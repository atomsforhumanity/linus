//! The escalation's second stage: trust-region Newton steps on the exact orbital Hessian
//! (docs/internal/scfreg.md, part B).
//!
//! The escalation's quasi-Newton steps model the orbital Hessian by its orbital-energy diagonal.
//! On the soft mode of a degenerate open shell (a hole turning among equivalent orientations,
//! which an XC grid or a PCM surface breaks slightly) that model overestimates the curvature
//! 3e3 to 7e4 fold and gets its sign wrong where the mode is negative: L-BFGS then crawls at
//! the diagonal step, or takes steps far longer than the model holds, with nothing to shorten
//! them. Once the escalation's lowest max |F_ai| has not improved for
//! [`crate::ScfAlgorithm::newton_window`] iterations (`crate::control::EscalationRule`), each
//! step is instead:
//!
//! - the ratio test of the last step: its actual energy change against the model's; a step that
//!   raised the energy is undone (the step is taken again from where it started, within a smaller
//!   radius);
//! - Steihaug's truncated preconditioned CG for H s = -g within the trust radius (in the M-norm,
//!   M the orbital-energy differences floored as the quasi-Newton diagonal is), which stops at the
//!   boundary along a direction of zero or negative curvature, at a relative residual of
//!   [`CG_TOL`], or after [`MAX_PRODUCTS`] products;
//! - Hessian-vector products as one-sided differences of the orbital gradient along unit
//!   vectors, H u = [g(h u) - g(0)] / h, each one trial Fock build of the rotated orbitals
//!   ([`FockEvaluator::trial`]: every J/K, XC and environment term, of the density alone), from
//!   the gradient of the loop's own build at the current orbitals.
//!
//! Each step is one iteration of the SCF's budget; its trial builds are counted apart
//! ([`NewtonCounts`]). The products need the current iterate's build to be of the density alone
//! (`run` asks for one first), and the next accepted build, always a full one after trial
//! builds, puts back what the terms keep of the last state they saw.

use super::rotate;
use super::soscf::diagonal_hessian;
use super::StepFailure;
use crate::fock::FockEvaluator;
use crate::result::NewtonCounts;
use crate::stability::{orbital_gradient, rotated_gradient, unflatten};
use crate::state::OrbitalState;
use faer::{Mat, Par};
use linus_base::error::LinusError;

/// The finite-difference step of the one-sided Hessian-vector products (rad, along a unit
/// vector). On 12 escalations (atoms and diatomics in the gas phase and in cavities, B3LYP to
/// wB97M-V, HF) 1e-5 converged as many as central differences at 1e-4 at about half the trial
/// builds, and more in a cavity; 1e-6 lost one in a cavity (C-PCM HF), where the gradient's
/// rounding over the step starts to show (docs/internal/scfreg.md).
const FD_STEP: f64 = 1e-5;
/// Products per step at most: with the step's own iteration, a step costs at most
/// `MAX_PRODUCTS + 1` Fock builds. 20 rather than 10: the Pt atom (PBE/def2-TZVP), whose soft
/// d-shell rotations CG resolves only slowly with the diagonal preconditioner, hit 10 in 142 of
/// 146 steps and did not converge in 288 iterations; at 20 it converged in 17 Newton steps (160
/// iterations, against 241 with quasi-Newton steps alone), and the other escalations of the probe
/// set took as many or fewer builds.
pub const MAX_PRODUCTS: usize = 20;
/// CG stops once its residual is this fraction of the gradient. A fixed 0.1 rather than the
/// usual min(0.5, sqrt(|g|)): the tighter solves wander along near-free rotations (W4-11 SiH
/// wB97X-D3BJ: a two-cycle along the zero mode about the axis), and on the converging
/// escalations of the SCF sets 0.1 lost 4 where sqrt(|g|) lost 8, at 0.75x the Fock builds
/// (docs/internal/scfreg.md, P60 against P60-0.1).
pub const CG_TOL: f64 = 0.1;
/// The trust radius (M-norm) at the start, its largest value, and its smallest, below which a
/// step is never undone (its energy change is noise).
const RADIUS_START: f64 = 0.01;
const RADIUS_MAX: f64 = 0.3;
const RADIUS_MIN: f64 = 1e-5;
/// An energy change below 1e-13 |E| + 1e-12 Eh is noise: the ratio test then follows the
/// gradient norm.
const NOISE_REL: f64 = 1e-13;
const NOISE_ABS: f64 = 1e-12;

/// The point a step started from: what undoing it needs and what the ratio test compares.
struct Start {
    c: Vec<Mat<f64>>,
    energy: f64,
    g: Vec<f64>,
    m: Vec<f64>,
    /// The model's energy change (Eh) and the step's M-norm.
    pred: f64,
    snorm: f64,
}

/// The trust-region state across the stage's steps.
pub(crate) struct TrustNewton {
    radius: f64,
    last: Option<Start>,
    pub counts: NewtonCounts,
}

impl TrustNewton {
    pub fn new() -> Self {
        TrustNewton {
            radius: RADIUS_START,
            last: None,
            counts: NewtonCounts::default(),
        }
    }

    /// The next step is not compared with the last: the operator changed (the J/K builder's next
    /// approximation), or a stability step moved the orbitals.
    pub fn forget_last_step(&mut self) {
        self.last = None;
    }

    /// One step from the iterate `st` (its Fock matrices `f` per channel from a build of the
    /// density alone, its energy `energy`): new orbitals in `st`, or the step undone and taken
    /// again from where it started.
    pub fn step(
        &mut self,
        fock: &mut FockEvaluator<'_, '_>,
        st: &mut OrbitalState,
        f: &[&Mat<f64>],
        energy: f64,
        par: Par,
    ) -> Result<&'static str, StepFailure> {
        let nch = f.len();
        let nocc = &st.nocc[..nch];
        let mut c: Vec<Mat<f64>> = [&st.c_a, &st.c_b][..nch]
            .iter()
            .map(|&m| m.clone())
            .collect();
        let mut g = orbital_gradient(&c, f, nocc, par);
        let mut m = diagonal_hessian(&c, f, nocc, par);
        let mut e0 = energy;
        let mut name = "newton";
        if let Some(p) = self.last.take() {
            let actual = energy - p.energy;
            let noise = NOISE_REL * energy.abs() + NOISE_ABS;
            if actual > noise && p.snorm > RADIUS_MIN {
                // the step raised the energy: from where it started again, within a smaller radius
                (c, g, m, e0) = (p.c, p.g, p.m, p.energy);
                self.radius = (0.25 * p.snorm).max(RADIUS_MIN);
                self.counts.rejected += 1;
                name = "newton_reject";
            } else {
                // a predicted change below the energies' noise: the gradient norm decides
                let rho = if p.pred.abs() > noise {
                    actual / p.pred
                } else if norm(&g) < norm(&p.g) {
                    1.0
                } else {
                    0.5
                };
                if rho < 0.25 {
                    self.radius = (0.25 * p.snorm).max(RADIUS_MIN);
                } else if rho > 0.75 && p.snorm > 0.8 * self.radius {
                    self.radius = (2.0 * self.radius).min(RADIUS_MAX);
                }
            }
        }
        let cg = self.truncated_cg(fock, &c, nocc, &g, &m, par)?;
        self.counts.steps += 1;
        self.counts.trial_builds += cg.products;
        self.counts.negative_curvature += usize::from(cg.negative);
        // E(s) ~ E + 2 n (g.s + s.H s / 2): g = F_ai is the energy gradient over 2 n, n the
        // electrons per orbital (2 restricted, 1 unrestricted)
        let n = if st.restricted { 2.0 } else { 1.0 };
        let pred = 2.0 * n * (dot(&g, &cg.s) + 0.5 * dot(&cg.s, &cg.hs));
        let snorm = mdot(&cg.s, &cg.s, &m).sqrt();
        let nmo = c[0].ncols();
        let k = unflatten(&cg.s, nmo, nocc, 1.0);
        let new: Vec<Mat<f64>> = c
            .iter()
            .zip(&k)
            .zip(nocc)
            .map(|((cs, ks), &no)| rotate(cs, ks, no, par))
            .collect();
        let c_a = new[0].clone();
        let c_b = new[nch - 1].clone();
        self.last = Some(Start {
            c,
            energy: e0,
            g,
            m,
            pred,
            snorm,
        });
        st.set_orbitals(c_a, c_b, par);
        Ok(name)
    }

    /// Steihaug-Toint truncated preconditioned CG for H s = -g at the orbitals `c` within the trust
    /// radius (M-norm, `m` the diagonal preconditioner): the step and H s.
    fn truncated_cg(
        &self,
        fock: &mut FockEvaluator<'_, '_>,
        c: &[Mat<f64>],
        nocc: &[usize],
        g: &[f64],
        m: &[f64],
        par: Par,
    ) -> Result<Cg, StepFailure> {
        let mut failed: Option<LinusError> = None;
        let mut products = 0;
        let mut hess = |d: &[f64]| -> Vec<f64> {
            products += 1;
            let dn = norm(d);
            let u: Vec<f64> = d.iter().map(|x| x / dn).collect();
            let mut at = |cr: &[Mat<f64>]| match fock.trial(cr, nocc) {
                Ok(f) => f,
                Err(e) => {
                    failed.get_or_insert(e);
                    let n = cr[0].nrows();
                    (
                        vec![Mat::from_fn(n, n, |_, _| f64::NAN); cr.len()],
                        f64::NAN,
                    )
                }
            };
            let gh = rotated_gradient(&mut at, c, nocc, &u, FD_STEP, par);
            gh.iter()
                .zip(g)
                .map(|(p, q)| dn * (p - q) / FD_STEP)
                .collect()
        };
        let radius = self.radius;
        // the step length along d to the boundary ||s + tau d||_M = radius
        let boundary = |s: &[f64], d: &[f64]| {
            let (a, b, cc) = (
                mdot(d, d, m),
                2.0 * mdot(s, d, m),
                mdot(s, s, m) - radius * radius,
            );
            (-b + (b * b - 4.0 * a * cc).max(0.0).sqrt()) / (2.0 * a)
        };
        let n = g.len();
        let gn = norm(g);
        let mut s = vec![0.0; n];
        let mut hs = vec![0.0; n];
        if gn == 0.0 {
            // stationary already: no direction to take
            return Ok(Cg {
                s,
                hs,
                negative: false,
                products: 0,
            });
        }
        let mut r = g.to_vec();
        let mut z: Vec<f64> = r.iter().zip(m).map(|(x, w)| x / w).collect();
        let mut d: Vec<f64> = z.iter().map(|x| -x).collect();
        let mut rz = dot(&r, &z);
        let mut negative = false;
        for _ in 0..MAX_PRODUCTS {
            let hd = hess(&d);
            let dhd = dot(&d, &hd);
            if !dhd.is_finite() {
                return Err(match failed {
                    Some(e) => StepFailure::Fock(e),
                    None => StepFailure::NonFinite,
                });
            }
            if dhd <= 0.0 {
                // zero or negative curvature: to the boundary along d
                let tau = boundary(&s, &d);
                axpy(&mut s, tau, &d);
                axpy(&mut hs, tau, &hd);
                negative = true;
                break;
            }
            let alpha = rz / dhd;
            let s_new: Vec<f64> = s.iter().zip(&d).map(|(x, y)| x + alpha * y).collect();
            if mdot(&s_new, &s_new, m).sqrt() >= radius {
                let tau = boundary(&s, &d);
                axpy(&mut s, tau, &d);
                axpy(&mut hs, tau, &hd);
                break;
            }
            s = s_new;
            axpy(&mut hs, alpha, &hd);
            axpy(&mut r, alpha, &hd);
            if norm(&r) <= CG_TOL * gn {
                break;
            }
            z = r.iter().zip(m).map(|(x, w)| x / w).collect();
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            d = z.iter().zip(&d).map(|(x, y)| -x + beta * y).collect();
        }
        Ok(Cg {
            s,
            hs,
            negative,
            products,
        })
    }
}

/// A truncated CG solve: the step, H times it, whether it ended along zero or negative curvature,
/// and the products (trial builds) it took.
struct Cg {
    s: Vec<f64>,
    hs: Vec<f64>,
    negative: bool,
    products: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// a . M b for the diagonal M `m`.
fn mdot(a: &[f64], b: &[f64], m: &[f64]) -> f64 {
    a.iter().zip(b).zip(m).map(|((x, y), w)| x * y * w).sum()
}

/// y += a x.
fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(u, v)| *u += a * v);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fock::FockTerms;
    use crate::{ScfAlgorithm, ScfConfig, ScfInput};
    use linus_base::terms::{JkBuilder, JkOutput, JkRequest};
    use linus_core::timing::Timers;
    use linus_ints::operator::Operator;

    /// J = K = D / 4 for every density: a deterministic model whose energy is quartic in the
    /// orbitals, weak enough that its aufbau solutions are minima.
    struct Model;

    impl JkBuilder for Model {
        fn name(&self) -> String {
            "model".into()
        }

        fn compute(&mut self, req: &JkRequest, _par: Par) -> Result<JkOutput, LinusError> {
            let d: Vec<Mat<f64>> = req.dens.iter().map(|d| d * 0.25).collect();
            Ok(JkOutput {
                j: d.clone(),
                k: d,
                k_energy: None,
                seconds: Default::default(),
            })
        }
    }

    /// From the SCF's converged orbitals turned by up to 0.05 rad, Newton steps (restricted: one
    /// channel's builds) come back to its energy with max |F_ai| below 1e-10, each step's energy at
    /// or below the last accepted one's, at most `MAX_PRODUCTS` trial builds a step.
    fn newton_returns(restricted: bool, nocc: [usize; 2]) {
        let n = 7;
        let h = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.3 * i as f64 - 1.0
            } else {
                -0.2 / (1.0 + (i as f64 - j as f64).abs())
            }
        });
        let s = Mat::<f64>::identity(n, n);
        let inp = ScfInput {
            h: h.as_ref(),
            s: s.as_ref(),
            e_nuc: 0.0,
            nalpha: nocc[0],
            nbeta: nocc[1],
            exchange: Some(Operator::Coulomb),
            guess_density: None,
            geometry: None,
        };
        let opts = ScfConfig {
            restricted: Some(restricted),
            ..ScfConfig::default()
        };
        let r = crate::run_scf(&inp, &mut Model, None, None, &opts, Par::Seq).unwrap();
        assert!(r.converged);
        let mut jk = Model;
        let algo = ScfAlgorithm::default();
        let mut fock = FockEvaluator::new(
            FockTerms::new(&mut jk, None, None),
            &inp,
            s.as_ref(),
            restricted,
            &algo,
            Par::Seq,
        );
        let turn = |c: &Mat<f64>, no: usize| {
            let k = Mat::from_fn(n - no, no, |a, i| 0.05 * ((a + 2 * i) as f64).cos());
            rotate(c, &k, no, Par::Seq)
        };
        let mut st = OrbitalState::new(restricted, nocc, n, Mat::zeros(n, n), Mat::zeros(n, n));
        st.set_orbitals(turn(&r.c_a, nocc[0]), turn(&r.c_b, nocc[1]), Par::Seq);
        let mut tn = TrustNewton::new();
        let mut timers = Timers::default();
        let mut accepted = f64::INFINITY;
        for _ in 0..40 {
            let ev = fock.evaluate(&st, true, &mut timers).unwrap();
            if ev.gmax < 1e-10 {
                assert!(
                    (ev.energy - r.energy).abs() < 1e-10,
                    "{} {}",
                    ev.energy,
                    r.energy
                );
                let c = tn.counts;
                assert!(
                    c.steps > 3 && c.trial_builds <= MAX_PRODUCTS * c.steps,
                    "{c:?}"
                );
                return;
            }
            let f = if restricted {
                vec![&ev.fa]
            } else {
                vec![&ev.fa, &ev.fb]
            };
            let name = tn
                .step(&mut fock, &mut st, &f, ev.energy, Par::Seq)
                .unwrap();
            if name == "newton" {
                assert!(
                    ev.energy <= accepted + 1e-12,
                    "{} after {accepted}",
                    ev.energy
                );
                accepted = ev.energy;
            }
        }
        panic!("no convergence: {:?}", tn.counts);
    }

    #[test]
    fn newton_steps_converge_a_restricted_model() {
        newton_returns(true, [2, 2]);
    }

    #[test]
    fn newton_steps_converge_an_unrestricted_model() {
        newton_returns(false, [3, 2]);
    }
}
