//! The analyses of converged points: the host loop's stability analysis of a converged UHF/UKS
//! point and its step along a negative mode (`analyse`; for a Hessian SCF its search at the
//! accepted point is the zero-mode check's record, [`point_check`]), and, for both loops, the
//! zero-mode check where no search ran at the accepted point ([`mode_check`]) and the closed-shell
//! probe of RHF/RKS points (D36, [`closed_shell_probe`]). The Davidson searches are `super::stability`'s; they run on the SCF's
//! own Fock builds through [`RotatedGradient`]: the host loop's trial evaluations
//! (`HostRotations`) or the device loop's rotations (`linus::backend::gpu::scf_control`).

use super::accel::rotate;
use super::control::Analysis;
use super::fock::FockEvaluator;
use super::stability::{
    closed_shell_mode, lowest_hessian_mode, orbital_gradient, rotated_gradient, rotation_towards,
    unflatten, ClosedShellProbe, RotatedGradient, Search, StabilityCheck, Starts, PROBE_NEGATIVE,
};
use super::state::OrbitalState;
use super::{ModeCheck, ScfConfig};
use faer::Mat;
use linus_base::error::LinusError;
use linus_base::progress::Progress;
use linus_base::symmetry::ao::AoGroup;
use linus_core::timing::Timers;
use std::time::Instant;

/// The host loop's rotations of the reference orbitals `c` (per spin, `nocc` occupied): trial
/// evaluations of the Fock evaluator; a failed build gives NaN and keeps its error. Settling puts
/// back the accepted state `st`.
pub(crate) struct HostRotations<'f, 't, 'm> {
    fock: &'f mut FockEvaluator<'t, 'm>,
    st: &'f OrbitalState,
    c: Vec<Mat<f64>>,
    nocc: [usize; 2],
    failed: Option<LinusError>,
}

impl<'f, 't, 'm> HostRotations<'f, 't, 'm> {
    pub fn new(
        fock: &'f mut FockEvaluator<'t, 'm>,
        st: &'f OrbitalState,
        c: Vec<Mat<f64>>,
        nocc: [usize; 2],
    ) -> Self {
        HostRotations {
            fock,
            st,
            c,
            nocc,
            failed: None,
        }
    }

    /// The UHF/UKS Fock matrices and energy of the orbitals `c` (a trial evaluation; NaN after a
    /// failed build).
    fn evaluate(&mut self, c: &[Mat<f64>]) -> (Vec<Mat<f64>>, f64) {
        trial(self.fock, &mut self.failed, c, &self.nocc)
    }
}

/// A trial evaluation of `fock` at the orbitals `c` (`nocc` occupied), NaN after a failed build,
/// whose error goes to `failed` (the first one stays).
fn trial(
    fock: &mut FockEvaluator<'_, '_>,
    failed: &mut Option<LinusError>,
    c: &[Mat<f64>],
    nocc: &[usize],
) -> (Vec<Mat<f64>>, f64) {
    match fock.trial(c, nocc) {
        Ok(f) => f,
        Err(e) => {
            failed.get_or_insert(e);
            let n = c[0].nrows();
            let nan = Mat::from_fn(n, n, |_, _| f64::NAN);
            (vec![nan.clone(), nan], f64::NAN)
        }
    }
}

impl RotatedGradient for HostRotations<'_, '_, '_> {
    type Error = LinusError;

    fn nmo(&self) -> usize {
        self.c[0].ncols()
    }

    fn nocc(&self) -> [usize; 2] {
        self.nocc
    }

    fn orbital(&mut self, s: usize, p: usize) -> Vec<f64> {
        (0..self.c[s].nrows()).map(|r| self.c[s][(r, p)]).collect()
    }

    fn orbitals(&mut self, s: usize) -> Mat<f64> {
        self.c[s].clone()
    }

    fn gradient(&mut self, v: &[f64], h: f64) -> Vec<f64> {
        let HostRotations {
            fock,
            c,
            nocc,
            failed,
            ..
        } = self;
        let par = fock.par;
        let mut fock_at = |cr: &[Mat<f64>]| trial(fock, failed, cr, &nocc[..]);
        rotated_gradient(&mut fock_at, c, &nocc[..], v, h, par)
    }

    fn failure(&mut self) -> Option<LinusError> {
        self.failed.take()
    }

    fn settle(&mut self) -> Result<bool, LinusError> {
        self.fock.settle(self.st)
    }
}

/// What a stability analysis found.
pub(crate) enum Outcome {
    /// The probe found no negative mode: the converged point stands (the terms were put back at
    /// it, counted in the record's builds).
    ProbeMinimum,
    /// No negative mode: a minimum.
    Minimum,
    /// A negative mode, but no rotation along it lowers the energy (down to 1/64 of the unit
    /// mode, where a mode of eigenvalue theta below `PROBE_NEGATIVE` changes it by theta t^2,
    /// -2.4e-8 Eh or more, unless its well is shallower still): the analysis cannot tell the
    /// point from a saddle. It stands, recorded ([`StabilityCheck::no_descent`]) and warned about
    /// (`stability_unresolved`), never as a minimum (docs/internal/scfstab.md).
    NoDescent,
    /// The orbitals rotated along the negative mode, which lowered the energy.
    Step(Vec<Mat<f64>>),
}

/// What an analysis reads of the SCF.
pub(crate) struct AnalysisInput<'a> {
    /// The converged iteration and its energy.
    pub iter: usize,
    pub energy: f64,
    /// The converged Fock matrices.
    pub fa: &'a Mat<f64>,
    pub fb: &'a Mat<f64>,
    /// The occupied orbitals of the lowest-energy iterate (the saddle check's first direction).
    pub lowest: Option<&'a Vec<Mat<f64>>>,
    /// The molecule's point group on its basis (None: the searches ignore symmetry).
    pub group: Option<&'a AoGroup>,
    pub progress: &'a Progress,
}

/// The stability analysis `a` of a converged UHF/UKS point (`st`, the converged state): the lowest
/// orbital-Hessian mode by Davidson iterations at the canonical orbitals of the state's occupied
/// space in the converged Fock matrices ([`OrbitalState::canonical_orbitals`], the SCF's final
/// orbitals; the probe's one-sided products first, then the full analysis' central differences if
/// it finds a negative mode), and along a negative mode the lowest energy of the rotations by 0.25,
/// 0.5 and 1, else the first lower one of 0.125 halved down to 1/64.
pub(crate) fn analyse(
    fock: &mut FockEvaluator<'_, '_>,
    st: &OrbitalState,
    a: &Analysis,
    inp: &AnalysisInput<'_>,
) -> Result<(Outcome, StabilityCheck), LinusError> {
    let (par, s, x) = (fock.par, fock.s, fock.x);
    // the reference: the canonical orbitals of the converged state's own occupied space, the
    // SCF's final orbitals. After rotations (the escalation's quasi-Newton steps) the occupied set
    // need not be the aufbau set of the converged Fock matrices, whose aufbau eigenvectors were
    // another determinant: its negative mode was not the state's, and no step along it lowered
    // the state's energy (docs/internal/scfstab.md)
    let reference = |ch: usize, f: &Mat<f64>| {
        st.canonical_orbitals(ch, f, x, s, par).ok_or_else(|| {
            LinusError::Numerical(
                "the stability analysis: a converged Fock matrix with non-finite elements".into(),
            )
        })
    };
    let (eps_ca, cca) = reference(0, inp.fa)?;
    let (eps_cb, ccb) = reference(1, inp.fb)?;
    let nocc = st.nocc;
    let cs = vec![cca, ccb];
    // (the lowest iterate is kept for the escalation too: the direction only with the saddle check)
    let guess = inp
        .lowest
        .filter(|_| a.towards_lowest)
        .map(|lo| rotation_towards(&cs, lo, &nocc, s, par));
    let e_here = inp.energy;
    let eps_c: [&[f64]; 2] = [&eps_ca, &eps_cb];
    // the probe's products are one-sided, from the converged point's gradient
    let g0 = a
        .probing
        .then(|| orbital_gradient(&cs, &[inp.fa, inp.fb], &nocc, par));
    let mut rot = HostRotations::new(fock, st, cs, nocc);
    // one search per irrep of the converged state's symmetry (the single lowest pair without)
    let starts = Starts::new(&mut rot, &eps_c, inp.group, s);
    let first = lowest_hessian_mode(
        &mut rot,
        &starts,
        Search {
            products: a.products,
            g0: g0.as_deref(),
            guess,
            guess_first: a.saddle_fired,
            irrep: None,
            stop_below: PROBE_NEGATIVE,
        },
    );
    let searched = first.searched;
    let (mut theta, mut rnorm, mut mode, mut irrep) =
        (first.theta, first.residual, first.vector, first.irrep);
    let (mut dav_it, mut nfb) = (first.iterations, first.builds);
    // the Ritz value bounds the lowest eigenvalue from above: a negative probe is a negative mode;
    // converge it with the full analysis from the probe's vector, in the probe's irrep
    let probe_only = a.probing && theta >= PROBE_NEGATIVE;
    if a.probing && !probe_only {
        let full = lowest_hessian_mode(
            &mut rot,
            &starts,
            Search {
                products: super::control::FULL_PRODUCTS,
                g0: None,
                guess: Some(mode),
                guess_first: true,
                irrep: Some(irrep),
                stop_below: PROBE_NEGATIVE,
            },
        );
        (theta, rnorm, mode, irrep) = (full.theta, full.residual, full.vector, full.irrep);
        dav_it += full.iterations;
        nfb += full.builds;
    }
    let mut chk = StabilityCheck {
        iter: inp.iter,
        e_above_min: a.e_above,
        eigenvalue: theta,
        residual: rnorm,
        davidson_iterations: dav_it,
        fock_builds: 0,
        step: 0.0,
        de: 0.0,
        probe: probe_only,
        no_descent: false,
        irreps: starts.record(irrep, searched),
    };
    // a negative mode: the lowest energy of three steps along it, else a shorter one
    // the reference rotated by t along the mode
    let rotated = |c: &[Mat<f64>], t: f64| -> Vec<Mat<f64>> {
        let k = unflatten(&mode, c[0].ncols(), &nocc, t);
        c.iter()
            .zip(&k)
            .zip(nocc)
            .map(|((c, ks), no)| rotate(c, ks, no, par))
            .collect()
    };
    let mut best: Option<(f64, f64, Vec<Mat<f64>>)> = None;
    if theta < PROBE_NEGATIVE {
        for t in [0.25, 0.5, 1.0] {
            let cr = rotated(&rot.c, t);
            let (_, e_t) = rot.evaluate(&cr);
            nfb += 1;
            if e_t < best.as_ref().map_or(e_here, |b| b.1) {
                best = Some((t, e_t, cr));
            }
        }
        // none of them lowers the energy: the minimum along the mode lies closer than 0.25 (a
        // shallow well whose quartic term already wins there; HF+ r2SCAN: eigenvalue -1.7e-3,
        // minimum 1.1e-5 Eh down near 0.1). Halve the step down to 1/64 and take the first that
        // lowers it.
        if !best.as_ref().is_some_and(|b| b.1 < e_here - 1e-9) {
            let mut t = 0.125;
            while t > 0.01 {
                let cr = rotated(&rot.c, t);
                let (_, e_t) = rot.evaluate(&cr);
                nfb += 1;
                if e_t < e_here - 1e-9 {
                    best = Some((t, e_t, cr));
                    break;
                }
                t *= 0.5;
            }
        }
    }
    chk.fock_builds = nfb;
    if let Some(e) = rot.failure() {
        return Err(e);
    }
    let e_above = a.e_above;
    inp.progress.line(format_args!("          stability: lowest Hessian eigenvalue {theta:+.3e} (residual {rnorm:.1e}, {dav_it} Davidson iterations, {nfb} Fock builds), converged {e_above:.2e} Eh above the lowest energy visited"));
    if probe_only {
        // the probe found no negative mode: the SCF ends as it would have without it (the
        // converged Fock matrices, energy and density are untouched); its builds left the terms at
        // a rotated density, which one build at the converged state puts back
        if rot.settle()? {
            chk.fock_builds += 1;
        }
        return Ok((Outcome::ProbeMinimum, chk));
    }
    match best.filter(|b| b.1 < e_here - 1e-9) {
        Some((t, e_t, cr)) => {
            (chk.step, chk.de) = (t, e_t - e_here);
            inp.progress.line(format_args!(
                "          stability: step {t} along the mode, dE {:+.3e}; restarting",
                e_t - e_here
            ));
            Ok((Outcome::Step(cr), chk))
        }
        None if theta < PROBE_NEGATIVE => {
            chk.no_descent = true;
            inp.progress.line(format_args!(
                "          stability: no step along the mode lowers the energy; the point stands, not verified a minimum"
            ));
            Ok((Outcome::NoDescent, chk))
        }
        None => Ok((Outcome::Minimum, chk)),
    }
}

/// The zero-mode check's record of a Hessian SCF from the search at the point it accepted, `chk`
/// (the trigger's probe with the check's products, or the full analysis that found the point a
/// minimum), which took `seconds`.
pub fn point_check(chk: &StabilityCheck, seconds: f64) -> ModeCheck {
    ModeCheck {
        eigenvalue: chk.eigenvalue,
        residual: chk.residual,
        fock_builds: chk.fock_builds,
        seconds,
        irreps: chk.irreps,
    }
}

/// The zero-mode check of a converged UHF/UKS SCF where no search ran at the accepted point (the
/// analyses' budget spent, a plateau accepted), on either loop: `opts.mode_check` one-sided
/// Davidson products of `rot` per irrep of `starts` (at the final orbitals; `g0` their gradient)
/// for the lowest orbital-Hessian eigenvalue's estimate, the terms put back afterwards; timed from
/// `t0`. A record: the SCF has ended.
pub fn mode_check<R: RotatedGradient + ?Sized>(
    rot: &mut R,
    starts: &Starts,
    g0: &[f64],
    opts: &ScfConfig,
    t0: Instant,
    timers: &mut Timers,
) -> Result<ModeCheck, R::Error> {
    let m = lowest_hessian_mode(
        rot,
        starts,
        Search {
            products: opts.mode_check,
            g0: Some(g0),
            guess: None,
            guess_first: false,
            irrep: None,
            stop_below: super::MODE_CHECK_THRESHOLD,
        },
    );
    let (theta, rnorm, nfb) = (m.theta, m.residual, m.builds);
    if let Some(e) = rot.failure() {
        return Err(e);
    }
    // the check's builds left the terms at a rotated density: one build at the SCF's last state
    // puts back what they keep, counted in its builds
    let nfb = nfb + usize::from(rot.settle()?);
    let secs = t0.elapsed().as_secs_f64();
    timers.add("mode_check", secs);
    opts.progress.line(format_args!("          mode check: lowest orbital-Hessian eigenvalue <= {theta:+.3e} (residual {rnorm:.1e}, {nfb} Fock builds, {secs:.2} s)"));
    Ok(ModeCheck {
        eigenvalue: theta,
        residual: rnorm,
        fock_builds: nfb,
        seconds: secs,
        irreps: starts.record(m.irrep, m.searched),
    })
}

/// The closed-shell probe (D36) of the RHF/RKS record `rec` that passed its gate, on either loop:
/// one-sided products of the UHF/UKS orbital Hessian with `rot` (at the final orbitals, alpha =
/// beta; `g0` the gradient) from the external start of each irrep of `starts` (both spins'
/// energies the restricted ones), the terms put back afterwards; timed from `t0`. A record only.
pub fn closed_shell_probe<R: RotatedGradient + ?Sized>(
    rot: &mut R,
    rec: &mut ClosedShellProbe,
    starts: &Starts,
    g0: &[f64],
    opts: &ScfConfig,
    t0: Instant,
    timers: &mut Timers,
) -> Result<(), R::Error> {
    let m = closed_shell_mode(rot, starts, rec.products, g0);
    let (theta, rnorm, mode, nfb) = (m.theta, m.residual, m.vector, m.builds);
    rec.irreps = Some(starts.record(m.irrep, m.searched));
    if let Some(e) = rot.failure() {
        return Err(e);
    }
    // the probe's builds left the terms at a rotated density: one build at the SCF's last state
    // (restricted) puts back what they keep, counted
    let nfb = nfb + usize::from(rot.settle()?);
    let secs = t0.elapsed().as_secs_f64();
    timers.add("closed_shell_probe", secs);
    rec.ran(theta, rnorm, &mode, nfb, secs);
    opts.progress.line(format_args!(
        "          closed-shell probe: HOMO-LUMO gap {:.3e}, lowest UHF/UKS orbital-Hessian eigenvalue <= {theta:+.3e} ({:?}, residual {rnorm:.1e}, {nfb} Fock builds, {secs:.2} s)",
        rec.gap.unwrap_or(f64::NAN),
        rec.kind
    ));
    Ok(())
}

/// The host loop's rotations at the final orbitals `c` (per spin, `nocc` occupied) and their
/// gradient for the converged Fock matrices `f`: the mode check's and the closed-shell probe's.
pub(crate) fn host_rotations<'f, 't, 'm>(
    fock: &'f mut FockEvaluator<'t, 'm>,
    st: &'f OrbitalState,
    c: Vec<Mat<f64>>,
    f: [&Mat<f64>; 2],
    nocc: [usize; 2],
) -> (HostRotations<'f, 't, 'm>, Vec<f64>) {
    let g0 = orbital_gradient(&c, &f, &nocc, fock.par);
    (HostRotations::new(fock, st, c, nocc), g0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::FULL_PRODUCTS;
    use crate::fock::FockTerms;
    use crate::{ScfAlgorithm, ScfInput};
    use faer::Par;
    use linus_base::terms::{EnvironmentTerm, JkBuilder, JkOutput, JkRequest, XcDensity};

    /// No electron-electron terms: the Fock matrix is the core Hamiltonian at every density, and
    /// the orbital Hessian of a determinant occupying its eigenvectors is e_a - e_i per spin.
    struct NoJk;

    impl JkBuilder for NoJk {
        fn name(&self) -> String {
            "none".into()
        }

        fn compute(&mut self, req: &JkRequest, _par: Par) -> Result<JkOutput, LinusError> {
            let z = |d: &Mat<f64>| Mat::zeros(d.nrows(), d.ncols());
            Ok(JkOutput {
                j: req.dens.iter().map(z).collect(),
                k: req.dens.iter().map(z).collect(),
                k_energy: None,
                seconds: Default::default(),
            })
        }
    }

    /// The energy a (b^T D b)^2 of the total density D in the orbital b, and its potential
    /// 2a (b^T D b) b b^T: zero, with a zero potential, at a state that leaves b empty, and quartic
    /// in a rotation that fills it.
    struct Quartic {
        a: f64,
        b: Vec<f64>,
    }

    impl EnvironmentTerm for Quartic {
        fn name(&self) -> &'static str {
            "quartic"
        }

        fn compute(
            &mut self,
            d: &XcDensity<'_>,
            _par: Par,
        ) -> Result<(f64, Option<Mat<f64>>), LinusError> {
            let n = self.b.len();
            let w: f64 = (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| self.b[i] * (d.da[(i, j)] + d.db[(i, j)]) * self.b[j])
                .sum();
            let v = Mat::from_fn(n, n, |i, j| 2.0 * self.a * w * self.b[i] * self.b[j]);
            Ok((self.a * w * w, Some(v)))
        }
    }

    /// The analysis of a UHF state (2 alpha, 1 beta electrons) of a model without
    /// electron-electron terms whose core Hamiltonian has the eigenvalues `e`, with the alpha
    /// electrons in its eigenvectors `alpha` (the beta one in the lowest) reached by rotations (as
    /// after the escalation), and with the energy `quartic` (a (b^T D b)^2 in the first empty alpha
    /// eigenvector b) when given: the outcome and its record.
    fn analyse_model(
        e: [f64; 4],
        alpha: [usize; 2],
        quartic: Option<f64>,
    ) -> (Outcome, StabilityCheck) {
        let n = 4;
        // eigenvectors U (orthogonal, from a symmetric matrix's), h = U diag(e) U^T, S = 1
        let a = Mat::from_fn(n, n, |i, j| {
            ((i * 7 + j * 3) % 5) as f64 + (i == j) as u8 as f64
        });
        let (_, u) = linus_base::linalg::eigh((&a + a.transpose()).as_ref(), Par::Seq);
        let h = Mat::from_fn(n, n, |i, j| {
            (0..n).map(|k| u[(i, k)] * e[k] * u[(j, k)]).sum()
        });
        let s = Mat::<f64>::identity(n, n);
        let inp = ScfInput {
            h: h.as_ref(),
            s: s.as_ref(),
            e_nuc: 0.0,
            nalpha: 2,
            nbeta: 1,
            exchange: None,
            guess_density: None,
            geometry: None,
        };
        // occupied first, in the order given; the rest after
        let rest = |occ: &[usize]| -> Vec<usize> {
            occ.iter()
                .copied()
                .chain((0..n).filter(|k| !occ.contains(k)))
                .collect()
        };
        let order = |occ: &[usize]| -> Mat<f64> {
            let cols = rest(occ);
            Mat::from_fn(n, n, |i, j| u[(i, cols[j])])
        };
        let mut st = OrbitalState::new(false, [2, 1], n, Mat::zeros(n, n), Mat::zeros(n, n));
        st.set_orbitals(order(&alpha), order(&[0]), Par::Seq);
        let algo = ScfAlgorithm::default();
        let mut jk = NoJk;
        let b = rest(&alpha)[2];
        let mut env = quartic.map(|a| Quartic {
            a,
            b: (0..n).map(|i| u[(i, b)]).collect(),
        });
        let terms = FockTerms::new(&mut jk, None, env.as_mut().map(|q| q as _));
        let mut fock = FockEvaluator::new(terms, &inp, s.as_ref(), false, &algo, Par::Seq);
        let ev = fock.evaluate(&st, true, &mut Timers::default()).unwrap();
        let a = Analysis {
            probing: false,
            products: FULL_PRODUCTS,
            e_above: 0.0,
            towards_lowest: false,
            saddle_fired: false,
        };
        let progress = Progress::off();
        let ainp = AnalysisInput {
            iter: 1,
            energy: ev.energy,
            fa: &ev.fa,
            fb: &ev.fb,
            lowest: None,
            group: None,
            progress: &progress,
        };
        analyse(&mut fock, &st, &a, &ainp).unwrap()
    }

    /// A non-aufbau state is analysed in its own occupied space (docs/internal/scfstab.md): alpha
    /// in eigenvectors 0 and 2 leaves eigenvector 1 empty 0.1 Eh below an occupied one, a saddle
    /// with the eigenvalue e_1 - e_2 = -0.1, and the step along it lowers the energy. The aufbau
    /// eigenvectors of the same Fock matrix (alpha in 0 and 1) are another determinant, a minimum
    /// (lowest eigenvalue +0.1): the analysis used to find that and accept the saddle. The aufbau
    /// state itself is a minimum.
    #[test]
    fn a_non_aufbau_state_is_analysed_in_its_own_occupied_space() {
        let e = [-1.0, -0.6, -0.5, 0.2];
        let (out, chk) = analyse_model(e, [0, 2], None);
        assert!(matches!(out, Outcome::Step(_)), "{chk:?}");
        assert!((chk.eigenvalue + 0.1).abs() < 1e-5, "{chk:?}");
        assert!(
            chk.step > 0.0 && chk.de < -1e-2 && !chk.no_descent,
            "{chk:?}"
        );
        let (out, chk) = analyse_model(e, [0, 1], None);
        assert!(matches!(out, Outcome::Minimum), "{chk:?}");
        assert!((chk.eigenvalue - 0.1).abs() < 1e-5, "{chk:?}");
        assert_eq!((chk.step, chk.no_descent), (0.0, false));
    }

    /// A negative mode no step descends is not a minimum: the hole 2e-4 Eh below the occupied
    /// orbital gives the eigenvalue -2e-4, and the quartic energy 2 (b^T D b)^2 of filling it
    /// raises the energy at every trial rotation, 1/64 to 1 (E(t) = -2e-4 sin^2 t + 2 sin^4 t: a
    /// well 5e-9 Eh deep at t = 0.007). The analysis ends `NoDescent`, recorded, never `Minimum`.
    #[test]
    fn a_negative_mode_no_step_descends_is_not_a_minimum() {
        let (out, chk) = analyse_model([-1.0, -0.5002, -0.5, 0.2], [0, 2], Some(2.0));
        assert!(matches!(out, Outcome::NoDescent), "{chk:?}");
        assert!(
            chk.eigenvalue < PROBE_NEGATIVE && chk.eigenvalue > -3e-4,
            "{chk:?}"
        );
        assert!(
            chk.no_descent && chk.step == 0.0 && chk.de == 0.0,
            "{chk:?}"
        );
    }
}
