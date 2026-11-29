//! The gradient of the integral-direct J/K energy on the device: the two-electron part of a
//! nuclear gradient with `jk: exact`, the device counterpart of linus-jk's exact gradient
//! (`gradient_2e`: linus-ints' four-center derivative contractions).
//!
//! For the total density D_t and the exact-exchange fraction a_x,
//!
//!   E_2e = 1/2 sum (ab|cd) D_t,ab D_t,cd - a_x/4 sum (ab|cd)_x D_t,ac D_t,bd    (closed shell),
//!   E_2e = 1/2 sum (ab|cd) D_t,ab D_t,cd - a_x/2 sum_s sum (ab|cd)_x D_s,ac D_s,bd  (open shell),
//!
//! (ab|cd)_x the integrals of the exchange operator: 1/r for HF and global hybrids, a
//! range-separated hybrid's attenuated a/r + b erf(omega r)/r with a_x = 1 (linus-base's
//! `exchange_parts`), and its gradient is
//! - J's: the J-engine's derivative pass ([`super::coulomb`]), its terms screened at
//!   [`DirectGradOptions::j_factor`] times the threshold (as the SCF's J);
//! - the exchange's: the derivative quartets ([`super::exchange_grad`]) at the threshold (the
//!   operator's: [`super::exchange_grad`]'s module docs), the CPU gradient's quartets.
//!
//! Both add to one fixed-point accumulator per atom ([`crate::detsum`]): the gradient is bitwise
//! reproducible run to run.

use super::coulomb::JEngineHost;
use super::exchange_grad::ExchangeGradHost;
use super::Profile;
use crate::cpu::{BasisSet, Operator, PairSet};
use crate::error::GpuError;

/// The options of the integral-direct J/K's gradient.
#[derive(Clone, Copy, Debug)]
pub struct DirectGradOptions {
    /// The quartet threshold of the exchange (the CPU gradient's: its Schwarz-derivative times
    /// density estimate).
    pub thresh: f64,
    /// The J-engine's term threshold relative to `thresh` ([`super::J_FACTOR`]).
    pub j_factor: f64,
    /// Time the exchange's launches (benchmarks; device events between the launches): any
    /// profile on ([`Profile::on`]; the gradient's kernels keep no statistics).
    pub profile: Profile,
}

impl DirectGradOptions {
    /// The CPU gradient's threshold `thresh`, the J-engine's factor of the SCF.
    pub fn new(thresh: f64) -> Self {
        DirectGradOptions {
            thresh,
            j_factor: super::J_FACTOR,
            profile: Profile::Off,
        }
    }
}

/// A gradient's exact exchange as linus-base's `exchange_parts` gives it: K's fraction `a_x` and
/// its operator `op` (1/r scaled by a_x for HF and global hybrids; a range-separated hybrid's
/// attenuated operator, its coefficients included, with a_x = 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradExchange {
    pub a_x: f64,
    pub op: Operator,
}

/// The packed host data of the gradient (no GPU needed): the J-engine's pairs with their
/// derivative expansions, and the exchange's derivative pairs (of its operator) with its
/// fraction when there is exact exchange.
#[derive(Clone, Debug)]
pub struct DirectGradHost {
    pub j: JEngineHost,
    pub k: Option<ExchangeGradHost>,
    pub opts: DirectGradOptions,
    /// The exact-exchange fraction (0 without exact exchange), set with `k`'s operator.
    a_x: f64,
}

impl DirectGradHost {
    /// Packs the derivative pairs `pairs` of `basis` (the CPU gradient's: index-ordered,
    /// derivative order >= 1), the exchange's for `exchange` (None or a_x 0: no exact exchange).
    /// An attenuated operator carries its coefficients: its a_x must be 1 (a contract error
    /// otherwise). CPU work runs on the current rayon pool.
    pub fn new(
        basis: &BasisSet,
        pairs: &PairSet,
        opts: DirectGradOptions,
        exchange: Option<GradExchange>,
    ) -> Result<DirectGradHost, GpuError> {
        let exchange = exchange.filter(|x| x.a_x != 0.0);
        if let Some(x) = exchange {
            if !x.op.is_coulomb() && x.a_x != 1.0 {
                return Err(GpuError::Contract(format!(
                    "direct gradient: an attenuated exchange operator with a_x {} (its \
                     coefficients carry the fraction: a_x 1)",
                    x.a_x
                )));
            }
        }
        let j = JEngineHost::new(basis, Some(pairs), true)?;
        let k = match exchange {
            Some(x) => Some(ExchangeGradHost::new(basis, pairs, opts.thresh, x.op)?),
            None => None,
        };
        Ok(DirectGradHost {
            j,
            k,
            opts,
            a_x: exchange.map_or(0.0, |x| x.a_x),
        })
    }

    /// The exact-exchange fraction (0 without exact exchange).
    pub fn a_x(&self) -> f64 {
        self.a_x
    }
}

#[cfg(feature = "gpu")]
pub use device::{DirectGradTimes, GpuDirectGrad};

#[cfg(feature = "gpu")]
mod device {
    use super::super::coulomb::GpuJEngine;
    use super::super::exchange_grad::GpuExchangeGrad;
    use super::*;
    use crate::blas::MatRef;
    use crate::detsum::DetAcc;
    use crate::engine::{Phases, Timeline};
    use crate::{DeviceBuf, Gpu};

    /// The device seconds of a gradient: J (the J-engine's derivative pass) and K (the
    /// derivative quartets).
    #[derive(Clone, Debug, Default)]
    pub struct DirectGradTimes {
        pub j: f64,
        pub k: f64,
    }

    impl Phases for DirectGradTimes {
        fn phases(&self) -> impl IntoIterator<Item = (&'static str, f64)> {
            [("j", self.j), ("k", self.k)]
        }
    }

    /// The device gradient of the integral-direct J/K (module docs).
    pub struct GpuDirectGrad {
        nbf: usize,
        opts: DirectGradOptions,
        j: GpuJEngine,
        /// The exchange's engine with its fraction a_x (None: no exact exchange).
        k: Option<(GpuExchangeGrad, f64)>,
        times: DirectGradTimes,
    }

    impl GpuDirectGrad {
        /// Uploads `host` and compiles the kernels it needs (together: [`Gpu::compile_batch`]).
        pub fn new(gpu: &Gpu, host: &DirectGradHost) -> Result<Self, GpuError> {
            gpu.compile_batch(|| {
                Ok(GpuDirectGrad {
                    nbf: host.j.pairs.nbf,
                    opts: host.opts,
                    j: GpuJEngine::new(gpu, &host.j)?,
                    k: match &host.k {
                        Some(k) => {
                            Some((GpuExchangeGrad::new(gpu, k, host.opts.profile)?, host.a_x))
                        }
                        None => None,
                    },
                    times: DirectGradTimes::default(),
                })
            })
        }

        /// Device bytes the engine holds.
        pub fn device_bytes(&self) -> usize {
            self.j.device_bytes() + self.k.as_ref().map_or(0, |(k, _)| k.device_bytes())
        }

        /// The exchange's device seconds per ordered class pair (profiling; zero otherwise; empty
        /// without exact exchange).
        pub fn k_class_seconds(&self) -> Vec<(&'static str, f64)> {
            self.k
                .as_ref()
                .map_or_else(Vec::new, |(k, _)| k.class_seconds())
        }

        /// The device seconds of the gradients so far.
        pub fn times(&self) -> &DirectGradTimes {
            &self.times
        }

        /// The gradient of E_2e (module docs) per atom with the setup's exact exchange (its
        /// operator and fraction, [`DirectGradHost::new`]) for the densities in `dens` (nbf x
        /// nbf each, back to back): closed shell (`restricted`) the total density; open shell
        /// the alpha and beta densities, then the total.
        pub fn gradient(
            &mut self,
            gpu: &Gpu,
            dens: &DeviceBuf<f64>,
            restricted: bool,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            let natom = self.j.natom();
            let n2 = self.nbf * self.nbf;
            let nmat = if restricted { 1 } else { 3 };
            if dens.len() < nmat * n2 {
                return Err(GpuError::Contract(format!(
                    "direct gradient: {nmat} densities of {} functions in a buffer of {}",
                    self.nbf,
                    dens.len()
                )));
            }
            let mut acc = DetAcc::new(gpu, 3 * natom)?;
            let mut tl = Timeline::new(gpu);
            let t0 = tl.mark()?;
            let dt = MatRef::new(dens, if restricted { 0 } else { 2 * n2 }, self.nbf);
            self.j.gradient(
                gpu,
                dt,
                self.opts.thresh * self.opts.j_factor,
                1.0,
                &mut acc,
            )?;
            let t = tl.close(|x: &mut DirectGradTimes| &mut x.j, t0)?;
            if let Some((k, a_x)) = self.k.as_mut() {
                let a_x = *a_x;
                // the CPU's exchange terms (linus-jk's SpinDensities): -a_x/4 D_t (x) D_t, or
                // -a_x/2 D_s (x) D_s per spin
                let coefs: &[f64] = if restricted {
                    &[-0.25 * a_x]
                } else {
                    &[-0.5 * a_x, -0.5 * a_x]
                };
                k.gradient(gpu, dens, coefs, &mut acc)?;
                tl.close(|x: &mut DirectGradTimes| &mut x.k, t)?;
            }
            tl.add_to(&mut self.times)?;
            let g = acc.to_f64(gpu)?;
            Ok((0..natom)
                .map(|a| [g[3 * a], g[3 * a + 1], g[3 * a + 2]])
                .collect())
        }
    }
}
