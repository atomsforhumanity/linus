//! Integral-direct Coulomb and exchange matrices on the device (`jk: exact`), without a
//! density-fitting tensor: the device counterpart of linus-jk's `FastJk` over linus-ints'
//! `JkPlan`.
//!
//! - J by the Hermite J-engine ([`coulomb`]): the ket pair primitives' Hermite densities against
//!   every bra pair primitive, Cauchy-Schwarz screening over Hermite functions.
//! - K by screened shell quartets ([`exchange`]): the CPU's `JkPlan`'s pairs and quartet rule at
//!   its threshold, with the GPU's own primitive cut ([`K_PRIM_FACTOR`]), fixed-point digestion
//!   (bitwise reproducible).
//!
//! `GpuDirectJk::build` takes a symmetric density and a screening threshold; an SCF passes its
//! difference densities with a tighter threshold for incremental builds, as `FastJk` does (the
//! caller keeps the previous matrices).
//!
//! The J-engine screens each (bra, ket) primitive term at its own threshold,
//! [`DirectJkOptions::j_factor`] times the build's: its bound is per element of J, where the
//! quartet threshold of the CPU's J bounds the integral times the density, so the factor keeps
//! the J-engine's error below the CPU's own screening error.
//!
//! Coverage: closed- and open-shell densities alike (one density per call), orbital l <= 3
//! (spherical d and f; [`covers`]), J of the Coulomb operator, K of the Coulomb or an attenuated
//! operator.

pub mod coulomb;
pub mod exchange;
pub mod exchange_grad;
pub mod grad;

pub use coulomb::JEngineHost;
pub use exchange::{BlockForm, ClassCounts, ExchangeHost, Profile};
pub use exchange_grad::ExchangeGradHost;
pub use grad::{DirectGradHost, DirectGradOptions, GradExchange};
#[cfg(feature = "gpu")]
pub use grad::{DirectGradTimes, GpuDirectGrad};

use crate::cpu::{BasisSet, JkOptions, Operator, PairSet};
use crate::error::GpuError;

/// How the J-engine's threshold follows a build's (module docs): measured on la18 and
/// u1an39/def2-SVP (docs/internal/h2/direct-k.md).
pub const J_FACTOR: f64 = 1e-2;

/// The exchange's primitive quartets are skipped below this times a build's threshold (each
/// quartet's own Schwarz bound and density factor; [`exchange`]). At the converged B3LYP densities
/// of urea376 and water768 it keeps tr(D K) within 7e-12 of K without primitive screening, for 1 %
/// of K's time (1e-2, the CPU's factor: 5.7e-11 and 7.3e-11; docs/internal/h2/direct-k.md).
pub const K_PRIM_FACTOR: f64 = 1e-3;

/// The options of the integral-direct J/K.
#[derive(Clone, Copy, Debug)]
pub struct DirectJkOptions {
    /// The exchange's quartet threshold of full builds (the CPU's `jk.screening`): the layout's
    /// pairs and primitives, and the quartet rule (linus-ints' `JkOptions::thresh`).
    pub thresh: f64,
    /// The layout's primitive pairs at `prim_factor` times the threshold (linus-ints'
    /// `PRIM_FACTOR`: the CPU's pairs and primitives).
    pub prim_factor: f64,
    /// The exchange's primitive quartets at `quartet_prim_factor` times a build's threshold
    /// ([`K_PRIM_FACTOR`]).
    pub quartet_prim_factor: f64,
    /// The J-engine's term threshold relative to a build's ([`J_FACTOR`]).
    pub j_factor: f64,
    /// Profiling (benchmarks, tests): the exchange's statistics ([`Profile`]). Off: the
    /// production kernels, no per-launch events.
    pub profile: Profile,
    /// The exchange's block form ([`BlockForm`]: the same K bit for bit in either, the speed of
    /// the device's class): the caller's choice by the card (linus: its device policy's
    /// `k_block_rich`, decision D27; the crate's tests and benchmarks: `BlockForm::of_device`).
    /// [`DirectJkOptions::new`] takes the lean form.
    pub block_form: BlockForm,
}

impl DirectJkOptions {
    /// The CPU's options at the quartet threshold `thresh`.
    pub fn new(thresh: f64) -> Self {
        DirectJkOptions {
            thresh,
            prim_factor: crate::cpu::PRIM_FACTOR,
            quartet_prim_factor: K_PRIM_FACTOR,
            j_factor: J_FACTOR,
            profile: Profile::Off,
            block_form: BlockForm::Lean,
        }
    }
}

/// The packed host data of the integral-direct J/K (no GPU needed).
#[derive(Clone, Debug)]
pub struct DirectJkHost {
    pub j: JEngineHost,
    pub k: ExchangeHost,
    pub opts: DirectJkOptions,
}

/// Whether the integral-direct J/K's kernels cover `basis`: Err(why) where they do not (orbital
/// l above [`crate::kernels::directk_gen::MAX_L`] for K or [`crate::kernels::jengine_gen::MAX_K`]
/// / 2 for J; Cartesian d and higher). The one rule: linus's plan asks it before placing
/// `jk: exact` on the device, and the setup checks it again. The gradient's: [`covers_gradient`].
pub fn covers(basis: &BasisSet) -> Result<(), String> {
    use crate::kernels::{directk_gen::MAX_L, jengine_gen::MAX_K};
    let lmax = MAX_L.min(MAX_K / 2);
    for s in &basis.shells {
        if s.l > lmax {
            return Err(format!(
                "the integral-direct J/K's kernels have orbital l <= {lmax}, the basis has l = {}",
                s.l
            ));
        }
        if s.l >= 2 && !s.pure {
            return Err(format!(
                "the integral-direct J/K's kernels are spherical; the basis has Cartesian l = {}",
                s.l
            ));
        }
    }
    Ok(())
}

/// The source prelude of the exchange kernels' variant for the two-electron operator `op`, pasted
/// in front of the generated operator header (`operator.cuh`,
/// [`crate::kernels::directk_gen::OPERATOR`]): nothing for 1/r, `DK_ATTEN` for an attenuated or
/// long-range operator (linus-ints' coulomb / r + long_range erf(omega r) / r), whose Boys stage
/// sums the two terms'. One rule with `operator_args` (feature `gpu`) for every engine that
/// compiles the generated exchange kernels.
pub fn operator_prelude(op: Operator) -> &'static str {
    if op.is_coulomb() {
        ""
    } else {
        "#define DK_ATTEN\n"
    }
}

/// The kernel arguments of [`operator_prelude`]'s variant for `op`, after the kernel's own
/// (`operator.cuh`'s `DK_OPERATOR_PARAMS`: dk_cw, dk_lw, dk_w2 = omega^2): none for 1/r.
#[cfg(feature = "gpu")]
pub fn operator_args(op: Operator) -> Vec<crate::Arg> {
    use crate::Arg;
    if op.is_coulomb() {
        Vec::new()
    } else {
        vec![
            Arg::F64(op.coulomb()),
            Arg::F64(op.long_range()),
            Arg::F64(op.omega() * op.omega()),
        ]
    }
}

/// `x`, an index or count of the packed host data (`what` names it and its engine), as the
/// kernels' 32-bit integer: NotCovered beyond it.
pub(crate) fn i32_index<T: TryInto<i32> + Copy + std::fmt::Display>(
    x: T,
    what: &str,
) -> Result<i32, GpuError> {
    x.try_into()
        .map_err(|_| GpuError::NotCovered(format!("{what} {x} beyond the kernels' 32-bit indices")))
}

/// Whether the integral-direct gradient's kernels cover `basis` (`jk: exact`'s two-electron
/// gradient): Err(why) where they do not. [`covers`], and orbital l at most
/// [`crate::kernels::directk_grad_gen::MAX_L`] for the exchange's derivative quartets and
/// [`crate::kernels::jengine_gen::MAX_K_GRAD`] / 2 for the J-engine's derivative pass (its bras
/// one Hermite degree up): s, p, d and f, as the SCF's J/K. The one rule of the gradient: linus's
/// plan asks it before placing the gradient on the device, and the setups check it again.
pub fn covers_gradient(basis: &BasisSet) -> Result<(), String> {
    use crate::kernels::{directk_grad_gen::MAX_L, jengine_gen::MAX_K_GRAD};
    covers(basis)?;
    let lmax = MAX_L.min(MAX_K_GRAD / 2);
    match basis.shells.iter().find(|s| s.l > lmax) {
        Some(s) => Err(format!(
            "the integral-direct gradient's kernels have orbital l <= {lmax}, the basis has l = {}",
            s.l
        )),
        None => Ok(()),
    }
}

impl DirectJkHost {
    /// Packs the pairs of `basis` (those of `pairs` when it is the basis's default set, else built
    /// here) for J and K. CPU work runs on the current rayon pool.
    pub fn new(
        basis: &BasisSet,
        pairs: Option<&PairSet>,
        opts: DirectJkOptions,
    ) -> Result<DirectJkHost, GpuError> {
        covers(basis).map_err(GpuError::NotCovered)?;
        let k = ExchangeHost::new(
            basis,
            pairs,
            JkOptions {
                thresh: opts.thresh,
                prim_factor: opts.prim_factor,
                ..Default::default()
            },
        )?;
        let j = JEngineHost::new(basis, pairs, false)?;
        Ok(DirectJkHost { j, k, opts })
    }
}

#[cfg(feature = "gpu")]
pub use crate::blas::{MatMut, MatRef};
#[cfg(feature = "gpu")]
pub(crate) use device::{compile_with_smem, split_blocks, square, square_mut, MODULE};
#[cfg(feature = "gpu")]
pub use device::{DirectJkTerm, DirectJkTimes, GpuDirectJk};

#[cfg(feature = "gpu")]
mod device {
    use super::*;
    use crate::blas::{MatMut, MatRef};
    use crate::engine::{Phases, Timeline};
    use crate::kernels::registry::KernelModule;
    use crate::scf::FockState;
    use crate::{Arg, DeviceBuf, Gpu, Kernel, Launch};
    use std::borrow::Cow;

    /// The support kernels (the J-engine's ket bounds, the exchange's density screen and
    /// symmetrization): the exchange's accumulator, then device/direct/support.cu.
    pub(crate) const MODULE: KernelModule = KernelModule::new(
        "direct_support",
        || {
            Cow::Owned(format!(
                "{}\n{}",
                exchange::ACC_SRC,
                include_str!("../../device/direct/support.cu")
            ))
        },
        &[
            "jeng_ket_bound",
            "dk_shell_max",
            "dk_symmetrize",
            "dk_sum2",
            "dk_count_max",
        ],
    );

    /// Error unless `m` is an n x n matrix inside its buffer (`what` names the engine).
    pub(crate) fn square(m: &MatRef<'_, f64>, n: usize, what: &str) -> Result<(), GpuError> {
        square_at(m.check(n, n, 1), m.offset(), m.ld(), n, what)
    }

    /// As [`square`] for a written matrix.
    pub(crate) fn square_mut(m: &MatMut<'_, f64>, n: usize, what: &str) -> Result<(), GpuError> {
        square_at(m.check(n, n, 1), m.offset(), m.ld(), n, what)
    }

    /// [`square`]'s rule for a matrix at element `offset` with leading dimension `ld`, `inside`
    /// its buffer or not.
    fn square_at(
        inside: bool,
        offset: usize,
        ld: usize,
        n: usize,
        what: &str,
    ) -> Result<(), GpuError> {
        if inside && ld == n {
            Ok(())
        } else {
            Err(GpuError::Contract(format!(
                "{what}: an {n} x {n} matrix at element {offset} (ld {ld}) outside its buffer"
            )))
        }
    }

    /// The most blocks per bra pair of a block-form launch of the exchange or its gradient.
    const SPLIT_MAX: usize = 32;

    /// Blocks per bra pair of a class pair's launch (the exchange's and its gradient's): a
    /// block-form kernel (dynamic shared memory `smem` > 0) splits a bra pair's kets over enough
    /// blocks for `per_sm` blocks on each of the device's `sms` SMs (a class with few bra pairs,
    /// such as (ff), would leave most of the device idle with one block each), at most SPLIT_MAX;
    /// the others take one.
    pub(crate) fn split_blocks(smem: u32, nbra: usize, sms: usize, per_sm: usize) -> usize {
        if smem == 0 {
            return 1;
        }
        (per_sm * sms).div_ceil(nbra.max(1)).clamp(1, SPLIT_MAX)
    }

    /// The generated kernel `name` (module and entry point) of the full source `src`, allowed
    /// `smem` bytes of dynamic shared memory (a block form's; none asked for 0).
    pub(crate) fn compile_with_smem(
        gpu: &Gpu,
        name: &str,
        src: &str,
        smem: u32,
    ) -> Result<Kernel, GpuError> {
        let kernel = gpu.kernel(name, src, name)?;
        if smem > 0 {
            kernel.set_max_dynamic_shared(smem)?;
        }
        Ok(kernel)
    }

    /// The device seconds of the builds: J (the J-engine) and K (the exchange).
    #[derive(Clone, Debug, Default)]
    pub struct DirectJkTimes {
        pub j: f64,
        pub k: f64,
    }

    impl Phases for DirectJkTimes {
        fn phases(&self) -> impl IntoIterator<Item = (&'static str, f64)> {
            [("j", self.j), ("k", self.k)]
        }
    }

    /// The device integral-direct J/K (module docs).
    pub struct GpuDirectJk {
        opts: DirectJkOptions,
        j: coulomb::GpuJEngine,
        k: exchange::GpuExchange,
        times: DirectJkTimes,
    }

    impl GpuDirectJk {
        /// Uploads `host` and compiles the kernels it needs (together: [`Gpu::compile_batch`]).
        pub fn new(gpu: &Gpu, host: &DirectJkHost) -> Result<Self, GpuError> {
            gpu.compile_batch(|| {
                Ok(GpuDirectJk {
                    opts: host.opts,
                    j: coulomb::GpuJEngine::new(gpu, &host.j)?,
                    k: exchange::GpuExchange::new(
                        gpu,
                        &host.k,
                        host.opts.quartet_prim_factor,
                        host.opts.profile,
                        host.opts.block_form,
                    )?,
                    times: DirectJkTimes::default(),
                })
            })
        }

        /// The options the engine was built with.
        pub fn options(&self) -> &DirectJkOptions {
            &self.opts
        }

        /// Device bytes the engine holds.
        pub fn device_bytes(&self) -> usize {
            self.j.device_bytes() + self.k.device_bytes()
        }

        /// The device bytes [`GpuDirectJk::new`] takes for `host` on a device of `sm_count`
        /// multiprocessors, from the host data's sizes alone (no device): linus's plan sizes
        /// `jk: exact` with it before any setup (tests/direct.rs: equal to
        /// [`GpuDirectJk::device_bytes`]).
        pub fn bytes_for(host: &DirectJkHost, sm_count: usize) -> usize {
            coulomb::GpuJEngine::bytes_for(&host.j, sm_count)
                + exchange::GpuExchange::bytes_for(&host.k, host.opts.profile)
        }

        /// The device seconds of the builds so far.
        pub fn times(&self) -> &DirectJkTimes {
            &self.times
        }

        /// The exchange operator of the builds from now on: 1/r (the default) or linus-ints'
        /// attenuated or long-range operator of a range-separated hybrid (J stays 1/r).
        pub fn set_k_operator(
            &mut self,
            gpu: &Gpu,
            op: crate::cpu::Operator,
        ) -> Result<(), GpuError> {
            gpu.compile_batch(|| self.k.set_operator(gpu, op))
        }

        /// The exchange operator.
        pub fn k_operator(&self) -> crate::cpu::Operator {
            self.k.operator()
        }

        /// The exchange's kets scanned, quartets kept and most additions to one element per
        /// class pair in the last build (profiling).
        pub fn k_class_counts(&self, gpu: &Gpu) -> Result<Vec<ClassCounts>, GpuError> {
            self.k.class_counts(gpu)
        }

        /// The exchange's kernels with their registers and local bytes per thread.
        pub fn k_kernel_resources(&self) -> Vec<(&'static str, i32, i32)> {
            self.k.kernel_resources()
        }

        /// The exchange's device seconds per class pair's kernel, summed over the builds.
        pub fn k_class_seconds(&self) -> Vec<(&'static str, f64)> {
            self.k.class_seconds()
        }

        /// J and K (each when given, nbf x nbf, every element written) of the symmetric `dens`
        /// at the quartet threshold `thresh` (the J-engine's at `j_factor` times it).
        pub fn build(
            &mut self,
            gpu: &Gpu,
            dens: MatRef<'_, f64>,
            thresh: f64,
            j: Option<MatMut<'_, f64>>,
            k: Option<MatMut<'_, f64>>,
        ) -> Result<(), GpuError> {
            let mut tl = Timeline::new(gpu);
            let t0 = tl.mark()?;
            let mut t = t0;
            if let Some(j) = j {
                self.j
                    .coulomb(gpu, dens, thresh * self.opts.j_factor, 1.0, j)?;
                t = tl.close(|x: &mut DirectJkTimes| &mut x.j, t)?;
            }
            if let Some(k) = k {
                self.k.exchange(gpu, dens, thresh, 1.0, k)?;
                tl.close(|x: &mut DirectJkTimes| &mut x.k, t)?;
            }
            tl.add_to(&mut self.times)
        }
    }

    /// The integral-direct J/K as an SCF's Fock term (the device loop's `DeviceJ::Exact`): every
    /// channel's K of its density, and J of the total density (an open shell's J\[D_a + D_b\]
    /// in channel 0 and zero in channel 1: one J build, the loop reads the channels' sum), at the
    /// engine's threshold, or of difference densities at `delta_factor` times it
    /// ([`DirectJkTerm::coulomb_exchange_delta`], the CPU's `FastJk` rule). The term keeps no state
    /// between builds: the device loop keeps the last accepted build for its incremental ones, as
    /// the CPU's Fock evaluator does, so trial builds (the stability analysis', the closed-shell
    /// probe's) are full builds that change nothing.
    pub struct DirectJkTerm {
        engine: GpuDirectJk,
        delta_factor: f64,
        sum2: Kernel,
        /// An open shell's total density (allocated at its first build).
        dsum: Option<DeviceBuf<f64>>,
    }

    impl DirectJkTerm {
        pub fn new(gpu: &Gpu, engine: GpuDirectJk, delta_factor: f64) -> Result<Self, GpuError> {
            Ok(DirectJkTerm {
                engine,
                delta_factor,
                sum2: gpu.kernel(MODULE.name, &MODULE.source(), "dk_sum2")?,
                dsum: None,
            })
        }

        /// The engine (its times, its threshold).
        pub fn engine(&self) -> &GpuDirectJk {
            &self.engine
        }

        /// The engine, for builds outside the SCF term's own (a host loop's).
        pub fn engine_mut(&mut self) -> &mut GpuDirectJk {
            &mut self.engine
        }

        /// The threshold factor of difference densities' builds.
        pub fn delta_factor(&self) -> f64 {
            self.delta_factor
        }

        /// J\[D_s\] of each channel's density of `st` into `j` and, when `k` is given, K\[D_s\]
        /// into `k` (the loop's `FockTerms::coulomb_exchange`).
        pub fn coulomb_exchange(
            &mut self,
            gpu: &Gpu,
            st: &FockState<'_>,
            j: &mut DeviceBuf<f64>,
            k: Option<&mut DeviceBuf<f64>>,
        ) -> Result<(), GpuError> {
            let thresh = self.engine.opts.thresh;
            self.build_channels(gpu, st, thresh, j, k)
        }

        /// As [`Self::coulomb_exchange`] for the channels' difference densities in `st`, at
        /// `delta_factor` times the threshold (the loop's `FockTerms::coulomb_exchange_delta`).
        pub fn coulomb_exchange_delta(
            &mut self,
            gpu: &Gpu,
            st: &FockState<'_>,
            j: &mut DeviceBuf<f64>,
            k: Option<&mut DeviceBuf<f64>>,
        ) -> Result<(), GpuError> {
            let thresh = self.engine.opts.thresh * self.delta_factor;
            self.build_channels(gpu, st, thresh, j, k)
        }

        fn build_channels(
            &mut self,
            gpu: &Gpu,
            st: &FockState<'_>,
            thresh: f64,
            j: &mut DeviceBuf<f64>,
            k: Option<&mut DeviceBuf<f64>>,
        ) -> Result<(), GpuError> {
            let n2 = st.nbf * st.nbf;
            let n = st.nbf;
            if st.nspin() == 1 {
                let d = MatRef::new(st.densities, 0, n);
                let jm = MatMut::new(j, 0, n);
                let km = k.map(|k| MatMut::new(k, 0, n));
                return self.engine.build(gpu, d, thresh, Some(jm), km);
            }
            // an open shell: J of D_a + D_b once into channel 0, channel 1 zero; K per channel
            let (da, db) = (
                MatRef::new(st.densities, 0, n),
                MatRef::new(st.densities, n2, n),
            );
            square(&da, n, "direct J/K")?;
            square(&db, n, "direct J/K")?;
            if self.dsum.as_ref().is_none_or(|b| b.len() != n2) {
                self.dsum = None;
                self.dsum = Some(gpu.alloc_zeros(n2)?);
            }
            let dsum = self
                .dsum
                .as_mut()
                .ok_or_else(|| GpuError::Contract("the direct J/K's total density".into()))?;
            // SAFETY: matches dk_sum2; n2 elements of each channel (checked) and of the sum.
            unsafe {
                gpu.launch(
                    &self.sum2,
                    Launch::linear(n2, 256),
                    &[
                        Arg::I64(n2 as i64),
                        da.ptr().into(),
                        db.ptr().into(),
                        Arg::buf_mut(dsum),
                    ],
                )
            }?;
            let total = MatRef::new(dsum, 0, n);
            self.engine
                .build(gpu, total, thresh, Some(MatMut::new(&mut *j, 0, n)), None)?;
            gpu.zero_range(j, n2, n2)?;
            if let Some(k) = k {
                for (s, d) in [da, db].into_iter().enumerate() {
                    let km = MatMut::new(&mut *k, s * n2, n);
                    self.engine.build(gpu, d, thresh, None, Some(km))?;
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness;

    /// The coverage rules: the SCF's J/K and its gradient cover def2-SVP and def2-TZVP (f
    /// shells); g shells (def2-QZVP) and Cartesian d or f are not covered, with the reason. The
    /// host packings refuse what the rules refuse.
    #[test]
    fn coverage_of_the_kernels() {
        let mol = harness::structure("la18").unwrap();
        let svp = harness::basis(&mol, "def2-svp").unwrap();
        let tzvp = harness::basis(&mol, "def2-tzvp").unwrap();
        assert!(tzvp.shells.iter().any(|s| s.l == 3));
        assert!(covers(&svp).is_ok());
        assert!(covers(&tzvp).is_ok());
        let qzvp = harness::basis(&mol, "def2-qzvp").unwrap();
        let why = covers(&qzvp).unwrap_err();
        assert!(why.contains("l <= 3, the basis has l = 4"), "{why}");
        assert!(matches!(
            DirectJkHost::new(&qzvp, None, DirectJkOptions::new(1e-12)),
            Err(GpuError::NotCovered(_))
        ));
        for b in [&svp, &tzvp] {
            let mut cart = b.clone();
            for s in cart.shells.iter_mut().filter(|s| s.l >= 2) {
                s.pure = false;
            }
            let why = covers(&cart).unwrap_err();
            assert!(why.contains("Cartesian"), "{why}");
            assert_eq!(covers_gradient(&cart).unwrap_err(), why);
        }
        // the gradient: s, p, d, f
        assert!(covers_gradient(&svp).is_ok());
        assert!(covers_gradient(&tzvp).is_ok());
        assert_eq!(
            covers_gradient(&qzvp).unwrap_err(),
            covers(&qzvp).unwrap_err()
        );
        assert!(matches!(
            JEngineHost::new(&qzvp, None, true),
            Err(GpuError::NotCovered(_))
        ));
        assert!(JEngineHost::new(&tzvp, None, true).is_ok());
    }

    /// The exchange accumulator's headroom (the packing's `adds_bound`: per class pair the most
    /// additions to one element of the two-word accumulator, whose sum the packing checks against
    /// the low word's `MAX_ADDITIONS2`), with its share printed: u1an39/def2-TZVP and, where the
    /// internal benchmark molecules are present (bench/gpu/, not in the public cut), the 376-atom
    /// urea cluster with def2-TZVP. The bound grows with the most pairs on one shell, which levels
    /// off with size. tests/direct.rs measures each kernel's additions against its part.
    #[test]
    fn the_accumulator_headroom_bound_fits() {
        use crate::detsum::MAX_ADDITIONS2;
        let urea = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/gpu/h2/molecules/urea376.xyz");
        let mut mols = vec![("u1an39", harness::structure("u1an39").unwrap())];
        if urea.exists() {
            mols.push(("urea376", harness::load_xyz(&urea).unwrap()));
        }
        for (name, mol) in mols {
            let basis = harness::basis(&mol, "def2-tzvp").unwrap();
            let host = DirectJkHost::new(&basis, None, DirectJkOptions::new(1e-12)).unwrap();
            let total: u64 = host.k.adds_bound.iter().sum();
            eprintln!(
                "{name}/def2-tzvp: the headroom bound {total} of {MAX_ADDITIONS2} ({:.1} %)",
                100.0 * total as f64 / MAX_ADDITIONS2 as f64
            );
            assert!(total <= MAX_ADDITIONS2, "{name}");
        }
    }
}
