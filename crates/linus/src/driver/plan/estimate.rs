//! What a calculation will need from the machine, estimated before it runs: its peak host
//! memory, its device memory and the threads it uses well (the plan's `estimates`; qccompute's
//! `Plan.resources`). A scheduler packs calculations onto CPUs and GPUs by them.
//!
//! Each estimate is a model of the calculation's sizes and kind, fitted to what linus took on its
//! test molecules (water to atorvastatin, def2-SVP and def2-TZVP; HF, GGA, meta-GGA, hybrid and
//! range-separated functionals; closed and open shells; 8 threads), and carries its `band`: the
//! largest relative error over the cases it was fitted on (`cases`), rounded up to 5%, and at
//! least 25% for three cases or fewer. It is an estimate, not a bound: a molecule unlike those
//! can fall outside its band.
//!
//! The sizes, in GiB: `T` the SCF's DF tensors (naux x npair x 8 bytes, the share of the pairs
//! the Schwarz screening keeps falling with the atom count, twice for a range-separated exchange's
//! long-range tensor), `S` a matrix of the basis (nbf^2 x 8 bytes), `D` a dense 3-index DF array
//! (naux x nbf^2 x 8 bytes; the engines block it by fixed budgets, hence the caps), `G` an
//! XC grid's basis values (natoms x nbf x 8 bytes per 33 000 points), `P` a gradient's
//! derivative pair set (`CalcContext::derivative_pairs_bytes`).
//!
//! - Host, CPU J/K: 0.06 (the process: Python with linus loaded) + T + the calculation's working
//!   arrays (the table in [`EstimateInputs::host`]).
//! - Host, J/K on a device: energies 0.65 (the process with the CUDA libraries) + 9e-6 natoms
//!   nbf, Hessians 0.65 + 1900 S (x 1.6 for an open shell), gradients 0.5 + 10 S + 2.8 P, 0.17
//!   more with f shells and 0.19 more on an FP64-poor card ([`EstimateInputs::host_device`]).
//! - Device: the card's overhead O beyond the pool (the CUDA context, the libraries' handles, the
//!   kernel modules and their local memory: [`CardOverhead`]) + T + G (and the exchange's planes
//!   on FP64-poor cards, VV10's and a meta-GGA's arrays; Hessians also 2.3 + 1.5 D); with `jk:
//!   exact` on the device O + X + E + L, the XC engines' X with the exact J/K's engine and device
//!   loop sized, and a gradient's engine on the derivative pairs ([`EstimateInputs::device`]'s
//!   docs); within the device's limit.
//!
//! - rij_cgk adds its grid-K arrays, sized from its grid's points rather than fitted
//!   (`CalcContext::gridk_memory`): on the host the SCF's builds' with the J/K on the CPU and the
//!   gradient's (on the CPU), on the device the engine's.
//!
//! With `memory_gib` set the budgets keep the run within it, and the host estimate is at most
//! the limit.

use crate::driver::options::JkMethod;
use crate::driver::report::CalcType;
use serde::Serialize;

const GIB: f64 = 1073741824.0;

/// The threads a calculation uses well: one CCD's 8 cores. From 1 to 8 cores of one CCD the 9
/// requests measured (gradients from water to testosterone/def2-TZVP, Hessians of p-benzyne and
/// caffeine) sped up 5.2-6.5 times, small molecules as much as large ones (the step from 4 to 8
/// cores still gives each core more than half its speed), and the cores' SMT siblings added at
/// most 10% (two Hessians and testosterone ran slower). More cores, across CCDs, were not
/// measured by size; one 8-thread job per CCD gives the best throughput. The plan's
/// `estimates.threads`, and linus's own cap under a runner: a calculation given more threads and
/// no `threads` keyword uses this many (qc* decision 16; Python's `linus.Session`).
pub const THREADS_USED_WELL: usize = linus_base::cpus::THREADS_AUTO_CAP;

/// One estimate: its value, its relative error band and how it was made.
#[derive(Clone, Debug, Serialize)]
pub struct Estimate {
    /// GiB for memory, a count for threads.
    pub value: f64,
    /// The largest relative error |estimate / measured - 1| over the cases the model was
    /// checked on.
    pub band: f64,
    /// How many cases.
    pub cases: u32,
    /// How the value was made.
    pub model: String,
    /// Always true: an estimate, not a measurement.
    pub estimate: bool,
}

/// The estimates of a plan.
#[derive(Clone, Debug, Serialize)]
pub struct PlannedEstimates {
    /// The process's peak resident memory during the calculation (GiB).
    pub memory_gib: Estimate,
    /// The device memory the calculation takes, with the CUDA context and the libraries'
    /// handles (GiB); absent without a device.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_memory_gib: Option<Estimate>,
    /// The threads the calculation uses well: more add less than half a thread's speed each.
    pub threads: Estimate,
}

/// The exact exchange of a method, as far as memory goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exchange {
    /// None (semilocal functionals): J only.
    None,
    /// Global (HF, global hybrids).
    Global,
    /// Range-separated: a long-range operator beside 1/r.
    RangeSeparated,
}

/// The device's parts of a calculation the plan sizes (not fitted) and what selects its card's
/// overheads ([`CardOverhead`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DeviceSized {
    /// The SCF's `jk: exact` runs on the device.
    pub exact_on_device: bool,
    /// Its engine with the host loop's build (bytes, `Plan::exact_need`; zero: not sized).
    pub exact: usize,
    /// The device SCF loop's memory (bytes, `linus_gpu::scf::loop_bytes`; zero: the host loop,
    /// or density fitting, whose model is fitted with its loop).
    pub device_loop: usize,
    /// `jk: exact`'s gradient (its two-electron term) runs on the device (its engine on the
    /// derivative pairs).
    pub exact_gradient: bool,
    /// The exact exchange's gradient kernels run on the device (their local memory).
    pub exact_k_gradient: bool,
    /// The exact J/K's kernels run with f shells (the block form's local memory).
    pub exact_f: bool,
    /// An FP64-rich card (the H200's class), else an FP64-poor one (the RTX PRO 6000's).
    pub fp64_rich: bool,
    /// The implicit solvent's engine on the device (bytes: its surface matrices and integrals,
    /// `linus_gpu::pcm`; zero: none, or on the CPU).
    pub pcm: usize,
}

/// A card class's device memory beyond the pool's (GiB): the CUDA context, the libraries'
/// handles, the kernel modules and the local memory the driver reserves for the kernels that
/// spill, measured as the process's device memory (nvidia-smi) less the pool's peak
/// (`resources.mem_device_peak_gib`) on an RTX PRO 6000 and an H200. The local memory
/// is the largest any launched kernel asks, so the extras do not add.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CardOverhead {
    /// Every calculation (an SCF on the device).
    pub base: f64,
    /// More with `jk: exact`'s exchange gradient on the device (its derivative kernels).
    pub exact_k_gradient: f64,
    /// More with `jk: exact`'s kernels on f shells (the block form).
    pub exact_f: f64,
    /// More with `jk: exact`'s gradient on f shells (the J-engine's degree-7 derivative bras,
    /// the largest local memory of all: 14.7 KB per thread on sm_120, 15.1 KB on sm_90).
    pub exact_f_gradient: f64,
}

/// [`CardOverhead`] of FP64-poor cards (the RTX PRO 6000, 0.1.4's kernels: an SCF 0.60-0.66 GiB,
/// 0.85-0.90 GiB with the exact exchange's gradient, 3.19 GiB with f shells, 4.28-4.29 GiB with
/// f shells' gradient; 34 jk exact runs, metronidazole to ts113, def2-SVP and def2-TZVP).
pub(crate) const OVERHEAD_FP64_POOR: CardOverhead = CardOverhead {
    base: 0.7,
    exact_k_gradient: 0.25,
    exact_f: 2.6,
    exact_f_gradient: 3.7,
};

/// [`CardOverhead`] of FP64-rich cards (the H200, 0.1.4's kernels: an SCF 0.60-0.96 GiB, the exact
/// exchange's gradient within that (0.69-0.78 GiB; its kernels took 2.9 GiB before 0.1.4), 3.27-3.30
/// GiB with f shells, 4.10-4.11 GiB with f shells' gradient; 43 jk exact runs, water to urea376).
pub(crate) const OVERHEAD_FP64_RICH: CardOverhead = CardOverhead {
    base: 1.0,
    exact_k_gradient: 0.0,
    exact_f: 2.6,
    exact_f_gradient: 3.2,
};

/// What the estimates depend on.
pub(crate) struct EstimateInputs<'a> {
    pub calctype: CalcType,
    pub natoms: usize,
    pub nbf: usize,
    /// The DF auxiliary basis set's functions (None without density fitting).
    pub naux: Option<usize>,
    pub jk: &'a JkMethod,
    pub exchange: Exchange,
    pub open_shell: bool,
    /// `memory_gib` (bytes), when set.
    pub memory_limit: Option<usize>,
    /// The device's memory limit (bytes), with a device.
    pub device_limit: Option<usize>,
    /// Whether the SCF's J/K runs on the device.
    pub jk_on_device: bool,
    /// rij_cgk's grid-K arrays (bytes; None without them), sized from its grid's points, not
    /// fitted: they come on top of the models.
    pub gridk: Option<crate::two_electron::GridKMemory>,
    /// The CPU's `jk: exact` gradient's sizes: the threads, the derivative pair set (bytes,
    /// `CalcContext::derivative_pairs_bytes`, of every gradient: a device J/K's host model takes
    /// it too), an implicit solvent's reservation (bytes) and f shells in the basis.
    pub threads: usize,
    pub deriv_pairs: usize,
    pub pcm_reserved: usize,
    pub f_shells: bool,
    /// A density functional (an XC term), a meta-GGA, VV10 (-V functionals).
    pub dft: bool,
    pub meta: bool,
    pub vv10: bool,
    /// The device's sized parts and card class (with a device).
    pub sized: DeviceSized,
}

/// An estimate's model: its value (GiB), its description and its (band, cases).
type Model = (f64, &'static str, (f64, u32));

impl EstimateInputs<'_> {
    fn s(&self) -> f64 {
        let n = self.nbf as f64;
        n * n * 8.0 / GIB
    }

    fn d(&self) -> f64 {
        self.naux.unwrap_or(0) as f64 * self.s()
    }

    /// The SCF's DF tensors (the module docs' `T`): the share of the packed pairs the
    /// screening keeps was 0.91 at 24 atoms, 0.58 at 76.
    fn t(&self) -> f64 {
        let Some(naux) = self.naux else { return 0.0 };
        let n = self.nbf as f64;
        let kept = (1.1 - 0.0065 * self.natoms as f64).clamp(0.3, 1.0);
        let lr = if self.exchange == Exchange::RangeSeparated {
            2.0
        } else {
            1.0
        };
        naux as f64 * n * (n + 1.0) / 2.0 * 8.0 * kept * lr / GIB
    }

    /// The open-shell factor of a Hessian's response arrays (both spins).
    fn open(&self) -> f64 {
        if self.open_shell {
            1.6
        } else {
            1.0
        }
    }

    /// The peak host memory with the J/K on the CPU.
    fn host_cpu(&self) -> Model {
        let (s, d) = (self.s(), self.d());
        let df = matches!(self.jk, JkMethod::Df { .. });
        let k = self.exchange != Exchange::None;
        let n3s = 3.0 * self.natoms as f64 * s;
        let energy = 0.0096 + 237.0 * s + 0.035 * d.min(1.5);
        let base = 0.06 + self.t();
        match self.calctype {
            CalcType::Energy => (
                base + energy,
                "0.06 + T + 0.0096 + 237 S + 0.035 min(D, 1.5)",
                (0.05, 6),
            ),
            CalcType::Gradient if df && k => (
                base + 0.033 + 0.79 * d.min(1.6) + 26.75 * s,
                "0.06 + T + 0.033 + 0.79 min(D, 1.6) + 27 S",
                (0.2, 13),
            ),
            CalcType::Gradient if *self.jk == JkMethod::Exact => {
                // the exact four-center gradient's thread blocks past ~400 basis functions, its
                // derivative pairs, f shells' derivative classes, an implicit solvent's arrays
                let s = self.s() * if self.open_shell { 2.0 } else { 1.0 };
                let p = self.deriv_pairs as f64 / GIB;
                let r = self.pcm_reserved as f64 / GIB;
                let f = if self.f_shells { 0.1 } else { 0.0 };
                // the threads' part grows to 8 threads and no further (the allocator's arenas:
                // ts113/def2-SVP held 1.43, 1.90 and 1.89 GiB at 2, 8 and 16 threads)
                let threads = self.threads.min(8) as f64;
                let knee = 100.0 * threads / 8.0 * (s - 0.0015).max(0.0);
                (
                    0.04 + 46.0 * s + 2.7 * p + f + 0.2 * r + knee,
                    "0.04 + 46 S + 2.7 P + 0.1 (f shells) + 0.2 R + 100 min(threads, 8)/8 max(0, S \
                     - 0.0015) (S per spin channel, P the derivative pairs, R a solvent's)",
                    (1.65, 9078),
                )
            }
            CalcType::Gradient => (
                base + energy,
                "0.06 + T + 0.0096 + 237 S + 0.035 min(D, 1.5)",
                (0.1, 6),
            ),
            CalcType::Hessian if !df => (
                base + 0.83 + 53.2 * n3s * self.open(),
                "0.06 + 0.83 + 53 x 3 natoms S",
                (0.25, 3),
            ),
            CalcType::Hessian => (
                base + 0.042 + (if k { 1.46 } else { 0.73 } * d.min(0.7) + 897.0 * s) * self.open(),
                "0.06 + T + 0.042 + (1.46 min(D, 0.7) (0.73 without exact exchange) + 897 S) \
                 (x 1.6 for an open shell)",
                (0.25, 11),
            ),
        }
    }

    /// The peak host memory with the J/K on a device.
    ///
    /// A gradient's: 0.5 (the process with the CUDA libraries) + 10 S (the SCF's and the
    /// gradient's matrices) + 2.8 P (the derivative pair set the host builds and packs for the
    /// device, which grows with the shells' primitives and angular momenta and falls behind nbf^2
    /// as screening drops pairs), 0.17 more with f shells in the basis and 0.19 more on an
    /// FP64-poor card. Fitted on the exact-J/K sweep's GPU gradients (`jk: exact`, 0.1.4's code;
    /// docs/internal/h2/exact-sweep.md, section 6): 18,315 runs of 1 to 768 atoms, def2-SVP
    /// and def2-TZVP, HF, PBE, r2SCAN, B3LYP, wB97X-D3BJ and wB97M-V, closed and open shells, on
    /// H200s (2 threads) and an RTX PRO 6000 (8 threads): the process's peak 0.84-1.19 times the
    /// estimate. The card term is what the RTX PRO 6000's processes held beyond the H200's on
    /// the same runs (0.12-0.25 GiB, 10th to 90th percentile over 515 cases both cards ran; a
    /// different driver too, 610 against 580, so the card class stands for both); the threads
    /// add little: from 1 to 8 at most 0.1 GiB on the RTX PRO 6000, which also put 14
    /// density-fitting gradients within 0.85-1.09 times their peaks. Outside the band: a run that
    /// compiles device kernels (a kernel cache without them) holds up to
    /// [`linus_base::memory::KERNEL_COMPILE_BYTES`] more for each compile running at once while
    /// it compiles (8 of the sweep's runs, 0.3-1.5 GiB more). The earlier model, 0.75 + 330 S on
    /// 10 cases, had no pairs, f shells or card class: 407 of the 18,332 runs of both images were
    /// above its band of 0.15, def2-TZVP's up to 1.5 times the estimate.
    fn host_device(&self) -> Model {
        let na = self.natoms as f64 * self.nbf as f64;
        match self.calctype {
            CalcType::Energy => (0.65 + 9e-6 * na, "0.65 + 9e-6 natoms nbf", (0.25, 3)),
            CalcType::Gradient => {
                let p = self.deriv_pairs as f64 / GIB;
                let f = if self.f_shells { 0.17 } else { 0.0 };
                let card = if self.sized.fp64_rich { 0.0 } else { 0.19 };
                (
                    0.5 + 10.0 * self.s() + 2.8 * p + f + card,
                    "0.5 + 10 S + 2.8 P + 0.17 (f shells) + 0.19 (an FP64-poor card) (P the \
                     derivative pairs)",
                    (0.2, 18315),
                )
            }
            CalcType::Hessian => (
                0.65 + 1900.0 * self.s() * self.open(),
                "0.65 + 1900 S (x 1.6 for an open shell)",
                (0.25, 3),
            ),
        }
    }

    /// The card class's overhead beyond the pool ([`CardOverhead`]).
    fn overhead(&self) -> f64 {
        let s = &self.sized;
        let o = if s.fp64_rich {
            OVERHEAD_FP64_RICH
        } else {
            OVERHEAD_FP64_POOR
        };
        let gradient = s.exact_k_gradient && self.calctype != CalcType::Energy;
        let f_gradient = s.exact_f && s.exact_gradient && self.calctype != CalcType::Energy;
        o.base
            + [
                if gradient { o.exact_k_gradient } else { 0.0 },
                if s.exact_f { o.exact_f } else { 0.0 },
                if f_gradient { o.exact_f_gradient } else { 0.0 },
            ]
            .into_iter()
            .fold(0.0, f64::max)
    }

    /// The XC engines' device memory beside the J/K (GiB; the module docs' `X`): the energy's
    /// grid and workspace, 0.75 + 0.00037 nbf (it grows with the basis: urea376 B3LYP held 2.0
    /// GiB with def2-SVP, 3.3 with def2-TZVP); a gradient's, with the grid response's stored
    /// basis values (0.031 GiB an atom, 1.5 times for an open shell, kept while they fit their
    /// 8 GiB store; above it 0.005 natoms), 0.6 + those; both ramping up over the first ten
    /// atoms; with [`Self::xc_extra`]. Measured with `jk: exact`.
    fn xc_device(&self) -> f64 {
        if !self.dft {
            return 0.0;
        }
        let n = self.natoms as f64;
        let ramp = (n / 10.0).min(1.0);
        let x = if self.calctype == CalcType::Energy {
            0.75 * ramp + 0.00037 * self.nbf as f64
        } else {
            let stored = 0.031 * n * if self.open_shell { 1.5 } else { 1.0 };
            0.6 * ramp + if stored <= 8.0 { stored } else { 0.005 * n }
        };
        x + self.xc_extra()
    }

    /// VV10's and a meta-GGA's device arrays beside the XC grid's (GiB): VV10 0.02 natoms (an
    /// energy) or 0.85 + 0.012 natoms (a gradient, ramping up over the first ten atoms; fitted on
    /// wB97M-V, so with its meta-GGA part), a meta-GGA's gradient without VV10 0.01 natoms
    /// (r2SCAN).
    fn xc_extra(&self) -> f64 {
        let n = self.natoms as f64;
        let ramp = (n / 10.0).min(1.0);
        let energy = self.calctype == CalcType::Energy;
        match (self.vv10, self.meta && !energy) {
            (true, _) if energy => 0.02 * n,
            (true, _) => 0.85 * ramp + 0.012 * n,
            (false, true) => 0.01 * n,
            (false, false) => 0.0,
        }
    }

    /// The device memory, with a device: the process's (nvidia-smi's), within the device's
    /// limit and the card's overhead.
    ///
    /// - `jk: exact` on the device: O + X + E + L, the card's overhead ([`CardOverhead`]), the XC
    ///   engines' ([`Self::xc_device`]) and the sizes of the exact J/K's engine with a host loop's
    ///   build (E) and the device loop's (L), sized for the calculation, not fitted; a gradient's
    ///   engine on the device holds 0.47-1.48 times the derivative pairs P (the exact sweep's 147
    ///   device gradients and the memory measurements'), more than E + L for small and
    ///   heavy-element molecules (I2, KrF2: twice), so a gradient's is O + X + max(E + L, 1.5 P); a
    ///   range-separated gradient's engine is a global hybrid's. Checked against nvidia-smi's peak
    ///   of the process with 0.1.4's kernels (bench/results/2026-11-27-fixinteg-mem: the release
    ///   image's runs, `newband.py`): 34 runs on an RTX PRO 6000 and 38 on an H200 of 18 to 376
    ///   atoms (def2-SVP and def2-TZVP, HF, B3LYP, r2SCAN, wB97X-D3BJ, wB97M-V, closed and open
    ///   shells, energies and gradients), 1.04-1.39 and 1.04-1.49 times the peak, and the pool's
    ///   part on 371 runs of the exact sweep (up to 768 atoms). Water's device phases end within
    ///   nvidia-smi's sampling (0.1-0.3 s), so its peaks are not measured (estimated 1.3-1.8
    ///   times what nvidia-smi saw).
    ///   Hessians add 2.3 as below (not measured with `jk: exact`).
    /// - Density fitting: O + T + G + the VV10 and meta-GGA parts of X ([`Self::xc_extra`]), and
    ///   on FP64-poor cards with exact exchange 1.9 T for the Ozaki scheme's pre-sliced planes of
    ///   the exchange; Hessians also 2.3 + 1.5 D. The planes (7 x naux x nbf^2 bytes in fact) are
    ///   taken where they fit the free device memory, so on an idle card (an AFH pod's RTX PRO
    ///   6000: 12 energies and gradients of metronidazole, la18, u1an39, ts61 and ts113; B3LYP,
    ///   PBE, r2SCAN, wB97M-V) the estimate is 0.86-1.18 times the process's peak
    ///   (ts113/def2-SVP's energy 67.6 GiB for 58.4), and on a card another process holds memory
    ///   on, they take less (the same molecule's gradient: 26.8 GiB beside a process holding
    ///   21.5). On an FP64-rich card (no planes) it over-estimates: 0.96-2.64 times the peak over
    ///   18 runs on an H200 (G stands in for the exchange's per-build workspace and the planes,
    ///   not a grid cache: a pure functional's u1an39 gradient held 3.0 GiB, estimated 7.5). The
    ///   band covers both cards (30 runs); a model sized from the DF storage plan is the
    ///   follow-up.
    fn device(&self) -> Option<Model> {
        let limit = self.device_limit? as f64 / GIB;
        let o = self.overhead();
        let hess = if self.calctype == CalcType::Hessian {
            2.3 + 1.5 * self.d()
        } else {
            0.0
        };
        let (v, model, band) = if self.sized.exact_on_device {
            let sized = (self.sized.exact + self.sized.device_loop) as f64 / GIB;
            let pairs = if self.sized.exact_gradient && self.calctype == CalcType::Gradient {
                1.5 * self.deriv_pairs as f64 / GIB
            } else {
                0.0
            };
            (
                o + self.xc_device() + sized.max(pairs) + hess,
                "O + X + max(E + L, 1.5 P) (the exact J/K's engine and the device loop, sized; a \
                 gradient's engine on the derivative pairs P)",
                (0.5, 72),
            )
        } else {
            // the exchange's Ozaki planes, sliced once where they fit (FP64-poor cards)
            let planes = if !self.sized.fp64_rich && self.exchange != Exchange::None {
                1.9 * self.t()
            } else {
                0.0
            };
            let g = 33e3 * self.natoms as f64 * self.nbf as f64 * 8.0 / GIB;
            let band = match self.calctype {
                CalcType::Hessian => (0.25, 3),
                _ => (1.65, 30),
            };
            (
                o + self.t() + planes + g + self.xc_extra() + hess,
                "O + T + G (+ VV10, meta-GGA; 1.9 T of exchange planes on FP64-poor cards)",
                band,
            )
        };
        Some((v.min(o + limit), model, band))
    }

    /// The threads used well ([`THREADS_USED_WELL`]).
    fn threads(&self) -> Model {
        (THREADS_USED_WELL as f64, "8: one CCD's cores", (0.0, 9))
    }

    /// Every estimate.
    pub(crate) fn estimates(&self) -> PlannedEstimates {
        let est = |(value, model, (band, cases)): Model| Estimate {
            value,
            band,
            cases,
            model: model.into(),
            estimate: true,
        };
        let mut memory = est(if self.jk_on_device {
            self.host_device()
        } else {
            self.host_cpu()
        });
        let mut device_memory = self.device().map(est);
        if let Some(d) = device_memory.as_mut() {
            if let (true, Some(limit)) = (self.sized.pcm > 0, self.device_limit) {
                // within the device's limit, as the models
                d.value = (d.value + self.sized.pcm as f64 / GIB)
                    .min(self.overhead() + limit as f64 / GIB);
                d.model += " + the implicit solvent's surface matrices and integrals";
            }
            // the card class's overhead in the model (the plan's own number)
            d.model += &format!("; O = {:.2} GiB", self.overhead());
        }
        // rij_cgk's grid-K: the host's arrays of a CPU J/K's SCF and of the gradient (on the
        // CPU), the device engine's with a device J/K
        if let Some(m) = &self.gridk {
            let host = match self.calctype {
                CalcType::Energy if !self.jk_on_device => m.scf_host,
                CalcType::Gradient if self.jk_on_device => m.gradient_host,
                CalcType::Gradient => m.scf_host.max(m.gradient_host),
                _ => 0,
            };
            if host > 0 {
                memory.value += host as f64 / GIB;
                memory.model += " + grid-K arrays";
            }
            if let (Some(d), Some(limit), true) =
                (device_memory.as_mut(), self.device_limit, self.jk_on_device)
            {
                // within the device's limit, as the models
                d.value =
                    (d.value + m.device as f64 / GIB).min(self.overhead() + limit as f64 / GIB);
                d.model += " + grid-K engine";
            }
        }
        if let Some(limit) = self.memory_limit {
            memory.value = memory.value.min(limit as f64 / GIB);
        }
        PlannedEstimates {
            memory_gib: memory,
            device_memory_gib: device_memory,
            threads: est(self.threads()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::options::AuxBasis;

    fn caffeine(calctype: CalcType, jk: &JkMethod) -> EstimateInputs<'_> {
        EstimateInputs {
            calctype,
            natoms: 24,
            nbf: 246,
            naux: Some(1242),
            jk,
            exchange: Exchange::Global,
            open_shell: false,
            memory_limit: None,
            device_limit: None,
            jk_on_device: false,
            gridk: None,
            threads: 8,
            deriv_pairs: 0,
            pcm_reserved: 0,
            f_shells: false,
            dft: true,
            meta: false,
            vv10: false,
            sized: DeviceSized::default(),
        }
    }

    /// The models reproduce measured cases within their bands (caffeine B3LYP/def2-SVP on 8
    /// threads: 0.475, 0.867 and 1.544 GiB of host memory), `memory_gib` caps the host estimate,
    /// and only a device has a device estimate; density fitting's device model within its band on
    /// an RTX PRO 6000 (caffeine's gradient 2.672 GiB; on an idle card ts113 B3LYP/def2-SVP's
    /// energy 67.6 GiB, u1an39 wB97M-V's gradient 15.5 GiB).
    #[test]
    fn estimates_are_within_their_bands() {
        let df = JkMethod::Df {
            aux: AuxBasis::Auto,
        };
        for (c, measured) in [
            (CalcType::Energy, 0.475),
            (CalcType::Gradient, 0.867),
            (CalcType::Hessian, 1.544),
        ] {
            let e = caffeine(c, &df).estimates();
            let m = &e.memory_gib;
            assert!(m.estimate && m.cases > 0);
            assert!(
                (m.value / measured - 1.0).abs() <= m.band,
                "{c:?}: {}",
                m.value
            );
            assert!(e.device_memory_gib.is_none() && e.threads.value == 8.0);
        }
        let capped = EstimateInputs {
            memory_limit: Some(1 << 29),
            ..caffeine(CalcType::Hessian, &df)
        };
        assert_eq!(capped.estimates().memory_gib.value, 0.5);
        // (natoms, nbf, naux, calctype, range-separated meta-GGA with VV10, peak)
        for (natoms, nbf, naux, calctype, wb97mv, measured) in [
            (24, 246, 1242, CalcType::Gradient, false, 2.672),
            (113, 1106, 5520, CalcType::Energy, false, 67.59),
            (39, 483, 2556, CalcType::Gradient, true, 15.52),
        ] {
            let gpu = EstimateInputs {
                natoms,
                nbf,
                naux: Some(naux),
                device_limit: Some(90 << 30),
                jk_on_device: true,
                exchange: if wb97mv {
                    Exchange::RangeSeparated
                } else {
                    Exchange::Global
                },
                meta: wb97mv,
                vv10: wb97mv,
                ..caffeine(calctype, &df)
            };
            let d = gpu.estimates().device_memory_gib.unwrap();
            assert_eq!(d.band, 1.65);
            assert!(
                (d.value / measured - 1.0).abs() <= d.band,
                "{natoms} atoms: {}",
                d.value
            );
        }
    }

    /// `jk: exact`'s models on measured runs, within 25 % of them, not only within
    /// the band: the device's (nvidia-smi's peak of the process with 0.1.4's kernels; the sized
    /// engine and device loop as the runs recorded them, the derivative pairs as the plan counts
    /// them) at or above the peak, on both card classes, and urea376/def2-TZVP's energy (f
    /// shells; its XC part grows with the basis) without the host-loop build's margin; the
    /// CPU's gradient on the size ladder's largest (ts113 B3LYP/def2-SVP, 8 threads: 2.17 GiB)
    /// within 20 %.
    #[test]
    fn exact_estimates_are_within_their_bands() {
        const G: f64 = 1073741824.0;
        let exact = JkMethod::Exact;
        // (natoms, nbf, calctype, card fp64-rich, gradient on the device, E, L, P, peak)
        for (natoms, nbf, calctype, rich, grad, e, l, p, peak) in [
            (
                39,
                483,
                CalcType::Gradient,
                false,
                true,
                0.047,
                0.084,
                0.155,
                2.54,
            ),
            (
                39,
                483,
                CalcType::Energy,
                false,
                false,
                0.047,
                0.084,
                0.0,
                1.58,
            ),
            (
                61,
                666,
                CalcType::Gradient,
                false,
                true,
                0.073,
                0.158,
                0.295,
                3.39,
            ),
            (
                113,
                1106,
                CalcType::Gradient,
                true,
                true,
                0.136,
                0.434,
                0.659,
                5.46,
            ),
            (
                61,
                666,
                CalcType::Gradient,
                true,
                true,
                0.072,
                0.158,
                0.295,
                3.27,
            ),
        ] {
            let i = EstimateInputs {
                calctype,
                natoms,
                nbf,
                naux: None,
                device_limit: Some(90 << 30),
                jk_on_device: true,
                deriv_pairs: (p * G) as usize,
                sized: DeviceSized {
                    exact_on_device: true,
                    exact: (e * G) as usize,
                    device_loop: (l * G) as usize,
                    exact_gradient: grad,
                    exact_k_gradient: grad,
                    exact_f: false,
                    fp64_rich: rich,
                    pcm: 0,
                },
                ..caffeine(calctype, &exact)
            };
            let d = i.estimates().device_memory_gib.unwrap();
            assert!(
                d.value >= peak && d.value / peak <= 1.25 && d.value / peak - 1.0 <= d.band,
                "{natoms} atoms {calctype:?}: {} for {peak}",
                d.value
            );
        }
        // urea376/def2-TZVP's energy on the H200 (f shells): 26.15 GiB, the engine as recorded
        let urea = EstimateInputs {
            natoms: 376,
            nbf: 6956,
            naux: None,
            device_limit: Some(130 << 30),
            jk_on_device: true,
            sized: DeviceSized {
                exact_on_device: true,
                exact: (2.499 * G) as usize,
                device_loop: (17.029 * G) as usize,
                exact_f: true,
                fp64_rich: true,
                ..Default::default()
            },
            ..caffeine(CalcType::Energy, &exact)
        };
        let d = urea.estimates().device_memory_gib.unwrap();
        assert!(d.value >= 26.15 && d.value / 26.15 <= 1.25, "{}", d.value);
        // a small molecule's gradient engine beyond E + L: 1.5 P
        let small = |grad: bool| EstimateInputs {
            calctype: CalcType::Gradient,
            natoms: 2,
            nbf: 52,
            naux: None,
            device_limit: Some(90 << 30),
            jk_on_device: true,
            dft: false,
            deriv_pairs: (0.0124 * G) as usize,
            sized: DeviceSized {
                exact_on_device: true,
                exact: (0.0019 * G) as usize,
                device_loop: (0.0023 * G) as usize,
                exact_gradient: grad,
                ..Default::default()
            },
            ..caffeine(CalcType::Gradient, &exact)
        };
        let v = |grad| small(grad).estimates().device_memory_gib.unwrap().value;
        assert!((v(true) - v(false) - (1.5 * 0.0124 - 0.0042)).abs() < 1e-6);
        let cpu = EstimateInputs {
            natoms: 113,
            nbf: 1106,
            naux: None,
            deriv_pairs: (0.234 * G) as usize,
            exchange: Exchange::Global,
            ..caffeine(CalcType::Gradient, &exact)
        };
        let m = cpu.estimates().memory_gib;
        assert!((m.value / 2.17 - 1.0).abs() <= 0.2, "{}", m.value);
    }

    /// The card overhead of `jk: exact`'s gradient with f shells covers what the RTX PRO 6000
    /// measured beyond the pool (4.26-4.31 GiB: u1an39 B3LYP and wB97X-D3BJ, ts61 B3LYP,
    /// def2-TZVP; bench/results/2026-11-27-fixinteg-mem/device/rtx-dkgradf.jsonl and
    /// rtx-3d79afb.jsonl), above the f-shell energy's (3.19 GiB), and it is the one extra that
    /// counts (the largest local memory).
    #[test]
    fn the_f_shell_gradient_overhead() {
        let exact = JkMethod::Exact;
        let with = |calctype: CalcType, rich: bool| EstimateInputs {
            sized: DeviceSized {
                exact_on_device: true,
                exact_gradient: calctype == CalcType::Gradient,
                exact_k_gradient: calctype == CalcType::Gradient,
                exact_f: true,
                fp64_rich: rich,
                ..Default::default()
            },
            ..caffeine(calctype, &exact)
        };
        let (grad, energy) = (
            with(CalcType::Gradient, false).overhead(),
            with(CalcType::Energy, false).overhead(),
        );
        assert!((4.31..=4.31 * 1.25).contains(&grad), "{grad}");
        assert!(energy < grad && energy >= 3.19, "{energy}");
        assert_eq!(
            grad,
            OVERHEAD_FP64_POOR.base + OVERHEAD_FP64_POOR.exact_f_gradient
        );
        assert!(
            with(CalcType::Gradient, true).overhead() > with(CalcType::Energy, true).overhead()
        );
    }

    /// A device J/K's host model on measured gradients (the process's peak, ru_maxrss): the
    /// exact-J/K sweep's (bench/results/2026-11-28-exsweep, `memory_*.csv.gz`) on an H200 and an
    /// RTX PRO 6000, among them the largest (water768, crambin642), and a density-fitting
    /// gradient on the RTX PRO 6000, within the band either way; the card class and f shells.
    #[test]
    fn device_host_estimates_are_within_their_band() {
        const G: f64 = 1073741824.0;
        let (exact, df) = (
            JkMethod::Exact,
            JkMethod::Df {
                aux: AuxBasis::Auto,
            },
        );
        let gradient = |natoms, nbf, p: f64, f_shells, fp64_rich, jk| EstimateInputs {
            natoms,
            nbf,
            jk_on_device: true,
            deriv_pairs: (p * G) as usize,
            f_shells,
            sized: DeviceSized {
                fp64_rich,
                ..Default::default()
            },
            ..caffeine(CalcType::Gradient, jk)
        };
        // (natoms, nbf, P (GiB), f shells, FP64-rich card, J/K, peak)
        for (natoms, nbf, p, f, rich, jk, peak) in [
            // protonated amantadine B3LYP/def2-SVP
            (29, 244, 0.05933, false, true, &exact, 0.672),
            (29, 244, 0.05933, false, false, &exact, 0.866),
            // naphthalene wB97X-D3BJ/def2-TZVP
            (18, 358, 0.19253, true, true, &exact, 1.130),
            (18, 358, 0.19253, true, false, &exact, 1.454),
            // a hafnium complex (tmQM TIFYOX) wB97X-D3BJ/def2-TZVP
            (29, 570, 0.46806, true, false, &exact, 2.342),
            // water768 and crambin642 B3LYP/def2-SVP
            (768, 6144, 4.75021, false, true, &exact, 19.688),
            (642, 6177, 6.39654, false, true, &exact, 22.534),
            // Ru(NH3)6 2+ B3LYP/def2-TZVP, density fitting
            (25, 334, 0.13710, true, false, &df, 1.250),
        ] {
            let m = gradient(natoms, nbf, p, f, rich, jk).estimates().memory_gib;
            assert_eq!((m.band, m.cases), (0.2, 18315));
            assert!(m.model.starts_with("0.5 + 10 S + 2.8 P"), "{}", m.model);
            assert!(
                peak / m.value - 1.0 <= m.band && m.value / peak - 1.0 <= m.band,
                "{natoms} atoms, nbf {nbf}: {} for {peak}",
                m.value
            );
        }
        let v = |f, rich| {
            gradient(24, 246, 0.06, f, rich, &exact)
                .estimates()
                .memory_gib
                .value
        };
        assert!((v(true, true) - v(false, true) - 0.17).abs() < 1e-12);
        assert!((v(false, false) - v(false, true) - 0.19).abs() < 1e-12);
    }
}
