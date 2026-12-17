//! What each phase of a calculation holds in host memory at its peak, and the smallest
//! `memory_gib` that runs it: one function for the plan's `memory.required_gib` and for the
//! failure before any work (`host_memory` with `details.required_gib`), so the two agree.
//!
//! `memory_gib` limits the whole process (linus_base::memory's module docs). A phase's need is
//! the process's baseline ([`linus_base::memory::Process`], a device's host part), with a device
//! the driver's host copies of the kernels the phase has loaded and one kernel compile
//! (`CalcContext::device_parts`) and the density-fitting data its session keeps in host memory
//! (`CalcContext::df_device_part`), the reservations of the SCF's large allocations (the PCM's,
//! rij_cgk's grid-K arrays on the CPU: [`linus_jk::gridk::host_bytes`]), the parts its engines
//! size from the problem with their own functions (the SCF's DF tensors and exchange workspace,
//! [`linus_jk::df::DfJk::scf_storage_needs`]; the DF gradient's blocks,
//! [`linus_jk::df::gradient::df_gradient_workspace`]; a response's fixed arrays,
//! `CalcContext::response_memory`), the budgets that are a share of the limit (the Hessian's H-bar
//! blocks, the response's exchange slots, the XC kernel's accumulators) and [`RestModel`]: the
//! measured matrices, XC buffers, per-thread buffers and allocator slack of the phase. With
//! density-fitted exchange the SCF's tensors also keep their own rule (at most 75% of the limit
//! less the reservations), so its requirement is the larger of the two.

use crate::derivatives::capabilities::Request;
use crate::driver::backend::{Family, Placement};
use crate::driver::memory::{
    device_limit_holding, device_limit_holding_beside, DeviceMemoryPlan, ResponseJkFit,
};
use crate::driver::plan::settings::{Applies, CalcTypes};
use crate::driver::{CalcContext, JkMethod, LinusError, Purpose};
use crate::two_electron::ResponseUse;
use linus_base::error::MemoryNeed;
use linus_base::memory::{
    gib_holding, Part, PhaseNeed, DEVICE_HOST_BYTES, KERNEL_COMPILE_BYTES, MODULE_HOST_PER_IMAGE,
};
use linus_ints::core::hermite::nherm;
use linus_ints::DerivOrder;

const GIB: f64 = 1073741824.0;

/// The measured part of a phase's need beside the parts sized from the problem: the matrices of
/// the basis (bytes per nbf^2 f64 matrix and spin channel), the buffers of each thread and a
/// fixed part (small arrays and the allocator's slack: glibc keeps freed blocks of up to 32 MiB
/// in its arenas, 0.02-0.15 GiB in the measurements). Fitted to the peaks of the MEMFIT spread
/// (bench/memfit/README.md) with a margin.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RestModel {
    pub per_matrix: f64,
    pub per_thread: usize,
    pub fixed: usize,
}

impl RestModel {
    /// Bytes for `nbf` basis functions, `nch` spin channels and `threads` threads.
    pub fn bytes(&self, nbf: usize, nch: usize, threads: usize) -> usize {
        let s = (nbf * nbf * 8) as f64;
        (self.per_matrix * s * nch as f64) as usize + self.per_thread * threads + self.fixed
    }
}

/// The SCF's: the SCF's matrices and accelerators (DIIS), the XC grid and its buffers.
pub(crate) const SCF_REST: RestModel = RestModel {
    per_matrix: 60.0,
    per_thread: 32 << 20,
    fixed: 96 << 20,
};

/// The gradient's beside its derivative pairs ([`DERIV_PAIR_LAYOUTS`]): the reference's and the
/// ground state's matrices, the XC gradient's buffers. Its per-matrix part was 340 when it also
/// covered the pair data (a per-nbf^2 model, fitted on caffeine-size molecules: 4.6x the measured
/// peak at water768/def2-SVP, whose pairs grow about linearly with the size); the pairs are
/// counted from the geometry's own now.
pub(crate) const GRADIENT_REST: RestModel = RestModel {
    per_matrix: 40.0,
    per_thread: 32 << 20,
    fixed: 192 << 20,
};

/// The allocator's memory per thread of the CPU's `jk: exact` (its SCF and gradient), per basis
/// function and spin channel (bytes): glibc gives each thread its own arena, which keeps the
/// blocks the thread freed (the quartets' and the XC batches' transients), so the peak RSS
/// grows with the threads although the engines' own per-thread data is small (ts61
/// B3LYP/def2-SVP gradient, 8 threads: 0.92 GiB, 0.63 GiB with one arena, `MALLOC_ARENA_MAX=1`;
/// ts113: 1.43, 1.90 and 1.89 GiB at 2, 8 and 16 threads). 128 KiB a function a thread holds
/// every CPU exact-gradient run of the exact-exchange sweep (9075, 8 threads) within 0.78 of its
/// requirement with [`GRADIENT_REST`] (whose 32 MiB a thread is part of the fit), the size
/// ladder's ts113 (2.17 GiB on the sweep's machines) within 0.91; the transients
/// grow with the basis, linearly, not with nbf^2 (as the per-thread nbf^2 blocks of 0.1.4's
/// first model had it: 146 GiB at 32 threads for crambin642/def2-SVP).
pub(crate) const EXACT_ARENA_PER_FUNCTION: usize = 128 << 10;

/// The derivative pairs' layouts a gradient holds at once, in units of the derivative pair set
/// (`CalcContext::gradient_pairs`): the set itself, and an engine's layout of the same pairs of
/// about its size (density fitting's 3-center derivative pairs with their E^A; a device
/// gradient's packed records: the J-engine's derivative expansions with the exact exchange's, or
/// the device DF gradient's staged records).
pub(crate) const DERIV_PAIR_LAYOUTS: f64 = 2.0;

/// The host packing of the device's `jk: exact` at its peak per byte of the geometry's pair set's
/// E data (`CalcContext::exact_packing_part`): the exchange's layout of the pairs (the CPU plan's
/// E values over each class's nonzeros, copied into the device's arrays while the layout is
/// alive) and the J-engine's Hermite data. The packing's peak RSS beyond the pair set was 1.66-2.46
/// times its E data (u1an39 def2-SVP and -TZVP, ts113 def2-SVP and -TZVP, urea376 def2-SVP,
/// -TZVP and -TZVPD: 0.03 to 5.8 GiB).
pub(crate) const EXACT_PACKING_PER_E: f64 = 2.5;

/// A response's (Hessian, polarizability): the response J/K's term-1 blocks, the explicit
/// terms' derivative blocks, the XC kernel (measured with the CPHF/CPKS subspace, which the
/// response's need now counts of its own, [`SUBSPACE`]).
pub(crate) const RESPONSE_REST: RestModel = RestModel {
    per_matrix: 120.0,
    per_thread: 40 << 20,
    fixed: 448 << 20,
};

/// The images of the integral kernels a calculation loads on one card class (MiB; NVRTC 13.1
/// CUBINs), per family and by the basis's highest angular momentum l (index l; l 0 as l 1): a
/// basis with that l loads the classes up to it. Measured on the modules the sweep's `jk: exact`
/// gradients and an 80-run density-fitting sample loaded (`LINUS_GPU_KERNEL_DUMP`; 1,000-odd
/// modules, each compiled alone for sm_120 and for sm_90 and its CUBIN weighed:
/// bench/gpu/exsweep/kernel_images.py, bench/results/2026-11-28-exsweep/kernel_images.json.gz;
/// docs/internal/h2/exact-sweep.md, section 6), rounded up. The XC, grid, SCF-loop and solvent
/// kernels of `jk: exact` runs (up to 5 MiB) are within [`DEVICE_HOST_BYTES`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelImages {
    /// `jk: exact`'s J-engine: its classes up to total angular momentum 2l on each side, with
    /// the gradient's derivative row (30 modules at l 2, 56 at l 3).
    pub j_engine: [f64; 4],
    /// `jk: exact`'s exchange, per two-electron operator (1/r; a range-separated hybrid's
    /// attenuated one beside it): the quartet classes up to l (21 modules at l 2, 55 at l 3).
    pub exchange: [f64; 4],
    /// `jk: exact`'s exchange gradient (one operator: 1/r, or the attenuated one): the
    /// derivative quartets (36 modules at l 2, 100 at l 3).
    pub exchange_gradient: [f64; 4],
    /// Density fitting's three-center kernels of an SCF and its gradient, per operator (1/r,
    /// and a range-separated hybrid's attenuated one), the auxiliary basis's classes up to its
    /// own l (140 modules an operator at l 3 with heavy elements' def2-universal-jkfit).
    pub df: [f64; 4],
    /// The same with a Hessian's second-derivative kernels (210 modules an operator at l 3).
    pub df_hessian: [f64; 4],
    /// Density fitting's other kernels: the direct J of a pure functional, the XC Hessian's
    /// (up to 19 MiB on sm_120).
    pub df_other: f64,
}

/// [`KernelImages`] of FP64-poor cards (sm_120: the RTX PRO 6000).
pub(crate) const IMAGES_FP64_POOR: KernelImages = KernelImages {
    j_engine: [1.0, 1.0, 4.0, 22.0],
    exchange: [3.0, 3.0, 21.0, 70.0],
    exchange_gradient: [6.0, 6.0, 35.0, 123.0],
    df: [10.0, 10.0, 10.0, 34.0],
    df_hessian: [26.0, 26.0, 26.0, 79.0],
    df_other: 20.0,
};

/// [`KernelImages`] of FP64-rich cards (sm_90: the H200; its CUBINs are 0.5-0.85 times
/// sm_120's).
pub(crate) const IMAGES_FP64_RICH: KernelImages = KernelImages {
    j_engine: [1.0, 1.0, 3.0, 12.0],
    exchange: [2.0, 2.0, 13.0, 43.0],
    exchange_gradient: [3.0, 3.0, 19.0, 76.0],
    df: [7.0, 7.0, 7.0, 22.0],
    df_hessian: [22.0, 22.0, 22.0, 61.0],
    df_other: 12.0,
};

/// The largest compile of density fitting's kernels of an SCF and its gradient (the
/// three-center integrals and first derivatives; at most 148 MiB, sm_120), of a Hessian's
/// second-derivative ones (592 MiB for sm_120, 299 for sm_90: `eri3ch_320`), and of the other
/// device kernels (XC, the J-engine's variants, solvent, VV10, the XC Hessian: at most 118 MiB),
/// as [`KERNEL_COMPILE_BYTES`] measures `jk: exact`'s; rounded up.
pub(crate) const DF_COMPILE_BYTES: usize = 160 << 20;
pub(crate) const DF_HESSIAN_COMPILE_BYTES: usize = 600 << 20;
pub(crate) const OTHER_COMPILE_BYTES: usize = 120 << 20;

/// The phase whose device kernels a need counts ([`CalcContext::device_parts`]): an SCF's, a
/// gradient's (with the SCF's), a response's (a Hessian's, with the gradient's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelPhase {
    Scf,
    Gradient,
    Response,
}

/// A share of the limit a phase's engine takes, up to a cap (bytes): `cap` and `fraction`.
type Share = (usize, f64);

/// The smallest limit `m` with `fixed + sum min(cap, fraction m) <= m` (the shares grow with
/// the limit at slopes below one, so it exists and is unique).
fn holding(fixed: usize, shares: &[Share]) -> usize {
    let need = |m: f64| {
        fixed as f64
            + shares
                .iter()
                .map(|&(cap, f)| (cap as f64).min(f * m))
                .sum::<f64>()
    };
    let (mut lo, mut hi) = (
        fixed as f64,
        fixed as f64 + shares.iter().map(|s| s.0 as f64).sum::<f64>(),
    );
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if need(mid) <= mid {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi.ceil() as usize
}

/// The part of a Hessian's need that a device's split store keeps of H in host memory.
pub(crate) const SPLIT_STORE: &str = "device Hessian terms' split store (host)";

/// The part of a response's need that a device response J/K streams from page-locked host
/// memory: its tensor where it does not fit the device.
pub(crate) const RESPONSE_STREAM: &str = "response J/K's tensor streamed (host)";

/// The part of a response's need the CPHF/CPKS subspace holds in host memory
/// (`linus_scf::response::solver::host_bytes` for its iterations).
pub(crate) const SUBSPACE: &str = "CPHF/CPKS subspace (host)";

/// Where a Hessian's density-fitted two-electron terms run, for its memory need
/// (`CalcContext::hessian_jk_path`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HessJkPath {
    /// On the device, beside the one-electron terms; `host`: a split store's rows of H in host
    /// memory (bytes; the plan's, `crate::driver::memory::HessJkFit`); `cpu`: the arrays of a
    /// term the CPU adds beside the device's (a range-separated hybrid's robust long-range fit,
    /// one exchange call of `linus_jk::df::hessian`, with its H-bar blocks; 0 without one).
    Device { host: usize, cpu: usize },
    /// On the CPU, after the one-electron terms; `workspace`: its arrays
    /// (`linus_jk::df::hessian::df_hessian_workspace`), beside its H-bar blocks (a share).
    CpuDf { workspace: usize },
}

impl CalcContext {
    /// The process's baseline: its kind's ([`linus_base::memory::Process`]) and a device's host part.
    pub(crate) fn baseline_part(&self) -> Part {
        let device = self.backend.device().is_some();
        Part {
            what: self.process.name(),
            bytes: self.process.baseline_bytes() + if device { DEVICE_HOST_BYTES } else { 0 },
        }
    }

    /// With a device, what its kernels hold in host memory during a phase: the driver's copies
    /// of the integral kernels it has loaded ([`MODULE_HOST_PER_IMAGE`] times their images,
    /// [`KernelImages`] of the card class for the families the plan puts on the device in
    /// `phase` and the phases before it) and one compile of the largest kernel the phase may
    /// compile (a first run's, with the kernel caches empty: [`KERNEL_COMPILE_BYTES`] for `jk:
    /// exact`'s, [`DF_COMPILE_BYTES`] and [`DF_HESSIAN_COMPILE_BYTES`] for density fitting's,
    /// [`OTHER_COMPILE_BYTES`] else; more run at once only where the memory beside the largest
    /// need holds them, [`Self::kernel_compiles`]). Nothing on the CPU.
    fn device_parts(&self, phase: KernelPhase) -> Vec<Part> {
        let Some(dp) = self.plan.device() else {
            return Vec::new();
        };
        let t = if dp.policy.card.fp64_rich() {
            &IMAGES_FP64_RICH
        } else {
            &IMAGES_FP64_POOR
        };
        let l = self.basis.max_l().min(3);
        let on = |k| self.placement(k) == Some(Placement::Device);
        let exact = *self.plan.jk() == JkMethod::Exact;
        // the exchange's operators: 1/r, and a range-separated hybrid's attenuated one beside it
        let ops = self.method.exchange.map_or(0.0, |op| {
            if op.has_erf() && op.coulomb() != 0.0 {
                2.0
            } else {
                1.0
            }
        });
        let scf = on(Family::Jk);
        let grad = phase != KernelPhase::Scf && on(Family::GradientJk);
        let (mut mib, mut compile) = (0.0, OTHER_COMPILE_BYTES);
        if exact {
            if scf || grad {
                mib += t.j_engine[l];
                compile = KERNEL_COMPILE_BYTES;
            }
            if scf {
                mib += ops * t.exchange[l];
            }
            if grad && ops > 0.0 {
                mib += t.exchange_gradient[l];
            }
        } else if scf || grad {
            // density fitting's three-center kernels: J's 1/r without exact exchange
            let (per_op, c) = if phase == KernelPhase::Response {
                (t.df_hessian[l], DF_HESSIAN_COMPILE_BYTES)
            } else {
                (t.df[l], DF_COMPILE_BYTES)
            };
            mib += ops.max(1.0) * per_op + t.df_other;
            compile = c;
        }
        vec![
            Part {
                what: "device kernels (the driver's copies)",
                bytes: (MODULE_HOST_PER_IMAGE * mib * (1 << 20) as f64) as usize,
            },
            Part {
                what: "kernel compile",
                bytes: compile,
            },
        ]
    }

    /// With the SCF's density fitting on a device, its data the device session keeps in host
    /// memory from the SCF's setup until the derivatives are done (`crate::backend::gpu::session`,
    /// linus-gpu's `DfShared`): the layout, the packed three-center records of the integrals and
    /// of the derivatives an SCF converged for a gradient or a Hessian hands on, the metric, and
    /// for those their page-locked copies, sized by the device's provider before any work
    /// ([`crate::backend::Backend::df_host_bytes`]). None otherwise.
    fn df_device_part(&self, purpose: Purpose) -> Result<Option<Part>, LinusError> {
        let df = matches!(
            self.plan.jk(),
            JkMethod::Df { .. } | JkMethod::RijSnk { .. } | JkMethod::RijCgk { .. }
        );
        let (Some(aux), Some(provider)) =
            (self.plan.jk().aux().filter(|_| df), self.backend.provider())
        else {
            return Ok(None);
        };
        if self.placement(Family::Jk) != Some(Placement::Device) {
            return Ok(None);
        }
        let auxb = self.aux_set(aux)?;
        Ok(provider
            .df_host_bytes(self, aux.resolved(), &auxb, purpose)
            .map(|bytes| Part {
                what: "device DF data (host, with its page-locked copies)",
                bytes,
            }))
    }

    fn nch_occ(&self) -> Result<(usize, [usize; 2]), LinusError> {
        let (na, nb) = self.mol.nalpha_nbeta().map_err(LinusError::Input)?;
        let restricted = self.plan.restricted_for(na, nb);
        Ok((if restricted { 1 } else { 2 }, [na, nb]))
    }

    /// The Coulomb metric's Cholesky factor of the J/K's auxiliary basis (kept for the
    /// geometry), when the J/K fits.
    fn metric_part(&self) -> Result<Option<Part>, LinusError> {
        Ok(match self.plan.jk().aux() {
            Some(a) => {
                let naux = self.aux_set(a)?.nbf;
                Some(Part {
                    what: "DF metric",
                    bytes: naux * naux * 8,
                })
            }
            None => None,
        })
    }

    /// The SCF's need beside its DF tensors and exchange workspace: the baseline, the
    /// reservations `reserved`, the metric and [`SCF_REST`].
    pub(crate) fn scf_fixed_parts(
        &self,
        purpose: Purpose,
        reserved: &[linus_base::memory::Reservation],
    ) -> Result<Vec<Part>, LinusError> {
        let (nch, _) = self.nch_occ()?;
        let mut parts = vec![self.baseline_part()];
        parts.extend(self.device_parts(KernelPhase::Scf));
        parts.extend(self.df_device_part(purpose)?);
        parts.extend(reserved.iter().map(|r| Part {
            what: match r.what {
                "grid-K" => "reserved (grid-K)",
                _ => "reserved (pcm)",
            },
            bytes: r.bytes,
        }));
        parts.extend(self.metric_part()?);
        parts.push(Part {
            what: "SCF matrices, XC, threads, allocator",
            bytes: SCF_REST.bytes(self.basis.nbf, nch, self.plan.threads()),
        });
        Ok(parts)
    }

    /// The SCF's need for `purpose` (see the module docs): with density-fitted exchange on the
    /// CPU, the storage the run takes at this limit (the one whose limit is smallest when none
    /// fits), its requirement the smallest over the storages allowed.
    fn scf_need(&self, purpose: Purpose) -> Result<PhaseNeed, LinusError> {
        let at = match self.plan.device().map(|d| d.memory) {
            Some(m) if self.placement(Family::Jk) == Some(Placement::Device) => JkAt::Device {
                df_held: self.df_fits_device(m)?,
            },
            _ => JkAt::Cpu,
        };
        self.scf_need_with(purpose, at)
    }

    /// [`Self::scf_need`] with the SCF's J/K where `at` says: density fitting's tensors in host
    /// memory with density-fitted exchange where the device does not hold them; `jk: exact`'s
    /// host packing on the device, its threads' blocks on the CPU.
    fn scf_need_with(&self, purpose: Purpose, at: JkAt) -> Result<PhaseNeed, LinusError> {
        let reserved = self.scf_memory_reservations()?;
        let r: usize = reserved.iter().map(|x| x.bytes).sum();
        let mut parts = self.scf_fixed_parts(purpose, &reserved)?;
        let df_k = matches!(self.plan.jk(), JkMethod::Df { .. })
            && self.method.exchange.is_some()
            && at != (JkAt::Device { df_held: true });
        if let (true, Some(aux), Some(_)) =
            (df_k, self.plan.jk().aux(), self.method.range_separated())
        {
            // the robust long-range fit's setup beside the tensors: Omega (naux^2), a batch of
            // the one-sided fit's erf integrals (256 MiB) and each thread's row block of B
            let naux = self.aux_set(aux)?.nbf;
            parts.push(Part {
                what: "DF long-range fit (setup)",
                bytes: 8 * naux * naux + (256 << 20) + self.plan.threads() * 8 * 192 * naux,
            });
        }
        let fixed: usize = parts.iter().map(|p| p.bytes).sum();
        if matches!(self.plan.jk(), JkMethod::Exact)
            && self.plan.exact_storage() == crate::driver::ExactStorage::Incore
        {
            // the in-core four-index integrals: within the tensors' budget and the whole process
            let t = linus_jk::IncoreJk::bytes_needed(self.basis.nbf, self.method.omega().is_some());
            parts.push(Part {
                what: "in-core integrals",
                bytes: t,
            });
            let mut need = PhaseNeed::new("scf", parts);
            need.required = scf_df_required(t, 0, r, fixed);
            return Ok(need);
        }
        if !df_k {
            if *self.plan.jk() == JkMethod::Exact {
                if at == JkAt::Cpu {
                    // jk exact's integral-direct J/K on the CPU: each thread's workers and the
                    // allocator's arena
                    let (nch, _) = self.nch_occ()?;
                    parts.push(Part {
                        what: "exact J/K's workspaces",
                        bytes: self.exact_jk_workspaces()?,
                    });
                    parts.push(self.exact_arena_part(nch));
                } else {
                    parts.push(self.exact_packing_part());
                }
            }
            return Ok(PhaseNeed::new("scf", parts));
        }
        let JkMethod::Df { aux } = self.plan.jk() else {
            unreachable!()
        };
        let auxb = self.aux_set(aux)?;
        let pairs = self.integrals.pairs(&self.basis, DerivOrder::Zero);
        let (_, occ) = self.nch_occ()?;
        let cfg = linus_jk::df::DfConfig {
            scf_occ: occ,
            ..self.df_config(self.method.range_separated(), 0)
        };
        let options = linus_jk::df::DfJk::scf_storage_needs(
            &self.basis,
            &pairs,
            &auxb,
            &cfg,
            self.plan.threads(),
        );
        let limit = self.plan.memory().bytes();
        let budget = limit.map(|m| (m / 4 * 3).saturating_sub(r));
        let req = |&(t, ws): &(usize, usize)| scf_df_required(t, ws, r, fixed);
        let fits = |o: &(usize, usize)| {
            limit.is_some_and(|m| budget.is_some_and(|b| o.0 <= b) && req(o) <= m)
        };
        let pick = options
            .iter()
            .find(|o| fits(o))
            .or_else(|| options.iter().min_by_key(|o| req(o)))
            .copied();
        let required = options.iter().map(req).min();
        if let Some((t, ws)) = pick {
            parts.push(Part {
                what: "DF tensors",
                bytes: t,
            });
            parts.push(Part {
                what: "DF exchange blocks",
                bytes: ws,
            });
        }
        let mut need = PhaseNeed::new("scf", parts);
        if let Some(req) = required {
            need.required = req;
        }
        Ok(need)
    }

    /// Whether a device J/K holds its density-fitting tensors on the device within the device
    /// memory plan `memory` (the session's; the card's for the automatic switch): the device's
    /// DF-J/K storage plan (its setup's rule, through the device's provider) for the layout's
    /// sizes (the shell pairs it keeps, `linus_ints::eri3c::df_kept_pairs` at the density-fitting
    /// pair threshold; the pairs and their Schwarz factors are the integral context's, built while
    /// the device opened), B and, with a range-separated operator, W, on any device rung. When
    /// they do not fit, the tensors land in host memory (the device streams them, or the CPU's
    /// J/K takes over after the device's setup declines), so the SCF's need is the CPU's DF
    /// storage's: a calculation neither holds is refused before any setup instead of after the
    /// device's and the CPU's (ubiquitin/def2-SVP on the H200: 295 s and 57 GiB of setup before
    /// RI-K's refusal). False without density fitting or a device.
    fn df_fits_device(
        &self,
        memory: crate::driver::memory::DeviceMemoryPlan,
    ) -> Result<bool, LinusError> {
        let (JkMethod::Df { aux }, Some(provider)) = (self.plan.jk(), self.backend.provider())
        else {
            return Ok(false);
        };
        let auxb = self.aux_set(aux)?;
        let rows = self
            .integrals
            .df_kept(aux.resolved(), &self.basis, &auxb)
            .rows;
        Ok(provider
            .df_on_device(self, &auxb, rows, memory)
            .unwrap_or(false))
    }

    /// The host packing of the device's `jk: exact` at its peak ([`EXACT_PACKING_PER_E`] times
    /// the geometry's pair set's E data, [`Self::pair_e_bytes`]): its setup packs the pairs for J
    /// and K on the host (linus-gpu's `DirectJkHost`) before the device takes them, beside the
    /// SCF's matrices.
    fn exact_packing_part(&self) -> Part {
        Part {
            what: "jk exact's host packing",
            bytes: (EXACT_PACKING_PER_E * self.pair_e_bytes() as f64) as usize,
        }
    }

    /// The geometry's shell pairs' E data (order zero): per shell pair with primitives, their
    /// exponents and centres and E (the order-zero part of [`Self::derivative_pairs_bytes`]).
    fn pair_e_bytes(&self) -> usize {
        let pairs = self.integrals.pairs(&self.basis, DerivOrder::Zero);
        (0..pairs.len())
            .map(|k| pairs.pair(k))
            .filter(|p| p.nprim > 0)
            .map(|p| 8 * p.nprim * (4 + p.nab() * nherm(p.lab())))
            .sum()
    }

    /// The CPU's integral-direct `jk: exact` J/K's workspaces as linus-ints sizes them
    /// (`JkPlan::workspace_size` of the SCF's plan: per thread, each thread's 128-bit fixed-point
    /// accumulators of K over the lower-triangle shell blocks and of J over the screened pairs'
    /// functions, and the shared copies of the densities), one per request shape the SCF builds
    /// and keeps (`linus_jk::exact::FastJk` keeps up to four): the SCF's densities (one, or two
    /// for an open shell; J alone without exact exchange) and, where the closed-shell probe may
    /// run (a restricted determinant, the probe on: by default for KS-DFT), its two spin
    /// densities beside them. crambin642 B3LYP/def2-SVP, whose probe ran: 0.33 and 0.67 GiB a
    /// thread, 32 threads, 33 of its 61.8 GiB.
    fn exact_jk_workspaces(&self) -> Result<usize, LinusError> {
        let (nch, [na, nb]) = self.nch_occ()?;
        let pairs = self.integrals.pairs(&self.basis, DerivOrder::Zero);
        let opts = linus_ints::JkOptions {
            thresh: self.plan.int_thresh(),
            ..Default::default()
        };
        let plan = linus_ints::JkPlan::new(&self.basis, &pairs, opts)
            .map_err(|e| LinusError::Internal(format!("the exact J/K's plan: {e}")))?;
        let k = self.method.exchange.is_some();
        let algo = self.plan.scf_algorithm();
        let probe = nch == 1
            && na == nb
            && match algo.closed_shell_probe {
                Some(n) => n > 0,
                None => self.method.functional.is_some(),
            };
        let mut shapes = vec![nch];
        if probe {
            shapes.push(2);
        }
        let threads = self.plan.threads();
        Ok(shapes
            .into_iter()
            .map(|ndens| {
                let w = plan.workspace_size(&linus_ints::JkShape { ndens, j: true, k });
                threads * w.per_thread + w.shared
            })
            .sum())
    }

    /// The allocator's arenas of the CPU's `jk: exact` threads ([`EXACT_ARENA_PER_FUNCTION`]) for
    /// `nch` spin channels.
    fn exact_arena_part(&self, nch: usize) -> Part {
        Part {
            what: "allocator's thread arenas",
            bytes: EXACT_ARENA_PER_FUNCTION * self.basis.nbf * nch * self.plan.threads(),
        }
    }

    /// The gradient's derivative pair set (`CalcContext::gradient_pairs`, order one): per
    /// shell pair with primitives, their exponents and centres, E, and E^A in its two layouts.
    pub(crate) fn derivative_pairs_bytes(&self) -> usize {
        let pairs = self.integrals.pairs(&self.basis, DerivOrder::Zero);
        (0..pairs.len())
            .map(|k| pairs.pair(k))
            .filter(|p| p.nprim > 0)
            .map(|p| {
                let (h0, h1) = (nherm(p.lab()), nherm(p.lab() + 1));
                8 * p.nprim * (4 + p.nab() * (h0 + 6 * h1))
            })
            .sum()
    }

    /// `jk: exact`'s device need beside the other engines' reserve (bytes): its engine, sized from
    /// its host-side packing (`crate::backend::Backend::exact_engine_bytes`: no device memory
    /// taken; the packing is kept for the SCF's setup), and the host loop's build (a density, its
    /// J and its K: `GpuExactJk::fit`'s). Err(why) where it is not sized: no device, kernels that
    /// do not cover the basis, or a host packing ([`Self::exact_packing_part`]) beyond the memory
    /// the calculation may hold now (not packed then: the calculation is refused for its memory
    /// before any work, [`CalcContext::check_memory`], instead of being killed while it packs).
    fn exact_device_need(&self) -> Result<ExactNeed, LinusError> {
        let Some(provider) = self.backend.provider() else {
            return Ok(Err("no device".into()));
        };
        let need = self.baseline_part().bytes + self.exact_packing_part().bytes;
        if let Some((limit, source)) = self.plan.memory().run_limit().filter(|l| need > l.0) {
            return Ok(Err(format!(
                "its host packing needs {:.2} GiB, more than the {:.2} GiB of the {source}",
                need as f64 / GIB,
                limit as f64 / GIB
            )));
        }
        let pairs = self.integrals.pairs(&self.basis, DerivOrder::Zero);
        let engine = self
            .pool
            .install(|| provider.exact_engine_bytes(self, &pairs))?;
        Ok(engine
            .map(|e| e + 3 * 8 * self.basis.nbf * self.basis.nbf)
            .ok_or_else(|| "its device setup does not cover the basis".to_string()))
    }

    /// The device's parts of the plan's device estimate that the plan sizes
    /// ([`crate::driver::plan::estimate::DeviceSized`]): `jk: exact`'s engine and the device
    /// loop, where the plan puts them on the device, and what selects the card's overheads.
    pub(crate) fn device_sized(
        &self,
        gradient: bool,
    ) -> Result<crate::driver::plan::estimate::DeviceSized, LinusError> {
        let (Some(dp), Some(provider)) = (self.plan.device(), self.backend.provider()) else {
            return Ok(Default::default());
        };
        let on = |k| self.placement(k) == Some(Placement::Device);
        let exact = self.exact_jk_on_device();
        let k = self.method.exchange.is_some();
        Ok(crate::driver::plan::estimate::DeviceSized {
            exact_on_device: exact,
            exact: if exact {
                self.plan.exact_need().unwrap_or(0)
            } else {
                0
            },
            // (density fitting's model is fitted with its loop)
            device_loop: if exact && on(Family::ScfLoop) {
                provider.device_loop_bytes(self)?.unwrap_or(0)
            } else {
                0
            },
            exact_gradient: *self.plan.jk() == JkMethod::Exact && on(Family::GradientJk),
            exact_k_gradient: k && *self.plan.jk() == JkMethod::Exact && on(Family::GradientJk),
            exact_f: exact && self.basis.max_l() >= 3,
            pcm: if on(Family::Pcm) {
                provider.pcm_device_bytes(self, gradient)?.unwrap_or(0)
            } else {
                0
            },
            fp64_rich: dp.policy.card.fp64_rich(),
        })
    }

    /// The SCF's J/K with a device, before any setup (from `Session::new`, after the coverage):
    /// the default J/K's automatic switch to the device's `jk: exact` where density fitting
    /// cannot run ([`decide_switch`], from stable inputs), and `jk: exact`'s device-memory fit
    /// at the session's limit ([`exact_fit`]; where it does not fit, the plan puts it on the CPU
    /// with the reason, `Plan::exact_memory`). A switched run that then does not fit the
    /// session's device is refused before any work ([`CalcContext::check_memory`]), never run as
    /// the CPU's exact J/K.
    ///
    /// Sizing `jk: exact`'s engine packs the geometry's pairs on the host (every session with an
    /// explicit `jk: exact` on a device, `--plan` too; the setup's `setup_jk_direct_pack` reports
    /// the seconds spent here); the setup of the same pairs takes the packing, and where the plan
    /// does not put the J/K on the device after all, it is dropped here.
    pub(crate) fn plan_jk(&mut self) -> Result<(), LinusError> {
        let Some(dp) = self.plan.device() else {
            return Ok(());
        };
        let (session, card) = (dp.memory, dp.card_memory);
        let sizing = ExactSizing::default();
        let exact_set = *self.plan.jk() == JkMethod::Exact;
        let switch = if exact_set {
            JkSwitch::Keep
        } else {
            self.jk_switch(card, &|| sizing.need(self))?
        };
        let exact_now = matches!(switch, JkSwitch::Exact(..))
            || (exact_set && self.placement(Family::Jk) == Some(Placement::Device));
        let need = if exact_now {
            sizing.need(self)?.ok()
        } else {
            None
        };
        let short = need.and_then(|n| exact_fit(n, &session, SESSION_LIMIT).err().map(|e| e.0));
        let method = self.method.clone();
        match switch {
            JkSwitch::Exact(reason, df_need) => self.plan.switch_to_exact(&method, reason, df_need),
            JkSwitch::Blocked(why) => self.plan.set_jk_kept(why),
            JkSwitch::Keep => {}
        }
        self.plan.exact_memory(&method, need, short);
        if !self.exact_jk_on_device() {
            if let Some(provider) = self.backend.provider() {
                provider.release_exact_packing();
            }
        }
        Ok(())
    }

    /// A Hessian's density-fitted two-electron terms with a device, before any setup (from
    /// `Session::new`): the device's plan for them in the session's device memory plan
    /// (`crate::backend::Backend::hessian_jk_fit`: all of H on the device, or the split store with
    /// H's rows beyond the device's in host memory); where not even the split store fits, the
    /// plan puts them on the CPU with the reason, so the memory plan counts the CPU's terms
    /// (`Self::hessian_jk_path`) and the Hessian runs them after the one-electron terms, not
    /// beside them.
    pub(crate) fn plan_hessian_jk(&mut self) -> Result<(), LinusError> {
        let (JkMethod::Df { aux }, Some(dp), Some(provider)) =
            (self.plan.jk(), self.plan.device(), self.backend.provider())
        else {
            return Ok(());
        };
        if self.plan.uncovered().is_some() {
            return Ok(());
        }
        let auxb = self.aux_set(aux)?;
        let fit = provider.hessian_jk_fit(self, aux.resolved(), &auxb, dp.memory);
        let method = self.method.clone();
        self.plan.hessian_jk_fit(&method, fit);
        Ok(())
    }

    /// A response's density-fitted J/K with a device, before any setup (after
    /// [`Self::plan_hessian_jk`]): where the device's would stream its tensor from host memory
    /// ([`RESPONSE_STREAM`]) and its response stage then does not fit the limit (`memory_gib`,
    /// else the machine's) while the CPU's does, the plan puts the response J/K on the CPU with
    /// the reason (where neither fits, the device's stays: the refusal states its need).
    pub(crate) fn plan_response_jk(&mut self) -> Result<(), LinusError> {
        let (JkMethod::Df { .. }, Some(_), Some(limit)) = (
            self.plan.jk(),
            self.plan.device(),
            self.plan.memory().bytes(),
        ) else {
            return Ok(());
        };
        let method = self.method.clone();
        self.plan.response_jk_cpu(&method, None);
        if self.placement(Family::ResponseJk) != Some(Placement::Device) {
            return Ok(());
        }
        let mut why = None;
        let ct = self.calctypes;
        let uses = [
            (ct.hessian, ResponseUse::Hessian),
            (ct.ir, ResponseUse::Polarizability),
        ];
        for what in uses.into_iter().filter(|u| u.0).map(|u| u.1) {
            let device = self.response_need_with(what, Some(false))?;
            let stream = device
                .parts
                .iter()
                .find(|p| p.what == RESPONSE_STREAM)
                .map_or(0, |p| p.bytes);
            if stream == 0 || device.required() <= limit {
                continue;
            }
            let cpu = self.response_need_with(what, Some(true))?;
            if cpu.required() <= limit {
                why = Some(format!(
                    "host memory: the device's response J/K would stream its tensor ({:.1} GiB) \
                     from host memory, and its response would need {:.1} GiB, more than the \
                     {:.1} GiB limit; the CPU's needs {:.1} GiB",
                    stream as f64 / GIB,
                    device.required() as f64 / GIB,
                    limit as f64 / GIB,
                    cpu.required() as f64 / GIB
                ));
                break;
            }
        }
        self.plan.response_jk_cpu(&method, why);
        Ok(())
    }

    /// The plan puts the SCF's `jk: exact` on the device.
    fn exact_jk_on_device(&self) -> bool {
        *self.plan.jk() == JkMethod::Exact && self.placement(Family::Jk) == Some(Placement::Device)
    }

    /// The automatic switch's decision for this session ([`decide_switch`]) within the card's
    /// device memory plan `card`, with `jk: exact`'s device need from `exact_need`.
    fn jk_switch(
        &self,
        card: DeviceMemoryPlan,
        exact_need: &dyn Fn() -> Result<ExactNeed, LinusError>,
    ) -> Result<JkSwitch, LinusError> {
        let given = self.plan.given();
        let memory = self.plan.memory();
        decide_switch(&SwitchFacts {
            jk_given: given.iter().any(|p| p == "jk" || p.starts_with("jk.")),
            exact_exchange: self.method.exchange.is_some(),
            jk_on_device: self.placement(Family::Jk) == Some(Placement::Device),
            df_fits_device: &|| self.df_fits_device(card),
            df_host: &|| {
                let at = JkAt::Device { df_held: false };
                let need = self.scf_need_with(Purpose::Energy, at)?.required();
                Ok((need, memory.bytes().map(|b| (b, memory.source()))))
            },
            exact_blocked: &|| self.exact_blocked(card, exact_need),
        })
    }

    /// Why the device's `jk: exact` cannot take the SCF in place of density fitting (None: it
    /// can): its kernels do not cover the basis; a given setting would take no effect under it
    /// (decision D41: the switch must not drop what the user set), or needs density-fitted J
    /// (`solvent.scf_terms` predicted); it does not fit the card's device memory plan `card`
    /// ([`exact_fit`]).
    fn exact_blocked(
        &self,
        card: DeviceMemoryPlan,
        exact_need: &dyn Fn() -> Result<ExactNeed, LinusError>,
    ) -> Result<Option<String>, LinusError> {
        if let Some(why) = self.plan.exact_scf_uncovered() {
            return Ok(Some(why.to_string()));
        }
        let mut switched = self.plan.clone();
        switched.switch_to_exact(&self.method, String::new(), MemoryNeed::default());
        let (na, nb) = self.mol.nalpha_nbeta().map_err(LinusError::Input)?;
        let applies =
            self.applies_under(&switched, CalcTypes::ALL, !self.plan.restricted_for(na, nb));
        for path in self.plan.given() {
            if let Applies::No(why) = applies(&path) {
                return Ok(Some(format!("{path} would take no effect with it ({why})")));
            }
        }
        if let Some(so) = self.plan.solvent() {
            if let Err(e) = crate::solvent::resolve_scf_mode(so, &JkMethod::Exact) {
                return Ok(Some(match e {
                    LinusError::Input(m) => m,
                    e => e.to_string(),
                }));
            }
        }
        Ok(match exact_need()? {
            Ok(n) => exact_fit(n, &card, CARD_LIMIT).err().map(|e| e.0),
            Err(why) => Some(why),
        })
    }

    /// The gradient's need (SCF purpose `purpose`'s ground state): the baseline, the metric, the
    /// DF gradient's blocks (exchange on the CPU), the derivative pairs with their engines'
    /// layouts ([`DERIV_PAIR_LAYOUTS`]) and [`GRADIENT_REST`].
    fn gradient_need(&self, purpose: Purpose) -> Result<PhaseNeed, LinusError> {
        let on_device = self.placement(Family::GradientJk) == Some(Placement::Device);
        self.gradient_need_with(purpose, on_device)
    }

    /// [`Self::gradient_need`] with the gradient's J/K on the device or not (`on_device`).
    fn gradient_need_with(
        &self,
        purpose: Purpose,
        on_device: bool,
    ) -> Result<PhaseNeed, LinusError> {
        let (nch, occ) = self.nch_occ()?;
        let mut parts = vec![self.baseline_part()];
        parts.extend(self.device_parts(KernelPhase::Gradient));
        parts.extend(self.df_device_part(purpose)?);
        parts.extend(self.metric_part()?);
        if let (JkMethod::Df { aux }, Some(xop), false) =
            (self.plan.jk(), self.method.exchange, on_device)
        {
            let auxb = self.aux_set(aux)?;
            let pairs = self.integrals.pairs(&self.basis, DerivOrder::Zero);
            // the rows of the significant shell pairs (an upper bound of the DF screening's)
            let nx: usize = (0..pairs.len())
                .map(|i| pairs.pair(i))
                .filter(|p| p.nprim > 0)
                .map(|p| self.basis.shells[p.sa].nfunc() * self.basis.shells[p.sb].nfunc())
                .sum();
            let occ: &[usize] = if nch == 1 { &occ[..1] } else { &occ };
            parts.push(Part {
                what: "DF gradient blocks",
                bytes: linus_jk::df::gradient::df_gradient_workspace(
                    self.basis.nbf,
                    &auxb.shells,
                    nx,
                    occ,
                    true,
                    xop.has_erf(),
                ),
            });
        }
        // jk exact's two-electron gradient on the CPU: the allocator's arena of each thread (the
        // derivative plan's own accumulators, one per reduction chunk, at most 64 of a quartet's
        // scratch and the atoms' rows, are within GRADIENT_REST's fixed part)
        if *self.plan.jk() == JkMethod::Exact && !on_device {
            parts.push(self.exact_arena_part(nch));
        }
        // rij_cgk's grid-K gradient (on the CPU): its arrays of the grid's points
        if let Some(m) = self.gridk_memory()? {
            parts.push(Part {
                what: "grid-K gradient arrays",
                bytes: m.gradient_host,
            });
        }
        parts.push(Part {
            what: "derivative pairs and their layouts",
            bytes: (DERIV_PAIR_LAYOUTS * self.derivative_pairs_bytes() as f64) as usize,
        });
        parts.push(Part {
            what: "gradient matrices, XC, threads, allocator",
            bytes: GRADIENT_REST.bytes(self.basis.nbf, nch, self.plan.threads()),
        });
        Ok(PhaseNeed::new("gradient", parts))
    }

    /// Where a Hessian's density-fitted two-electron terms run, for its memory need
    /// ([`HessJkPath`]): on the device where the plan puts them there (`on_device` None), else
    /// on the CPU (`on_device` false: the CPU's in place of a device that declined); None
    /// without density fitting.
    pub(crate) fn hessian_jk_path(
        &self,
        on_device: Option<bool>,
    ) -> Result<Option<HessJkPath>, LinusError> {
        let JkMethod::Df { aux } = self.plan.jk() else {
            return Ok(None);
        };
        let device =
            on_device.unwrap_or(self.placement(Family::HessianJk) == Some(Placement::Device));
        let (nch, occ) = self.nch_occ()?;
        let occ: &[usize] = if nch == 1 { &occ[..1] } else { &occ };
        let naux = self.aux_set(aux)?.nbf;
        let xop = self.method.exchange;
        let range_separated = xop.is_some_and(|op| op.has_erf() && op.global_fraction().is_none());
        if device {
            // a range-separated hybrid's robust long-range fit adds one exchange call on the CPU
            // (its erf-metric term beside the call's arrays and its F^x C)
            let cpu = if range_separated {
                linus_jk::df::hessian::df_hessian_workspace(
                    self.basis.nbf,
                    self.mol.natom(),
                    naux,
                    occ,
                    true,
                    true,
                )
            } else {
                0
            };
            return Ok(Some(HessJkPath::Device {
                host: self.plan.hessian_jk().map_or(0, |f| f.host_bytes),
                cpu,
            }));
        }
        Ok(Some(HessJkPath::CpuDf {
            workspace: linus_jk::df::hessian::df_hessian_workspace(
                self.basis.nbf,
                self.mol.natom(),
                naux,
                occ,
                xop.is_some(),
                xop.is_some_and(|op| op.global_fraction().is_none()),
            ),
        }))
    }

    /// The need of a Hessian's explicit terms (phase `hessian`): the baseline, the metric, its
    /// fixed arrays (`CalcContext::response_memory`'s first), with its density-fitted
    /// two-electron terms where they run ([`Self::hessian_jk_path`]; `on_device` as there: on
    /// the device, their host arrays beside the one-electron terms and a split store's rows of
    /// H; on the CPU, their workspace after them and their H-bar blocks, a share of the limit),
    /// the XC kernel's accumulators (a share) and [`RESPONSE_REST`].
    pub(crate) fn hessian_explicit_need(
        &self,
        on_device: Option<bool>,
    ) -> Result<PhaseNeed, LinusError> {
        let (nch, occ) = self.nch_occ()?;
        let path = self.hessian_jk_path(on_device)?;
        let mut parts = self.response_base_parts()?;
        parts.push(Part {
            what: "response arrays",
            bytes: self.response_memory(ResponseUse::Hessian, path, false)?.0 as usize,
        });
        if let Some(HessJkPath::Device { host, .. }) = path {
            if host > 0 {
                parts.push(Part {
                    what: SPLIT_STORE,
                    bytes: host,
                });
            }
        }
        parts.push(Part {
            what: "response blocks, XC kernel, threads, allocator",
            bytes: RESPONSE_REST.bytes(self.basis.nbf, nch, self.plan.threads()),
        });
        if matches!(path, Some(HessJkPath::Device { .. })) && self.plan.threads() > 1 {
            // the one-electron terms beside the device's on a pool of their own: its threads'
            // buffers and allocator arenas beside the session's
            parts.push(Part {
                what: "one-electron terms' threads",
                bytes: RESPONSE_REST.per_thread * (self.plan.threads() - 1),
            });
        }
        let df_k = matches!(self.plan.jk(), JkMethod::Df { .. }) && self.method.exchange.is_some();
        let mut shares: Vec<(&'static str, Share)> = vec![];
        // the CPU's terms (or a device's CPU term beside its own) take H-bar blocks
        let cpu_2e = !matches!(path, Some(HessJkPath::Device { cpu: 0, .. }));
        if df_k && cpu_2e {
            // H-bar: at most all of it, a quarter of it or 1500 MB, a quarter of the limit
            let naux = match self.plan.jk().aux() {
                Some(a) => self.aux_set(a)?.nbf,
                None => 0,
            };
            let ot: usize = occ[..nch].iter().sum();
            let all = 3 * self.basis.nbf * ot * naux * 8;
            let want = (all / 4).max(1_500_000_000).min(all);
            shares.push(("H-bar blocks", (want, 0.25)));
        }
        if self.method.functional.is_some() {
            shares.push(("XC kernel accumulators", (1 << 30, 0.125)));
        }
        Ok(self.with_shares("hessian", parts, &shares))
    }

    /// The parts every stage of a response holds: the baseline, the device's kernels, the
    /// device DF data's host copies, the metric.
    fn response_base_parts(&self) -> Result<Vec<Part>, LinusError> {
        let mut parts = vec![self.baseline_part()];
        parts.extend(self.device_parts(KernelPhase::Response));
        parts.extend(self.df_device_part(Purpose::Hessian)?);
        parts.extend(self.metric_part()?);
        Ok(parts)
    }

    /// The need of `name`'s `parts` with the shares `shares` of the limit
    /// ([`holding`]: the smallest limit that holds them).
    fn with_shares(
        &self,
        name: &'static str,
        mut parts: Vec<Part>,
        shares: &[(&'static str, Share)],
    ) -> PhaseNeed {
        let fixed: usize = parts.iter().map(|p| p.bytes).sum();
        let required = holding(fixed, &shares.iter().map(|s| s.1).collect::<Vec<_>>());
        let at = self.plan.memory().bytes().unwrap_or(required).max(required);
        parts.extend(shares.iter().map(|&(w, (cap, f))| Part {
            what: w,
            bytes: (cap as f64).min(f * at as f64) as usize,
        }));
        let mut need = PhaseNeed::new(name, parts);
        need.required = required;
        need
    }

    /// Where a response's J/K runs for its memory need: the CPU's (`cpu`, or by the plan's
    /// placement), or the device's with its plan ([`crate::backend::Backend::response_jk_fit`];
    /// a fit without a stream, None, is the CPU's).
    fn response_jk_at(
        &self,
        what: ResponseUse,
        cpu: Option<bool>,
    ) -> Result<Option<ResponseJkFit>, LinusError> {
        let on_device = match cpu {
            Some(c) => !c,
            None => self.placement(Family::ResponseJk) == Some(Placement::Device),
        };
        let (JkMethod::Df { aux }, Some(dp), Some(provider), true) = (
            self.plan.jk(),
            self.plan.device(),
            self.backend.provider(),
            on_device,
        ) else {
            return Ok(None);
        };
        let auxb = self.aux_set(aux)?;
        Ok(provider
            .response_jk_fit(self, aux.resolved(), &auxb, what, dp.memory)
            .filter(|f| f.stream.is_some()))
    }

    /// A response's need (phase `hessian_response`, or `polarizability`): the baseline, the
    /// metric, its fixed arrays (`CalcContext::response_memory`'s second: the response arrays,
    /// with the CPU's response J/K its B), the device response J/K's tensor streamed from host
    /// memory ([`RESPONSE_STREAM`], by the device's plan of it), the CPHF/CPKS subspace where
    /// the host's algebra holds it ([`SUBSPACE`]), its shares of the limit (the CPU's exchange
    /// slots, the XC kernel's accumulators) and [`RESPONSE_REST`]. `cpu_jk`: the response J/K on
    /// the CPU (None: where the plan puts it).
    pub(crate) fn response_need_with(
        &self,
        what: ResponseUse,
        cpu_jk: Option<bool>,
    ) -> Result<PhaseNeed, LinusError> {
        let (nch, occ) = self.nch_occ()?;
        let fit = self.response_jk_at(what, cpu_jk)?;
        let mut parts = self.response_base_parts()?;
        parts.push(Part {
            what: "response arrays",
            bytes: self.response_memory(what, None, fit.is_none())?.1 as usize,
        });
        if let Some(stream) = fit.and_then(|f| f.stream).filter(|&b| b > 0) {
            parts.push(Part {
                what: RESPONSE_STREAM,
                bytes: stream,
            });
        }
        // the subspace: the driver's extras of every direction, and V, A V and the blocks of
        // the right-hand sides where the host's algebra runs (a Hessian's on the device where
        // its response J/K and the subspace fit there)
        let n = self.basis.nbf;
        let occ = &occ[..nch];
        let nr = match what {
            ResponseUse::Hessian => 3 * self.mol.natom(),
            ResponseUse::Polarizability => 3,
        };
        let len: usize = occ.iter().map(|&o| n.saturating_sub(o) * o).sum();
        let elen = n * occ.iter().sum::<usize>();
        let host_algebra = !fit.is_some_and(|f| f.solver_on_device);
        parts.push(Part {
            what: SUBSPACE,
            bytes: linus_scf::response::solver::host_bytes(len, nr, elen, host_algebra),
        });
        parts.push(Part {
            what: "response blocks, XC kernel, threads, allocator",
            bytes: RESPONSE_REST.bytes(n, nch, self.plan.threads()),
        });
        let df_k = matches!(self.plan.jk(), JkMethod::Df { .. }) && self.method.exchange.is_some();
        let mut shares: Vec<(&'static str, Share)> = vec![];
        if df_k && fit.is_none() {
            shares.push(("response exchange slots", (1 << 30, 0.125)));
        }
        if self.method.functional.is_some() {
            shares.push(("XC kernel accumulators", (1 << 30, 0.125)));
        }
        let name = match what {
            ResponseUse::Hessian => "hessian_response",
            ResponseUse::Polarizability => "polarizability",
        };
        Ok(self.with_shares(name, parts, &shares))
    }

    /// The needs of the phases of `req`, in the order they run.
    pub(crate) fn memory_needs(&self, req: Request) -> Result<Vec<PhaseNeed>, LinusError> {
        let purpose = req.purpose();
        let mut out = vec![self.scf_need(purpose)?];
        match req {
            Request::Energy => {}
            Request::Gradient => out.push(self.gradient_need(purpose)?),
            Request::Hessian { dipole_derivatives } => {
                out.push(self.hessian_explicit_need(None)?);
                out.push(self.response_need_with(ResponseUse::Hessian, None)?);
                if dipole_derivatives {
                    out.push(self.response_need_with(ResponseUse::Polarizability, None)?);
                }
            }
            Request::Polarizability => {
                out.push(self.response_need_with(ResponseUse::Polarizability, None)?)
            }
        }
        Ok(out)
    }

    /// The device kernels a setup of `req` compiles at once (`linus_gpu::Gpu::compile_batch`):
    /// the session's threads, fewer when the memory beside the largest phase's need (of
    /// `memory_gib`, else the machine's limit: fixed for the process, never the free memory)
    /// holds fewer compiles of the largest the calculation may run ([`Self::compile_unit`]) beside
    /// the one each device phase counts ([`Self::device_parts`]): at `memory_gib` =
    /// `memory.required_gib`, one at a time. Only the wall time of the compiles follows it, never
    /// the compiled code.
    pub(crate) fn kernel_compiles(&self, req: Request) -> Result<usize, LinusError> {
        let threads = self.plan.threads().max(1);
        let Some(limit) = self.plan.memory().bytes() else {
            return Ok(threads);
        };
        let needs = self.memory_needs(req)?;
        let top = needs.iter().map(PhaseNeed::required).max().unwrap_or(0);
        Ok(threads.min(1 + limit.saturating_sub(top) / Self::compile_unit(&needs)))
    }

    /// The largest compile of the phases `needs` (their `kernel compile` parts,
    /// [`Self::device_parts`]): what each compile beside the first may take;
    /// [`KERNEL_COMPILE_BYTES`] without a device.
    fn compile_unit(needs: &[PhaseNeed]) -> usize {
        needs
            .iter()
            .flat_map(|n| n.parts.iter())
            .filter(|p| p.what == "kernel compile")
            .map(|p| p.bytes)
            .max()
            .unwrap_or(KERNEL_COMPILE_BYTES)
    }

    /// Sets the device kernel compiles at once for `req` ([`CalcContext::kernel_compiles`]) on
    /// the device, if one is open (`Session::scf_stage`, before each SCF: requests and direct
    /// calls alike). A need the memory model cannot size leaves the session's threads (the
    /// request's own check reports it).
    pub(crate) fn set_kernel_compiles(&self, req: Request) {
        if let Some(p) = self.backend.provider() {
            let n = self
                .kernel_compiles(req)
                .unwrap_or_else(|_| self.plan.threads().max(1));
            p.set_kernel_compiles(n);
        }
    }

    /// The memory the calculation may hold holds every phase of `req` (checked before any
    /// work): `memory_gib`, else the machine's limit within 90% of the memory free now
    /// ([`linus_base::memory::MemoryLimit::run_limit`]: the checked limit only, never a budget,
    /// so no number and no storage follows it). A `host_memory` failure names the `memory_gib`
    /// that holds the calculation (the largest phase's requirement, as the plan's
    /// `memory.required_gib`) otherwise, instead of an out-of-memory kill later. A default J/K
    /// switched to the device's `jk: exact` is refused here too where the session's device does
    /// not hold it ([`CalcContext::switched_exact_refused`]) or where a J/K of `req` would run on
    /// the CPU ([`CalcContext::switched_cpu_refused`]).
    pub(crate) fn check_memory(&self, req: Request) -> Result<(), LinusError> {
        if self.plan.jk_switch().is_some() {
            if let Some(Placement::Cpu(Some(why))) = self.placement(Family::Jk) {
                return Err(self.switched_exact_refused(&why));
            }
            let (what, families): (&str, &[Family]) = match req {
                Request::Energy => ("energy", &[]),
                Request::Gradient => ("gradient", &[Family::GradientJk]),
                Request::Hessian { .. } => ("Hessian", &[Family::HessianJk, Family::ResponseJk]),
                Request::Polarizability => ("polarizability", &[Family::ResponseJk]),
            };
            for &k in families {
                if let Some(Placement::Cpu(why)) = self.placement(k) {
                    return Err(self.switched_cpu_refused(what, why.as_deref()));
                }
            }
        }
        match self.plan.memory().run_limit() {
            Some((limit, source)) => self.check_needs(req, limit, source),
            None => Ok(()),
        }
    }

    /// The refusal of a default J/K switched to the device's `jk: exact` (density fitting fits
    /// neither the card nor host memory) that the device does not hold after all (`why`: the
    /// plan's placement at the session's limit, or its setup or fit declined): code
    /// `device_memory`, with the device limit that holds the exact J/K beside what the other
    /// engines hold now (`required_gib`) and the session's limit (`available_gib`). The CPU's
    /// exact J/K at sizes density fitting could not hold would take hours where the device takes
    /// minutes, so it never runs in its place.
    pub(crate) fn switched_exact_refused(&self, why: &str) -> LinusError {
        let held = self.backend.provider().map_or(0, |p| p.device_in_use());
        let need = MemoryNeed {
            required_gib: self
                .plan
                .exact_need()
                .map(|n| device_limit_holding_beside(n, held) as f64 / GIB),
            available_gib: self.plan.device().map(|d| d.memory.limit as f64 / GIB),
        };
        LinusError::device_memory(
            format!(
                "the default J/K switched to the device's integral-direct exact J/K (the DF \
                 tensors fit neither the device nor host memory), and the device does not hold \
                 it now: {why}. Give the process more device memory (device_memory_gib, a less \
                 busy card) or more host memory for density fitting (memory_gib)"
            ),
            need,
        )
    }

    /// The refusal of a `what` (gradient, Hessian, polarizability) whose J/K would run on the CPU
    /// (`why`) where the default J/K switched to the device's `jk: exact`: the CPU's exact
    /// integrals at a size density fitting could not hold would take hours. Code `host_memory`
    /// with density fitting's need (its SCF's, from the switch); an explicit `jk: exact` runs it
    /// on the CPU.
    fn switched_cpu_refused(&self, what: &str, why: Option<&str>) -> LinusError {
        let df = self.plan.switch_df_need().unwrap_or_default();
        let holding = df.required_gib.map_or(String::new(), |g| {
            format!(
                " (memory_gib {:.1} or more holds its SCF; the {what} checks its own need)",
                gib_holding((g * GIB) as usize)
            )
        });
        LinusError::host_memory(
            format!(
                "the default J/K switched to the device's integral-direct exact J/K ({}), and the \
                 {what}'s J/K would run on the CPU's exact integrals ({}), which take hours at a \
                 size density fitting could not hold. Give density fitting more host memory{holding}, \
                 or set jk \"exact\" to run it on the CPU",
                self.plan.jk_switch().unwrap_or_default(),
                why.unwrap_or("not on the device")
            ),
            df,
        )
    }

    /// A device setup or fit of the family `k` that declined (`why`): recorded, the CPU's engine
    /// then taking the family ([`CalcContext::resolve`], the SCF's fit before the first
    /// iteration), except where that breaks the memory plan: a default J/K switched to the
    /// device's `jk: exact` is refused ([`CalcContext::switched_exact_refused`]), and `jk:
    /// exact`'s J/K or gradient, or a Hessian's density-fitted two-electron terms, whose CPU
    /// engine ([`CalcContext::check_cpu_fallback`]) the memory the calculation may hold does not
    /// hold is refused for its host memory.
    pub(crate) fn device_declined(&self, k: Family, why: String) -> Result<(), LinusError> {
        let exact =
            *self.plan.jk() == JkMethod::Exact && matches!(k, Family::Jk | Family::GradientJk);
        if exact && self.plan.jk_switch().is_some() {
            return Err(self.switched_exact_refused(&why));
        }
        if exact || (k == Family::HessianJk && matches!(self.plan.jk(), JkMethod::Df { .. })) {
            self.check_cpu_fallback(k, &why)?;
        }
        self.note_setup(k, Some(why));
        Ok(())
    }

    /// The CPU's engine of the family `k` (`jk: exact`'s SCF J/K or gradient, or a Hessian's
    /// density-fitted two-electron terms) in place of the device's, which declined (`why`): its
    /// phase's need with the family on the CPU (the threads' blocks; the Hessian's workspace and
    /// H-bar blocks, `Self::hessian_jk_path`) within `memory_gib`, or a `host_memory` refusal.
    /// `jk: exact` has no auxiliary basis, so the phase's purpose does not enter.
    fn check_cpu_fallback(&self, k: Family, why: &str) -> Result<(), LinusError> {
        let mem = self.plan.memory();
        let Some(limit) = mem.bytes() else {
            return Ok(());
        };
        let need = match k {
            Family::GradientJk => self.gradient_need_with(Purpose::Gradient, false)?,
            Family::HessianJk => self.hessian_explicit_need(Some(false))?,
            _ => self.scf_need_with(Purpose::Energy, JkAt::Cpu)?,
        };
        if need.required() <= limit {
            return Ok(());
        }
        let what = if k == Family::HessianJk {
            "the Hessian's density-fitted two-electron terms"
        } else {
            "jk exact's"
        };
        Err(host_memory_refused(
            &format!(
                "the device declined {what} {} ({why}), and with the CPU's in its place ",
                k.name()
            ),
            &need,
            (limit, mem.source()),
            "",
        ))
    }

    /// A device response J/K (of `what`) that declined at its setup (`why`, e.g. its tensor
    /// fit neither the device nor the host memory the limit left it): the CPU's in its place
    /// within the memory the calculation may hold (its response stage with the CPU's B and
    /// exchange slots), or a `host_memory` refusal.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn check_response_jk_cpu(
        &self,
        what: ResponseUse,
        why: &str,
    ) -> Result<(), LinusError> {
        let mem = self.plan.memory();
        let Some(limit) = mem.bytes() else {
            return Ok(());
        };
        let need = self.response_need_with(what, Some(true))?;
        if need.required() <= limit {
            return Ok(());
        }
        Err(host_memory_refused(
            &format!(
                "the device declined the response J/K ({why}), and with the CPU's in its place "
            ),
            &need,
            (limit, mem.source()),
            "",
        ))
    }

    /// Whether the memory plan has a Hessian's CPHF/CPKS subspace on the device (its response
    /// J/K there, and the device's plan of it, [`crate::backend::Backend::response_jk_fit`]).
    pub(crate) fn solver_planned_on_device(&self) -> Result<bool, LinusError> {
        Ok(self
            .response_jk_at(ResponseUse::Hessian, None)?
            .is_some_and(|f| f.solver_on_device))
    }

    /// A Hessian's CPHF/CPKS solver whose subspace the device declined (`why`) where the plan
    /// had it on the device: the host's algebra in its place within the memory the calculation
    /// may hold (its response stage with the host's subspace), or a `host_memory` refusal.
    pub(crate) fn check_host_solver(&self, why: &str) -> Result<(), LinusError> {
        let mem = self.plan.memory();
        let Some(limit) = mem.bytes() else {
            return Ok(());
        };
        let mut need = self.response_need_with(ResponseUse::Hessian, None)?;
        let (nch, occ) = self.nch_occ()?;
        let n = self.basis.nbf;
        let nr = 3 * self.mol.natom();
        let len: usize = occ[..nch].iter().map(|&o| n.saturating_sub(o) * o).sum();
        let elen = n * occ[..nch].iter().sum::<usize>();
        let host = linus_scf::response::solver::host_bytes(len, nr, elen, true);
        let mut extra = 0;
        for p in need.parts.iter_mut().filter(|p| p.what == SUBSPACE) {
            extra += host.saturating_sub(p.bytes);
            p.bytes = p.bytes.max(host);
        }
        need.required += extra;
        if need.required() <= limit {
            return Ok(());
        }
        Err(host_memory_refused(
            &format!(
                "the device declined the CPHF/CPKS solver's subspace ({why}), and with the host's in \
                 its place "
            ),
            &need,
            (limit, mem.source()),
            "",
        ))
    }

    /// [`CalcContext::check_memory`] against `limit` bytes from `source`.
    fn check_needs(&self, req: Request, limit: usize, source: &str) -> Result<(), LinusError> {
        let needs = self.memory_needs(req)?;
        let Some(top) = needs.iter().max_by_key(|n| n.required()) else {
            return Ok(());
        };
        if top.required() <= limit {
            return Ok(());
        }
        // the SCF's tensors: the ways out of RI-K's 3-index tensor
        let mut ways = if top.phase == "scf" && top.parts.iter().any(|p| p.what == "DF tensors") {
            let compressed = if self.plan.df_storage() == linus_jk::df::DfPrecision::Auto {
                "jk.df_storage \"f48\" (compressed: relative error at most 9e-13; auto never chooses it), "
            } else {
                ""
            };
            format!(
                ". Other ways: {compressed}jk \"rij_snk\" (RI-J with seminumerical exchange, no 3-index \
                 exchange tensor)"
            )
        } else {
            String::new()
        };
        // why the default J/K did not switch to the device's exact J/K, whichever phase is short
        if let Some(why) = self.plan.jk_kept() {
            ways += &format!(
                "; the device's integral-direct exact J/K, which needs no tensor, cannot take it: \
                 {why}"
            );
        }
        Err(host_memory_refused("", top, (limit, source), &ways))
    }
}

/// A `host_memory` refusal of the phase need `top` beyond `limit` bytes from its source:
/// `lead` before it and `ways` (other ways out) after the `memory_gib` that holds it.
fn host_memory_refused(
    lead: &str,
    top: &PhaseNeed,
    (limit, source): (usize, &str),
    ways: &str,
) -> LinusError {
    LinusError::host_memory(
        format!(
            "{lead}the {} of this calculation needs {:.2} GiB ({}), more than the {:.2} GiB of the {}: memory_gib {:.1} \
             or more holds every phase{ways}",
            top.phase,
            top.required() as f64 / GIB,
            top.describe(),
            limit as f64 / GIB,
            source,
            gib_holding(top.required()),
        ),
        MemoryNeed {
            required_gib: Some(top.required() as f64 / GIB),
            available_gib: Some(limit as f64 / GIB),
        },
    )
}

/// `jk: exact`'s device need where it is sized (bytes: `CalcContext::exact_device_need`), else
/// why not.
pub(crate) type ExactNeed = Result<usize, String>;

/// `jk: exact`'s device need, sized on the first ask only (`CalcContext::plan_jk`: the switch
/// and the session's fit ask for it; sizing packs the geometry's pairs).
#[derive(Default)]
struct ExactSizing(std::cell::OnceCell<ExactNeed>);

impl ExactSizing {
    fn need(&self, cx: &CalcContext) -> Result<ExactNeed, LinusError> {
        if let Some(n) = self.0.get() {
            return Ok(n.clone());
        }
        let n = cx.exact_device_need()?;
        Ok(self.0.get_or_init(|| n).clone())
    }
}

/// A need (bytes) and the limit it is held against with its source (None: unknown).
pub(crate) type HostNeed = (usize, Option<(usize, &'static str)>);

/// Where the SCF's J/K takes its memory ([`CalcContext::scf_need_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JkAt {
    /// On the device, holding density fitting's tensors there or not.
    Device { df_held: bool },
    /// On the CPU.
    Cpu,
}

/// What the automatic switch to the device's `jk: exact` decided ([`decide_switch`]).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum JkSwitch {
    /// The J/K as set: density fitting runs, or the switch is not for this calculation.
    Keep,
    /// Density fitting fits neither the device nor host memory, and `jk: exact` cannot take it:
    /// why (the memory refusal says so).
    Blocked(String),
    /// The device's `jk: exact`, for the reason (`resolved.reasons["jk.kind"]`), with the SCF's
    /// need with the DF tensors in host memory against the host's limit (what density fitting
    /// would take: a switched run that would run J/K on the CPU is refused with it).
    Exact(String, MemoryNeed),
}

/// What the automatic switch is decided from ([`decide_switch`]): stable inputs only, the
/// settings, the method, the basis, `memory_gib` or the machine's limit, and `device_memory_gib`
/// or the card's memory (`DevicePlan::card_memory`). The memory free now never chooses the method
/// (a busy card or host would run exact J/K where an idle one runs density fitting): it may refuse
/// a run, or put a family on the CPU with the reason. The costly facts are asked in the rule's
/// order, only where it needs them.
pub(crate) struct SwitchFacts<'a> {
    /// `jk` or a `jk.*` setting given: the J/K is the user's.
    pub jk_given: bool,
    /// The method has exact exchange (Hartree-Fock, hybrids; a pure functional's J alone runs on
    /// the memory-lean DF-J, `backend.df_j`).
    pub exact_exchange: bool,
    /// The plan puts the default J/K on the device (not with `solvent.df`).
    pub jk_on_device: bool,
    /// The DF tensors fit the card by its DF storage plan (any device rung).
    pub df_fits_device: &'a dyn Fn() -> Result<bool, LinusError>,
    /// The SCF's need with the DF tensors in host memory, and the host's limit with its source
    /// (`memory_gib`, else the machine's; None: unknown).
    pub df_host: &'a dyn Fn() -> Result<HostNeed, LinusError>,
    /// Why the device's `jk: exact` cannot take the SCF (None: it can).
    pub exact_blocked: &'a dyn Fn() -> Result<Option<String>, LinusError>,
}

/// The automatic switch (docs/gpu.md): with `jk` unset (its default, `df`), a method with exact
/// exchange whose J/K the plan puts on the device, and DF tensors that fit neither the card (its
/// DF storage plan) nor host memory (the SCF's need beyond the limit, where the calculation would
/// be refused), the device's integral-direct `jk: exact` runs instead (no tensor; exact J/K, the
/// more accurate method), where it can ([`SwitchFacts::exact_blocked`]); where it cannot, the
/// calculation is refused for its memory as before, with why the switch did not happen.
pub(crate) fn decide_switch(f: &SwitchFacts<'_>) -> Result<JkSwitch, LinusError> {
    if f.jk_given || !f.exact_exchange || !f.jk_on_device || (f.df_fits_device)()? {
        return Ok(JkSwitch::Keep);
    }
    let (need, limit) = (f.df_host)()?;
    let Some((limit, source)) = limit.filter(|&(l, _)| need > l) else {
        return Ok(JkSwitch::Keep);
    };
    if let Some(why) = (f.exact_blocked)()? {
        return Ok(JkSwitch::Blocked(why));
    }
    Ok(JkSwitch::Exact(
        format!(
            "auto: the DF tensors fit neither the device nor host memory (the SCF with them needs \
             {:.2} GiB, more than the {:.2} GiB of the {source}): the device's integral-direct \
             exact J/K, which needs no tensor",
            need as f64 / GIB,
            limit as f64 / GIB
        ),
        MemoryNeed::bytes(need as f64, limit as f64),
    ))
}

/// The session's device limit, as [`exact_fit`] names it.
pub(crate) const SESSION_LIMIT: &str =
    "the device's limit (95 % of its memory free when it opened, at most device_memory_gib)";

/// The card's limit, as [`exact_fit`] names it.
pub(crate) const CARD_LIMIT: &str = "the card's limit (device_memory_gib, else 95 % of its memory)";

/// Whether `jk: exact`'s device need of `need` bytes (its engine and the host loop's build:
/// `CalcContext::exact_device_need`) fits the device memory plan `m` beside the other engines'
/// reserve (`others_reserve`: the XC engines, the PCM, the device loop's state); else why (the
/// limit named `limit_is`) and the memory that would hold it (`device_memory_gib`).
pub(crate) fn exact_fit(
    need: usize,
    m: &DeviceMemoryPlan,
    limit_is: &str,
) -> Result<(), (String, MemoryNeed)> {
    if need.saturating_add(m.others_reserve) <= m.limit {
        return Ok(());
    }
    let holding = device_limit_holding(need);
    Err((
        format!(
            "its engine and the host loop's build need {:.2} GiB of device memory beside the \
             other engines' reserve of {:.2} GiB, more than the {:.2} GiB of {limit_is} \
             (device_memory_gib {:.1} or more holds it)",
            need as f64 / GIB,
            m.others_reserve as f64 / GIB,
            m.limit as f64 / GIB,
            gib_holding(holding)
        ),
        MemoryNeed {
            required_gib: Some(holding as f64 / GIB),
            available_gib: Some(m.limit as f64 / GIB),
        },
    ))
}

/// The smallest limit for DF tensors of `tensor` bytes with an exchange workspace of
/// `workspace` bytes beside `fixed` bytes of the SCF's other parts and `reserved` bytes reserved
/// (part of `fixed`): the tensors within 75% of the limit less the reservations, and the whole
/// within the limit.
pub(crate) fn scf_df_required(
    tensor: usize,
    workspace: usize,
    reserved: usize,
    fixed: usize,
) -> usize {
    let by_budget = ((tensor + reserved) as f64 * 4.0 / 3.0).ceil() as usize;
    by_budget.max(fixed + tensor + workspace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::report::CalcType;
    use crate::driver::{CalcOptions, Session};
    use crate::Structure;

    const WATER: &str = "3\nwater\nO 0.0 0.0 0.12\nH 0.0 0.76 -0.47\nH 0.0 -0.76 -0.47\n";

    /// The shares grow with the limit at slopes below one: the solution holds exactly.
    #[test]
    fn the_smallest_limit_holding_the_shares() {
        assert_eq!(holding(100, &[]), 100);
        // 100 + m/4 <= m: m = 400/3
        let m = holding(100, &[(1000, 0.25)]);
        assert!((m as f64 - 400.0 / 3.0).abs() <= 1.0, "{m}");
        // a capped share: 100 + 10 <= m
        assert_eq!(holding(100, &[(10, 0.5)]), 110);
    }

    /// The plan's `memory.required_gib` is what the failure below it reports (the same
    /// function), and at it the calculation runs.
    #[test]
    fn the_plan_states_what_the_failure_reports() {
        for (method, calc) in [
            ("wb97x-d3bj", CalcType::Energy),
            ("wb97x-d3bj", CalcType::Gradient),
            ("b3lyp", CalcType::Hessian),
        ] {
            let opts = |gib: f64| {
                CalcOptions::from_json(serde_json::json!({
                    "method": method, "basis": "def2-svp", "threads": 1, "memory_gib": gib
                }))
                .unwrap()
            };
            let mol = || Structure::from_xyz_str(WATER, 0, 1).unwrap();
            let plan = Session::new(mol(), opts(64.0)).unwrap().plan(calc).unwrap();
            let req = plan.memory.required_gib;
            assert!(req > 0.1 && !plan.memory.phases.is_empty(), "{req}");
            let Err(e) = Session::new(mol(), opts(req - 0.01)).unwrap().run(calc) else {
                panic!("{method} {calc:?} ran below its requirement {req}");
            };
            assert_eq!(e.code(), Some("host_memory"), "{e}");
            let need = e.memory_need().unwrap();
            assert_eq!(need.required_gib, Some(req), "{method} {calc:?}: {e}");
            Session::new(mol(), opts(req)).unwrap().run(calc).unwrap();
        }
    }

    /// Without `memory_gib` the same check runs against the memory the calculation may hold
    /// (the machine's limit within 90% of the free memory): at a small one it fails before any
    /// work with the requirement the plan states; at today's machine it passes.
    #[test]
    fn without_memory_gib_the_free_memory_is_checked() {
        let opts = CalcOptions::from_json(serde_json::json!({
            "method": "wb97x-d3bj", "basis": "def2-svp", "threads": 1
        }))
        .unwrap();
        let s = Session::new(Structure::from_xyz_str(WATER, 0, 1).unwrap(), opts).unwrap();
        let req = Request::Gradient;
        let need =
            s.cx.memory_needs(req)
                .unwrap()
                .iter()
                .map(|n| n.required())
                .max()
                .unwrap();
        let e =
            s.cx.check_needs(req, need - 1, "memory available")
                .unwrap_err();
        assert_eq!(e.code(), Some("host_memory"), "{e}");
        let plan = s.plan(CalcType::Gradient).unwrap();
        assert_eq!(
            e.memory_need().unwrap().required_gib,
            Some(plan.memory.required_gib)
        );
        assert!(s.cx.check_needs(req, need, "memory available").is_ok());
        assert!(s.cx.check_memory(req).is_ok());
    }

    /// The device kernel compiles at once: the session's threads where the memory beside the
    /// largest phase's need holds them, fewer as it holds fewer (one more per
    /// KERNEL_COMPILE_BYTES), never below one; one thread, one compile.
    #[test]
    fn kernel_compiles_fit_the_memory_beside_the_need() {
        let session = |threads: usize, gib: Option<f64>| {
            let mut o = serde_json::json!({"method": "hf", "basis": "def2-svp", "jk": "exact",
                                           "threads": threads});
            if let Some(g) = gib {
                o["memory_gib"] = serde_json::json!(g);
            }
            Session::new(
                Structure::from_xyz_str(WATER, 0, 1).unwrap(),
                CalcOptions::from_json(o).unwrap(),
            )
            .unwrap()
        };
        let req = Request::Energy;
        let need = |s: &Session| {
            s.cx.memory_needs(req)
                .unwrap()
                .iter()
                .map(PhaseNeed::required)
                .max()
                .unwrap()
        };
        assert_eq!(session(8, Some(64.0)).cx.kernel_compiles(req).unwrap(), 8);
        assert_eq!(session(1, Some(64.0)).cx.kernel_compiles(req).unwrap(), 1);
        assert_eq!(session(8, None).cx.kernel_compiles(req).unwrap(), 8);
        // the need itself (no compile beside the device's own) and 2.5 compiles beyond it
        let n = need(&session(8, Some(64.0)));
        for (extra, want) in [(0.0, 1), (2.5, 3)] {
            let gib = (n as f64 + extra * KERNEL_COMPILE_BYTES as f64) / GIB;
            let s = session(8, Some(gib));
            assert_eq!(need(&s), n, "the need does not follow memory_gib here");
            assert_eq!(s.cx.kernel_compiles(req).unwrap(), want, "{gib} GiB");
        }
    }

    /// The automatic switch's rule, branch by branch, from its facts alone (a pure function):
    /// the facts it does not need are not asked (they panic here).
    #[test]
    fn the_switch_decision() {
        let never_b = || -> Result<bool, LinusError> { panic!("asked whether DF fits the card") };
        let never_h = || -> Result<HostNeed, LinusError> { panic!("asked for the host need") };
        let never_x = || -> Result<Option<String>, LinusError> { panic!("asked about exact") };
        let base = SwitchFacts {
            jk_given: false,
            exact_exchange: true,
            jk_on_device: true,
            df_fits_device: &never_b,
            df_host: &never_h,
            exact_blocked: &never_x,
        };
        let keep = |f: SwitchFacts<'_>| assert_eq!(decide_switch(&f).unwrap(), JkSwitch::Keep);
        // the user's J/K, a pure functional, a J/K the plan keeps on the CPU (solvent.df)
        keep(SwitchFacts {
            jk_given: true,
            ..base
        });
        keep(SwitchFacts {
            exact_exchange: false,
            ..base
        });
        keep(SwitchFacts {
            jk_on_device: false,
            ..base
        });
        // the DF tensors fit the card
        keep(SwitchFacts {
            df_fits_device: &|| Ok(true),
            ..base
        });
        let g = 1usize << 30;
        let no = || Ok(false);
        // they fit host memory, or its limit is unknown
        keep(SwitchFacts {
            df_fits_device: &no,
            df_host: &|| Ok((3 * g, Some((4 * g, "memory_gib")))),
            ..base
        });
        keep(SwitchFacts {
            df_fits_device: &no,
            df_host: &|| Ok((3 * g, None)),
            ..base
        });
        // neither: exact where it can, else kept with why
        let host = || Ok((6 * g, Some((4 * g, "memory_gib"))));
        let blocked = decide_switch(&SwitchFacts {
            df_fits_device: &no,
            df_host: &host,
            exact_blocked: &|| Ok(Some("a reason".into())),
            ..base
        });
        assert_eq!(blocked.unwrap(), JkSwitch::Blocked("a reason".into()));
        let JkSwitch::Exact(why, df) = decide_switch(&SwitchFacts {
            df_fits_device: &no,
            df_host: &host,
            exact_blocked: &|| Ok(None),
            ..base
        })
        .unwrap() else {
            panic!("no switch")
        };
        assert!(
            why.contains("6.00 GiB, more than the 4.00 GiB of the memory_gib"),
            "{why}"
        );
        assert_eq!((df.required_gib, df.available_gib), (Some(6.0), Some(4.0)));
    }

    /// `jk: exact`'s device fit: its need and the other engines' reserve within the limit, else
    /// why, with the `device_memory_gib` that holds it.
    #[test]
    fn the_exact_device_fit() {
        use crate::driver::memory::ResponseDefaults;
        const G: usize = 1 << 30;
        let d = ResponseDefaults {
            workspace: 8 * G,
            k_operator_reserve: 6 * G,
            w_planes_reserve: 2 * G,
        };
        // a 1.5 GiB cap: reserve 0.375 GiB
        let m = DeviceMemoryPlan::for_limit(3 * G / 2, d);
        assert!(exact_fit(G, &m, "a limit").is_ok());
        let (why, need) = exact_fit(5 * G / 4, &m, "a limit").unwrap_err();
        assert!(
            why.contains("1.25 GiB")
                && why.contains("0.38 GiB")
                && why.contains("1.50 GiB of a limit"),
            "{why}"
        );
        // 1.25 GiB beside a quarter: 5/3 GiB
        let r = need.required_gib.unwrap();
        assert!((r - 5.0 / 3.0).abs() < 1e-6, "{r}");
        assert!(why.contains("device_memory_gib 1.7"), "{why}");
        assert_eq!(need.available_gib, Some(1.5));
    }

    /// What blocks the switch on the plan's side: a given setting that takes no effect with
    /// `jk: exact` (D41: precision.response, response.iteration_aux), `solvent.scf_terms`
    /// predicted (density-fitted J), and `jk: exact`'s device memory; nothing else.
    #[test]
    fn what_keeps_the_default_jk() {
        use crate::driver::memory::ResponseDefaults;
        const G: usize = 1 << 30;
        let card = DeviceMemoryPlan::for_limit(
            8 * G,
            ResponseDefaults {
                workspace: 8 * G,
                k_operator_reserve: 6 * G,
                w_planes_reserve: 2 * G,
            },
        );
        let session = |extra: serde_json::Value| {
            let mut o = serde_json::json!({"method": "b3lyp", "basis": "sto-3g", "threads": 1});
            for (k, v) in extra.as_object().unwrap() {
                o[k] = v.clone();
            }
            Session::new(
                Structure::from_xyz_str(WATER, 0, 1).unwrap(),
                CalcOptions::from_json(o).unwrap(),
            )
            .unwrap()
        };
        let small = || Ok(Ok(G));
        let s = session(serde_json::json!({}));
        assert_eq!(s.cx.exact_blocked(card, &small).unwrap(), None);
        // its device memory at the card's limit
        let big = || Ok(Ok(7 * G));
        let why = s.cx.exact_blocked(card, &big).unwrap().unwrap();
        assert!(why.contains("the card's limit"), "{why}");
        for (extra, says) in [
            (
                serde_json::json!({"precision": {"response": "fp32"}}),
                "precision.response would take no effect",
            ),
            (
                serde_json::json!({"response": {"iteration_aux": "main"}}),
                "response.iteration_aux would take no effect",
            ),
            (
                serde_json::json!({"solvent": {"name": "water", "scf_terms": "predicted"}}),
                "solvent.scf_terms predicted needs density-fitted J",
            ),
        ] {
            let s = session(extra.clone());
            let why =
                s.cx.exact_blocked(card, &small)
                    .unwrap()
                    .unwrap_or_default();
            assert!(why.contains(says), "{extra}: {why}");
        }
        // the solvent's automatic terms resolve to exact with it
        let s = session(serde_json::json!({"solvent": "water"}));
        assert_eq!(s.cx.exact_blocked(card, &small).unwrap(), None);
    }

    /// A switched run's settings are those of the same run with `jk: exact` set: the
    /// same `resolved.settings` J/K tree (`exact_storage` resolved, the incremental builds and
    /// the screening), judged against the J/K that runs. On the CPU the plan is switched by hand
    /// (the switch itself needs a device: tests/gpu_exact.rs).
    #[test]
    fn a_switched_run_has_the_explicit_runs_settings() {
        let opts = |v: serde_json::Value| CalcOptions::from_json(v).unwrap();
        let mol = || Structure::from_xyz_str(WATER, 0, 1).unwrap();
        let base = serde_json::json!({"method": "b3lyp", "basis": "sto-3g", "threads": 1});
        let mut explicit = base.clone();
        explicit["jk"] = serde_json::json!("exact");
        let e = Session::new(mol(), opts(explicit))
            .unwrap()
            .run(CalcType::Energy)
            .unwrap();
        let mut s = Session::new(mol(), opts(base)).unwrap();
        let method = s.cx.method.clone();
        s.cx.plan
            .switch_to_exact(&method, "auto: a test".into(), MemoryNeed::default());
        let r = s.run(CalcType::Energy).unwrap();
        assert_eq!(
            r.resolved.settings["jk"], e.resolved.settings["jk"],
            "switched against explicit"
        );
        assert_eq!(r.resolved.settings["jk"]["exact_storage"], "direct");
        assert_eq!(
            r.resolved.reasons.get("jk.kind").map(String::as_str),
            Some("auto: a test")
        );
        assert!(r.resolved.reasons.contains_key("jk.exact_storage"));
        assert_eq!(r.energy.to_bits(), e.energy.to_bits());
    }

    /// Where `jk: exact` would run on the CPU outside the plan (a CPU session with a card's
    /// plan): a switched run the session's device does not hold is refused with the
    /// device limit that holds it; a switched run's Hessian and polarizability (their response
    /// J/K on the CPU) are refused with density fitting's need, an explicit `jk: exact`'s are
    /// not; a declined device J/K of a switched run is refused, an explicit one's CPU engine is
    /// held against the memory the calculation may hold.
    #[test]
    fn the_refusals_of_exact_on_the_cpu() {
        use crate::driver::backend::Device;
        const G: usize = 1 << 30;
        let session = |extra: serde_json::Value| {
            let mut o = serde_json::json!({"method": "b3lyp", "basis": "def2-svp", "threads": 8});
            for (k, v) in extra.as_object().unwrap() {
                o[k] = v.clone();
            }
            let mut s = Session::new(
                Structure::from_xyz_str(WATER, 0, 1).unwrap(),
                CalcOptions::from_json(o).unwrap(),
            )
            .unwrap();
            let method = s.cx.method.clone();
            s.cx.plan.decide(&method, Some(&Device::for_test(16 * G)));
            s
        };
        let df = MemoryNeed::bytes(6.0 * G as f64, 4.0 * G as f64);
        let switched = || {
            let mut s = session(serde_json::json!({}));
            let method = s.cx.method.clone();
            s.cx.plan
                .switch_to_exact(&method, "auto: a test".into(), df);
            s
        };
        // the session's device holds it: an energy and a gradient pass
        let s = switched();
        let method = s.cx.method.clone();
        let mut s = s;
        s.cx.plan.exact_memory(&method, Some(G), None);
        for req in [Request::Energy, Request::Gradient] {
            s.cx.check_memory(req).unwrap();
        }
        // a Hessian's and a polarizability's response J/K would run on the CPU
        for (req, what) in [
            (
                Request::Hessian {
                    dipole_derivatives: false,
                },
                "the Hessian's J/K",
            ),
            (Request::Polarizability, "the polarizability's J/K"),
        ] {
            let e = s.cx.check_memory(req).unwrap_err();
            assert_eq!(e.code(), Some("host_memory"), "{e}");
            assert_eq!(e.memory_need(), Some(df), "{e}");
            let m = e.to_string();
            assert!(m.contains(what) && m.contains("auto: a test"), "{m}");
            assert!(m.contains("memory_gib 6.0 or more holds its SCF"), "{m}");
        }
        // an explicit jk exact computes them on the CPU
        let e = session(serde_json::json!({"jk": "exact"}));
        e.cx.check_memory(Request::Hessian {
            dipole_derivatives: true,
        })
        .unwrap();
        // a device that does not hold it: the limit that does beside the other engines'
        // reserve, against the session's
        let mut s = switched();
        s.cx.plan
            .exact_memory(&method, Some(14 * G), Some("short".into()));
        let e = s.cx.check_memory(Request::Energy).unwrap_err();
        assert_eq!(e.code(), Some("device_memory"), "{e}");
        let holding = device_limit_holding(14 * G) as f64;
        assert!(holding > 18.0 * G as f64, "{holding}");
        assert_eq!(
            e.memory_need(),
            Some(MemoryNeed::bytes(holding, 16.0 * G as f64))
        );
        // a declined device J/K: a switched run's refused, an explicit run's CPU engine checked
        let s = switched();
        let mut s = s;
        s.cx.plan.exact_memory(&method, Some(G), None);
        let e =
            s.cx.device_declined(Family::Jk, "a test".into())
                .unwrap_err();
        assert_eq!(e.code(), Some("device_memory"), "{e}");
        assert_eq!(
            e.memory_need().unwrap().required_gib,
            Some(device_limit_holding(G) as f64 / GIB)
        );
        let cpu_need = |s: &Session, k: Family| match k {
            Family::Jk => {
                s.cx.scf_need_with(Purpose::Energy, JkAt::Cpu)
                    .unwrap()
                    .required()
            }
            _ => {
                s.cx.gradient_need_with(Purpose::Gradient, false)
                    .unwrap()
                    .required()
            }
        };
        for k in [Family::Jk, Family::GradientJk] {
            let need = cpu_need(&session(serde_json::json!({"jk": "exact"})), k);
            let at = |bytes: usize| {
                session(serde_json::json!({"jk": "exact", "memory_gib": bytes as f64 / GIB}))
            };
            let e = at(need - 4096)
                .cx
                .device_declined(k, "a test".into())
                .unwrap_err();
            assert_eq!(e.code(), Some("host_memory"), "{e}");
            assert!(
                e.to_string().starts_with("the device declined jk exact's"),
                "{e}"
            );
            let s = at(need + 4096);
            s.cx.device_declined(k, "a test".into()).unwrap();
            assert_eq!(s.cx.record.setup(k), Some(Some("a test".into())));
        }
    }

    /// The CPU's integral-direct `jk: exact` counts its threads' memory as the engines and the
    /// allocator hold it: the J/K's workspaces as linus-ints sizes them (B3LYP: the SCF's density
    /// and the closed-shell probe's two; HF without the probe by default) and each thread's
    /// arena, linear in the basis (not the per-thread nbf^2 blocks that refused crambin642 at 32
    /// threads).
    #[test]
    fn exact_cpu_counts_its_threads() {
        let need = |method: &str| {
            let o = CalcOptions::from_json(serde_json::json!({
                "method": method, "basis": "def2-svp", "jk": "exact", "threads": 8
            }))
            .unwrap();
            let s = Session::new(Structure::from_xyz_str(WATER, 0, 1).unwrap(), o).unwrap();
            let needs = s.cx.memory_needs(Request::Gradient).unwrap();
            let part = |phase: &str, what: &str| {
                needs
                    .iter()
                    .find(|p| p.phase == phase)
                    .and_then(|p| p.parts.iter().find(|x| x.what == what))
                    .map(|x| x.bytes)
            };
            let n = s.cx.basis.nbf;
            let arenas = Some(EXACT_ARENA_PER_FUNCTION * n * 8);
            assert_eq!(part("scf", "allocator's thread arenas"), arenas);
            assert_eq!(part("gradient", "allocator's thread arenas"), arenas);
            let pairs = s.cx.integrals.pairs(&s.cx.basis, DerivOrder::Zero);
            let opts = linus_ints::JkOptions {
                thresh: s.cx.plan.int_thresh(),
                ..Default::default()
            };
            let plan = linus_ints::JkPlan::new(&s.cx.basis, &pairs, opts).unwrap();
            let ws = |ndens| {
                let w = plan.workspace_size(&linus_ints::JkShape {
                    ndens,
                    j: true,
                    k: true,
                });
                8 * w.per_thread + w.shared
            };
            (part("scf", "exact J/K's workspaces"), ws(1), ws(2))
        };
        let (b3lyp, one, two) = need("b3lyp");
        assert_eq!(b3lyp, Some(one + two));
        let (hf, one, _) = need("hf");
        assert_eq!(hf, Some(one));
    }

    /// Below what every phase needs the calculation fails before any work, naming the
    /// `memory_gib` that holds it; at that it runs: an energy and a gradient of a
    /// range-separated hybrid with density fitting, and a Hessian.
    #[test]
    fn below_the_need_the_failure_names_the_memory() {
        for (method, calc) in [
            ("wb97x-d3bj", CalcType::Energy),
            ("wb97x-d3bj", CalcType::Gradient),
            ("b3lyp", CalcType::Hessian),
        ] {
            let opts = |gib: f64| {
                CalcOptions::from_json(serde_json::json!({
                    "method": method, "basis": "def2-svp", "threads": 1, "memory_gib": gib
                }))
                .unwrap()
            };
            let mol = || Structure::from_xyz_str(WATER, 0, 1).unwrap();
            let Err(e) = Session::new(mol(), opts(0.05)).unwrap().run(calc) else {
                panic!("{method} {calc:?} ran in 0.05 GiB");
            };
            assert_eq!(e.code(), Some("host_memory"), "{e}");
            let req = e.memory_need().unwrap().required_gib.unwrap();
            assert!(req > 0.05, "{method} {calc:?}: {e}");
            Session::new(mol(), opts(req)).unwrap().run(calc).unwrap();
        }
    }
}
