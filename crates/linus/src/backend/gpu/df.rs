//! Density-fitted J/K on the GPU (feature `gpu`): linus's builder traits over linus-gpu's
//! engines, for the SCF ([`GpuDfJkBuilder`], a [`JkBuilder`] over `linus_gpu::df::GpuDfJk`)
//! and for CPHF/CPKS responses ([`GpuResponseJk`], a [`ResponseJk`] over
//! `linus_gpu::response::df::GpuDfResponse`), the Hessian's explicit terms ([`GpuHessianJk`]),
//! the two-electron gradient (`linus_gpu::grad::df::GpuDfGrad`, [`gradient`]), and their setups
//! as the GPU's provider asks for them (`crate::backend`: [`scf_jk`], [`response_setup`]).
//!
//! The engines store the CPU builders' screened tensor, row for row, fitted on the device, and
//! give the CPU's J and K to round-off (matrices ~1e-14 relative, energies ~1e-12 Eh);
//! their results are bitwise reproducible run to run on one device and independent of the host
//! thread count, not bitwise equal to the CPU's. What they do not cover resolves to the CPU
//! before the SCF (`crate::driver::backend`): the density-fitted PCM's Coulomb hook
//! (`solvent.scf: "df"`), exact and seminumerical exchange. The `predicted` PCM mode's hook gets the fit coefficients
//! of every J build ([`CoulombFit`]).
//!
//! The device policy's arithmetic becomes the engines' settings here: an FP64 exchange runs on
//! the first tier of its fallback chain that sets up ([`apply_chain`]), and a response J/K's
//! arithmetic (the plan's [`ResponseArith`]) its recipe ([`ResponseRecipe`]: the chain, the
//! stored operator's precision, D37's costing, the CPKS kernel's precision).
//!
//! Matrices cross the boundary column-major (`mat_to_colmajor`, `mat_from_colmajor`).

use crate::backend::gpu::costing::{auto_choice, AutoChoice, ExchangeCosting};
use crate::backend::gpu::device_error;
use crate::backend::gpu::setup;
use crate::backend::scf::{ScfJk, ScfJkBuilt, ScfRun};
use crate::backend::Setup;
use crate::derivatives::terms::{
    ExplicitHessian, GradientInputs, GradientTerm, HessianTerm, Lane, TermInputs,
};
use crate::driver::backend::{Family, ResponseRecords};
use crate::driver::ground::ScfSetup;
use crate::driver::memory::DeviceMemoryPlan;
use crate::driver::options::Fp32Mode;
use crate::driver::policy::{
    DevicePolicy, DevicePrecision, ResponseArith, ResponseMode, CUBLAS, NATIVE,
};
use crate::driver::report::{EmulationUsed, FitEmulation};
use crate::driver::CalcContext;
use crate::two_electron::{ResponseRequest, ResponseSetup, ResponseUse};
use faer::{Mat, MatRef, Par};
use linus_base::error::LinusError;
use linus_base::linalg::{mat_from_colmajor as from_cm, mat_to_colmajor as to_cm};
use linus_base::terms::{JkBuilder, JkOutput, JkRequest, ResponseJk};
use linus_core::timing::{JkSplit, Timers};
use linus_core::Arith;
use linus_gpu::df::{
    DfFit, DfIntegrals, DfShared, DfStorage, Factor, GpuDfJk, GpuDfJkOptions, GpuJkOutput,
    GpuJkRequest, KMath,
};
use linus_gpu::engine::Phases;
use linus_gpu::response::df::{GpuDfResponse, GpuDfResponseOptions, RespMath};
use linus_gpu::{Gpu, GpuError};
use linus_ints::operator::Operator;
use linus_ints::BasisSet;
use linus_jk::df::{factor_symmetric, DfLongRangeSource, DfPlan, ResolvedDf};
use std::sync::Arc;

const GIB: f64 = 1073741824.0;

/// The DF-J/K engine's exchange arithmetic of an [`Arith`].
fn kmath(a: Arith) -> KMath {
    match a {
        Arith::Ozaki { slices } => KMath::Ozaki {
            slices: slices as usize,
        },
        Arith::Fp64Emulated { bits } => KMath::Emulated { bits: bits as i32 },
        _ => KMath::Native,
    }
}

/// The response engine's exchange arithmetic of an [`Arith`].
fn resp_math(a: Arith) -> RespMath {
    match a {
        Arith::Ozaki { slices } => RespMath::Ozaki {
            slices: slices as usize,
        },
        Arith::Fp64Emulated { bits } => RespMath::Emulated { bits: bits as i32 },
        Arith::Fp32 => RespMath::Single,
        _ => RespMath::Native,
    }
}

/// The DF-J/K engine's fit arithmetic of an [`Arith`].
fn df_fit(a: Arith) -> DfFit {
    match a {
        Arith::Ozaki { slices } => DfFit::Ozaki {
            slices: slices as usize,
        },
        _ => DfFit::Native,
    }
}

/// The emulation of a response exchange on the stored operator: its GEMMs in cuBLAS's
/// emulation (the Ozaki scheme's GEMM1 planes would sit unused), else FP64.
pub(crate) const OPERATOR_EMULATION: &[Arith] = &[CUBLAS, Arith::Fp64];

/// The outcome of a fallback chain ([`apply_chain`]): the arithmetic that set up and why each
/// earlier one did not.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ArithUsed {
    pub arith: Arith,
    /// "tier: error" for each tier that did not set up, in order.
    pub declined: Vec<String>,
}

impl ArithUsed {
    /// The declined tiers' reasons as one sentence (None: the first tier ran).
    pub(crate) fn reason(&self) -> Option<String> {
        (!self.declined.is_empty()).then(|| self.declined.join("; "))
    }
}

/// The name of a tier in a fallback reason.
fn tier_name(a: Arith) -> &'static str {
    match a {
        Arith::Ozaki { .. } => "Ozaki exchange",
        Arith::Fp64Emulated { .. } => "cuBLAS emulation",
        Arith::Fp64 => "FP64",
        Arith::Fp32 => "FP32",
        Arith::DoubleFloat => "double-float",
    }
}

/// Sets up the first arithmetic of `chain` that `set` accepts, each tier that fails recorded
/// with its error; the last is taken whatever `set` returns (native FP64 always sets up on a
/// built engine). The one ladder of the SCF's, the response's and the Hessian's exchange.
pub(crate) fn apply_chain<E: std::fmt::Display>(
    chain: &[Arith],
    mut set: impl FnMut(Arith) -> Result<(), E>,
) -> ArithUsed {
    let mut declined = Vec::new();
    for (i, &a) in chain.iter().enumerate() {
        match set(a) {
            Ok(()) => return ArithUsed { arith: a, declined },
            Err(_) if i + 1 == chain.len() => return ArithUsed { arith: a, declined },
            Err(e) => declined.push(format!("{}: {e}", tier_name(a))),
        }
    }
    ArithUsed {
        arith: Arith::Fp64,
        declined,
    }
}

/// The record of an exchange's fallback chain (`resolved.record.backend.emulation`): the arithmetic
/// that ran and its bits, why a lower tier than the first ran (else `note`), and whether the
/// tensor was sliced once (`presliced`).
fn emulation_used(
    kernel: Family,
    used: &ArithUsed,
    presliced: Option<bool>,
    note: Option<String>,
    fit: Option<FitEmulation>,
) -> EmulationUsed {
    EmulationUsed {
        kernel: kernel.name(),
        scheme: used.arith.name(),
        bits: used.arith.emulated_bits().unwrap_or(53),
        presliced,
        reason: used.reason().or(note),
        fit,
    }
}

/// Puts `eng`'s exchange GEMMs on the first arithmetic of the policy's `chain` that sets up (the
/// Ozaki scheme with the stored tensor sliced once, or per build when its planes do not fit;
/// cuBLAS's fixed-mantissa emulation; native FP64), with the reason for a lower tier.
fn emulate_k(gpu: &Gpu, eng: &mut GpuDfJk, chain: &[Arith]) -> EmulationUsed {
    // the setup's fit (GpuDfJkBuilder::new asks for the policy's)
    let r = eng.resolved();
    let fit = Some(match r.fit {
        DfFit::Ozaki { slices } => FitEmulation {
            scheme: "ozaki",
            bits: 8 * slices as u32 - 1,
            reason: None,
        },
        DfFit::Native => FitEmulation {
            scheme: "fp64",
            bits: 53,
            reason: r.fit_note.clone(),
        },
    });
    let used = apply_chain(chain, |a| eng.set_k_math(gpu, kmath(a)));
    let r = eng.resolved();
    let ozaki = matches!(used.arith, Arith::Ozaki { .. });
    emulation_used(
        Family::Jk,
        &used,
        ozaki.then_some(r.k_planes_bytes > 0),
        r.k_planes_note.clone().filter(|_| ozaki),
        fit,
    )
}

/// [`JkBuilder`] over the device DF-J/K engine: J from the densities, K from the symmetric
/// factors of the request (an SCF's occupied orbitals) or, without them, from the densities
/// split as P P^T - N N^T (as the CPU's `DfJk`).
pub(crate) struct GpuDfJkBuilder {
    gpu: Arc<Gpu>,
    eng: GpuDfJk,
    /// The auxiliary basis (the fit of a Coulomb hook).
    aux: BasisSet,
    /// A Coulomb hook (the `predicted` PCM mode) and the fit it is fed from.
    hook: Option<(CoulombFit, Box<dyn linus_base::terms::CoulombHook>)>,
}

/// The fit coefficients of a device J build, c = V^-1 gamma = L^-T g, from the engine's kept
/// g = L^-1 gamma ([`GpuDfJk::last_coulomb_fit`]) and the metric's Cholesky factor L, built here
/// as the engine builds it (the same integrals and cuSOLVER factorization, so the same bits): a
/// [`linus_base::terms::CoulombHook`] gets the coefficients the CPU's `DfJk` gives it, to
/// round-off.
pub(crate) struct CoulombFit {
    naux: usize,
    /// The metric's Cholesky factor and the triangular solve: on the device, or (when the
    /// device's factorization did not fit: a full card, a per-process cap) on the host.
    solve: FitSolve,
    c: linus_gpu::DeviceBuf<f64>,
}

enum FitSolve {
    Device {
        l: linus_gpu::DeviceBuf<f64>,
        gemm: linus_gpu::linalg::Gemm,
    },
    Host(Mat<f64>),
}

impl CoulombFit {
    pub(crate) fn new(gpu: &Gpu, aux: &BasisSet) -> Result<Self, GpuError> {
        Self::with_solve(gpu, aux, false)
    }

    /// As [`CoulombFit::new`]; `host`: the solve on the host whether or not the device's fits.
    fn with_solve(gpu: &Gpu, aux: &BasisSet, host: bool) -> Result<Self, GpuError> {
        let naux = aux.nbf;
        let v = linus_gpu::cpu::metric(&linus_gpu::cpu::Aux3c::new(aux), 0.0, &Operator::Coulomb);
        let device = || -> Result<FitSolve, GpuError> {
            if host {
                return Err(GpuError::NotCovered("the solve on the host".into()));
            }
            let mut l = gpu.upload(&v)?;
            linus_gpu::solver::Solver::new(gpu)?.potrf_lower(gpu, &mut l, naux)?;
            Ok(FitSolve::Device {
                l,
                gemm: linus_gpu::linalg::Gemm::new(gpu)?,
            })
        };
        let solve = match device() {
            Ok(s) => s,
            // the factor (naux^2) and the libraries' workspaces did not fit: the solve, naux^2
            // per density and SCF iteration, runs on the host
            Err(e) if e.falls_back_at_setup() => {
                let l = linus_jk::df::metric_cholesky(from_cm(naux, naux, &v), Par::Seq).map_err(
                    |e| GpuError::Numerical {
                        op: "the Coulomb metric's host potrf",
                        // the order of the failing leading minor, as cuSOLVER's
                        info: match e {
                            linus_jk::df::DfSetupError::Metric { pivot, .. } => {
                                i32::try_from(pivot + 1).unwrap_or(i32::MAX)
                            }
                            _ => 0,
                        },
                    },
                )?;
                FitSolve::Host(l)
            }
            Err(e) => return Err(e),
        };
        Ok(CoulombFit {
            naux,
            solve,
            c: gpu.alloc_zeros(2 * naux.max(1))?,
        })
    }

    /// Feeds the fit coefficients of the engine's last J build to `hook`: on the device when it
    /// takes them there, else on the host, where it must add nothing to J (the density-fitted PCM,
    /// whose extra coefficients the device J does not expand, runs with the CPU's J:
    /// `crate::driver::backend`). Nothing without a kept fit.
    pub(crate) fn feed(
        &mut self,
        gpu: &Gpu,
        eng: &GpuDfJk,
        hook: &mut dyn linus_base::terms::CoulombHook,
    ) -> Result<(), GpuError> {
        let Some((g, nd)) = eng.last_coulomb_fit() else {
            return Ok(());
        };
        let n = self.naux;
        if self.c.len() < n * nd {
            self.c = gpu.alloc_zeros(n * nd)?;
        }
        match &self.solve {
            FitSolve::Device { l, gemm } => {
                use linus_gpu::blas::{MatMut, MatRef, Op};
                gpu.copy_range(g, 0, &mut self.c, 0, n * nd)?;
                gemm.trsm_lower_left(
                    Op::T,
                    (n, nd),
                    MatRef::new(l, 0, n),
                    MatMut::new(&mut self.c, 0, n),
                )?;
            }
            FitSolve::Host(l) => {
                // c = L^-T g, column by column
                let mut c = from_cm(n, nd, &gpu.download_range(g, 0, n * nd)?);
                linus_base::linalg::solve_upper_in_place(l.transpose(), c.as_mut(), Par::Seq);
                gpu.upload_into(&mut self.c, 0, &to_cm(c.as_ref()))?;
            }
        }
        // a device consumer (the GPU's PCM term) takes them on the device
        if let Some(h) = hook
            .device_form()
            .and_then(|a| a.downcast_mut::<crate::backend::gpu::pcm::GpuPcmHook>())
        {
            h.device_coefficients(gpu, &self.c, nd);
            return Ok(());
        }
        let ch = gpu.download_range(&self.c, 0, n * nd)?;
        let c: Vec<Vec<f64>> = ch.chunks(n).map(|x| x.to_vec()).collect();
        let solved = std::cell::Cell::new(false);
        let extra = hook.extra_coefficients(&c, &|_| solved.set(true));
        if solved.get() || extra.iter().any(|e| e.iter().any(|&x| x != 0.0)) {
            return Err(GpuError::NotCovered(
                "a Coulomb hook that changes J (the density-fitted PCM) ran on the device's J \
                     build"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// A DF-J/K engine for `basis` and `aux` on the rung of its storage plan
/// (`linus_gpu::df::plan::plan`: the cheapest rung of decision D11's ladder that fits
/// `opts.device_budget`; streamed only within `host_budget` bytes, None: the device only). A plan
/// with no rung that fits is an out-of-memory or unsupported error, which makes the caller fall
/// back to the CPU (the host loop and the CPU's J/K are the SCF's next rungs,
/// `crate::backend::scf`). The layout, packed integrals and metric come from `shared` when given
/// ([`GpuDfJk::with_shared`]).
fn df_engine(
    gpu: &Gpu,
    basis: &BasisSet,
    aux: &BasisSet,
    opts: GpuDfJkOptions,
    host_budget: Option<usize>,
    shared: Option<&DfShared>,
) -> Result<GpuDfJk, GpuError> {
    let opts = GpuDfJkOptions {
        host_budget: Some(host_budget.unwrap_or(0)),
        ..opts
    };
    GpuDfJk::with_shared(gpu, basis, aux, &opts, shared)
}

/// The storage rung a device DF-J/K engine set up on ([`df_engine`]) and why, for
/// `resolved.record.df.rung`.
fn df_rung(r: &linus_gpu::df::GpuDfJkResolved) -> String {
    let gib = |b: usize| b as f64 / 1073741824.0;
    let (p, auto) = (&r.plan, r.plan.auto_block);
    let ms = |s: f64| 1e3 * s;
    let shrunk = if p.k_block < auto {
        let costs = if r.storage == DfStorage::Host {
            String::new()
        } else {
            format!(
                " (about {:.0} ms per build, against {:.0} ms for streaming the tensor from host \
                 memory: decision D11's costs)",
                ms(p.extra_seconds),
                ms(p.stream_seconds)
            )
        };
        format!(
            ", with the K block shrunk from {auto} to {} functions to fit beside the other engines' \
             reserve{costs}",
            p.k_block
        )
    } else {
        String::new()
    };
    // the SCF's check before its first build (GpuScfJk::fit)
    let fitted = if r.k_block < p.k_block {
        format!(
            "; the K block stepped down from {} to {} functions before the first build: the other \
             engines' per-call needs (VV10's, the PCM's, the XC batches') beside their reserve \
             are no plan item",
            p.k_block, r.k_block
        )
    } else {
        String::new()
    };
    let shrunk = shrunk + &fitted;
    match r.storage {
        DfStorage::Host => format!(
            "streamed from host memory: the tensor ({:.2} GiB) and a build's workspace do not fit the \
             {:.2} GiB the engine may hold{shrunk}",
            gib(r.tensor_bytes),
            gib(r.device_budget)
        ),
        _ => format!(
            "on the device: the tensor ({:.2} GiB) and a build's workspace fit the {:.2} GiB the \
             engine may hold{shrunk}",
            gib(r.tensor_bytes),
            gib(r.device_budget)
        ),
    }
}

/// What the SCF's device J/K is set up with ([`GpuDfJkBuilder::new`]).
pub(crate) struct ScfJkSetup {
    /// The exchange GEMMs' fallback chain and the fit's arithmetic (the device policy's).
    pub k: &'static [Arith],
    pub fit: Arith,
    /// Native K's panel GEMM (the device policy's, [`panel_kernel`]).
    pub k_panel_kernel: linus_gpu::df::PanelKernel,
    /// The device bytes the engine plans within ([`scf_df_budget`]) and the factor columns of
    /// the SCF's builds ([`scf_k_columns`]).
    pub device_budget: usize,
    pub k_columns: usize,
    /// The range separation of a range-separated hybrid (B^omega prepared at setup).
    pub omega: Option<f64>,
    /// Bytes of host memory for a streamed tensor.
    pub host_budget: usize,
    /// The device memory plan's reserve for the other engines.
    pub others_reserve: usize,
    /// Where the three-center integrals are computed: the CPU where the plan found the
    /// generated kernels do not cover the basis sets (decision D40).
    pub integrals: DfIntegrals,
}

impl GpuDfJkBuilder {
    /// The SCF's engine for `basis` and `aux` ([`df_engine`], from `shared`'s layout,
    /// integrals and metric), K in the first arithmetic of the policy's chain that sets up
    /// ([`emulate_k`], returned unless native) and the setup's fit as the policy says (the
    /// Ozaki scheme's blocked updates, [`DfFit::Ozaki`], FP64 when its workspace does not fit;
    /// reported with K's tier); with `omega` (a range-separated hybrid) the long-range tensor
    /// B^omega is prepared at setup, for [`JkBuilder::set_exchange_operator`].
    pub(crate) fn new(
        gpu: Arc<Gpu>,
        basis: &BasisSet,
        aux: &BasisSet,
        setup: ScfJkSetup,
        shared: Option<&DfShared>,
    ) -> Result<(Self, Option<EmulationUsed>), GpuError> {
        let opts = scf_df_options(&setup);
        let mut eng = df_engine(&gpu, basis, aux, opts, Some(setup.host_budget), shared)?;
        let emu = (setup.k != NATIVE).then(|| emulate_k(&gpu, &mut eng, setup.k));
        Ok((
            GpuDfJkBuilder {
                gpu,
                eng,
                aux: aux.clone(),
                hook: None,
            },
            emu,
        ))
    }

    /// The device, the engine and the auxiliary basis (for the device SCF loop's Fock
    /// terms); a Coulomb hook is dropped.
    pub(crate) fn into_parts(self) -> (Arc<Gpu>, GpuDfJk, BasisSet) {
        (self.gpu, self.eng, self.aux)
    }

    /// The builder of an engine set up on `gpu`.
    pub(crate) fn from_parts(gpu: Arc<Gpu>, eng: GpuDfJk, aux: BasisSet) -> Self {
        GpuDfJkBuilder {
            gpu,
            eng,
            aux,
            hook: None,
        }
    }

    /// What the setup resolved to (and the SCF's check before its first build fitted), as
    /// `resolved.record.df` reports it.
    pub(crate) fn resolved(&self) -> ResolvedDf {
        let r = self.eng.resolved();
        ResolvedDf {
            plan: match r.storage {
                DfStorage::Host => DfPlan::HostStreamed,
                _ => DfPlan::Device,
            },
            long_range: match r.lr_omega {
                Some(_) => DfLongRangeSource::Stored,
                None => DfLongRangeSource::None,
            },
            store_bytes: r.tensor_bytes * if r.lr_omega.is_some() { 2 } else { 1 },
            budget_bytes: r.device_budget,
            naux: r.naux,
            integrals: Some(match r.integrals {
                DfIntegrals::Cpu => "cpu",
                _ => "device",
            }),
            integrals_note: r.integrals_note.clone(),
            k_block: Some(r.k_block),
            rung: Some(df_rung(r)),
            plan_violation: r.tensor_violations.first().map(|v| {
                format!(
                    "{}: {} bytes drawn with {} of the {} granted left",
                    v.what, v.requested, v.remaining, v.granted
                )
            }),
            // the panels' GEMM runs for native FP64 K
            k_kernel: matches!(r.k_math, linus_gpu::df::KMath::Native)
                .then(|| r.k_panel_kernel.name()),
        }
    }

    fn run(
        &mut self,
        dens: &[Vec<f64>],
        facs: &[(Vec<f64>, usize)],
        want_j: bool,
        want_k: bool,
    ) -> Result<GpuJkOutput, LinusError> {
        let d: Vec<&[f64]> = dens.iter().map(|x| x.as_slice()).collect();
        let f: Vec<Factor> = facs.iter().map(|(c, n)| Factor { c, ncol: *n }).collect();
        self.eng
            .compute(
                &self.gpu,
                &GpuJkRequest {
                    dens: &d,
                    factors: &f,
                    want_j,
                    want_k,
                },
            )
            .map_err(|e| scf_build_error(Family::Jk, e))
    }

    /// The least device memory one build of `nd` densities and the factors of `ncols` columns
    /// allocates beyond the engine ([`GpuDfJk::build_bytes`]; `device_loop`: the device SCF
    /// loop's builds, whose inputs and results are the loop's), and the device's free bytes now.
    pub(crate) fn build_fit(
        &self,
        nd: usize,
        ncols: &[usize],
        device_loop: bool,
    ) -> (usize, usize) {
        (
            self.eng.build_bytes(nd, ncols, !device_loop),
            self.gpu.budget().free(),
        )
    }
}

/// An error of an SCF's J/K build (or its device loop) as the calculation's: out of device memory
/// after the setup's check (`GpuScfJk::fit` sizes the builds it knows) is a
/// `resource` error that names what to change, any other [`device_error`].
pub(crate) fn scf_build_error(k: Family, e: GpuError) -> LinusError {
    match e {
        GpuError::OutOfMemory { .. } => LinusError::device_memory(
            format!(
                "GPU backend, {}: an SCF build ran out of device memory after the setup ({e}); give the \
                 process more device memory (device_memory_gib, or a less busy card) or run backend \"cpu\"",
                k.name()
            ),
            crate::backend::gpu::device_need(&e),
        ),
        e => device_error(k, e),
    }
}

impl JkBuilder for GpuDfJkBuilder {
    /// The wK exchange of a range-separated hybrid on the device (B^omega prepared at setup,
    /// [`GpuDfJkBuilder::new`]); false when the device cannot hold it.
    fn set_exchange_operator(&mut self, op: Operator) -> bool {
        self.eng.set_exchange_operator(&self.gpu, op).is_ok()
    }

    /// The `predicted` PCM mode's hook: every J build keeps its fit and feeds the coefficients
    /// to the hook ([`CoulombFit`]). It falls back (with the reason) when the fit's setup does
    /// not fit the device or is not covered, and fails on any other device error.
    fn set_coulomb_hook(
        &mut self,
        hook: Option<Box<dyn linus_base::terms::CoulombHook>>,
    ) -> Result<linus_base::terms::HookOutcome, LinusError> {
        use linus_base::terms::HookOutcome;
        match hook {
            None => {
                self.hook = None;
                self.eng.set_keep_coulomb_fit(false);
                Ok(HookOutcome::Installed)
            }
            Some(h) => match CoulombFit::new(&self.gpu, &self.aux) {
                Ok(fit) => {
                    self.eng.set_keep_coulomb_fit(true);
                    self.hook = Some((fit, h));
                    Ok(HookOutcome::Installed)
                }
                Err(e) if e.falls_back_at_setup() => Ok(HookOutcome::FellBack {
                    reason: e.to_string(),
                }),
                Err(e) => Err(device_error(Family::Jk, e)),
            },
        }
    }

    fn name(&self) -> String {
        let r = self.eng.resolved();
        format!(
            "gpu-df(naux={}, rows={}, storage={:?}, k={:?})",
            r.naux, r.nx, r.storage, r.k_math
        )
    }

    fn compute(&mut self, req: &JkRequest, par: Par) -> Result<JkOutput, LinusError> {
        let t0 = std::time::Instant::now();
        let mut out = self.compute_jk(req, par)?;
        out.seconds = device_split(&self.eng.last).of_request(
            req.want_j,
            req.want_k,
            t0.elapsed().as_secs_f64(),
        );
        Ok(out)
    }
}

/// The J and K of a device density-fitted build from its device times (events on the stream):
/// J's kernels, and K's unpacking and products; the uploads, the host storage's streaming and
/// the downloads are the build's shared time.
pub(crate) fn device_split(t: &linus_gpu::df::GpuDfJkCallTimes) -> JkSplit {
    JkSplit {
        j: t.j,
        k: t.k_unpack + t.k_gemm1 + t.k_gemm2,
    }
}

impl GpuDfJkBuilder {
    fn compute_jk(&mut self, req: &JkRequest, par: Par) -> Result<JkOutput, LinusError> {
        let n = self.eng.nbf();
        let sq = |v: &Vec<f64>| from_cm(n, n, v);
        let dens: Vec<Vec<f64>> = if req.want_j {
            req.dens.iter().map(|d| to_cm(d.as_ref())).collect()
        } else {
            Vec::new()
        };
        let mut out = JkOutput::default();
        if !req.want_k {
            let r = self.run(&dens, &[], req.want_j, false)?;
            out.j = r.j.iter().map(sq).collect();
            self.feed_hook()?;
            return Ok(out);
        }
        match req.factors.and_then(|f| f.symmetric()) {
            Some(cs) => {
                let facs: Vec<(Vec<f64>, usize)> =
                    cs.iter().map(|c| (to_cm(c.as_ref()), c.ncols())).collect();
                let r = self.run(&dens, &facs, req.want_j, true)?;
                out.j = r.j.iter().map(sq).collect();
                out.k = r.k.iter().map(sq).collect();
            }
            None => {
                // D = P P^T - N N^T: K[D] = K[P] - K[N]
                let split: Vec<(Mat<f64>, Mat<f64>)> = req
                    .dens
                    .iter()
                    .map(|d| factor_symmetric(d.as_ref(), par))
                    .collect();
                let facs: Vec<(Vec<f64>, usize)> = split
                    .iter()
                    .flat_map(|(p, m)| {
                        [
                            (to_cm(p.as_ref()), p.ncols()),
                            (to_cm(m.as_ref()), m.ncols()),
                        ]
                    })
                    .collect();
                let r = self.run(&dens, &facs, req.want_j, true)?;
                out.j = r.j.iter().map(sq).collect();
                out.k = (0..split.len())
                    .map(|i| sq(&r.k[2 * i]) - sq(&r.k[2 * i + 1]))
                    .collect();
            }
        }
        if req.want_j {
            self.feed_hook()?;
        }
        Ok(out)
    }
}

impl GpuDfJkBuilder {
    /// The hook's share of the J build just done (none without a hook or a J build).
    fn feed_hook(&mut self) -> Result<(), LinusError> {
        if let Some((fit, hook)) = self.hook.as_mut() {
            fit.feed(&self.gpu, &self.eng, hook.as_mut())
                .map_err(|e| device_error(Family::Jk, e))?;
        }
        Ok(())
    }
}

/// The SCF's J/K on the device (family `jk`): the builder, which the device loop takes while it
/// runs ([`crate::backend::gpu::scf_loop`]).
pub(crate) struct GpuScfJk {
    b: Option<GpuDfJkBuilder>,
}

impl GpuScfJk {
    /// The builder, for the device loop (None once it has been taken).
    pub(crate) fn take(&mut self) -> Option<GpuDfJkBuilder> {
        self.b.take()
    }

    /// The builder back from the device loop.
    pub(crate) fn put(&mut self, b: GpuDfJkBuilder) {
        self.b = Some(b);
    }

    fn get(&mut self) -> &mut GpuDfJkBuilder {
        self.b
            .as_mut()
            .expect("the SCF's device J/K after the device loop took it")
    }
}

impl ScfJk for GpuScfJk {
    fn builder(&mut self) -> &mut dyn JkBuilder {
        self.get()
    }

    fn into_builder(self: Box<Self>) -> Box<dyn JkBuilder> {
        Box::new(
            self.b
                .expect("the SCF's device J/K after the device loop took it"),
        )
    }

    fn df_record(&mut self) -> Option<ResolvedDf> {
        self.b.as_ref().map(|b| b.resolved())
    }

    /// The device's J/K against the device memory free once every SCF engine is set up, before
    /// the first iteration (decided here, never between iterations): the SCF's J/K builds known
    /// in advance (of the SCF `run`: the iterations', a closed shell's probe builds, the SAD
    /// guess's) and,
    /// where the plan puts the loop on the device, the device loop's state. When the device
    /// loop's builds and state do not fit, the host loop runs (`loop_declined`); when the host
    /// loop's builds do not fit either, declined: the CPU's J/K. A build that still runs out of
    /// device memory (one not known here: a guess density that is not a superposition of atomic
    /// blocks; a PCM set up after this) is a `resource` error.
    fn fit(
        &mut self,
        cx: &CalcContext,
        run: &ScfRun<'_>,
        loop_declined: &mut Option<String>,
    ) -> Result<Setup<()>, LinusError> {
        let known = scf_builds(cx, run);
        let builds = &known.0;
        let reserve = device_memory(cx)?.others_reserve;
        let b = self.get();
        // the panel path's automatic block stepped down until the largest build fits what the
        // other engines left, their reserve kept free for what they allocate per call. The
        // setup's plan cannot know this yet: it counts the other engines by that reserve alone,
        // and their setups and per-call needs (VV10's, the PCM's, the XC batches') are no plan
        // item (u1an39/def2-SVP wB97M-V UKS with C-PCM under an 8 GB cap ran out of device
        // memory in its second build). Here every engine is set up and nothing runs beside
        // this check, and `free` is the device pool's own accounting under its limit (not the
        // driver's free memory, which other processes on the card move): the same block for
        // one device, cap and calculation. The record says so (`df_rung`).
        loop {
            let (_, free) = b.build_fit(0, &[], false);
            let largest = builds
                .iter()
                .map(|(nd, cols)| b.build_fit(*nd, cols, false).0)
                .max()
                .unwrap_or(0);
            if largest + reserve <= free || !b.eng.shrink_panel_block() {
                break;
            }
        }
        let (_, free) = b.build_fit(0, &[], false);
        let fit = fit_device_loop(
            cx,
            &b.gpu,
            (run, &known),
            loop_declined,
            free,
            false,
            &|nd, cols, device_loop| b.build_fit(nd, cols, device_loop).0,
        )?;
        if matches!(fit, Setup::Declined(_)) {
            // the CPU's J/K: no device emulation ran
            cx.note_emulation(Family::Jk, None);
        }
        Ok(fit)
    }
}

/// The device J/K builders' fit before the SCF's first iteration (`ScfJk::fit`), from the SCF
/// `run`'s builds known in advance ([`scf_builds`]: the iterations', a closed shell's probe builds,
/// the SAD guess's) and `free` device bytes beside the engines: with the device loop (where the
/// plan puts it), its largest build (`need(densities, factor columns, true)`) and the loop's state
/// on `gpu` ([`device_loop_state`], with the incremental builds' J and K for a J/K that builds
/// `incremental`ly) must fit, else the host loop runs (`loop_declined`); with the host loop, its
/// largest build, else declined (the CPU's J/K).
pub(crate) fn fit_device_loop(
    cx: &CalcContext,
    gpu: &Gpu,
    (run, (builds, probe)): (&ScfRun<'_>, &ScfBuilds),
    loop_declined: &mut Option<String>,
    free: usize,
    incremental: bool,
    need: &dyn Fn(usize, &[usize], bool) -> usize,
) -> Result<Setup<()>, LinusError> {
    use crate::driver::backend::Placement;
    let device_loop =
        cx.placement(Family::ScfLoop) == Some(Placement::Device) && loop_declined.is_none();
    let gib = |x: usize| x as f64 / 1073741824.0;
    // the closed-shell probe's builds count whether or not its gap gate fires
    let counted = if *probe {
        " (the closed-shell probe's two-spin builds counted)"
    } else {
        ""
    };
    let largest = |device_loop: bool| {
        builds
            .iter()
            .map(|(nd, cols)| need(*nd, cols, device_loop))
            .max()
            .unwrap_or(0)
    };
    if device_loop {
        let n = largest(true) + device_loop_state(cx, gpu, run, incremental)?;
        if n <= free {
            return Ok(Setup::Ready(()));
        }
        *loop_declined = Some(format!(
            "device call: the device loop's state and largest J/K build need {:.2} GiB of device \
             memory{counted}, {:.2} GiB is free beside the engines, so the host loop ran",
            gib(n),
            gib(free)
        ));
    }
    let n = largest(false);
    if n <= free {
        return Ok(Setup::Ready(()));
    }
    Ok(Setup::Declined(format!(
        "device call: the SCF's largest J/K build needs {:.2} GiB of device memory{counted}, \
         {:.2} GiB is free beside the engines",
        gib(n),
        gib(free)
    )))
}

/// The J/K builds of an SCF known before it starts, as (densities, factor columns), and whether
/// the closed-shell probe's are among them ([`scf_builds`]).
pub(crate) type ScfBuilds = (Vec<(usize, Vec<usize>)>, bool);

/// The J/K builds of the SCF `run` known before it starts, as (densities, factor columns),
/// with whether the closed-shell probe's builds are among them: the iterations' (a density and its
/// occupied orbitals per channel), a closed shell's probe builds when the closed-shell probe may
/// run (both spins), and the guess's when the guess density is a superposition of atomic blocks
/// (the SAD guess: its factors' columns counted per block, as `factor_symmetric` keeps them).
/// Without exact exchange, no factors.
pub(crate) fn scf_builds(cx: &CalcContext, run: &ScfRun<'_>) -> ScfBuilds {
    let (na, nb) = (run.inp.nalpha, run.inp.nbeta);
    let opts = run.opts;
    let restricted = cx.plan.restricted_for(na, nb);
    let k = linus_base::terms::exchange_parts(cx.method.exchange).0 != 0.0;
    let cols = |c: Vec<usize>| if k { c } else { Vec::new() };
    let mut builds = vec![if restricted {
        (1, cols(vec![na]))
    } else {
        (2, cols(vec![na, nb]))
    }];
    let probe = opts.algo.closed_shell_probe.unwrap_or(0) > 0
        || opts
            .probe_trigger
            .as_ref()
            .is_some_and(|t| t.closed_products > 0);
    if restricted && probe {
        builds.push((2, cols(vec![na, na])));
    }
    if let Some((da, db)) = &run.inp.guess_density {
        let channels: Vec<&Mat<f64>> = if restricted { vec![da] } else { vec![da, db] };
        let counts: Option<Vec<usize>> = channels
            .iter()
            .map(|d| block_factor_columns(d, &cx.basis))
            .collect();
        if let Some(c) = counts {
            builds.push((channels.len(), cols(c)));
        }
    }
    (builds, restricted && probe)
}

/// The device SCF loop's memory for the SCF `run` on `gpu` beside its J/K (bytes): its state, the
/// DIIS store at its fullest, its end's results and its workspaces, from the list the loop
/// allocates from (`linus_gpu::scf::loop_bytes` of the loop's shape, `scf_control::loop_shape`),
/// with the last accepted build's J and K for a J/K that builds `incremental`ly.
pub(crate) fn device_loop_state(
    cx: &CalcContext,
    gpu: &Gpu,
    run: &ScfRun<'_>,
    incremental: bool,
) -> Result<usize, LinusError> {
    let k = linus_base::terms::exchange_parts(cx.method.exchange).0 != 0.0;
    let (shape, eigensolver) = crate::backend::gpu::scf_control::loop_shape(
        cx.basis.nbf,
        run.opts,
        (run.inp.nalpha, run.inp.nbeta),
        k,
        incremental,
    );
    linus_gpu::scf::loop_bytes(gpu, &shape, eigensolver)
        .map_err(|e| device_error(Family::ScfLoop, e))
}

/// The columns of the symmetric factors of the density `d` (`two_electron::df::factor_symmetric`:
/// its eigenvectors with eigenvalues above 1e-14 of the largest in magnitude, positive and
/// negative) when `d` is a superposition of atomic blocks of `basis` (None otherwise): counted
/// per atom, from the blocks' eigenvalues, without the whole matrix's decomposition.
fn block_factor_columns(d: &Mat<f64>, basis: &BasisSet) -> Option<usize> {
    let n = d.nrows();
    let mut atom = vec![usize::MAX; n];
    for s in &basis.shells {
        atom[s.ao_start..s.ao_start + s.nfunc()].fill(s.atom);
    }
    let block_diagonal = (0..n).all(|j| (0..n).all(|i| atom[i] == atom[j] || d[(i, j)] == 0.0));
    if !block_diagonal {
        return None;
    }
    let mut w = Vec::with_capacity(n);
    for a in 0..basis.atom_shells.len() {
        let idx: Vec<usize> = (0..n).filter(|&i| atom[i] == a).collect();
        if idx.is_empty() {
            continue;
        }
        let b = Mat::from_fn(idx.len(), idx.len(), |i, j| d[(idx[i], idx[j])]);
        w.extend(linus_base::linalg::eigh(b.as_ref(), Par::Seq).0);
    }
    let cut = 1e-14 * w.iter().fold(0.0f64, |a, &x| a.max(x.abs())).max(1e-300);
    Some(w.iter().filter(|&&x| x > cut || x < -cut).count())
}

/// The DF layout, packed integrals and metric of the SCF's J/K on the device for `aux` (the
/// layout screens the geometry's shell pairs, built while the device opened, with their
/// Schwarz factors: the same layout as from pairs of its own).
pub(crate) fn df_shared(calc: &CalcContext, aux: &BasisSet) -> Result<Arc<DfShared>, GpuError> {
    let pairs = calc
        .integrals
        .pairs(&calc.basis, linus_ints::DerivOrder::Zero);
    DfShared::with_pairs(
        &calc.basis,
        aux,
        &GpuDfJkOptions::default().thresholds,
        Some(&pairs),
    )
    .map(Arc::new)
}

/// What the SCF's device J/K is set up with: the device policy's arithmetic, the memory plan's
/// reserve, `scf`'s host budget, the plan's integrals, and the range separation `omega` of a
/// range-separated exchange on the engine (None: J alone, or K of another engine).
pub(crate) fn scf_jk_setup(
    calc: &CalcContext,
    scf: &ScfSetup,
    omega: Option<f64>,
) -> Result<ScfJkSetup, LinusError> {
    scf_jk_setup_within(calc, scf.memory.df_bytes(), omega, device_memory(calc)?)
}

/// [`scf_jk_setup`] with `host_budget` bytes of page-locked host memory for a streamed tensor
/// (zero: the device only) within the device memory plan `memory` (the session's; the card's for
/// the automatic switch), for callers ahead of the SCF's setup ([`scf_df_plan`]).
fn scf_jk_setup_within(
    calc: &CalcContext,
    host_budget: usize,
    omega: Option<f64>,
    memory: DeviceMemoryPlan,
) -> Result<ScfJkSetup, LinusError> {
    let policy = device_policy(calc)?;
    Ok(ScfJkSetup {
        k: policy.scf_k,
        fit: policy.scf_fit,
        k_panel_kernel: panel_kernel(policy),
        device_budget: memory.limit.saturating_sub(memory.others_reserve),
        k_columns: scf_k_columns(calc)?,
        omega,
        host_budget,
        others_reserve: memory.others_reserve,
        integrals: match calc.plan.uncovered() {
            Some(_) => DfIntegrals::Cpu,
            None => DfIntegrals::Auto,
        },
    })
}

/// The SCF's J/K on the device for the auxiliary basis `aux`, set up with `scf` (timed as
/// `setup_jk`), with the range-separated exchange operator of the method, on `shared` (the
/// layout, integrals and metric a caller built already) or a [`df_shared`] of its own;
/// declined (the CPU's `DfJk`) when the setup does not fit.
pub(crate) fn scf_jk(
    calc: &CalcContext,
    gpu: &Arc<Gpu>,
    scf: &ScfSetup,
    aux: &BasisSet,
    shared: Option<Arc<DfShared>>,
    timers: &mut Timers,
) -> Result<Setup<ScfJkBuilt>, LinusError> {
    let setup_opts = scf_jk_setup(calc, scf, calc.method.omega())?;
    let built = timers.time("setup_jk", || {
        // the layout, packed integrals and metric, kept for the derivatives
        // (crate::backend::gpu::session) of an SCF converged for them
        let shared = match shared {
            Some(s) => s,
            None => df_shared(calc, aux)?,
        };
        calc.hand_off_df(scf.purpose, shared.clone(), aux);
        GpuDfJkBuilder::new(gpu.clone(), &calc.basis, aux, setup_opts, Some(&shared))
    });
    let (mut b, emu) = match setup(Family::Jk, built)? {
        Setup::Ready(x) => x,
        Setup::Declined(why) => {
            calc.note_emulation(Family::Jk, None);
            return Ok(Setup::Declined(why));
        }
    };
    calc.note_emulation(Family::Jk, emu);
    let resolved = b.resolved();
    timers.resource("df_store_gib", resolved.store_bytes as f64 / 1073741824.0);
    timers.resource("df_bytes_per_elem", 8.0);
    // a range-separated hybrid's operator on the engine (the device loop's K is then a K + b
    // K_LR, exchange fraction 1)
    crate::two_electron::set_exchange_operator(&mut b, calc.method.exchange)?;
    Ok(Setup::Ready((
        Box::new(GpuScfJk { b: Some(b) }),
        Some(resolved),
    )))
}
/// Puts the response engine's exchange GEMMs on the first arithmetic of `chain` that sets up
/// ([`emulate_k`]'s, on the pre-sliced planes of its tensor), or, when the exchange will run on
/// the stored operator (`operator`), its GEMMs in cuBLAS's emulation (else FP64): the Ozaki
/// scheme's GEMM1 planes would sit unused, so they are not built.
fn emulate_response(
    gpu: &Gpu,
    eng: &mut GpuDfResponse,
    chain: &[Arith],
    operator: bool,
) -> EmulationUsed {
    if operator {
        let why =
            "the exchange runs on the stored operator (K as an (n o)^2 matrix): no Ozaki GEMM1 planes";
        let used = apply_chain(OPERATOR_EMULATION, |a| eng.set_k_math(gpu, resp_math(a)));
        let note = Some(match used.reason() {
            Some(r) => format!("{why}; {r}"),
            None => why.to_string(),
        });
        let used = ArithUsed {
            declined: Vec::new(),
            ..used
        };
        return emulation_used(Family::ResponseJk, &used, None, note, None);
    }
    let used = apply_chain(chain, |a| eng.set_k_math(gpu, resp_math(a)));
    let ozaki = matches!(used.arith, Arith::Ozaki { .. });
    emulation_used(Family::ResponseJk, &used, ozaki.then_some(true), None, None)
}

/// The session's device policy (a device is open when a family runs on it).
pub(crate) fn device_policy(calc: &CalcContext) -> Result<&DevicePolicy, LinusError> {
    calc.device_policy()
        .ok_or_else(|| LinusError::Internal("a device setup without a device".into()))
}

/// The engine options of the SCF's device DF-J/K set up with `setup` ([`GpuDfJkBuilder::new`],
/// [`scf_df_plan`]).
fn scf_df_options(setup: &ScfJkSetup) -> GpuDfJkOptions {
    GpuDfJkOptions {
        omega: setup.omega,
        fit: df_fit(setup.fit),
        k_panel_kernel: setup.k_panel_kernel,
        // the plan's budget is net of the other engines' reserve: no second reserve on the
        // shrunk rungs
        device_budget: Some(setup.device_budget),
        host_budget: Some(setup.host_budget),
        shrink_reserve: Some(0),
        k_columns: Some(setup.k_columns),
        others_reserve: setup.others_reserve,
        integrals: setup.integrals,
        // the exchange's arithmetic, set after the setup ([`emulate_k`]): its workspace counts in
        // the storage plan
        k_planned: setup.k.first().map_or(KMath::Native, |&a| kmath(a)),
        ..GpuDfJkOptions::default()
    }
}

/// The storage plan of the SCF's device DF-J/K for `sizes` (`linus_gpu::df::plan::plan`, the
/// rule its setup applies, with the setup's bytes beside the tensors less the device integrals'
/// builder, known only once packed), with B^omega for `omega` and `host_budget` bytes of
/// page-locked host memory for streamed tensors (zero: the device only), within the device
/// memory plan `memory`: for callers that decide ahead of the setup (the placement's memory
/// needs and the automatic switch, the memory-lean J's choice).
pub(crate) fn scf_df_plan(
    calc: &CalcContext,
    sizes: linus_gpu::df::plan::DfSizes,
    omega: Option<f64>,
    host_budget: usize,
    memory: DeviceMemoryPlan,
) -> Result<Result<linus_gpu::df::plan::DfPlan, linus_gpu::df::plan::DfPlanRefusal>, LinusError> {
    let setup = scf_jk_setup_within(calc, host_budget, omega, memory)?;
    let opts = scf_df_options(&setup);
    let request = linus_gpu::df::plan_request(
        &opts,
        sizes,
        setup.device_budget,
        linus_gpu::df::plan::setup_bytes(&sizes),
    );
    Ok(linus_gpu::df::plan::plan(&request))
}

/// The device bytes the SCF's DF-J/K engine plans within (`linus_gpu::df::plan`): the memory
/// plan's device limit less its reserve for the other engines (the XC engines, whose grid
/// partition sets up beside it, PCM, the device loop's state). A share of the plan, not the
/// memory free at the setup, so the storage, the K block and the bits do not depend on what the
/// other engines hold at that moment.
pub(crate) fn scf_df_budget(calc: &CalcContext) -> Result<usize, LinusError> {
    let m = device_memory(calc)?;
    Ok(m.limit.saturating_sub(m.others_reserve))
}

/// The factor columns of the SCF's largest builds, which the panel path's block is sized for:
/// none without exact exchange (J alone); a closed shell's two-spin builds (the closed-shell
/// probe's, twice the occupied orbitals; the SAD guess's per-atom factors stay below them);
/// both spins' for open shells. A build with more columns runs in passes, each reading the
/// tensor again (sized for a closed shell's occupied orbitals alone, ts61/def2-QZVP's J/K took
/// 19 % longer on the H200, the probe's and the guess's builds in two passes or more).
pub(crate) fn scf_k_columns(calc: &CalcContext) -> Result<usize, LinusError> {
    // as the SCF's builds count their factors (scf_builds)
    if linus_base::terms::exchange_parts(calc.method.exchange).0 == 0.0 {
        return Ok(0);
    }
    let (na, nb) = calc.mol.nalpha_nbeta().map_err(LinusError::Input)?;
    Ok(if calc.plan.restricted().unwrap_or(na == nb) {
        2 * na
    } else {
        na + nb
    })
}

/// Native K's panel GEMM of the device policy: the sm_90a tensor-core kernel
/// (`DevicePolicy::k_tensor_cores`), else cuBLAS on the gathered panels.
pub(crate) fn panel_kernel(policy: &DevicePolicy) -> linus_gpu::df::PanelKernel {
    if policy.k_tensor_cores {
        linus_gpu::df::PanelKernel::MmaSm90a
    } else {
        linus_gpu::df::PanelKernel::Strided
    }
}

/// The session's device memory plan (a device is open when a family runs on it).
pub(crate) fn device_memory(
    calc: &CalcContext,
) -> Result<crate::driver::memory::DeviceMemoryPlan, LinusError> {
    calc.device_memory()
        .ok_or_else(|| LinusError::Internal("a device setup without a device".into()))
}

/// The memory a device response J/K is set up with ([`GpuResponseJk::new`]).
pub(crate) struct ResponseMemory {
    /// Bytes of host memory for a streamed tensor.
    pub tensor_host: usize,
    /// Bytes of page-locked host memory for the stored operator's chunks that do not fit the
    /// device (streamed to it in every product).
    pub operator_host: usize,
    /// The device's reserves and workspaces.
    pub device: crate::driver::memory::DeviceMemoryPlan,
}

/// The label of an exchange arithmetic in `resolved.record.backend.response`.
fn jk_label(m: RespMath) -> &'static str {
    match m {
        RespMath::Native => "fp64",
        RespMath::Single => "fp32",
        RespMath::Emulated { .. } | RespMath::Ozaki { .. } => "emulated",
    }
}

/// How the device's response J/K sets up the plan's arithmetic ([`ResponseArith`]: what the
/// response computes in, decisions D23 and D37) under the device policy: the engine's settings
/// that follow from it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResponseRecipe {
    /// The exchange: FP64 (on the first arithmetic of `chain` that sets up) or FP32.
    pub k: Arith,
    /// The FP64 exchange's fallback chain through the tensor: the SCF exchange's ([`NATIVE`], or
    /// the policy's emulation chain), native for an FP32 exchange; on the stored operator
    /// [`OPERATOR_EMULATION`] instead.
    pub chain: &'static [Arith],
    /// The stored operator in FP32 where it pays and fits: `precision.fp32: on`, where the
    /// response runs single precision.
    pub fp32_operator: bool,
    /// [`ResponseMode::AutoOperator`]'s cost model (decision D37): where the CPU would run single
    /// precision, on a device with little FP64 throughput, the stored operator in FP64 or the
    /// FP32 exchange through the tensor, whichever is cheaper, the operator's setup emulated as
    /// the other exchange GEMMs are.
    pub costing: Option<ExchangeCosting>,
    /// The CPKS kernel runs as a single-precision response's (every mode but double;
    /// [`DevicePolicy::cpks_xc`]).
    pub single_kernel: bool,
}

impl ResponseRecipe {
    /// The recipe of the arithmetic `arith` under `policy`; `field`: an IR run's electric-field
    /// solve follows (D37's costing weighs its products too).
    pub(crate) fn new(policy: &DevicePolicy, arith: &ResponseArith, field: bool) -> Self {
        let single = arith.mode == ResponseMode::Single;
        ResponseRecipe {
            k: arith.k,
            chain: if single { NATIVE } else { policy.scf_k },
            fp32_operator: single && policy.fp32 == Fp32Mode::On,
            costing: (arith.mode == ResponseMode::AutoOperator).then_some(ExchangeCosting {
                rates: policy.rates,
                setup_emulated: policy.precision == DevicePrecision::Emulated,
                field,
            }),
            single_kernel: arith.mode != ResponseMode::Double,
        }
    }
}

/// [`ResponseJk`] over the device's response J/K: each channel's factors side by side
/// (n x nd o_s, column-major) in one call for all perturbations, the results split back into
/// `[s][d]`. The tensor and the projected Y = B C stay on the device, so `release` and
/// `restore` have nothing to do. The exchange runs on the stored operator when the products
/// pay for it and it fits (`linus_gpu::response::df::KOperator::Auto`), recorded in
/// `resolved.record.backend.response` after each product.
pub(crate) struct GpuResponseJk {
    gpu: Arc<Gpu>,
    eng: GpuDfResponse,
    n: usize,
    occ: Vec<usize>,
    timers: Timers,
    /// The last product's J and K seconds (device time; [`ResponseJk::last_seconds`]).
    last: JkSplit,
    records: ResponseRecords,
    purpose: &'static str,
}

impl GpuResponseJk {
    /// The response J/K of `basis` and `aux` for the occupied orbitals `occ` (one or two
    /// channels), the exchange operator `xop` of a range-separated hybrid (wK; None: global
    /// exchange) and the policy's arithmetic as its `recipe`: the FP64 exchange on the first
    /// arithmetic of its chain that sets up (returned unless native): the Ozaki scheme on the
    /// tensor's pre-sliced planes, else cuBLAS's emulation, else FP64. The tensor goes
    /// on the device when it, the projected Y and the exchange workspace fit, else it is
    /// streamed from host memory ([`df_engine`]; not for range-separated exchange, which needs
    /// it on the device), within `memory` (host bytes for a streamed tensor and for the stored
    /// operator's chunks beyond the device; the device plan's workspace and reserves).
    /// `expected_nd`: the perturbations of the products to come (a
    /// Hessian's 3N), when known: in emulation, an exchange that will run on the stored
    /// operator skips the Ozaki planes ([`emulate_response`]). `auto`
    /// ([`ResponseMode::AutoOperator`] on a device with little FP64 throughput): FP64 on the
    /// operator when it pays, fits (on the device, or streamed from host memory) and is the
    /// cheaper path by the policy's exchange costing, else (and if it later does not fit) the
    /// FP32 exchange through the tensor; returns the choice.
    #[allow(
        clippy::too_many_arguments,
        reason = "the response's inputs: the orbitals, the operator, the recipe, its memory and records"
    )]
    pub(crate) fn new(
        gpu: Arc<Gpu>,
        basis: &BasisSet,
        aux: &BasisSet,
        occ: &[MatRef<'_, f64>],
        xop: Option<Operator>,
        recipe: &ResponseRecipe,
        memory: ResponseMemory,
        expected_nd: Option<usize>,
        (records, purpose): (ResponseRecords, &'static str),
        shared: Option<&DfShared>,
    ) -> Result<(Self, Option<EmulationUsed>, Option<AutoChoice>), GpuError> {
        let n = basis.nbf;
        let plan = memory.device;
        let k_math = resp_math(recipe.k);
        let ropts = GpuDfResponseOptions {
            k_math,
            k_operator_fallback: recipe.costing.is_some().then_some(RespMath::Single),
            // the operator's chunks beyond the device in page-locked host memory (auto: where
            // its costing found the streamed operator the cheaper path; the products are
            // bitwise the same with any split)
            k_operator_host: memory.operator_host,
            // FP32 (`fp32`, and auto where the FP64 operator does not fit): through the
            // tensor; the FP32 operator only with `precision.fp32: on` (`fp32_operator`): its
            // Hessians lie 2-3.5x further from FP64 than the FP32 tensor exchange's (RESP2.4),
            // far below the grid's error
            k_operator_fp32: recipe.fp32_operator,
            k_operator_host32: Some(memory.operator_host),
            // the exchange workspace per call and the operator's reserve: the defaults, at most
            // a quarter of the device's limit each (a capped process, device_memory_gib: an 8
            // GB cap left the tensor a budget of 0 and every response J/K fell back to the CPU,
            // and the 6 GiB reserve sent larger molecules' operators to the FP32 exchange)
            workspace: plan.response_workspace,
            k_operator_reserve: plan.k_operator_reserve,
            w_planes_reserve: plan.w_planes_reserve,
            ..GpuDfResponseOptions::default()
        };
        // leave the device room for Y (and Yw) and the exchange workspace
        let rs = xop.is_some();
        let ybytes: usize = occ
            .iter()
            .map(|c| 8 * n * c.ncols() * aux.nbf)
            .sum::<usize>()
            * if rs { 2 } else { 1 };
        let free = gpu.budget().free();
        let jopts = GpuDfJkOptions {
            device_budget: Some(free.saturating_sub(ybytes + ropts.workspace)),
            others_reserve: plan.others_reserve,
            ..GpuDfJkOptions::default()
        };
        // range-separated exchange: its operator tensor needs the tensor on the device
        let jk = df_engine(
            &gpu,
            basis,
            aux,
            jopts,
            (!rs).then_some(memory.tensor_host),
            shared,
        )?;
        let cm: Vec<Vec<f64>> = occ.iter().map(|c| to_cm(*c)).collect();
        let fs: Vec<Factor> = cm
            .iter()
            .zip(occ)
            .map(|(c, m)| Factor { c, ncol: m.ncols() })
            .collect();
        let mut eng = GpuDfResponse::new(&gpu, jk, basis, aux, &fs, xop, &ropts)?;
        let plan = expected_nd.map(|nd| eng.k_operator_plan(&gpu, nd));
        let mut operator = plan.as_ref().is_some_and(|p| p.pays && p.blocked.is_none());
        let mut choice = recipe
            .costing
            .map(|c| auto_choice(&c, plan.as_ref(), operator, expected_nd));
        // the FP64 operator granted now (the memory plan's grant): built at the first product
        // within the device bytes set aside, whatever the Hessian allocates in between; not
        // granted, the decision is the tensor's for good (and auto's costing weighs again)
        if let (true, false, Some(nd)) = (
            operator && !choice.as_ref().is_some_and(|c| c.single),
            recipe.fp32_operator,
            expected_nd,
        ) {
            match eng.grant_k_operator(&gpu, nd) {
                Ok(_) => {}
                Err(e) if e.falls_back_at_setup() => {
                    operator = false;
                    eng.set_k_operator(linus_gpu::response::df::KOperator::Off);
                    choice = recipe
                        .costing
                        .map(|c| auto_choice(&c, plan.as_ref(), false, expected_nd));
                }
                Err(e) => return Err(e),
            }
        }
        let single = choice.as_ref().is_some_and(|c| c.single);
        if single {
            // auto without the FP64 operator: the FP32 exchange, as the CPU's rule chose
            eng.set_k_math(&gpu, RespMath::Single)?;
            operator = false;
        }
        let emu = (recipe.chain != NATIVE && !single && k_math == RespMath::Native)
            .then(|| emulate_response(&gpu, &mut eng, recipe.chain, operator));
        Ok((
            GpuResponseJk {
                gpu,
                eng,
                n,
                occ: occ.iter().map(|c| c.ncols()).collect(),
                timers: Timers::default(),
                last: JkSplit::default(),
                records,
                purpose,
            },
            emu,
            choice,
        ))
    }
}

impl ResponseJk for GpuResponseJk {
    fn name(&self) -> String {
        let r = self.eng.resolved();
        format!(
            "gpu-df-resp(naux={}, storage={:?}, k={:?})",
            r.naux, r.storage, r.k_math
        )
    }

    fn fock_occ(
        &mut self,
        a: &[Vec<Mat<f64>>],
        c_j: f64,
        c_k: f64,
        _par: Par,
    ) -> Result<Vec<Vec<Mat<f64>>>, LinusError> {
        let n = self.n;
        assert_eq!(
            a.len(),
            self.occ.len(),
            "GpuResponseJk: one list of factors per channel"
        );
        let nd = a.first().map_or(0, |v| v.len());
        let cat: Vec<Vec<f64>> = a
            .iter()
            .map(|ad| ad.iter().flat_map(|x| to_cm(x.as_ref())).collect())
            .collect();
        let refs: Vec<&[f64]> = cat.iter().map(|v| v.as_slice()).collect();
        let g = self
            .eng
            .fock_occ(&self.gpu, &refs, nd, c_j, c_k)
            .map_err(|e| device_error(Family::ResponseJk, e))?;
        // the device phases by their part of the J/K: J's kernels, K's unpacking, products and
        // stored operator; the transfers and the host storage's streaming are shared
        let t = &self.eng.last;
        self.last = JkSplit {
            j: t.j,
            k: t.k_unpack + t.k_gemm1 + t.k_contract + t.k_operator_setup + t.k_operator,
        };
        for (name, s) in t.phases() {
            let key = match name {
                "j" => "j_device".to_string(),
                // the stored operator's setup, not part of its product (`k_operator`)
                "k_operator_setup" => "k_build_operator".to_string(),
                n if n.starts_with("k_") => n.to_string(),
                n => format!("shared_{n}"),
            };
            self.timers.add(&key, s);
        }
        if c_k != 0.0 {
            let r = self.eng.resolved();
            self.records.set_exchange(
                self.purpose,
                jk_label(r.k_math),
                (r.k_operator_bytes > 0).then(|| {
                    (
                        r.k_operator_bytes as f64 / 1073741824.0,
                        r.k_operator_host_bytes as f64 / 1073741824.0,
                    )
                }),
                r.k_operator_note.clone(),
            );
            self.records
                .set_grant(self.purpose, r.k_operator_granted, &r.k_operator_violations);
        }
        Ok(g.iter()
            .zip(&self.occ)
            .map(|(gs, &o)| {
                (0..nd)
                    .map(|d| from_cm(n, o, &gs[d * n * o..(d + 1) * n * o]))
                    .collect()
            })
            .collect())
    }

    fn release(&mut self) {}

    fn restore(&mut self, _par: Par) {}

    fn last_seconds(&self) -> JkSplit {
        self.last
    }

    fn timers(&self) -> Option<Timers> {
        Some(self.timers.clone())
    }

    /// The device engine serves another response of its occupied orbitals when its exchange
    /// runs in double precision (native FP64, or with `precision.fp64: emulated` its FP64
    /// emulation, as that response's own engine would): an IR run's electric-field products
    /// then run on the Hessian's stored exchange operator, if it built one (else through the
    /// tensor, without a second setup). Not after its exchange went to FP32.
    fn serve(&mut self, purpose: &'static str) -> bool {
        let r = self.eng.resolved();
        if r.k_math == RespMath::Single {
            return false;
        }
        let label = jk_label(r.k_math);
        let from = self.purpose;
        self.records.start(
            purpose,
            Some(label),
            format!("the {from}'s response J/K in double precision, kept for these products"),
        );
        self.purpose = purpose;
        self.timers = Timers::default();
        true
    }
}

/// The response J/K on the device for the occupied orbitals `occ`, the auxiliary basis `aux`
/// and the exchange `xop`, when the session puts the response J/K there and the setup fits
/// (None: the CPU's `DfResponseJk`, with the reason recorded). One level (no iteration J/K);
/// the exchange arithmetic from `precision.response` as on the CPU (fp32: FP32 GEMMs;
/// polarizabilities: double) and `precision.fp64` (emulated: FP64 emulation for double).
pub(crate) fn response_setup(
    calc: &CalcContext,
    gpu: &Arc<Gpu>,
    req: &ResponseRequest<'_>,
    field: bool,
    aux: &BasisSet,
    rp: &crate::driver::plan::ResponsePlan,
    timers: &mut Timers,
) -> Result<Setup<ResponseSetup>, LinusError> {
    let ResponseRequest {
        ground: gs,
        occ,
        xop,
        purpose,
    } = *req;
    // the arithmetic, the plan's (the device policy's: as set, or auto by the CPU's rule with
    // the stored operator preferred to single precision, D37's costing on FP64-poor cards), and
    // the engine's recipe of it
    let policy = device_policy(calc)?;
    let arith = rp.device.ok_or_else(|| {
        LinusError::Internal("a device response J/K without the device's plan".into())
    })?;
    let recipe = ResponseRecipe::new(policy, &arith, field);
    // the perturbations of the products: a Hessian's 3N at first, a polarizability's three
    // field directions
    let expected_nd = Some(match purpose {
        ResponseUse::Hessian => 3 * calc.mol.natom(),
        ResponseUse::Polarizability => 3,
    });
    let stage = match purpose {
        ResponseUse::Hessian => "hess",
        ResponseUse::Polarizability => "pol",
    };
    let op = linus_base::terms::exchange_parts(xop).1;
    // host memory for a streamed tensor, and for the stored operator's chunks that do not fit
    // the device: what the limit leaves the response beside the rest of its need (the plan's
    // count of the stream, more under a larger memory_gib; the SCF's tensor budget without a
    // known limit); the device's reserves
    let stream = stream_allowance(calc, purpose)?.unwrap_or_else(|| gs.setup.memory.df_bytes());
    let memory = ResponseMemory {
        tensor_host: stream,
        operator_host: stream,
        device: device_memory(calc)?,
    };
    let t_setup = std::time::Instant::now();
    let built = GpuResponseJk::new(
        gpu.clone(),
        &calc.basis,
        aux,
        occ,
        op,
        &recipe,
        memory,
        expected_nd,
        (calc.backend.responses().clone(), purpose.name()),
        calc.device_session().and_then(|s| s.df()).as_deref(),
    );
    // part of the CPHF/CPKS's time, as the CPU's response J/K setup
    crate::derivatives::hessian::add_cphf_setup(
        timers,
        stage,
        Some("jk"),
        t_setup.elapsed().as_secs_f64(),
    );
    let (jk, emu, auto) = match setup(Family::ResponseJk, built)? {
        Setup::Ready(x) => x,
        Setup::Declined(why) => {
            calc.note_emulation(Family::ResponseJk, None);
            // the CPU's response J/K in its place, within the limit
            calc.check_response_jk_cpu(purpose, &why)?;
            return Ok(Setup::Declined(why));
        }
    };
    // FP32 exchange: as set, or auto's choice
    let single = arith.mode == ResponseMode::Single || auto.as_ref().is_some_and(|a| a.single);
    let label = if single {
        "fp32"
    } else if emu.is_some() {
        "emulated"
    } else {
        "fp64"
    };
    calc.note_emulation(Family::ResponseJk, emu);
    let reason = auto
        .as_ref()
        .map_or_else(|| arith.why.to_string(), |a| a.reason.clone());
    calc.backend
        .responses()
        .start(purpose.name(), Some(label), reason);
    if let Some(e) = auto.and_then(|a| a.estimate) {
        calc.backend.responses().set_estimate(e);
    }
    Ok(Setup::Ready(ResponseSetup {
        jk: Box::new(jk),
        plan: None,
        single_precision: single,
        kernel: crate::two_electron::KernelUse {
            purpose,
            single: recipe.single_kernel,
        },
    }))
}

/// The density-fitted two-electron terms of a Hessian on the device (family `hessian_jk`): F^x
/// C_s, the RI cross terms and the second-derivative integrals on the device
/// (`linus_gpu::hess::df`), the two-center second derivatives on the host, for the occupied
/// orbitals of the setup; added to the Hessian as the CPU's `df_hessian_2e` is. Timed as
/// `hess_2e`, split into J, K and shared by call as the CPU's (its setup as
/// `hess_2e_shared_setup`, a call's phases as `hess_2e_<part>_*`).
pub(crate) struct GpuHessianJk<'a> {
    calc: &'a CalcContext,
    gpu: Arc<Gpu>,
    eng: linus_gpu::hess::df::GpuDfHess,
    aux: Arc<BasisSet>,
    /// The channels' weights (closed shell \[2\], open shell \[1, 1\]).
    f: Vec<f64>,
    /// The calls: (a_x, Coulomb terms, operator of the exchange integrals), as `df_hessian_2e`.
    calls: Vec<(f64, bool, Operator)>,
    /// A range-separated operator: the robust long-range fit's own term
    /// (`linus_jk::df::hessian::robust_lr_hessian_2e`), from the CPU beside the device's calls.
    robust: Option<Operator>,
    ncols: Vec<usize>,
}

impl<'a> GpuHessianJk<'a> {
    /// The engine for the occupied orbitals `occ` per channel, the auxiliary basis `aux` and the
    /// method's exact exchange `xop` as [`linus_jk::df::hessian::df_hessian_2e`] takes
    /// it (a global fraction, or a range-separated operator with the SCF's robust long-range
    /// fit: the Coulomb call and the two polarization calls of the wK bilinear form with b
    /// doubled on the device, the fit's erf-metric term on the CPU), its workspace granted and its
    /// exchange in the policy's emulation; declined (the CPU's `df_hessian_2e` then runs) when the
    /// setup and its workspace do not fit.
    pub(crate) fn new(
        calc: &'a CalcContext,
        gpu: Arc<Gpu>,
        occ: &[MatRef<'_, f64>],
        aux: Arc<BasisSet>,
        xop: Option<Operator>,
        timers: &mut Timers,
    ) -> Result<Setup<Self>, LinusError> {
        use linus_gpu::hess::df::{GpuDfHess, GpuDfHessOptions};
        let ncols: Vec<usize> = occ.iter().map(|c| c.ncols()).collect();
        let nch = ncols.len();
        let f: Vec<f64> = if nch == 1 { vec![2.0] } else { vec![1.0; nch] };
        let calls = hessian_calls(xop);
        let robust = xop.filter(|x| x.global_fraction().is_none() && x.has_erf());
        let t0 = std::time::Instant::now();
        let ot: usize = ncols.iter().sum();
        // the SCF's layout, integrals, metric and derivative records (crate::backend::gpu::session)
        let shared = calc.device_session().and_then(|s| s.df());
        df_host_resource(timers, shared.as_deref());
        // a split store keeps at most the host memory the limit leaves the Hessian
        // ([`store_allowance`]; at the plan's `memory.required_gib`, what the plan counted for it)
        let host_allowed = store_allowance(calc)?.unwrap_or(usize::MAX);
        // the policy's emulation of the exchange's product (set below): its workspace stays free
        let emu_slices = ozaki_slices(device_policy(calc)?.hess_k);
        // what the other engines hold now, then what the setup takes (the plan's assumptions:
        // the others within their reserve, the setup its records and metric)
        let others = gpu.budget().in_use;
        let built = GpuDfHess::with_shared(
            &gpu,
            &calc.basis,
            &aux,
            &GpuDfHessOptions::default(),
            shared.as_deref(),
        )
        .and_then(|mut h| {
            for (_, _, op) in &calls {
                h.prepare_operator(&gpu, op)?;
            }
            let kinds: Vec<(bool, bool)> = calls
                .iter()
                .map(|(ax, _, op)| (*ax != 0.0 && ot > 0, op.has_erf()))
                .collect();
            let setup_bytes = gpu.budget().in_use.saturating_sub(others);
            timers.resource("hess_df_others_gib", others as f64 / GIB);
            timers.resource("hess_df_setup_gib", setup_bytes as f64 / GIB);
            let store = h.grant_calls(&gpu, &ncols, &kinds, emu_slices)?;
            calc.progress.line(format_args!(
                "hessian: two-electron terms on the device: {:.2} GiB of device memory beside \
                 {:.2} GiB of setup and {:.2} GiB of the other engines, {:.2} GiB of H in host \
                 memory",
                store.device_bytes as f64 / GIB,
                setup_bytes as f64 / GIB,
                others as f64 / GIB,
                store.host_bytes as f64 / GIB
            ));
            if store.host_bytes > host_allowed {
                return Err(GpuError::NotCovered(format!(
                    "device memory: its split store would keep {:.2} GiB of H in host memory (the \
                     rows the device does not hold now), more than the {:.2} GiB the memory limit \
                     leaves the Hessian",
                    store.host_bytes as f64 / GIB,
                    host_allowed as f64 / GIB
                )));
            }
            timers.resource("hess_df_device_gib", store.device_bytes as f64 / GIB);
            timers.resource("hess_df_host_gib", store.host_bytes as f64 / GIB);
            Ok(h)
        });
        let t_setup = t0.elapsed().as_secs_f64();
        // the setup serves J and the exchange: shared (J's without exchange)
        let with_k = calls.iter().any(|c| c.0 != 0.0);
        let part = jk_part(with_k);
        timers.add(&format!("hess_2e_{part}_setup"), t_setup);
        timers.add_jk(
            "hess_2e",
            t_setup,
            JkSplit::default().of_request(true, with_k, t_setup),
        );
        let mut eng = match setup(Family::HessianJk, built)? {
            Setup::Ready(e) => e,
            Setup::Declined(why) => {
                calc.note_emulation(Family::HessianJk, None);
                return Ok(Setup::Declined(why));
            }
        };
        // the policy's emulation (precision.fp64 emulated): the exchange part of F^x C (its
        // largest GEMM) in the Ozaki scheme, native FP64 when that does not set up (with the reason)
        let chain = device_policy(calc)?.hess_k;
        let emu = (chain != NATIVE).then(|| {
            let used = apply_chain(chain, |a| {
                eng.set_emulation(
                    &gpu,
                    match a {
                        Arith::Ozaki { slices } => Some(slices as usize),
                        _ => None,
                    },
                )
            });
            emulation_used(Family::HessianJk, &used, Some(false), None, None)
        });
        calc.note_emulation(Family::HessianJk, emu);
        Ok(Setup::Ready(GpuHessianJk {
            calc,
            gpu,
            eng,
            aux,
            f,
            calls,
            robust,
            ncols,
        }))
    }

    /// The terms of the occupied orbitals `occ` (the setup's shapes), summed over the calls.
    pub(crate) fn compute(
        &mut self,
        occ: &[MatRef<'_, f64>],
        timers: &mut Timers,
    ) -> Result<linus_jk::df::hessian::DfHess2e, LinusError> {
        use linus_jk::df::hessian::DfHess2e;
        let basis = &self.calc.basis;
        let n = basis.nbf;
        let ncols = &self.ncols;
        let cm: Vec<Vec<f64>> = occ.iter().map(|c| to_cm(*c)).collect();
        let o: Vec<(&[f64], usize)> = cm
            .iter()
            .zip(ncols)
            .map(|(c, &k)| (c.as_slice(), k))
            .collect();
        let n3 = 3 * basis.atom_shells.len().max(self.aux.atom_shells.len());
        let mut out = DfHess2e {
            fxo: (0..n3)
                .map(|_| ncols.iter().map(|&k| Mat::zeros(n, k)).collect())
                .collect(),
            hess: vec![0.0; n3 * n3],
        };
        for &(ax, want_j, op) in &self.calls {
            let t = std::time::Instant::now();
            let parts = self
                .eng
                .compute(&self.gpu, &o, &self.f, ax, want_j, &op)
                .map_err(|e| device_error(Family::HessianJk, e))?;
            // a call of J and the exchange is one pass (shared), of the Coulomb terms alone J,
            // of the exchange alone K (as the CPU's `df_hessian_2e`)
            let secs = t.elapsed().as_secs_f64();
            let part = match (want_j, ax != 0.0) {
                (true, true) => "shared",
                (true, false) => "j",
                (false, _) => "k",
            };
            let split = JkSplit::default().of_request(part != "k", part != "j", secs);
            timers.add_jk("hess_2e", secs, split);
            for (name, v) in self.eng.last.phases() {
                timers.add(&format!("hess_2e_{part}_{name}"), v);
            }
            out.hess
                .iter_mut()
                .zip(&parts.hess)
                .for_each(|(u, v)| *u += v);
            for (s, fs) in parts.fxo.iter().enumerate() {
                let k = ncols[s];
                for (xi, fx) in out.fxo.iter_mut().enumerate() {
                    let m = from_cm(n, k, &fs[xi * n * k..(xi + 1) * n * k]);
                    fx[s] += &m;
                }
            }
        }
        if let Some(x) = self.robust {
            // the robust long-range fit's erf-metric term on the CPU (timed under hess_2e's K)
            let calc = self.calc;
            let crate::driver::JkMethod::Df { aux } = calc.plan.jk() else {
                unreachable!("the device's density-fitted Hessian terms")
            };
            let metric = calc.df_metric(aux)?;
            let pairs = calc.integrals.pairs(basis, linus_ints::DerivOrder::Two);
            let p = linus_jk::df::hessian::robust_lr_hessian_2e(
                basis,
                &pairs,
                &self.aux,
                &metric,
                occ,
                &self.f,
                x,
                calc.plan.memory(),
                calc.par(),
                &calc.progress,
                timers,
            );
            if let Some(p) = p {
                out.hess.iter_mut().zip(&p.hess).for_each(|(u, v)| *u += v);
                for (fo, fp) in out.fxo.iter_mut().zip(&p.fxo) {
                    for (u, v) in fo.iter_mut().zip(fp) {
                        *u += v;
                    }
                }
            }
        }
        self.calc
            .note_grant(Family::HessianJk, &self.eng.workspace_violations());
        Ok(out)
    }
}

impl HessianTerm for GpuHessianJk<'_> {
    fn add_hessian(
        &mut self,
        inputs: &TermInputs<'_>,
        out: &mut ExplicitHessian,
        timers: &mut Timers,
    ) -> Result<(), LinusError> {
        let p2e = self.compute(&inputs.c_occ, timers)?;
        out.h.iter_mut().zip(&p2e.hess).for_each(|(a, b)| *a += b);
        for (p, gp) in p2e.fxo.iter().enumerate() {
            for (fs, gs) in out.fxo.iter_mut().zip(gp) {
                fs[p] += gs;
            }
        }
        linus_base::memory::mem_mark(timers, "explicit_ri");
        Ok(())
    }
}
/// The two-electron gradient on the device (family `gradient_jk`): its engine set up in the
/// gradient's device lane, beside the host's one-electron pass (the setup waits for the SCF's
/// derivative records and uploads them there: `grad_2e_shared_setup_wait`,
/// `grad_2e_shared_setup`; `_j_` without exchange), then its pass; declined (the CPU's
/// `df_gradient`, after the overlap) when the setup and its workspace do not fit. Timed as
/// `grad_2e`, one pass for J and K: shared.
pub(crate) struct GpuJkGradient<'a> {
    calc: &'a CalcContext,
    gpu: Arc<Gpu>,
    xop: Option<Operator>,
}

impl<'a> GpuJkGradient<'a> {
    pub(crate) fn new(calc: &'a CalcContext, gpu: Arc<Gpu>, xop: Option<Operator>) -> Self {
        GpuJkGradient { calc, gpu, xop }
    }
}

impl GradientTerm for GpuJkGradient<'_> {
    fn lane(&self) -> Lane {
        Lane::Device
    }

    fn gradient(
        &mut self,
        inputs: &GradientInputs<'_>,
        timers: &mut Timers,
    ) -> Result<Setup<Vec<[f64; 3]>>, LinusError> {
        let calc = self.calc;
        let crate::driver::JkMethod::Df { aux } = calc.plan.jk() else {
            return Ok(Setup::Declined(format!(
                "jk {}: no device engines",
                calc.plan.jk().name()
            )));
        };
        let auxb = calc.aux_set(aux)?;
        let r = &inputs.ground.scf;
        let nch = if r.restricted { 1 } else { 2 };
        let ncols = &[r.nalpha, r.nbeta][..nch];
        let xop = crate::two_electron::gradient_operator(self.xop);
        let g = match gradient_engine(calc, &self.gpu, &auxb, ncols, xop, timers)? {
            Setup::Ready(g) => g,
            Setup::Declined(why) => return Ok(Setup::Declined(why)),
        };
        let occ = &[inputs.ca, inputs.cb][..nch];
        gradient_with(calc, &self.gpu, g, occ, r.restricted, xop, timers).map(Setup::Ready)
    }
}
/// The device engine of the two-electron gradient for the auxiliary basis `aux`, `ncols` occupied
/// orbitals per channel and the exchange operator `xop` (coefficients included: a_x/r for HF and
/// global hybrids, a/r + b erf(omega r)/r for range-separated ones, the wK scheme of the CPU's
/// `df_gradient`), declined when its setup and workspace do not fit; timed as
/// `grad_2e_shared_setup` (`grad_2e_j_setup` without exchange; part of `grad_2e`). Its derivative planes are the device policy's
/// (`DevicePolicy::df_grad_planes`); the kernels it takes, and why, go to the record
/// (`resolved.record.backend.gradient_jk_kernels`).
fn gradient_engine(
    calc: &CalcContext,
    gpu: &Arc<Gpu>,
    aux: &BasisSet,
    ncols: &[usize],
    xop: Operator,
    timers: &mut Timers,
) -> Result<Setup<linus_gpu::grad::df::GpuDfGrad>, LinusError> {
    use linus_gpu::grad::df::{DerivPlanes, GpuDfGrad, GpuDfGradOptions};
    let policy = device_policy(calc)?;
    let opts = GpuDfGradOptions {
        planes: if policy.df_grad_planes {
            DerivPlanes::StoredOrFused
        } else {
            DerivPlanes::Fused
        },
        ..GpuDfGradOptions::default()
    };
    // one pass for J and K: its setup is the shared time's (J's without exchange)
    let with_k = xop.coulomb() != 0.0 || xop.has_erf();
    let part = format!("grad_2e_{}", jk_part(with_k));
    let t0 = std::time::Instant::now();
    // the SCF's layout, integrals, metric and derivative records (crate::backend::gpu::session),
    // once the records packed during the SCF are done
    let shared = calc.device_session().and_then(|s| s.df());
    timers.add(&format!("{part}_setup_wait"), t0.elapsed().as_secs_f64());
    df_host_resource(timers, shared.as_deref());
    let built = GpuDfGrad::with_shared(gpu, &calc.basis, aux, &opts, shared.as_deref()).and_then(
        |mut g| {
            // the erf integrals of a range-separated operator, then the workspace of the gradient
            // pass on top of the setup's allocations
            g.prepare_operator(gpu, &xop)?;
            g.grant_workspace(gpu, ncols, &xop)?;
            Ok(g)
        },
    );
    let t_setup = t0.elapsed().as_secs_f64();
    timers.add(&format!("{part}_setup"), t_setup);
    timers.add_jk(
        "grad_2e",
        t_setup,
        JkSplit::default().of_request(true, with_k, t_setup),
    );
    if let Ok(g) = &built {
        let k = g.kernels(ncols, &xop);
        let reason = match (k.declined, k.kernels) {
            (Some(why), _) => why,
            (None, "hermite_j") => "no exchange: the rank-1 Gamma contracted in Hermite space (no \
                                   integral block or derivative plane)"
                .to_string(),
            (None, "stored_planes") => "the device policy on FP64-rich cards: the derivative \
                                       planes stored and contracted (the fused kernels' atomics \
                                       bind there)"
                .to_string(),
            (None, _) => "the device policy: Gamma contracted inside the derivative kernels".into(),
        };
        calc.record
            .decide(crate::driver::record::Decision::GradientJkKernels {
                kernels: k.kernels,
                reason,
            });
        let s = &g.setup_times;
        for (name, v) in s.phases() {
            timers.add(&format!("{part}_setup_{name}"), v);
        }
        timers.resource(
            "grad_2e_setup_upload_gib",
            s.upload_bytes as f64 / 1073741824.0,
        );
    }
    setup(Family::GradientJk, built)
}

/// The two-electron gradient of the occupied orbitals `occ` (one channel for a closed shell with
/// `restricted`, else alpha and beta) with the device engine `g` ([`gradient_engine`], `xop` as
/// there).
fn gradient_with(
    calc: &CalcContext,
    gpu: &Arc<Gpu>,
    mut g: linus_gpu::grad::df::GpuDfGrad,
    occ: &[&Mat<f64>],
    restricted: bool,
    xop: Operator,
    timers: &mut Timers,
) -> Result<Vec<[f64; 3]>, LinusError> {
    let ncols: Vec<usize> = occ.iter().map(|c| c.ncols()).collect();
    let cm: Vec<Vec<f64>> = occ.iter().map(|c| to_cm(c.as_ref())).collect();
    let o: Vec<(&[f64], usize)> = cm
        .iter()
        .zip(&ncols)
        .map(|(c, &n)| (c.as_slice(), n))
        .collect();
    // one pass for J and K (shared; J alone without exchange)
    let t0 = std::time::Instant::now();
    let out = g.compute(gpu, &o, restricted, xop);
    let secs = t0.elapsed().as_secs_f64();
    let with_k = xop.coulomb() != 0.0 || xop.has_erf();
    timers.add_jk(
        "grad_2e",
        secs,
        JkSplit::default().of_request(true, with_k, secs),
    );
    calc.note_grant(Family::GradientJk, &g.workspace_violations());
    Ok(out
        .map_err(|e| device_error(Family::GradientJk, e))?
        .gradient)
}

/// The part of a J/K timer a pass that computes J, and K when `with_k`, counts to: `shared`
/// (one pass for both), else `j`.
pub(crate) fn jk_part(with_k: bool) -> &'static str {
    if with_k {
        "shared"
    } else {
        "j"
    }
}

/// The calls of a Hessian's density-fitted two-electron terms for the method's exact exchange
/// `xop`, as [`linus_jk::df::hessian::df_hessian_2e`] makes them: (a_x, Coulomb terms, operator of
/// the exchange integrals): one call of a global fraction (none: the Coulomb terms alone), or for
/// a range-separated operator with the SCF's robust long-range fit the Coulomb call and the two
/// polarization calls of the wK bilinear form with b doubled (the fit's erf-metric term is the
/// CPU's, [`GpuHessianJk`]'s `robust`).
fn hessian_calls(xop: Option<Operator>) -> Vec<(f64, bool, Operator)> {
    match xop.map(|op| (op, op.global_fraction())) {
        Some((x, None)) => {
            let mut v = vec![(0.0, true, Operator::Coulomb)];
            // the robust fit's bilinear part: wK's with b doubled
            for (ax, op) in [
                (
                    0.25,
                    Operator::Attenuated {
                        coulomb: 1.0 + x.coulomb(),
                        long_range: 2.0 * x.long_range(),
                        omega: x.omega(),
                    },
                ),
                (
                    -0.25,
                    Operator::Attenuated {
                        coulomb: 1.0 - x.coulomb(),
                        long_range: -2.0 * x.long_range(),
                        omega: x.omega(),
                    },
                ),
            ] {
                if op.coulomb() == 0.0 && !op.has_erf() {
                    continue;
                }
                v.push((ax, false, op));
            }
            v
        }
        global => vec![(
            global.and_then(|g| g.1).unwrap_or(0.0),
            true,
            Operator::Coulomb,
        )],
    }
}

/// The device's plan for the Hessian's density-fitted two-electron terms
/// ([`crate::backend::Backend::hessian_jk_fit`]): [`linus_gpu::hess::df::HessSizes`] bounded from
/// the kept pairs' rows and the basis sets ([`linus_gpu::hess::df::HessSizes::bounds`]), the
/// session's occupied orbitals and the method's calls, within the device's limit less the other
/// engines' reserve and the setup's data (the metric's factor, its inverse, its derivative rows
/// and their solves, and the device copies of the three-center records of the integrals, their
/// derivatives and second derivatives).
pub(crate) fn hessian_jk_fit(
    cx: &CalcContext,
    name: &str,
    aux: &BasisSet,
    memory: DeviceMemoryPlan,
) -> Result<crate::driver::memory::HessJkFit, String> {
    use linus_gpu::eri3c::Eri3cKind;
    use linus_gpu::hess::df::{GpuDfHessOptions, HessSizes};
    let (na, nb) = cx.mol.nalpha_nbeta().map_err(|e| e.to_string())?;
    let ncols: Vec<usize> = if cx.plan.restricted_for(na, nb) {
        vec![na]
    } else {
        vec![na, nb]
    };
    let ot: usize = ncols.iter().sum();
    let kinds: Vec<(bool, bool)> = hessian_calls(cx.method.exchange)
        .iter()
        .map(|(ax, _, op)| (*ax != 0.0 && ot > 0, op.has_erf()))
        .collect();
    let rec = crate::backend::gpu::session::df_records(
        cx,
        name,
        aux,
        &[
            Eri3cKind::Integrals,
            Eri3cKind::Derivatives,
            Eri3cKind::Hessian,
        ],
    );
    let sizes = HessSizes {
        emu_slices: ozaki_slices(device_policy(cx).map_err(|e| e.to_string())?.hess_k),
        ..HessSizes::bounds(&cx.basis, aux, rec.rows.nx, &GpuDfHessOptions::default())
    };
    let setup = 8 * 8 * aux.nbf * aux.nbf + rec.records.iter().sum::<usize>();
    let free = memory
        .limit
        .saturating_sub(memory.others_reserve)
        .saturating_sub(setup);
    match sizes.store(&ncols, &kinds, free, None) {
        Some(s) => Ok(crate::driver::memory::HessJkFit {
            device_bytes: s.device_bytes,
            host_bytes: s.host_bytes,
        }),
        None => {
            let kd = vec![0; ncols.len()];
            let least = kinds
                .iter()
                .map(|&(k, two)| {
                    if k {
                        sizes.split_bytes(&ncols, two, &kd)
                    } else {
                        sizes.workspace_bytes(&ncols, false, two)
                    }
                })
                .max()
                .unwrap_or(0)
                + sizes.emu_bytes(&ncols);
            Err(format!(
                "device memory: the Hessian's two-electron terms need {:.1} GiB of device memory \
                 with their stored intermediates in host memory, and {:.1} GiB for their setup, \
                 more than the {:.1} GiB the device's limit leaves beside the other engines' \
                 reserve of {:.1} GiB",
                least as f64 / GIB,
                setup as f64 / GIB,
                memory.limit.saturating_sub(memory.others_reserve) as f64 / GIB,
                memory.others_reserve as f64 / GIB
            ))
        }
    }
}

/// The device's plan for a response J/K's host memory
/// ([`crate::backend::Backend::response_jk_fit`]), before any setup, in the device memory plan
/// `memory` with nothing else held on the device (the explicit terms' engines are gone when the
/// response is set up): the response's engine as [`GpuResponseJk::new`] sets it up, within the
/// limit less the projected Y (twice with a range-separated exchange) and the exchange's
/// workspace, keeps its tensor on the device where a rung of the density-fitting plan without
/// streaming fits (the kept pairs' rows, the context's `df_kept`; the setup's metric, a batch of
/// rows and the device integrals' records beside it), else streams it from page-locked host
/// memory (8 nx naux bytes); a range-separated exchange's tensor must be on the device (else the
/// CPU's response J/K runs). A Hessian's CPHF/CPKS solver keeps its subspace on the device
/// ([`crate::backend::gpu::krylov::setup`]'s need for its iterations) where it, the products'
/// reserve, the engines' tensor and Y and the other engines' reserve fit the limit.
pub(crate) fn response_jk_fit(
    cx: &CalcContext,
    name: &str,
    aux: &BasisSet,
    purpose: ResponseUse,
    memory: DeviceMemoryPlan,
) -> Result<crate::driver::memory::ResponseJkFit, String> {
    use linus_gpu::df::plan::{setup_bytes, DfSizes};
    use linus_gpu::eri3c::Eri3cKind;
    let (na, nb) = cx.mol.nalpha_nbeta().map_err(|e| e.to_string())?;
    let occ: Vec<usize> = if cx.plan.restricted_for(na, nb) {
        vec![na]
    } else {
        vec![na, nb]
    };
    let (n, naux) = (cx.basis.nbf, aux.nbf);
    let rs = linus_base::terms::exchange_parts(cx.method.exchange)
        .1
        .is_some();
    let ybytes = occ.iter().map(|&o| 8 * n * o * naux).sum::<usize>() * if rs { 2 } else { 1 };
    let kept = cx.integrals.df_kept(name, &cx.basis, aux);
    let sizes = DfSizes {
        nbf: n,
        naux,
        rows: kept.rows,
    };
    let rec = crate::backend::gpu::session::df_records(cx, name, aux, &[Eri3cKind::Integrals]);
    let setup_extra = setup_bytes(&sizes) + rec.records.iter().sum::<usize>() + (16 << 20);
    let budget = memory
        .limit
        .saturating_sub(ybytes + memory.response_workspace);
    let opts = GpuDfJkOptions {
        device_budget: Some(budget),
        others_reserve: memory.others_reserve,
        ..GpuDfJkOptions::default()
    };
    let resident = linus_gpu::df::tensors_fit_device(&opts, sizes, budget, setup_extra);
    let tensor = sizes.tensor_bytes();
    let stream = match (resident, rs) {
        (true, _) => Some(0),
        (false, false) => Some(tensor),
        (false, true) => None,
    };
    let solver_on_device = purpose == ResponseUse::Hessian && stream.is_some() && {
        let n3 = 3 * cx.mol.natom();
        let len: usize = occ.iter().map(|&o| n.saturating_sub(o) * o).sum();
        let elen = n * occ.iter().sum::<usize>();
        let cap = linus_scf::response::solver::subspace_cap(n3);
        let need = linus_gpu::response::krylov::device_bytes(
            len,
            n3,
            cap,
            elen,
            linus_scf::response::solver::EXTRAS_BLOCK,
        );
        let held = ybytes + if resident { tensor } else { 0 };
        need + memory.k_operator_reserve + memory.response_workspace + held + memory.others_reserve
            <= memory.limit
    };
    Ok(crate::driver::memory::ResponseJkFit {
        stream,
        solver_on_device,
    })
}

/// The host memory a device response J/K may stream at run time (its tensor, or the chunks of
/// its stored exchange operator beyond the device): the process's limit (`memory_gib`, else the
/// machine's: the cgroup limit or the total RAM) less the response's need without it
/// ([`crate::driver::needs::RESPONSE_STREAM`]): what the plan counted for it, and what a larger
/// `memory_gib` leaves beyond the plan; None without a limit.
fn stream_allowance(calc: &CalcContext, purpose: ResponseUse) -> Result<Option<usize>, LinusError> {
    use crate::driver::needs::RESPONSE_STREAM;
    let Some(limit) = calc.plan.memory().bytes() else {
        return Ok(None);
    };
    let need = calc.response_need_with(purpose, None)?;
    let held: usize = need
        .parts
        .iter()
        .filter(|p| p.what != RESPONSE_STREAM)
        .map(|p| p.bytes)
        .sum();
    Ok(Some(limit.saturating_sub(held)))
}

/// The host memory a device Hessian's split store may take at run time: the process's limit
/// (`memory_gib`, else the machine's: the cgroup limit or the total RAM,
/// [`linus_base::memory::MemoryLimit::bytes`]) less the Hessian's need without it; None without a
/// limit. (Not the memory free now, which the running calculation's own memory already lowered.)
fn store_allowance(calc: &CalcContext) -> Result<Option<usize>, LinusError> {
    use crate::driver::needs::SPLIT_STORE;
    let Some(limit) = calc.plan.memory().bytes() else {
        return Ok(None);
    };
    let need = calc.hessian_explicit_need(Some(true))?;
    let held: usize = need
        .parts
        .iter()
        .filter(|p| p.what != SPLIT_STORE)
        .map(|p| p.bytes)
        .sum();
    Ok(Some(limit.saturating_sub(held)))
}

/// The slices of the Ozaki scheme a fallback chain tries first (None: it runs natively first).
fn ozaki_slices(chain: &[Arith]) -> Option<usize> {
    match chain.first() {
        Some(Arith::Ozaki { slices }) => Some(*slices as usize),
        _ => None,
    }
}

/// The host memory of the SCF's density-fitting data handed to a derivative's device engine
/// (`resources.df_host_gib`: its records, rows and metric and their page-locked copies), which
/// the memory plan counts (`crate::driver::needs`' device DF data).
fn df_host_resource(timers: &mut Timers, shared: Option<&linus_gpu::df::DfShared>) {
    if let Some(s) = shared {
        let gib = (s.host_bytes() + s.staged_bytes()) as f64 / 1073741824.0;
        timers.resource("df_host_gib", gib);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::CalcOptions;
    use crate::driver::Session;
    use crate::Structure;
    use linus_base::memory::MemoryLimit;
    use linus_ints::{DerivOrder, PairOptions, PairSet};
    use serde_json::json;

    const MOL: &str =
        "4\n\nO 0.10 -0.05 0.12\nH 0.85 0.52 -0.03\nH -0.68 0.55 0.05\nC 0.20 -1.30 0.60\n";

    /// One fallback chain for every exchange: the first tier that sets up runs; the last is
    /// taken whatever happens; the declined tiers' errors make the reason.
    #[test]
    fn fallback_chains() {
        use crate::driver::policy::EMULATION;
        let used = apply_chain(EMULATION, |a| match a {
            Arith::Ozaki { .. } => Err("no planes"),
            _ => Ok(()),
        });
        assert_eq!(used.arith, CUBLAS);
        assert_eq!(used.reason().as_deref(), Some("Ozaki exchange: no planes"));
        let used = apply_chain(OPERATOR_EMULATION, |_| Err::<(), _>("x"));
        assert_eq!(used.arith, Arith::Fp64);
        assert_eq!(used.reason().as_deref(), Some("cuBLAS emulation: x"));
        assert_eq!(apply_chain(NATIVE, |_| Ok::<(), String>(())).reason(), None);
    }

    /// The device response's recipe of the plan's arithmetic: auto on an FP64-poor card weighs
    /// the costing (with the field solve when one follows) and emulates the FP64 exchange; fp32
    /// on puts single-precision responses on the FP32 operator; double keeps the CPKS kernel in
    /// FP64.
    #[test]
    fn response_recipes() {
        use crate::driver::options::{Fp64Mode, ResponsePrecision as P};
        use crate::driver::policy::{CardClass, CardProps, EMULATION};
        let pol = |fp64, fp32, rich: bool| {
            let int8 = Some(if rich { 30.0 } else { 500.0 });
            DevicePolicy::new(
                fp64,
                fp32,
                &CardProps::of_class(CardClass::new(rich, int8), (12, 0)),
            )
        };
        let rich = pol(Fp64Mode::Auto, Fp32Mode::Auto, true);
        let poor = pol(Fp64Mode::Auto, Fp32Mode::Auto, false);
        let mixed = pol(Fp64Mode::Native, Fp32Mode::On, false);
        let h = ResponseUse::Hessian;
        let recipe = |p: &DevicePolicy, u, pr, field| {
            ResponseRecipe::new(p, &p.response(u, pr, 1e11, None), field)
        };
        let r = recipe(&rich, h, P::Auto, false);
        assert!(r.costing.is_none() && !r.single_kernel && r.chain == NATIVE);
        let r = recipe(&poor, h, P::Auto, true);
        assert!(r.chain == EMULATION && r.single_kernel && !r.fp32_operator);
        assert!(r.costing.is_some_and(|c| c.field && c.setup_emulated));
        let r = recipe(&mixed, h, P::Auto, false);
        assert!(r.fp32_operator && r.k == Arith::Fp32 && r.chain == NATIVE && r.single_kernel);
        assert!(r.costing.is_none());
        let r = recipe(&poor, ResponseUse::Polarizability, P::Fp32, false);
        assert!(r.chain == EMULATION && !r.single_kernel && r.costing.is_none());
    }

    /// The fit coefficients a Coulomb hook receives from the device's J build, through the
    /// device's triangular solve and through the host's (the fallback when the device's metric
    /// factor does not fit), agree to round-off amplified by the metric's conditioning. Skips
    /// without a device unless LINUS_GPU_REQUIRED=1.
    #[test]
    fn coulomb_fit_on_the_host_matches_the_device() {
        struct Capture(Vec<Vec<f64>>);
        impl linus_base::terms::CoulombHook for Capture {
            fn extra_coefficients(
                &mut self,
                c: &[Vec<f64>],
                _solve: &dyn Fn(&mut [f64]),
            ) -> Vec<Vec<f64>> {
                self.0 = c.to_vec();
                c.iter().map(|x| vec![0.0; x.len()]).collect()
            }
        }
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) if std::env::var("LINUS_GPU_REQUIRED").as_deref() != Ok("1") => {
                eprintln!("no usable GPU, skipping: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let mol = Structure::from_xyz_str(MOL, 0, 1).unwrap();
        let o = CalcOptions::from_json(json!({"method": "hf", "basis": "def2-svp", "jk": "df"}))
            .unwrap();
        let c = Session::new(mol, o).unwrap();
        let crate::driver::JkMethod::Df { aux } = c.cx.plan.jk().clone() else {
            unreachable!()
        };
        let auxb = c.aux_set(&aux).unwrap();
        let n = c.cx.basis.nbf;
        let mut eng = GpuDfJk::new(&gpu, &c.cx.basis, &auxb, &GpuDfJkOptions::default()).unwrap();
        eng.set_keep_coulomb_fit(true);
        // a symmetric density
        let d: Vec<f64> = (0..n * n)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                0.1 / (1.0 + (i as f64 - j as f64).abs())
            })
            .collect();
        eng.compute(
            &gpu,
            &linus_gpu::df::GpuJkRequest {
                dens: &[&d],
                factors: &[],
                want_j: true,
                want_k: false,
            },
        )
        .unwrap();
        let mut got = Vec::new();
        for host in [false, true] {
            let mut fit = CoulombFit::with_solve(&gpu, &auxb, host).unwrap();
            assert_eq!(matches!(fit.solve, FitSolve::Host(_)), host);
            let mut cap = Capture(Vec::new());
            fit.feed(&gpu, &eng, &mut cap).unwrap();
            got.push(cap.0.concat());
        }
        let big = got[0].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let diff = got[0]
            .iter()
            .zip(&got[1])
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        // the metric's conditioning amplifies the two factorizations' round-off (measured:
        // 6e-11 relative on the RTX PRO 6000)
        assert!(
            big > 0.0 && diff <= 1e-9 * big,
            "host vs device fit: {diff:e} of {big:e}"
        );
    }

    /// The device's DF Hessian terms ([`GpuHessianJk`]: F^x C_s and the explicit part with the
    /// second-derivative integrals) equal the CPU's `df_hessian_2e` to round-off,
    /// for HF, a global hybrid, a pure functional and a range-separated hybrid (wK), closed and
    /// open shells; repeated device runs are bitwise identical. Skips without a device unless
    /// LINUS_GPU_REQUIRED=1.
    #[test]
    fn hessian_terms_match_the_cpu() {
        for (charge, mult, method) in [
            (0, 1, "b3lyp"),
            (1, 2, "b3lyp"),
            (0, 1, "hf"),
            (0, 1, "pbe"),
            (0, 1, "wb97x"),
            (1, 2, "wb97x"),
        ] {
            let mol = Structure::from_xyz_str(MOL, charge, mult).unwrap();
            let o = CalcOptions::from_json(json!({
                "method": method, "basis": "def2-svp", "jk": "df", "threads": 4, "backend": "gpu"
            }))
            .unwrap();
            let mut c = match Session::new(mol, o) {
                Ok(c) => c,
                Err(LinusError::Backend { message, .. })
                    if std::env::var("LINUS_GPU_REQUIRED").as_deref() != Ok("1") =>
                {
                    eprintln!("no usable GPU, skipping: {message}");
                    return;
                }
                Err(e) => panic!("{e}"),
            };
            c.energy().unwrap();
            let r = c.last().unwrap().clone();
            let crate::driver::JkMethod::Df { aux } = c.cx.plan.jk().clone() else {
                unreachable!()
            };
            let auxb = c.aux_set(&aux).unwrap();
            let pairs = PairSet::build(&c.cx.basis, PairOptions::with_order(DerivOrder::Two));
            let (occ, f): (Vec<MatRef<'_, f64>>, Vec<f64>) = if r.restricted {
                (vec![r.c_a.subcols(0, r.nalpha)], vec![2.0])
            } else {
                (
                    vec![r.c_a.subcols(0, r.nalpha), r.c_b.subcols(0, r.nbeta)],
                    vec![1.0, 1.0],
                )
            };
            let xop = c.cx.method.exchange;
            let par = Par::rayon(4);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            pool.install(|| {
                let mut t = Timers::default();
                let cpu = linus_jk::df::hessian::df_hessian_2e(
                    &c.cx.basis,
                    &pairs,
                    &auxb,
                    &linus_jk::df::CoulombMetric::new(&auxb, faer::Par::Seq).unwrap(),
                    &occ,
                    &f,
                    xop,
                    MemoryLimit::from_gib(None),
                    par,
                    &linus_base::progress::Progress::off(),
                    &mut t,
                );
                let gpu = c.cx.device_for(Family::HessianJk).unwrap().clone();
                let dev = |t: &mut Timers| {
                    let aux = c.cx.aux_set(&aux).unwrap();
                    match GpuHessianJk::new(&c.cx, gpu.clone(), &occ, aux, xop, t).unwrap() {
                        Setup::Ready(mut h) => h.compute(&occ, t).unwrap(),
                        Setup::Declined(why) => panic!("the device's terms: {why}"),
                    }
                };
                let g = dev(&mut t);
                let dh = cpu
                    .hess
                    .iter()
                    .zip(&g.hess)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                let hmax = cpu.hess.iter().fold(0.0f64, |m, a| m.max(a.abs()));
                let mut df: f64 = 0.0;
                let mut fmax: f64 = 0.0;
                for (a, b) in cpu.fxo.iter().zip(&g.fxo) {
                    for (u, v) in a.iter().zip(b) {
                        df = df.max(linus_base::linalg::max_abs((u - v).as_ref()));
                        fmax = fmax.max(linus_base::linalg::max_abs(u.as_ref()));
                    }
                }
                println!(
                    "{method} {charge} {mult}: |dH| {dh:.2e} (|H| {hmax:.2e}), |dF^x C| {df:.2e} \
                     (|F^x C| {fmax:.2e})"
                );
                assert!(
                    dh < 1e-10 && df < 1e-10,
                    "{method} {charge} {mult}: dH {dh:e} dF {df:e}"
                );
                // bitwise run to run
                let g2 = dev(&mut t);
                assert!(
                    g.hess
                        .iter()
                        .zip(&g2.hess)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{method}: device Hessian terms differ run to run"
                );
                let bits = |m: &Mat<f64>| -> Vec<u64> {
                    to_cm(m.as_ref()).iter().map(|x| x.to_bits()).collect()
                };
                for (a, b) in g.fxo.iter().zip(&g2.fxo) {
                    for (u, v) in a.iter().zip(b) {
                        assert_eq!(bits(u), bits(v), "{method}: F^x C differs run to run");
                    }
                }
            });
        }
    }
}
