//! The plan of a session: the one reader of its settings (package PLAN, decision D41).
//!
//! [`Plan`] holds the request (the normalized [`CalcOptions`]) as a private field: nothing
//! outside this module reads a setting. The rest of the crate asks the plan for what it needs,
//! resolved where a rule resolves it (the auxiliary basis and the grids of a purpose, the SCF's
//! thresholds, the exact integrals' storage): the SCF gets its [`ScfConfig`], the J/K builders
//! their configurations, the engines their options. The settings echo of a report
//! (`options`) and [`crate::driver::Session::opts`] are the request as given.
//!
//! [`settings`] holds which settings take effect for a calculation and the run's canonical
//! settings (`resolved.settings`). The test `plan_is_the_only_reader` (in `tests`) keeps the rule:
//! no file outside the plan reads the request, and the functions that take the whole settings are
//! the plan's resolvers, called from here.

pub mod estimate;
pub mod report;
pub mod settings;

use crate::driver::backend::{Device, ExactUncovered, Family, Placement};
use crate::driver::memory::{DeviceMemoryPlan, HessJkFit};
use crate::driver::options::{
    Auto, BackendSettings, CalcOptions, DfLongRange, DfPrecision, ExactStorage, JkMethod,
    NuclearAttractionPlace, ResponseSettings, ScfLoop,
};
use crate::driver::policy::{DevicePolicy, ResponseArith};
use crate::driver::{GridChoice, LinusError, MethodInfo, Purpose};
use crate::solvent::SolventSettings;
use crate::structure::Structure;
use crate::two_electron::ResponseUse;
use linus_base::convergence::Convergence;
use linus_base::error::MemoryNeed;
use linus_base::memory::MemoryLimit;
use linus_ints::basis::BasisDef;
use linus_ints::operator::Operator;
use linus_jk::df::response::sym_op_usable;
use linus_jk::df::response::ITER_AUX_DEFAULT;
use linus_jk::df::response::TWO_LEVEL_WORK;
use linus_scf::{Guess, ScfAlgorithm};
use std::collections::BTreeMap;

/// The plan of a session (module docs).
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    /// The settings as requested, normalized; read only here.
    request: CalcOptions,
    /// What the plan reads often, resolved once: the method's and basis set's names, the J/K
    /// method and the SCF's algorithm settings.
    method: String,
    basis: String,
    jk: JkMethod,
    algo: ScfAlgorithm,
    /// The device's part (None: no device).
    device: Option<DevicePlan>,
    /// Where every family of kernels runs (None: the method has none), before any setup.
    placement: BTreeMap<Family, Option<Placement>>,
    /// Why the GPU's generated integral kernels do not cover the basis sets (None: they do,
    /// or no device): the J/K's derivatives run on the CPU, the SCF's tensor takes the CPU's
    /// integrals (decision D40).
    uncovered: Option<String>,
    /// Why the device's `jk: exact` kernels, the SCF's and the gradient's, do not cover the basis
    /// (each None: they do, or no device), whatever the J/K method (the default J/K may switch to
    /// `jk: exact`): what they do not cover runs on the CPU.
    exact_uncovered: ExactUncovered,
    /// Why the default J/K became the device's `jk: exact` (`Plan::switch_to_exact`; None: the
    /// J/K as set), with what density fitting's SCF would need of host memory.
    jk_switch: Option<(String, MemoryNeed)>,
    /// Why the device's `jk: exact` does not fit the session's device memory (its engine, the
    /// host loop's build and the other engines' reserve: `CalcContext::plan_jk`; None: it fits,
    /// or no device): the SCF's `jk: exact` on the CPU with the reason.
    exact_memory: Option<String>,
    /// With a device and density fitting: the plan of a Hessian's two-electron terms on it
    /// (`CalcContext::plan_hessian_jk`; None: not sized, or they do not fit) and why they do
    /// not fit the session's device (the family then on the CPU).
    hessian_jk: Option<HessJkFit>,
    hessian_jk_memory: Option<String>,
    /// Why a response's density-fitted J/K runs on the CPU: the device's would stream its
    /// tensor from more host memory than the limit leaves (`CalcContext::plan_response_jk`).
    response_jk_memory: Option<String>,
    /// `jk: exact`'s device need where the plan sized it (bytes: `CalcContext::exact_device_need`;
    /// None: not sized, no device or another J/K): the fit's and the device estimate's.
    exact_need: Option<usize>,
    /// Why the default J/K, which density fitting cannot run, did not switch to the device's
    /// `jk: exact` (`CalcContext::plan_jk`; None: the switch was not needed, or taken): the
    /// memory refusal says so.
    jk_kept: Option<String>,
    /// The threads, `threads: auto` resolved once for the session, and the probe that gave an
    /// automatic count (None: set; [`CalcOptions::threads_resolved`]).
    threads: (usize, Option<&'static str>),
}

/// What a response's decisions depend on ([`Plan::response_plan`]).
#[derive(Clone, Debug)]
pub(crate) struct ResponseSizes {
    /// Basis functions.
    pub nbf: usize,
    /// Auxiliary functions of the response J/K's fit.
    pub naux: usize,
    /// Occupied orbitals per channel.
    pub occ: Vec<usize>,
    /// The exchange operator of the response J/K's wK term (a range-separated hybrid's long
    /// range, [`linus_base::terms::exchange_parts`]).
    pub op: Option<Operator>,
}

impl ResponseSizes {
    /// The exchange work per density, n^2 o naux (the largest channel's).
    pub(crate) fn work(&self) -> f64 {
        self.occ
            .iter()
            .map(|&o| (self.nbf * self.nbf * o * self.naux) as f64)
            .fold(0.0, f64::max)
    }
}

/// A response's decisions ([`Plan::response_plan`]).
#[derive(Clone, Debug)]
pub(crate) struct ResponsePlan {
    /// The CPU's response J/K in single precision: `precision.response` for a Hessian (auto:
    /// [`linus_jk::df::response::auto_single`]), double for a polarizability.
    pub single: bool,
    /// The CPU's two-level response: the iteration J/K's auxiliary basis ("main": the main
    /// J/K's; None: one level), as `response.iteration_aux` and the size decide it
    /// ([`crate::driver::plan::iteration_aux`]).
    pub iteration_aux: Option<String>,
    /// The device response J/K's arithmetic ([`DevicePolicy::response`]; None: no device).
    pub device: Option<ResponseArith>,
}

/// The device's part of a plan: every kernel family's arithmetic and the engines' reserves and
/// workspaces.
#[derive(Clone, Debug)]
pub(crate) struct DevicePlan {
    /// The card class and every kernel family's arithmetic, from the `precision` settings.
    pub policy: DevicePolicy,
    /// The reserves and workspaces of the device's engines, from its limit.
    pub memory: DeviceMemoryPlan,
    /// The same at the limit an idle card gives (`Device::card_limit`: `device_memory_gib`, else
    /// 95 % of the card's memory): what the plan decides a method from (the automatic switch to
    /// `jk: exact`), so the method does not depend on the card's load when the device opened.
    pub card_memory: DeviceMemoryPlan,
}

impl Plan {
    /// The plan of `request` (normalized: [`CalcOptions::normalized`]).
    pub(crate) fn new(request: CalcOptions) -> Result<Plan, LinusError> {
        let request = request.normalized()?;
        Ok(Plan {
            method: request.method(),
            basis: request.basis(),
            jk: request.jk_method(),
            algo: request.scf_algorithm(),
            threads: request.threads_resolved(),
            request,
            device: None,
            placement: BTreeMap::new(),
            uncovered: None,
            exact_uncovered: ExactUncovered::default(),
            jk_switch: None,
            exact_memory: None,
            hessian_jk: None,
            hessian_jk_memory: None,
            response_jk_memory: None,
            exact_need: None,
            jk_kept: None,
        })
    }

    /// Decides what depends on the method and the device a session opened (`device`): the
    /// device's policy and memory plan, and where every family of kernels runs.
    pub(crate) fn decide(&mut self, method: &MethodInfo, device: Option<&Device>) {
        self.device = device.map(|d| DevicePlan {
            policy: DevicePolicy::new(
                self.request.precision.fp64(),
                self.request.precision.fp32(),
                &d.card,
            ),
            memory: DeviceMemoryPlan::for_limit(d.limit, d.response_defaults),
            card_memory: DeviceMemoryPlan::for_limit(d.card_limit, d.response_defaults),
        });
        self.placement = Family::ALL
            .into_iter()
            .map(|k| (k, self.place(k, method, device.is_some())))
            .collect();
    }

    /// The decisions of a response for `purpose` with the sizes `sizes`.
    pub(crate) fn response_plan(
        &self,
        purpose: ResponseUse,
        sizes: &ResponseSizes,
    ) -> ResponsePlan {
        use crate::driver::options::ResponsePrecision as P;
        use crate::driver::plan::iteration_aux;
        use linus_jk::df::response::auto_single;
        let r = &self.request.response;
        let work = sizes.work();
        let (precision, tol) = (self.response_precision(), self.request.response_tol());
        let single = match (purpose, precision) {
            (ResponseUse::Polarizability, _) | (_, P::Fp64) => false,
            (_, P::Fp32) => true,
            (_, P::Auto) => auto_single(work, tol),
        };
        ResponsePlan {
            single,
            iteration_aux: match purpose {
                ResponseUse::Hessian => {
                    iteration_aux(single, work, sizes.op, r.iteration_aux().as_str())
                }
                ResponseUse::Polarizability => None,
            },
            device: self
                .device
                .as_ref()
                .map(|d| d.policy.response(purpose, precision, work, tol)),
        }
    }

    /// With a device: where its kernels do not cover the basis sets (`uncovered`, the device's
    /// provider's answer, `crate::backend::Backend::uncovered`: the GPU's generated integral
    /// kernels), the families that need them are placed on the CPU with the reason (decision
    /// D40's first half; `backend.kind: "gpu"` makes it an unsupported error where a declared
    /// calctype needs them, `CalcContext::check_settings`). `exact_uncovered`: the same for the
    /// device's `jk: exact` kernels (`crate::backend::Backend::exact_uncovered`), which keeps
    /// `jk: exact` on the CPU where the SCF's kernels do not cover the basis, and its gradient
    /// where the gradient's do not; asked whatever the J/K method, so that a switch to
    /// `jk: exact` ([`Self::switch_to_exact`]) places by the same answers.
    pub(crate) fn cover(
        &mut self,
        method: &MethodInfo,
        uncovered: Option<String>,
        exact_uncovered: ExactUncovered,
    ) {
        if self.device.is_none() {
            return;
        }
        self.uncovered = uncovered;
        self.exact_uncovered = exact_uncovered;
        if self.uncovered.is_some() || self.exact_uncovered != ExactUncovered::default() {
            let device = true;
            self.placement = Family::ALL
                .into_iter()
                .map(|k| (k, self.place(k, method, device)))
                .collect();
        }
    }

    /// The default J/K (`jk` unset) as the device's `jk: exact` instead of density fitting, for
    /// `reason` (`CalcContext::plan_jk`; `df_need`: the SCF's need with the DF tensors in host
    /// memory, against the host's limit): the placements again for it.
    pub(crate) fn switch_to_exact(
        &mut self,
        method: &MethodInfo,
        reason: String,
        df_need: MemoryNeed,
    ) {
        self.jk = JkMethod::Exact;
        self.jk_switch = Some((reason, df_need));
        let device = self.device.is_some();
        self.placement = Family::ALL
            .into_iter()
            .map(|k| (k, self.place(k, method, device)))
            .collect();
    }

    /// Why the default J/K is the device's `jk: exact` (None: the J/K as set).
    pub(crate) fn jk_switch(&self) -> Option<&str> {
        self.jk_switch.as_ref().map(|s| s.0.as_str())
    }

    /// What density fitting's SCF would need of host memory where the default J/K switched to
    /// the device's `jk: exact` (`Self::switch_to_exact`; None: the J/K as set).
    pub(crate) fn switch_df_need(&self) -> Option<MemoryNeed> {
        self.jk_switch.as_ref().map(|s| s.1)
    }

    /// `jk: exact`'s device need where the plan sized it (bytes; `Self::exact_memory`).
    pub(crate) fn exact_need(&self) -> Option<usize> {
        self.exact_need
    }

    /// Why the default J/K, which density fitting cannot run, did not switch to the device's
    /// `jk: exact` (None: the switch was not needed, or taken).
    pub(crate) fn jk_kept(&self) -> Option<&str> {
        self.jk_kept.as_deref()
    }

    /// Records why the default J/K did not switch to the device's `jk: exact` where density
    /// fitting cannot run (the memory refusal says so).
    pub(crate) fn set_jk_kept(&mut self, why: String) {
        self.jk_kept = Some(why);
    }

    /// With a device: `jk: exact`'s device need `need` (bytes; None: not sized) and why it does not
    /// fit the session's device memory (`why`; None: it fits), from `CalcContext::plan_jk` before
    /// any setup: the SCF's `jk: exact` (and with it the gradient's and the device loop) on the
    /// CPU with the reason. The plan places again for it.
    pub(crate) fn exact_memory(
        &mut self,
        method: &MethodInfo,
        need: Option<usize>,
        why: Option<String>,
    ) {
        if self.device.is_none() {
            return;
        }
        self.exact_need = need;
        if self.exact_memory == why {
            return;
        }
        self.exact_memory = why;
        let device = true;
        self.placement = Family::ALL
            .into_iter()
            .map(|k| (k, self.place(k, method, device)))
            .collect();
    }

    /// With a device: the plan of a Hessian's density-fitted two-electron terms on it (`fit`,
    /// `crate::backend::Backend::hessian_jk_fit`: Ok where they fit, else why not; None: not
    /// sized), from `CalcContext::plan_hessian_jk` before any setup: where they do not fit, the
    /// family runs on the CPU with the reason (the memory plan then counts the CPU's terms). The
    /// plan places again for it.
    pub(crate) fn hessian_jk_fit(
        &mut self,
        method: &MethodInfo,
        fit: Option<Result<HessJkFit, String>>,
    ) {
        if self.device.is_none() {
            return;
        }
        let (fit, why) = match fit {
            Some(Ok(f)) => (Some(f), None),
            Some(Err(why)) => (None, Some(why)),
            None => (None, None),
        };
        self.hessian_jk = fit;
        if self.hessian_jk_memory == why {
            return;
        }
        self.hessian_jk_memory = why;
        let device = true;
        self.placement = Family::ALL
            .into_iter()
            .map(|k| (k, self.place(k, method, device)))
            .collect();
    }

    /// The response J/K on the CPU for its host memory (`why`; None: where the device takes it),
    /// placed again.
    pub(crate) fn response_jk_cpu(&mut self, method: &MethodInfo, why: Option<String>) {
        if self.device.is_none() || self.response_jk_memory == why {
            return;
        }
        self.response_jk_memory = why;
        self.placement = Family::ALL
            .into_iter()
            .map(|k| (k, self.place(k, method, true)))
            .collect();
    }

    /// The plan of a Hessian's density-fitted two-electron terms on the device (None: not sized
    /// or not on the device).
    pub(crate) fn hessian_jk(&self) -> Option<HessJkFit> {
        self.hessian_jk
    }

    /// Why the GPU's integral kernels do not cover the basis sets (None: they do).
    pub(crate) fn uncovered(&self) -> Option<&str> {
        self.uncovered.as_deref()
    }

    /// Why the device's `jk: exact` kernels do not cover the basis for the SCF's J/K (None: they
    /// do, or no device): the default J/K switches to `jk: exact` only where it is None.
    pub(crate) fn exact_scf_uncovered(&self) -> Option<&str> {
        self.exact_uncovered.scf.as_deref()
    }

    /// The device's part (None: no device).
    pub(crate) fn device(&self) -> Option<&DevicePlan> {
        self.device.as_ref()
    }

    /// Where the family `k` runs (None: the method has no such kernels), before any setup.
    pub(crate) fn placement(&self, k: Family) -> Option<Placement> {
        self.placement.get(&k).cloned().flatten()
    }

    /// The settings as requested (the report's `options` echo and `Session::opts`).
    pub(in crate::driver) fn request(&self) -> &CalcOptions {
        &self.request
    }

    /// The settings the request gave, by their dotted paths (the settings' presence: the same
    /// for JSON and for settings built in Rust).
    pub(crate) fn given(&self) -> Vec<String> {
        self.request.given()
    }

    /// The request, to change a setting of a session in a test.
    #[cfg(test)]
    pub(crate) fn request_mut(&mut self) -> &mut CalcOptions {
        &mut self.request
    }

    /// Checks the settings against the structure (`nalpha`, `nbeta` electrons) and resolves the
    /// method ([`MethodInfo::resolve`]): what cannot be honoured fails here, before any SCF.
    pub(crate) fn check(
        &self,
        mol: &Structure,
        nalpha: usize,
        nbeta: usize,
    ) -> Result<MethodInfo, LinusError> {
        self.request.check(nalpha, nbeta)?;
        crate::solvent::validate(&self.request, mol)?;
        MethodInfo::resolve(&self.request)
    }

    /// Whether `method` with these settings can do `req`
    /// ([`crate::derivatives::capabilities::check`]).
    pub(crate) fn capabilities(
        &self,
        req: crate::derivatives::capabilities::Request,
        method: &MethodInfo,
    ) -> Result<(), LinusError> {
        crate::derivatives::capabilities::check(req, method, &self.request)
    }

    // ---- the model

    /// The method's name (`method`).
    pub(crate) fn method(&self) -> &str {
        &self.method
    }

    /// The orbital basis set's name (`basis`).
    pub(crate) fn basis(&self) -> &str {
        &self.basis
    }

    /// Spherical (true) or Cartesian functions (`cartesian`).
    pub(crate) fn pure(&self) -> bool {
        !self.request.cartesian()
    }

    /// The determinant (`reference`; None: restricted for a closed shell).
    pub(crate) fn restricted(&self) -> Option<bool> {
        self.request.reference().restricted()
    }

    /// Whether the determinant of `na` alpha and `nb` beta electrons is restricted: as
    /// `reference` sets it, else for a closed shell (na == nb).
    pub(crate) fn restricted_for(&self, na: usize, nb: usize) -> bool {
        self.restricted().unwrap_or(na == nb)
    }

    /// The implicit solvent (`solvent`).
    pub(crate) fn solvent(&self) -> Option<&SolventSettings> {
        self.request.solvent.as_ref()
    }

    // ---- resources and output

    /// Worker threads (`threads`, `auto` resolved).
    pub(crate) fn threads(&self) -> usize {
        self.threads.0
    }

    /// The probe that gave an automatic thread count (None: `threads` was set).
    pub(crate) fn threads_source(&self) -> Option<&'static str> {
        self.threads.1
    }

    /// The cap on a device's memory limit (`device_memory_gib`, GiB): as given, else
    /// `$LINUS_GPU_MEMORY_GIB`; None: none (the limit is 95% of the memory free when the device
    /// opens). The flag: from the environment.
    pub(crate) fn device_memory_cap(&self) -> Result<Option<(f64, bool)>, LinusError> {
        if let Auto::Value(g) = self.request.device_memory_gib() {
            return Ok(Some((g, false)));
        }
        match std::env::var("LINUS_GPU_MEMORY_GIB") {
            Ok(v) if !v.trim().is_empty() => match v.trim().parse::<f64>() {
                Ok(g) if g > 0.0 && g.is_finite() => Ok(Some((g, true))),
                _ => Err(LinusError::Input(format!(
                    "LINUS_GPU_MEMORY_GIB={v:?} (device_memory_gib's default): a positive number of GiB"
                ))),
            },
            _ => Ok(None),
        }
    }

    /// The response exchange's arithmetic as set (`precision.response`, FP64 under
    /// `precision.fp32: off`).
    pub(crate) fn response_precision(&self) -> crate::driver::options::ResponsePrecision {
        self.request.precision.response_effective()
    }

    /// The progress lines of the SCF and of a Hessian's steps (`output.verbose`): on stderr, or
    /// collected for an in-process caller's logs (`Session::collect_progress`).
    pub(crate) fn verbose(&self) -> bool {
        self.request.output.verbose()
    }

    /// The Molden file of the orbitals in the result (`output.molden`).
    pub(crate) fn molden(&self) -> crate::driver::options::MoldenForm {
        self.request.output.molden()
    }

    /// The AO matrices the result carries (`output.overlap`, `output.core_hamiltonian`;
    /// `output.hamiltonian` brings the overlap).
    pub(crate) fn ao_outputs(&self) -> crate::driver::report::AoOutputs {
        crate::driver::report::AoOutputs::of(&self.request.output)
    }

    /// The memory limit the budgets derive from (`memory_gib`).
    pub(crate) fn memory(&self) -> MemoryLimit {
        self.request.memory()
    }

    /// A basis set from the search path (`basis_dir`; [`CalcOptions::load_basis`]).
    pub(crate) fn load_basis(&self, name: &str) -> Result<BasisDef, LinusError> {
        self.request.load_basis(name)
    }

    // ---- the J/K method

    /// The J/K method (`jk.kind`, its auxiliary basis and exchange grid).
    pub(crate) fn jk(&self) -> &JkMethod {
        &self.jk
    }

    /// Where jk exact keeps its integrals (`jk.exact_storage`, `auto` resolved).
    pub(crate) fn exact_storage(&self) -> ExactStorage {
        self.request.jk.exact_storage().resolved()
    }

    /// The screening threshold of the exact four-center integrals (`jk.screening`).
    pub(crate) fn int_thresh(&self) -> f64 {
        self.request.jk.screening()
    }

    /// The storage format of the DF exchange tensor (`jk.df_storage`).
    pub(crate) fn df_storage(&self) -> DfPrecision {
        self.request.jk.df_storage()
    }

    /// The long-range tensors of range-separated hybrids with DF (`jk.df_long_range`).
    pub(crate) fn df_long_range(&self) -> DfLongRange {
        self.request.jk.df_long_range()
    }

    // ---- grids

    /// The XC grid (`grid.xc`, `auto` resolved: the same for every calctype).
    pub(crate) fn grid(&self) -> GridChoice {
        self.request.grid.xc().resolved()
    }

    /// VV10's grid (`grid.nlc`, `auto` resolved: [`crate::driver::nlc_grid_for`]).
    pub(crate) fn nlc_grid(&self) -> GridChoice {
        self.request.nlc_grid_resolved()
    }

    /// The grids move with the atoms in derivatives (`grid.response`).
    pub(crate) fn grid_response(&self) -> bool {
        self.request.grid.response()
    }

    /// The CPKS kernel's grid of a Hessian whose SCF ran on `scf_grid`, if it differs
    /// ([`CalcOptions::response_grid_for`]).
    pub(crate) fn response_grid(
        &self,
        scf_grid: &GridChoice,
        meta_gga: bool,
    ) -> Option<GridChoice> {
        self.request.response_grid_for(scf_grid, meta_gga)
    }

    // ---- the SCF

    /// The SCF's thresholds for `purpose` ([`CalcOptions::convergence_for`]).
    pub(crate) fn convergence(&self, purpose: Purpose) -> Result<Convergence, LinusError> {
        self.request.convergence_for(purpose)
    }

    /// A given `scf.convergence` preset that is looser than `purpose`'s default in a threshold
    /// it sets (one `scf.e_tol`/`scf.g_tol` do not override): the warning
    /// `convergence_looser_than_default` (the presets are absolute, the defaults depend on the
    /// calctype: `tight` loosens a gradient's g_tol 5x, only `extreme` tightens a Hessian).
    pub(crate) fn convergence_warning(&self, purpose: Purpose) -> Option<linus_core::Warning> {
        let s = &self.request.scf;
        let Auto::Value(preset) = s.convergence() else {
            return None;
        };
        let (p, d) = (
            preset.thresholds(),
            crate::driver::options::default_convergence(purpose),
        );
        let mut looser = vec![];
        if s.e_tol() == Auto::Auto && p.e_tol > d.e_tol {
            looser.push(format!("e_tol {:.0e} against {:.0e}", p.e_tol, d.e_tol));
        }
        if s.g_tol() == Auto::Auto && p.g_tol > d.g_tol {
            looser.push(format!("g_tol {:.0e} against {:.0e}", p.g_tol, d.g_tol));
        }
        (!looser.is_empty()).then(|| linus_core::Warning {
            code: "convergence_looser_than_default",
            message: format!(
                "scf.convergence \"{}\" is looser than the {} default ({}): the result is less \
                 accurate than linus's default; leave scf.convergence auto, or set scf.e_tol and \
                 scf.g_tol",
                preset.name(),
                purpose.name(),
                looser.join(", ")
            ),
            path: "scf.convergence",
        })
    }

    /// The SCF's algorithm settings (`scf`, and `jk`'s incremental builds and grid switch).
    pub(crate) fn scf_algorithm(&self) -> &ScfAlgorithm {
        &self.algo
    }

    /// The SCF's iterations at most (`scf.max_iter`).
    pub(crate) fn max_iter(&self) -> usize {
        self.request.scf.max_iter()
    }

    /// The SCF's initial guess (`scf.guess`).
    pub(crate) fn guess(&self) -> Guess {
        self.request.scf.guess()
    }

    /// What a Hessian's analysis computes (`freq`; [`CalcOptions::freq_options`]).
    pub(crate) fn freq_options(&self) -> linus_vib::FrequencyOptions {
        self.request.freq_options()
    }

    /// The products of the zero-mode check before open-shell Hessians
    /// (`scf.stability_hessian_check`).
    pub(crate) fn hessian_check(&self) -> usize {
        self.request.scf.stability_hessian_check()
    }

    // ---- responses and the hardware

    /// The response equations' settings (`response`).
    pub(crate) fn response(&self) -> &ResponseSettings {
        &self.request.response
    }

    /// The Hessian's CPHF/CPKS tolerance as set, with the accuracy target's
    /// ([`CalcOptions::response_tol`]; None: the default).
    pub(crate) fn response_tol(&self) -> Option<f64> {
        self.request.response_tol()
    }

    /// The accuracy targets of the requests (`accuracy`; a session request's own replace them
    /// for that request, [`Plan::set_targets`]).
    pub(crate) fn targets(&self) -> crate::driver::accuracy::Targets {
        self.request.accuracy.targets()
    }

    /// Replace the accuracy targets (a session request's), returning the ones they replace.
    pub(crate) fn set_targets(
        &mut self,
        t: crate::driver::accuracy::Targets,
    ) -> crate::driver::accuracy::Targets {
        let old = self.targets();
        self.request.accuracy = crate::driver::options::AccuracySettings::of(t);
        old
    }

    /// The backend (`backend`).
    pub(crate) fn backend(&self) -> &BackendSettings {
        &self.request.backend
    }

    /// Whether the SCF's nuclear attraction V of `charges` point charges over `kept_pairs` shell
    /// pairs (with primitives kept) goes to the device beside a device J/K's setup, and why
    /// (`backend.nuclear_attraction`; auto: the device from [`VNUC_DEVICE_WORK`] pairs x charges).
    pub(crate) fn nuclear_attraction_on_device(
        &self,
        kept_pairs: usize,
        charges: usize,
    ) -> (bool, String) {
        let work = kept_pairs as f64 * charges as f64;
        let sizes = format!("{kept_pairs} pairs x {charges} charges = {work:.2e}");
        match self.backend().nuclear_attraction() {
            NuclearAttractionPlace::Gpu => {
                (true, format!("backend.nuclear_attraction gpu; {sizes}"))
            }
            NuclearAttractionPlace::Cpu => {
                (false, format!("backend.nuclear_attraction cpu; {sizes}"))
            }
            NuclearAttractionPlace::Auto if work >= VNUC_DEVICE_WORK => {
                (true, format!("{sizes} >= {VNUC_DEVICE_WORK:.0e}"))
            }
            NuclearAttractionPlace::Auto => (
                false,
                format!("{sizes} < {VNUC_DEVICE_WORK:.0e}: the host's is as quick"),
            ),
        }
    }
}

/// The work (kept shell pairs x point charges) from which `backend.nuclear_attraction` auto puts
/// the SCF's nuclear attraction on the device ([`Plan::nuclear_attraction_on_device`]): about a
/// second of the host's on 16 cores (ubiquitin/def2-SVP: 2.8 M pairs x 1231 nuclei, 15.7 s on 16
/// Zen 5 cores); u1an39/def2-TZVP (1.8e6) and the validation's molecules stay on the host.
pub(crate) const VNUC_DEVICE_WORK: f64 = 2e8;

impl Plan {
    /// Where the kernel family `k` runs for `method` and these settings, with a device open or
    /// not (None: the method has no such kernels, e.g. XC for Hartree-Fock), before any setup:
    /// the rules of `crate::driver::backend`'s module docs.
    fn place(&self, k: Family, method: &MethodInfo, device: bool) -> Option<Placement> {
        let applies = match k {
            Family::Xc | Family::GradientXc | Family::ResponseXc | Family::HessianXc => {
                method.is_dft()
            }
            Family::Vv10 => method.vv10,
            Family::ResponseJk => self.jk().has_second_derivatives(),
            Family::Jk | Family::GradientJk | Family::HessianJk | Family::ScfLoop => true,
            Family::Pcm => self.solvent().is_some(),
        };
        if !applies {
            return None;
        }
        if !device {
            return Some(Placement::Cpu(None));
        }
        let cpu = |why: &str| Some(Placement::Cpu(Some(why.to_string())));
        let no_exact = "jk exact: the four-center second derivatives and the response J/K have \
             no device kernels (jk df has them)";
        let no_snk =
            "jk rij_snk: the seminumerical exchange has no device kernels (jk df has them)";
        let no_cgk = "jk rij_cgk: compensated grid-K's derivatives have no device kernels yet";
        match k {
            Family::Jk => match self.jk() {
                JkMethod::Exact => self.exact_on_device(),
                JkMethod::RijSnk { .. } => cpu(no_snk),
                JkMethod::RijCgk { .. } if self.solvent_df_pcm() => cpu(
                    "solvent.df: the density-fitted PCM's terms ride on the CPU's density-fitted \
                     Coulomb build",
                ),
                JkMethod::RijCgk { .. } => Some(Placement::Device),
                JkMethod::Df { .. } if self.solvent_df_pcm() => cpu(
                    "solvent.df: the density-fitted PCM's terms ride on the CPU's density-fitted \
                     Coulomb build (without it the J/K runs on the device)",
                ),
                JkMethod::Df { .. } => Some(Placement::Device),
            },
            Family::GradientJk | Family::HessianJk => match self.jk() {
                JkMethod::Exact if k == Family::GradientJk => self.exact_gradient_on_device(),
                JkMethod::Exact => cpu(no_exact),
                JkMethod::RijSnk { .. } => cpu(no_snk),
                JkMethod::RijCgk { .. } => cpu(no_cgk),
                JkMethod::Df { .. } => match (&self.uncovered, &self.hessian_jk_memory) {
                    (Some(why), _) => cpu(why),
                    (None, Some(why)) if k == Family::HessianJk => cpu(why),
                    _ => Some(Placement::Device),
                },
            },
            Family::Xc
            | Family::GradientXc
            | Family::ResponseXc
            | Family::HessianXc
            | Family::Vv10 => Some(Placement::Device),
            Family::Pcm if self.solvent_df_pcm() => cpu(
                "solvent.df: the density-fitted PCM rides on the CPU's density-fitted \
                     Coulomb build",
            ),
            Family::Pcm => Some(Placement::Device),
            Family::ResponseJk => match (self.jk(), &self.response_jk_memory) {
                (JkMethod::Df { .. }, Some(why)) => cpu(why),
                (JkMethod::Df { .. }, None) => Some(Placement::Device),
                _ => cpu(no_exact),
            },
            Family::ScfLoop => {
                let algo = &self.algo;
                if self.backend().scf_loop() == ScfLoop::Host {
                    Some(Placement::Cpu(None))
                } else if self.place(Family::Jk, method, device) != Some(Placement::Device) {
                    cpu("the device loop needs the SCF's J/K on the device")
                } else if algo.adiis || algo.soscf || algo.damping > 0.0 {
                    cpu("scf.adiis, scf.soscf and scf.damping run on the host loop")
                } else {
                    Some(Placement::Device)
                }
            }
        }
    }

    /// Where the SCF's `jk: exact` runs with a device open: the integral-direct J/K on the
    /// device (`linus_gpu::direct`: J by the Hermite J-engine, K by the CPU's screened quartets),
    /// global and range-separated hybrids, with or without an implicit solvent (the PCM's exact
    /// SCF terms beside it); its gradient: [`Self::exact_gradient_on_device`]. It is chosen
    /// explicitly (`jk: exact`), or for the default J/K where DF cannot run (`switch_to_exact`,
    /// `crate::driver::needs::decide_switch`),
    /// never instead of `jk: df` (docs/internal/h2/direct-k.md: the evidence an automatic switch
    /// needs). Where its kernels do not cover the basis (`linus_gpu::direct::covers`: orbital
    /// l > 3, Cartesian d or f), on the CPU with the reason; also where the session's device
    /// memory does not hold its engine and the host loop's build beside the other engines'
    /// reserve ([`Self::exact_memory`], before any setup). Its setup and its fit before the first
    /// iteration still decline (recorded) where the device runs short then.
    fn exact_on_device(&self) -> Option<Placement> {
        let cpu = |why: &str| Some(Placement::Cpu(Some(why.to_string())));
        if let Some(why) = &self.exact_uncovered.scf {
            return cpu(&format!("jk exact: {why}"));
        }
        if self.exact_storage() == ExactStorage::Incore {
            cpu("jk.exact_storage incore: the in-memory four-center tensor is the CPU's")
        } else if let Some(why) = &self.exact_memory {
            cpu(&format!("jk exact: {why}"))
        } else {
            // an implicit solvent's terms are the PCM's own (its exact SCF terms: jk exact has
            // no DF fit for the predicted mode's Coulomb hook, so the mode resolves to exact)
            Some(Placement::Device)
        }
    }

    /// Where `jk: exact`'s gradient (its two-electron term) runs with a device open: where the
    /// SCF's J/K would ([`Self::exact_on_device`]: HF, pure, global and range-separated hybrids,
    /// with or without an implicit solvent, whose gradient is the PCM's own term), except a basis
    /// the gradient's kernels do not cover where the SCF's do (`linus_gpu::direct::covers_gradient`;
    /// today both cover s-f): on the CPU with the reason (the SCF's J/K on the device all the same).
    fn exact_gradient_on_device(&self) -> Option<Placement> {
        match (self.exact_on_device(), &self.exact_uncovered.gradient) {
            (Some(Placement::Device), Some(why)) => {
                Some(Placement::Cpu(Some(format!("jk exact's gradient: {why}"))))
            }
            (p, _) => p,
        }
    }

    /// The solvent's SCF terms are the density-fitted PCM's (`solvent.df`), which ride on
    /// the CPU's density-fitted Coulomb build.
    fn solvent_df_pcm(&self) -> bool {
        self.solvent().is_some_and(|so| {
            crate::solvent::resolve_scf_mode(so, self.jk())
                .is_ok_and(|m| m == linus_solvent::PcmScfMode::Df)
        })
    }
}

/// The auxiliary basis of a two-level response's iteration J/K ([`IterPlan`]; None: one level)
/// for a main response J/K in single precision or not (`single`), with the exchange work per
/// density `work` and the wK operator `op`, by `response.iteration_aux` (`iter_aux`, module docs
/// of [`iteration_plan`]): "main" or a basis set's name.
pub fn iteration_aux(
    single: bool,
    work: f64,
    op: Option<Operator>,
    iter_aux: &str,
) -> Option<String> {
    // range-separated hybrids in single precision: iterations with the symmetric RI of the
    // exchange operator (half the exchange work of wK)
    let sym = single && op.is_some_and(|op| sym_op_usable(&op));
    let key = crate::driver::options::norm_key(iter_aux);
    let name: String = match key.as_str() {
        "auto" if single && work > TWO_LEVEL_WORK => ITER_AUX_DEFAULT.into(),
        "auto" if sym => "main".into(),
        "auto" => return None,
        "none" | "main" => key.clone(),
        _ => iter_aux.trim().to_string(),
    };
    (name != "none").then_some(name)
}

#[cfg(test)]
mod tests {
    use crate::driver::{CalcOptions, Session};
    use crate::Structure;
    use serde_json::json;
    use std::path::{Path, PathBuf};

    fn mol() -> Structure {
        Structure::from_xyz_str(
            "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
            0,
            1,
        )
        .unwrap()
    }

    fn water(o: CalcOptions) -> Session {
        Session::new(mol(), o).unwrap()
    }

    /// IN5's F2: a given preset looser than the calctype's default warns (`tight` on a
    /// gradient: e_tol 1e-8 and g_tol 5e-7 against 1e-9 and 1e-7); one as tight, or a threshold
    /// the user set, does not.
    #[test]
    fn looser_preset_warns() {
        use crate::driver::Purpose;
        let calc = |scf: serde_json::Value| {
            water(CalcOptions::from_json(json!({"basis": "sto-3g", "scf": scf})).unwrap())
        };
        let c = calc(json!({"convergence": "tight"}));
        let w =
            c.cx.plan
                .convergence_warning(Purpose::Gradient)
                .expect("a warning");
        assert_eq!(
            (w.code, w.path),
            ("convergence_looser_than_default", "scf.convergence")
        );
        assert!(w.message.contains("e_tol 1e-8 against 1e-9") && w.message.contains("g_tol 5e-7"));
        assert!(c.cx.plan.convergence_warning(Purpose::Energy).is_none());
        let c = calc(json!({"convergence": "tight", "e_tol": 1e-8, "g_tol": 5e-7}));
        assert!(c.cx.plan.convergence_warning(Purpose::Gradient).is_none());
        let c = calc(json!({"convergence": "verytight"}));
        assert!(c.cx.plan.convergence_warning(Purpose::Gradient).is_none());
        let w =
            c.cx.plan
                .convergence_warning(Purpose::Hessian)
                .expect("a warning");
        assert!(w.message.contains("g_tol 1e-8 against 1e-9") && !w.message.contains("e_tol 1e"));
        assert!(calc(json!({}))
            .cx
            .plan
            .convergence_warning(Purpose::Hessian)
            .is_none());
    }

    /// Every `.rs` file under `dir`.
    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }

    /// The source of a file without its `#[cfg(test)]` module (the tests build settings to
    /// make sessions; they do not read a session's).
    fn non_test(src: &str) -> &str {
        src.find("#[cfg(test)]\nmod tests")
            .map_or(src, |i| &src[..i])
    }

    /// D41's table names every setting: each path of the default settings (and of their object
    /// forms) has a row (none is `not a setting`), so the table cannot fall behind the settings.
    #[test]
    fn the_table_names_every_setting() {
        use crate::driver::options::CalcOptions;
        use crate::driver::settings::CalcTypes;
        let c = water(CalcOptions {
            method: Some("b3lyp".into()),
            basis: Some("sto-3g".into()),
            ..Default::default()
        });
        let applies = c.cx.settings_applies(CalcTypes::ALL, false);
        let mut missing = Vec::new();
        for m in crate::driver::schema::table().settings.iter() {
            let path = m.path.to_string();
            if let super::settings::Applies::No(why) = applies(&path) {
                if why.ends_with("is not a setting") {
                    missing.push(path);
                }
            }
        }
        assert!(
            missing.is_empty(),
            "settings without a row in D41's table: {missing:?}"
        );
    }

    /// D41's errors before any work: a setting no calculation reads (`no_effect`), one only an
    /// undeclared calctype reads (`not_applicable`), and contingent ones passing.
    #[test]
    fn settings_that_cannot_take_effect_are_input_errors() {
        use crate::driver::options::CalcOptions;
        use crate::driver::report::CalcType;
        use crate::driver::settings::CalcTypes;
        use crate::driver::LinusError;
        let req = |v: serde_json::Value| CalcOptions::from_json(v).unwrap();
        let code = |e: LinusError| match e {
            LinusError::Setting { code, path, .. } => (code, path),
            e => panic!("not a setting error: {e}"),
        };
        // the grid of Hartree-Fock, the four-center screening of jk df: no effect anywhere
        let e = Session::new(mol(), req(json!({"method": "hf", "grid": "pyscf:4"})))
            .err()
            .unwrap();
        assert_eq!(code(e), ("no_effect", "grid.xc".to_string()));
        let e = Session::new(
            mol(),
            req(json!({"method": "pbe", "jk": {"kind": "df", "screening": 1e-10}})),
        )
        .err()
        .unwrap();
        assert_eq!(code(e), ("no_effect", "jk.screening".to_string()));
        // the response's settings: fine for a session (all calctypes), not for an energy's
        let mut c = Session::new(
            mol(),
            req(json!({"method": "pbe", "response": {"tol": 1e-8}})),
        )
        .unwrap();
        let e = c
            .declare(CalcTypes::of(CalcType::Energy, false))
            .err()
            .unwrap();
        assert_eq!(code(e), ("not_applicable", "response.tol".to_string()));
        // contingent settings pass (the level shift: while the gradient is large)
        let mut c = Session::new(
            mol(),
            req(json!({"method": "pbe", "scf": {"level_shift": 0.5}})),
        )
        .unwrap();
        c.declare(CalcTypes::of(CalcType::Energy, false)).unwrap();
        // a calculation outside the declared calctypes
        assert!(c.run(CalcType::Gradient).unwrap_err().is_input());
        // Rust settings: given is what differs from the defaults
        let o = CalcOptions {
            method: Some("hf".into()),
            grid: crate::driver::options::GridSettings {
                xc: Some(crate::driver::GridChoice::Pyscf { level: 4 }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(code(Session::new(mol(), o).err().unwrap()).1, "grid.xc");
        // where V is computed with the CPU's J/K: no effect
        let e = Session::new(
            mol(),
            req(json!({"backend": {"nuclear_attraction": "cpu"}})),
        )
        .err()
        .unwrap();
        assert_eq!(
            code(e),
            ("no_effect", "backend.nuclear_attraction".to_string())
        );
    }

    /// Where the SCF's nuclear attraction goes beside a device J/K: the setting, else from
    /// VNUC_DEVICE_WORK kept pairs x point charges on.
    #[test]
    fn the_nuclear_attraction_rule() {
        let plan =
            |v: serde_json::Value| super::Plan::new(CalcOptions::from_json(v).unwrap()).unwrap();
        let auto = plan(json!({}));
        assert!(!auto.nuclear_attraction_on_device(1_999_999, 100).0);
        let (on, why) = auto.nuclear_attraction_on_device(2_000_000, 100);
        assert!(on && why.contains(">= 2e8"), "{why}");
        let gpu = plan(json!({"backend": {"kind": "auto", "nuclear_attraction": "gpu"}}));
        assert!(gpu.nuclear_attraction_on_device(10, 3).0);
        let cpu = plan(json!({"backend": {"kind": "auto", "nuclear_attraction": "cpu"}}));
        assert!(!cpu.nuclear_attraction_on_device(10_000_000, 1000).0);
    }

    /// Device settings take effect where their kernels run (D41): `backend.nuclear_attraction`
    /// beside a device J/K's setup, or for a gradient's V gradient on any device; the
    /// arithmetic by its value: native FP64 and FP32 off wherever a device is open,
    /// `precision.fp64: emulated` only where a family can emulate (not `jk: exact`'s J/K), and
    /// `precision.fp32: on` only where a family has an FP32 path; `auto` resolves to native where
    /// nothing emulable ran.
    #[test]
    fn device_settings_apply_where_their_kernels_run() {
        use super::settings::{applies, auto_fp64, Applies, CalcTypes, Scope};
        use crate::driver::backend::Family;
        use crate::driver::report::CalcType;
        use crate::driver::{JkMethod, MethodInfo};
        let df = JkMethod::Df {
            aux: crate::driver::options::AuxBasis::Auto,
        };
        let energy = CalcTypes::of(CalcType::Energy, false);
        let gradient = CalcTypes::of(CalcType::Gradient, false);
        let at = |path: &str,
                  v: serde_json::Value,
                  jk: &JkMethod,
                  device: bool,
                  on: &[Family],
                  calctypes| {
            let o = CalcOptions::from_json(v).unwrap();
            let method = MethodInfo::resolve(&o).unwrap();
            let on_device = |k: Family| on.contains(&k);
            applies(
                path,
                &Scope {
                    opts: &o,
                    jk,
                    method: &method,
                    calctypes,
                    open_shell: false,
                    device,
                    on_device: &on_device,
                },
            ) == Applies::Used
        };
        let b3lyp = || json!({"method": "b3lyp"});
        let na = "backend.nuclear_attraction";
        assert!(!at(na, b3lyp(), &df, false, &[], gradient));
        assert!(at(na, b3lyp(), &df, true, &[Family::Jk], energy));
        // the J/K on the CPU (rij_snk, exact incore, solvent.df): a gradient's V gradient only
        assert!(!at(na, b3lyp(), &JkMethod::Exact, true, &[], energy));
        assert!(at(na, b3lyp(), &JkMethod::Exact, true, &[], gradient));
        // precision.fp64: native (the shorthand "fp64") wherever a device runs; emulated only
        // where a family can emulate
        let fp64 = "precision.fp64";
        let native = || json!({"method": "b3lyp", "precision": "fp64"});
        let emulated = || json!({"method": "b3lyp", "precision": {"fp64": "emulated"}});
        assert!(!at(fp64, native(), &df, false, &[], energy));
        assert!(at(
            fp64,
            native(),
            &JkMethod::Exact,
            true,
            &[Family::Jk],
            energy
        ));
        assert!(at(fp64, emulated(), &df, true, &[Family::Jk], energy));
        assert!(!at(
            fp64,
            emulated(),
            &JkMethod::Exact,
            true,
            &[Family::Jk],
            energy
        ));
        let hess = CalcTypes::of(CalcType::Hessian, false);
        assert!(at(
            fp64,
            emulated(),
            &JkMethod::Exact,
            true,
            &[Family::Jk, Family::HessianJk],
            hess
        ));
        // precision.fp32: off wherever a device runs; on only where a family has an FP32 path
        let fp32 = "precision.fp32";
        let off = json!({"method": "hf", "precision": "fp64"});
        assert!(at(fp32, off, &JkMethod::Exact, true, &[Family::Jk], energy));
        let on = |m: &str| json!({"method": m, "precision": {"fp32": "on"}});
        assert!(!at(
            fp32,
            on("hf"),
            &JkMethod::Exact,
            true,
            &[Family::Jk],
            gradient
        ));
        assert!(!at(
            fp32,
            on("b3lyp"),
            &JkMethod::Exact,
            true,
            &[Family::Jk, Family::Xc],
            energy
        ));
        assert!(at(
            fp32,
            on("b3lyp"),
            &JkMethod::Exact,
            true,
            &[Family::Jk, Family::GradientXc],
            gradient
        ));
        // auto resolves to what ran
        assert_eq!(auto_fp64("emulated", true), ("emulated", None));
        assert_eq!(auto_fp64("native", false), ("native", None));
        let (v, why) = auto_fp64("emulated", false);
        assert_eq!(v, "native");
        assert!(why.unwrap().contains("no FP64 emulation on the device"));
    }

    /// The SCF's and the gradient's nuclear-attraction rules count the same kept pairs: the pair
    /// set's primitive screen does not depend on its derivative order.
    #[test]
    fn the_v_rules_count_the_same_pairs() {
        use linus_ints::{DerivOrder, PairOptions, PairSet};
        let s = water(CalcOptions::from_json(json!({"basis": "def2-svp"})).unwrap());
        let kept = |o: DerivOrder| {
            let p = PairSet::build(&s.cx.basis, PairOptions::with_order(o));
            (0..p.len()).filter(|&k| p.pair(k).nprim > 0).count()
        };
        assert_eq!(kept(DerivOrder::Zero), kept(DerivOrder::One));
    }

    /// `jk: exact` with a device: the SCF's J/K and the gradient's two-electron term (the
    /// derivative passes of `linus_gpu::direct::grad`) on the device, range-separated hybrids and
    /// an implicit solvent too, except with `jk.exact_storage: "incore"` or a basis its kernels do
    /// not cover, each on the CPU with its reason (placements decided before any setup); the
    /// Hessian's terms stay on the CPU.
    #[test]
    fn the_exact_placements() {
        use crate::driver::backend::{ExactUncovered, Family, Placement};
        let place_of = |k: Family, v: serde_json::Value, exact_uncovered: Option<&str>| {
            let plan = super::Plan::new(CalcOptions::from_json(v).unwrap()).unwrap();
            let method = crate::driver::MethodInfo::resolve(&plan.request).unwrap();
            let mut plan = plan;
            // what the SCF's kernels do not cover, the gradient's do not either
            // (`linus_gpu::direct::covers_gradient` asks `covers` first)
            let why = exact_uncovered.map(String::from);
            plan.exact_uncovered = ExactUncovered {
                scf: why.clone(),
                gradient: why,
            };
            plan.place(k, &method, true)
        };
        let on_cpu = |p: Option<Placement>, why: &str| match p {
            Some(Placement::Cpu(Some(r))) => assert!(r.contains(why), "{r}"),
            p => panic!("{p:?}"),
        };
        for k in [Family::Jk, Family::GradientJk] {
            let place = |v: serde_json::Value, u: Option<&str>| place_of(k, v, u);
            let base = json!({"method": "b3lyp", "jk": "exact"});
            assert_eq!(place(base.clone(), None), Some(Placement::Device));
            on_cpu(
                place(
                    json!({"method": "b3lyp", "jk": {"kind": "exact", "exact_storage": "incore"}}),
                    None,
                ),
                "incore",
            );
            for rsh in ["wb97x-d3bj", "wb97m-v", "cam-b3lyp"] {
                let v = json!({"method": rsh, "jk": "exact"});
                assert_eq!(place(v, None), Some(Placement::Device), "{rsh}");
            }
            for v in [
                json!({"method": "b3lyp", "jk": "exact", "solvent": "water"}),
                json!({"method": "wb97x-d3bj", "jk": "exact", "solvent": "water"}),
            ] {
                assert_eq!(place(v.clone(), None), Some(Placement::Device), "{v}");
            }
            on_cpu(place(base, Some("orbital l <= 2")), "orbital l <= 2");
        }
        for m in ["hf", "pbe"] {
            let o = json!({"method": m, "jk": "exact"});
            assert_eq!(
                place_of(Family::GradientJk, o, None),
                Some(Placement::Device),
                "{m}"
            );
        }
        on_cpu(
            place_of(
                Family::HessianJk,
                json!({"method": "b3lyp", "jk": "exact"}),
                None,
            ),
            "second derivatives",
        );
    }

    /// A basis the SCF's `jk: exact` kernels cover and the gradient's do not (f shells:
    /// `linus_gpu::direct::covers` and `covers_gradient`): the SCF's J/K, the device loop and
    /// the gradient's XC on the device, the gradient's two-electron term on the CPU with the
    /// coverage's reason, whether `jk: exact` was set or the default J/K switched to it
    /// (`Plan::switch_to_exact`, which places by the coverage `Plan::cover` took for `jk: df`).
    /// Without a gradient-only gap the gradient follows the SCF to the device.
    #[test]
    fn the_exact_gradient_coverage() {
        use crate::driver::backend::{Device, ExactUncovered, Family, Placement};
        use crate::driver::JkMethod;
        let device = Device::for_test(130 << 30);
        // a gap of the gradient's kernels alone (as before the f-shell derivative kernels)
        let f_gap =
            "the integral-direct gradient's kernels have orbital l <= 2, the basis has l = 3";
        let covered = |gradient: Option<&str>| ExactUncovered {
            scf: None,
            gradient: gradient.map(String::from),
        };
        // the plan as the session makes it: decide with the device, then cover, then (jk unset)
        // the switch
        let plan_of = |v: serde_json::Value, cover: ExactUncovered, switch: bool| {
            let mut plan = super::Plan::new(CalcOptions::from_json(v).unwrap()).unwrap();
            let method = crate::driver::MethodInfo::resolve(&plan.request).unwrap();
            plan.decide(&method, Some(&device));
            plan.cover(&method, None, cover);
            if switch {
                let df = linus_base::error::MemoryNeed::default();
                plan.switch_to_exact(&method, "auto: a test".into(), df);
                assert_eq!(plan.jk_switch(), Some("auto: a test"));
            }
            plan
        };
        let gradient_on_cpu = |plan: &super::Plan| match plan.placement(Family::GradientJk) {
            Some(Placement::Cpu(Some(r))) => {
                assert!(
                    r.starts_with("jk exact's gradient: ") && r.contains(f_gap),
                    "{r}"
                )
            }
            p => panic!("{p:?}"),
        };
        for (v, switch) in [
            (
                json!({"method": "b3lyp", "basis": "def2-tzvp", "jk": "exact"}),
                false,
            ),
            (json!({"method": "b3lyp", "basis": "def2-tzvp"}), true),
            (
                json!({"method": "hf", "basis": "def2-tzvp", "jk": "exact"}),
                false,
            ),
        ] {
            let plan = plan_of(v.clone(), covered(Some(f_gap)), switch);
            assert!(matches!(plan.jk(), JkMethod::Exact), "{v}");
            for k in [Family::Jk, Family::ScfLoop, Family::GradientXc] {
                if k == Family::GradientXc && v["method"] == "hf" {
                    continue;
                }
                assert_eq!(plan.placement(k), Some(Placement::Device), "{v}: {k:?}");
            }
            gradient_on_cpu(&plan);
            // the same plan without the gradient's gap: the gradient on the device
            let plan = plan_of(v.clone(), covered(None), switch);
            assert_eq!(
                plan.placement(Family::GradientJk),
                Some(Placement::Device),
                "{v}"
            );
        }
        // the SCF's gap: everything of jk exact on the CPU with the SCF's reason
        let gap = "the integral-direct J/K's kernels have orbital l <= 3, the basis has l = 4";
        let plan = plan_of(
            json!({"method": "b3lyp", "basis": "def2-qzvp", "jk": "exact"}),
            ExactUncovered {
                scf: Some(gap.into()),
                gradient: Some(gap.into()),
            },
            false,
        );
        for k in [Family::Jk, Family::GradientJk] {
            match plan.placement(k) {
                Some(Placement::Cpu(Some(r))) => assert_eq!(r, format!("jk exact: {gap}")),
                p => panic!("{k:?}: {p:?}"),
            }
        }
        // a range-separated hybrid on an f basis: the coverage's reason first
        let plan = plan_of(
            json!({"method": "wb97x-d3bj", "basis": "def2-tzvp", "jk": "exact"}),
            covered(Some(f_gap)),
            false,
        );
        gradient_on_cpu(&plan);
    }

    /// D41's table checked by effect: for each case and every setting the table marks used or
    /// not applicable (resources, outputs and contingent ones aside), an alternative value. Not
    /// applicable: the result and the record are bitwise unchanged (nothing reads it in effect);
    /// used: something changes (energy, gradient or Hessian bits, iterations, Fock builds, the
    /// record). A setting in neither column fails the test, so the table cannot drift from the
    /// code silently.
    #[test]
    fn settings_applicability_checked_by_effect() {
        use super::settings::{Applies, CalcTypes};
        use crate::driver::report::CalcType;
        use serde_json::Value;
        let alternatives: Vec<(&str, Value)> = vec![
            ("grid.xc", json!("pyscf:2")),
            ("grid.nlc", json!("linus:1")),
            ("grid.response", json!(false)),
            ("jk.screening", json!(1e-8)),
            ("jk.aux", json!("def2-svp-rifit|def2-universal-jkfit")),
            ("jk.k_grid", json!("cosx:1")),
            ("jk.exact_storage", json!("incore")),
            ("jk.df_storage", json!("f32")),
            ("jk.df_long_range", json!("one_sided")),
            ("scf.convergence", json!("loose")),
            ("scf.e_tol", json!(1e-5)),
            ("scf.g_tol", json!(1e-3)),
            ("scf.max_iter", json!(5)),
            ("scf.guess", json!("core")),
            ("scf.lindep", json!(0.5)),
            ("scf.diis_space", json!(2)),
            ("scf.diis_start", json!(5)),
            ("scf.diis_drop", json!("oldest")),
            ("scf.diis_unpin", json!(1.0)),
            ("scf.damping", json!(0.4)),
            ("scf.adiis", json!(true)),
            ("scf.soscf", json!(true)),
            ("jk.incremental", json!(false)),
            ("jk.incremental_reset", json!(1)),
            ("scf.stability", json!("always")),
            ("scf.stability_probe", json!(0)),
            ("scf.stability_closed_probe", json!(0)),
            ("response.tol", json!(0.1)),
            ("response.field_tol", json!(1e-2)),
            ("precision.response", json!("fp32")),
            ("response.iteration_aux", json!("main")),
            ("grid.kernel", json!("linus:2")),
            ("scf.stability_hessian_check", json!(0)),
            ("precision.fp64", json!("native")),
            ("precision.fp32", json!("off")),
            ("backend.scf_loop", json!("host")),
            ("backend.nuclear_attraction", json!("cpu")),
        ];
        let water = |charge: i32, mult: u32| {
            Structure::from_xyz_str(
                "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
                charge,
                mult,
            )
            .unwrap()
        };
        // what a run computed and recorded (its settings echo and timings aside)
        let summary = |c: &mut Session, calc: CalcType| -> Option<Value> {
            let r = c.run(calc).ok()?;
            let mut v = r.to_json();
            let m = v.as_object_mut()?;
            for k in ["options", "timings", "resources"] {
                m.remove(k);
            }
            if let Some(res) = m.get_mut("resolved").and_then(|x| x.as_object_mut()) {
                res.remove("settings");
                res.remove("reasons");
                res.remove("declared_calctypes");
                // which given settings took effect: the echo of the setting under test
                if let Some(rec) = res.get_mut("record").and_then(|x| x.as_object_mut()) {
                    rec.remove("settings_applied");
                }
            }
            if let Some(scf) = m.get_mut("scf").and_then(|x| x.as_object_mut()) {
                scf.remove("history");
            }
            // wall times (the probes' `seconds`, ...)
            fn strip(v: &mut Value) {
                match v {
                    Value::Object(m) => {
                        m.retain(|k, _| {
                            !(k == "seconds"
                                || k == "available_gib"
                                || k.starts_with("time")
                                || k.starts_with("wall"))
                        });
                        m.values_mut().for_each(strip);
                    }
                    Value::Array(a) => a.iter_mut().for_each(strip),
                    _ => {}
                }
            }
            strip(&mut v);
            Some(v)
        };
        let cases = [
            ("hf", "exact", (0, 1), CalcType::Gradient, false),
            ("pbe", "df", (0, 1), CalcType::Gradient, false),
            ("b3lyp", "df", (1, 2), CalcType::Energy, false),
            ("b3lyp", "df", (0, 1), CalcType::Hessian, true),
            ("wb97x", "rij_snk", (0, 1), CalcType::Energy, false),
        ];
        let mut findings = Vec::new();
        for (method, jk, (charge, mult), calc, ir) in &cases {
            let mut base_req = json!({"method": method, "basis": "sto-3g", "jk": jk, "threads": 2, "memory_gib": 4});
            if *ir {
                base_req["freq"] = json!({"ir": true});
            }
            let mut base_c = Session::new(
                water(*charge, *mult),
                CalcOptions::from_json(base_req.clone()).unwrap(),
            )
            .unwrap();
            let base = summary(&mut base_c, *calc).expect("the base run");
            let open = *mult > 1;
            let applies = base_c.cx.settings_applies(CalcTypes::of(*calc, *ir), open);
            for (path, alt) in &alternatives {
                let a = applies(path);
                if matches!(a, Applies::Contingent(_)) {
                    continue;
                }
                let mut req = base_req.clone();
                match path.split_once('.') {
                    Some((g, k)) => {
                        let m = req.as_object_mut().unwrap();
                        let e = m.entry(g.to_string()).or_insert_with(|| json!({}));
                        if !e.is_object() {
                            *e = json!({"kind": e.clone()});
                        }
                        e.as_object_mut()
                            .unwrap()
                            .insert(k.to_string(), alt.clone());
                    }
                    None => {
                        req[*path] = alt.clone();
                    }
                }
                let Ok(o) = CalcOptions::from_json(req) else {
                    // a setting the J/K method's form cannot even hold (jk.aux of jk exact)
                    if a == Applies::Used {
                        findings.push(format!(
                            "{method} {jk}: {path} = {alt}: not a valid value here"
                        ));
                    }
                    continue;
                };
                let got = Session::new_unchecked(water(*charge, *mult), o)
                    .ok()
                    .and_then(|mut c| summary(&mut c, *calc));
                // a setting the run refuses (jk.exact_storage with jk df) takes no effect either
                let changed = got.as_ref().is_some_and(|g| g != &base);
                let changed = changed || (got.is_none() && a == Applies::Used);
                match (&a, changed) {
                    (Applies::Used, false) => {
                        findings.push(format!("{method} {jk} {}: {path} = {alt}: used, but nothing changed", calc.name()))
                    }
                    (Applies::No(why), true) => findings.push(format!(
                        "{method} {jk} {}: {path} = {alt}: not applicable ({why}), but the result changed",
                        calc.name()
                    )),
                    _ => {}
                }
            }
        }
        assert!(
            findings.is_empty(),
            "D41's table against the code:\n{}",
            findings.join("\n")
        );
    }

    /// The plan is the one reader of a session's settings: no file outside it asks for the
    /// request (but the settings echo of the report and `Session::opts`), and the functions
    /// outside it that take the whole settings are the resolvers the plan calls.
    #[test]
    fn plan_is_the_only_reader() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        sources(&root, &mut files);
        // the request's echo, once each: the report's `options` and `Session::opts`
        let echo = ["driver/report.rs", "driver/mod.rs"];
        // the resolvers of the plan, which take the whole settings, and the echo, where they are
        let resolvers = [
            ("driver/mod.rs", "pub fn resolve(opts: &CalcOptions)"),
            ("driver/mod.rs", "pub fn opts(&self) -> &CalcOptions"),
            ("dispersion.rs", "opts: &CalcOptions,"),
            ("solvent/scf.rs", "opts: &crate::driver::CalcOptions,"),
            (
                "derivatives/capabilities.rs",
                "pub fn check(req: Request, method: &MethodInfo, opts: &CalcOptions)",
            ),
        ];
        let mut bad = Vec::new();
        for f in &files {
            let rel = f
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            // the test-only modules (the method crates' whole-calculation tests, the solvent's)
            // build their settings as any caller does
            if rel.starts_with("driver/plan/")
                || rel == "driver/options.rs"
                || rel.starts_with("tests/")
                || rel == "solvent/tests.rs"
            {
                continue;
            }
            let full = std::fs::read_to_string(f).unwrap();
            let src = non_test(&full);
            let asks = src.matches(".request()").count();
            if asks > usize::from(echo.contains(&rel.as_str())) {
                bad.push(format!("{rel}: asks for the request {asks} times"));
            }
            for (i, line) in src.lines().enumerate() {
                let l = line.trim_start();
                if l.starts_with("//") {
                    continue;
                }
                let takes_all =
                    line.contains("&CalcOptions") || line.contains("&crate::driver::CalcOptions");
                if takes_all
                    && !resolvers
                        .iter()
                        .any(|(r, sig)| *r == rel && line.contains(sig))
                {
                    bad.push(format!("{rel}:{}: takes the whole settings: {l}", i + 1));
                }
            }
            // the resolvers are called from the plan only (and `MethodInfo::resolve` from its tests)
            for call in [
                "MethodInfo::resolve(",
                "solvent::validate(",
                "capabilities::check(",
            ] {
                if src.contains(call) {
                    bad.push(format!("{rel}: calls the plan's resolver {call}"));
                }
            }
        }
        assert!(
            bad.is_empty(),
            "settings read outside the plan:\n{}",
            bad.join("\n")
        );
    }
}
