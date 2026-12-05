//! Errors of a calculation ([`LinusError`]), the SCF failure they carry ([`ScfFailure`]), where a
//! calculation stopped on request ([`Stopped`]) and the did-you-mean hints of their messages (unknown functionals; the basis set and solvent names
//! use the same [`did_you_mean`] from the basis set library, `linus_ints::basis`).

use crate::convergence::{Convergence, GradNorm};
use linus_core::ErrorKind;
use linus_ints::basis::BasisError;

pub use linus_ints::basis::{did_you_mean, edit_distance};

/// Errors of a calculation, with one vocabulary of kinds across the front ends
/// ([`LinusError::kind`], linus-core's `ErrorKind`: input, basis, convergence, unsupported,
/// resource, backend, numerical, internal, stopped): the CLI's `error_kind` (exit code 2 for input and basis set errors, 1 otherwise),
/// the `.kind` of the Python exceptions (`InputError`, a `ValueError`; `UnsupportedError`, a
/// `NotImplementedError`; `ResourceError`, a `MemoryError`; `BackendError`;
/// `ConvergenceError`; `NumericalError`, an `ArithmeticError`; all `LinusError`) and the qcdata
/// results' extras.
#[derive(Debug, thiserror::Error)]
pub enum LinusError {
    /// Settings or molecule the calculation cannot run as given (fix the input).
    #[error("{0}")]
    Input(String),
    /// A setting that cannot take effect in this calculation (decision D41): `code`
    /// `no_effect` (in no calculation of these settings: `grid` for Hartree-Fock) or
    /// `not_applicable` (not in the calctypes declared: `response.*` for energies), the
    /// setting's dotted `path`, and why. An input error.
    #[error("{path}: {message}")]
    Setting {
        code: &'static str,
        path: String,
        message: String,
    },
    /// A basis set file that cannot be read or parsed.
    #[error("basis set: {0}")]
    Basis(BasisError),
    /// The SCF did not converge (the last iterate is kept as the session's unconverged result).
    #[error("{0}")]
    NotConverged(Box<ScfFailure>),
    /// A CPHF/CPKS solve (analytic Hessian, polarizability) stopped above its tolerance (the
    /// result of the unconverged solution is kept as the session's
    /// `unconverged_response`).
    #[error("{0}")]
    ResponseNotConverged(Box<ResponseFailure>),
    /// A valid request for something linus does not implement.
    #[error("{0}")]
    Unsupported(String),
    /// Not enough memory (or another resource) for the request as set up, with qcdata's shared
    /// code (decision 23) where one names it: `host_memory` (the host's memory: the DF tensors,
    /// the in-core integrals, the solvent's matrices, a Hessian's arrays) or `device_memory` (a
    /// GPU's), each with the memory it needed and could use ([`MemoryNeed`]); None for another
    /// resource (the thread pool could not start).
    #[error("{message}")]
    Resource {
        code: Option<&'static str>,
        message: String,
        /// Boxed: the error stays the size of its largest other variant.
        need: Box<MemoryNeed>,
    },
    /// The GPU backend failed: no usable device for backend `gpu`, or a device error in a
    /// calculation (out of device memory after the setup, a driver or library fault). The
    /// calculation stops (it never switches to the CPU midway); backend `cpu` runs it.
    #[error("GPU backend, {kernel}: {message}; rerun with backend \"cpu\" to use the CPU")]
    Backend {
        /// The kernel family that failed (`device` when no device opened).
        kernel: &'static str,
        message: String,
    },
    /// A numerical failure (non-finite energies, singular matrices).
    #[error("{0}")]
    Numerical(String),
    /// A broken internal invariant: a bug in linus (panics are reported with this kind too).
    #[error("internal error in linus: {0}")]
    Internal(String),
    /// The caller asked the calculation to stop ([`crate::progress::Progress::stop_due`]), and it
    /// stopped at its next step: where, and what it had reached beyond its SCF.
    #[error("{0}")]
    Stopped(Box<Stopped>),
}

impl LinusError {
    /// The kind of failure (linus-core's taxonomy, shared by every layer).
    pub fn error_kind(&self) -> ErrorKind {
        match self {
            LinusError::Input(_) | LinusError::Setting { .. } => ErrorKind::Input,
            LinusError::Basis(_) => ErrorKind::Basis,
            LinusError::NotConverged(_) | LinusError::ResponseNotConverged(_) => {
                ErrorKind::Convergence
            }
            LinusError::Unsupported(_) => ErrorKind::Unsupported,
            LinusError::Resource { .. } => ErrorKind::Resource,
            LinusError::Backend { .. } => ErrorKind::Backend,
            LinusError::Numerical(_) => ErrorKind::Numerical,
            LinusError::Internal(_) => ErrorKind::Internal,
            LinusError::Stopped(_) => ErrorKind::Stopped,
        }
    }

    /// Stopped on request at the start of `stage` (`after`: None) or in its iterations after
    /// iteration `after`.
    pub fn stopped(stage: &'static str, after: Option<usize>) -> LinusError {
        LinusError::Stopped(Box::new(Stopped {
            stage,
            after,
            gradient: None,
            hessian: None,
        }))
    }

    /// The error with what the calculation had reached when it stopped on request (a gradient, a
    /// Hessian), where the stop did not say already; any other error as it is.
    pub fn reached(self, gradient: Option<&[[f64; 3]]>, hessian: Option<&[f64]>) -> LinusError {
        match self {
            LinusError::Stopped(mut s) => {
                if s.gradient.is_none() {
                    s.gradient = gradient.map(<[_]>::to_vec);
                }
                if s.hessian.is_none() {
                    s.hessian = hessian.map(<[_]>::to_vec);
                }
                LinusError::Stopped(s)
            }
            e => e,
        }
    }

    /// The kind as a short name: input, basis, convergence, unsupported, resource, backend,
    /// numerical, internal, stopped.
    pub fn kind(&self) -> &'static str {
        self.error_kind().name()
    }

    /// Errors the user fixes in the input (CLI exit code 2).
    pub fn is_input(&self) -> bool {
        self.error_kind().is_input()
    }

    /// The error's code within its kind (qcdata's `ErrorInfo.code`; the CLI's `error_code`);
    /// every error has one. A setting's (`unknown_key`, `no_effect`, `not_applicable`,
    /// `out_of_range`, `ambiguous_value`), a resource's (`host_memory`, `device_memory`, and
    /// `thread_pool` when the threads could not start), a convergence failure's:
    /// `scf_not_converged` (the code every qc* program gives an SCF out of iterations) and
    /// `response_not_converged` (a CPHF/CPKS solve above its tolerance); otherwise the kind's
    /// general code: `invalid_value` (input), `basis_set` (basis, qcdata's kind `input`), `not_implemented`
    /// (unsupported), `backend_failure`, `numerical_failure`, `internal_error`, `stop_requested`.
    pub fn code(&self) -> Option<&'static str> {
        Some(match self {
            LinusError::Input(_) => "invalid_value",
            LinusError::Setting { code, .. } => code,
            LinusError::Basis(_) => "basis_set",
            LinusError::NotConverged(_) => "scf_not_converged",
            LinusError::ResponseNotConverged(_) => "response_not_converged",
            LinusError::Unsupported(_) => "not_implemented",
            LinusError::Resource { code, .. } => code.unwrap_or("thread_pool"),
            LinusError::Backend { .. } => "backend_failure",
            LinusError::Numerical(_) => "numerical_failure",
            LinusError::Internal(_) => "internal_error",
            LinusError::Stopped(_) => "stop_requested",
        })
    }

    /// Not enough host memory for the request (code `host_memory`): the message says how much
    /// it needs and the ways out, `need` the numbers.
    pub fn host_memory(message: impl Into<String>, need: MemoryNeed) -> LinusError {
        LinusError::Resource {
            code: Some("host_memory"),
            message: message.into(),
            need: Box::new(need),
        }
    }

    /// Not enough device memory for the request (code `device_memory`), `need` the numbers.
    pub fn device_memory(message: impl Into<String>, need: MemoryNeed) -> LinusError {
        LinusError::Resource {
            code: Some("device_memory"),
            message: message.into(),
            need: Box::new(need),
        }
    }

    /// Another resource that could not be had (no shared code: the thread pool did not start).
    pub fn resource(message: impl Into<String>) -> LinusError {
        LinusError::Resource {
            code: None,
            message: message.into(),
            need: Box::default(),
        }
    }

    /// The memory a `host_memory` or `device_memory` failure needed and could use (None for
    /// every other error).
    pub fn memory_need(&self) -> Option<MemoryNeed> {
        match self {
            LinusError::Resource {
                code: Some(_),
                need,
                ..
            } => Some(**need),
            _ => None,
        }
    }
}

/// The numbers of a memory failure (qc*'s `ErrorInfo.details` of `host_memory` and
/// `device_memory`), each given when known, in GiB, so a dispatcher that resubmits with more
/// memory reads them instead of the message: `required_gib` the memory the calculation needed
/// (the memory budget, `memory_gib` or `device_memory_gib`, that holds what failed; or what had
/// been allocated plus the request that failed), `available_gib` the memory it could use (that
/// budget as it was, or what the device had).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoryNeed {
    pub required_gib: Option<f64>,
    pub available_gib: Option<f64>,
}

impl MemoryNeed {
    /// Both numbers, from bytes.
    pub fn bytes(required: f64, available: f64) -> MemoryNeed {
        MemoryNeed {
            required_gib: Some(required / GIB),
            available_gib: Some(available / GIB),
        }
    }

    /// The memory needed alone (bytes), when what was usable is not known.
    pub fn required_bytes(required: f64) -> MemoryNeed {
        MemoryNeed {
            required_gib: Some(required / GIB),
            available_gib: None,
        }
    }
}

const GIB: f64 = 1073741824.0;

/// An SCF that ran out of iterations: where it stopped and the thresholds it missed (from the
/// SCF's result: `ScfResult::failure`).
#[derive(Clone, Debug)]
pub struct ScfFailure {
    pub iterations: usize,
    /// |dE| of the last iteration (Eh).
    pub de: f64,
    /// max |F_ai| of the last iteration.
    pub gmax: f64,
    /// PySCF's orbital-gradient norm of the last iteration.
    pub gnorm_pyscf: f64,
    pub convergence: Convergence,
    /// What the SCF tried before it stopped, for the message (empty: nothing): the escalation
    /// (`scf.escalate`) or why it did not run, a stability step after it whose descent the budget
    /// cut short, a plateau it did not accept.
    pub notes: String,
}

impl std::fmt::Display for ScfFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = &self.convergence;
        let (gname, g) = match c.g_norm {
            GradNorm::Max => ("max |F_ai|", self.gmax),
            GradNorm::Pyscf => ("orbital-gradient norm", self.gnorm_pyscf),
        };
        let esc = if self.notes.is_empty() {
            String::new()
        } else {
            format!(" ({})", self.notes)
        };
        write!(
            f,
            "SCF did not converge in {} iterations{esc}: last |dE| {:.2e} Eh (e_tol {:.0e}), {gname} {g:.2e} (g_tol {:.0e}). \
             Remedies: scf.soscf = true (second-order steps near convergence), scf.level_shift (e.g. 0.5 Eh with \
             level_shift_until 1e-3), scf.damping (e.g. 0.5 with damping_until 1e-2), guess \"core\", orbitals of a \
             converged nearby calculation as the guess, or a larger max_iter",
            self.iterations, self.de, c.e_tol, c.g_tol
        )
    }
}

/// Where a calculation stopped on its caller's request ([`LinusError::Stopped`]), and what it had
/// reached beyond its SCF: the stage (`scf`, `gradient`, `hessian`, `polarizability`: a stage of
/// the calculation, or the response solve of one), the iteration of that stage after which it
/// stopped (None: before the stage started), and the gradient and Hessian it had computed.
#[derive(Clone, Debug)]
pub struct Stopped {
    pub stage: &'static str,
    pub after: Option<usize>,
    pub gradient: Option<Vec<[f64; 3]>>,
    pub hessian: Option<Vec<f64>>,
}

impl Stopped {
    /// Whether it stopped within the SCF's iterations (its last iterate is what it reached), not
    /// after a converged SCF.
    pub fn in_scf(&self) -> bool {
        self.stage == "scf" && self.after.is_some()
    }
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stage = match self.stage {
            "scf" => "the SCF",
            "gradient" => "the gradient",
            "hessian" => "the Hessian",
            s => s,
        };
        match self.after {
            None => write!(f, "stopped on request before {stage}"),
            Some(n) => write!(f, "stopped on request in {stage} after iteration {n}"),
        }
    }
}

/// How a CPHF/CPKS solve ended (the shared-subspace solver's statistics, and a
/// [`ResponseFailure`]'s cause).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseEnd {
    /// Every right-hand side at or below the tolerance.
    Converged,
    /// At the iteration limit.
    Iterations,
    /// Every new direction lay in the subspace already: it holds all the solver can add, and the
    /// residual stayed above the tolerance, so the operator is singular or too ill-conditioned for
    /// the equations to have a solution there.
    Exhausted,
    /// The last projected operator was not positive definite (to round-off): the orbital Hessian
    /// has an eigenvalue at or below zero, and the residual stayed above the tolerance.
    Indefinite,
    /// The residual is not finite (NaN: a failed product).
    NonFinite,
}

/// A CPHF/CPKS solve that stopped above its tolerance: what it was for, where and why it stopped
/// and the tolerance it missed.
#[derive(Clone, Debug)]
pub struct ResponseFailure {
    /// "analytic Hessian" or "polarizability".
    pub what: &'static str,
    pub iterations: usize,
    /// Max-abs residual of the last iteration.
    pub max_residual: f64,
    /// The tolerance on it (`response.tol`, `response.field_tol`).
    pub tol: f64,
    /// How the solve ended.
    pub end: ResponseEnd,
}

impl std::fmt::Display for ResponseFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (what, it, r, tol) = (self.what, self.iterations, self.max_residual, self.tol);
        // a singular or indefinite operator: no setting of the solve gives it a solution
        let singular = "the SCF state has an orbital rotation of zero or negative curvature (a saddle \
             point, or a broken-symmetry state that rotates freely, as a linear molecule's about its \
             axis), and the response to this perturbation has no finite value there. No tolerance or \
             precision setting changes that; a stable SCF state (scf.stability) can";
        match self.end {
            ResponseEnd::Indefinite => write!(
                f,
                "the CPHF/CPKS of the {what} has no solution at this SCF state: its operator, the \
                 orbital Hessian, is not positive definite (an eigenvalue at or below zero; max \
                 residual {r:.2e} after {it} iterations, tolerance {tol:.0e}): {singular}"
            ),
            ResponseEnd::Exhausted => write!(
                f,
                "the CPHF/CPKS of the {what} stopped after {it} iterations with no direction left to \
                 add (max residual {r:.2e}, tolerance {tol:.0e}): its operator, the orbital Hessian, \
                 is singular or nearly so at this SCF state: {singular}"
            ),
            ResponseEnd::NonFinite => write!(
                f,
                "the CPHF/CPKS of the {what} failed after {it} iterations: its residual is not \
                 finite ({r:.2e}; a failed product)"
            ),
            ResponseEnd::Converged | ResponseEnd::Iterations => write!(
                f,
                "the CPHF/CPKS of the {what} did not converge in {it} iterations: max residual {r:.2e} \
                 (tolerance {tol:.0e}). Remedies: precision.response = \"fp64\" and \
                 response.iteration_aux = \"none\" (single-precision response J/K stall near a max \
                 residual of {:.0e}), a looser tolerance (the Hessian error is quadratic in the \
                 residual), or a tighter SCF convergence. A residual that hovers above the tolerance \
                 can also mean an orbital rotation of near-zero curvature at this SCF state (a \
                 broken-symmetry state that rotates freely), where the response has no finite value",
                crate::terms::SINGLE_FLOOR
            ),
        }
    }
}

impl From<linus_core::Error> for LinusError {
    fn from(e: linus_core::Error) -> Self {
        match e {
            linus_core::Error::Input(m) => LinusError::Input(m),
        }
    }
}

impl From<linus_xc::XcError> for LinusError {
    fn from(e: linus_xc::XcError) -> Self {
        use linus_xc::XcError as X;
        match e {
            X::UnknownFunctional(name) => LinusError::Input(unknown_functional(&name)),
            X::Parse { .. } => LinusError::Input(format!(
                "{e}; dispersion goes in `dispersion` or a suffix (b3lyp-d3bj)"
            )),
            X::Order { .. } => LinusError::Unsupported(e.to_string()),
            e => LinusError::Input(e.to_string()),
        }
    }
}

impl From<linus_ints::IntsError> for LinusError {
    /// By the error's kind: a request the kernels do not cover is unsupported, a plan built
    /// from the wrong pair set is a bug.
    fn from(e: linus_ints::IntsError) -> Self {
        match e.kind() {
            linus_core::ErrorKind::Unsupported => {
                LinusError::Unsupported(format!("integrals: {e}"))
            }
            _ => LinusError::Internal(format!("integrals: {e}")),
        }
    }
}

impl From<linus_grid::GridError> for LinusError {
    fn from(e: linus_grid::GridError) -> Self {
        match e {
            linus_grid::GridError::UnsupportedElement { .. } => {
                LinusError::Unsupported(format!("grid: {e}"))
            }
            // a device partition's failure is the calculation's error as its backend made it
            linus_grid::GridError::Device(e) => match e.downcast::<LinusError>() {
                Ok(e) => *e,
                Err(e) => LinusError::Internal(format!("grid: device partition: {e}")),
            },
            e => LinusError::Input(format!("grid: {e}")),
        }
    }
}

/// Where to ask for a method or feature linus does not implement.
pub const FEATURE_REQUEST_URL: &str = "https://github.com/atomsforhumanity/linus/issues/new/choose";

/// Well-known methods linus does not implement, by family: the error for `method` if it names
/// one (a valid request linus does not implement, kind `unsupported`, code `not_implemented`,
/// pointing to the feature-request form), else None. Names compare without case, spaces,
/// hyphens, underscores and parentheses (`CCSD(T)`, `dlpno-ccsd(t)`, `RI-MP2`).
pub fn not_implemented_method(method: &str) -> Option<LinusError> {
    let key: String = method
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' ' | '(' | ')' | '/'))
        .flat_map(char::to_lowercase)
        .collect();
    const CORRELATED: [&str; 22] = [
        "mp2", "mp3", "mp4", "mp25", "omp2", "ccd", "ccsd", "ccsdt", "ccsdtq", "cc2", "cc3",
        "qcisd", "qcisdt", "cisd", "cisdt", "cid", "bccd", "bccdt", "adc2", "adc3", "rpa", "gw",
    ];
    const LOCAL: [&str; 9] = [
        "dlpno", "lpno", "lno", "pno", "ri", "df", "scs", "sos", "local",
    ];
    const EXCITED: [&str; 7] = ["tddft", "tda", "tdhf", "cis", "eomccsd", "eomcc2", "td"];
    const MULTIREFERENCE: [&str; 9] = [
        "casscf", "casci", "caspt2", "nevpt2", "mrci", "mrcisd", "mcscf", "rasscf", "dmrg",
    ];
    const DOUBLE_HYBRIDS: [&str; 9] = [
        "b2plyp",
        "b2gpplyp",
        "mpw2plyp",
        "pwpb95",
        "pbe02",
        "pbeqidh",
        "wb2plyp",
        "wb2gpplyp",
        "wb97x2",
    ];
    const SEMIEMPIRICAL: [&str; 16] = [
        "xtb", "gxtb", "gfn0xtb", "gfn1xtb", "gfn2xtb", "gfnff", "gfn2", "gfn1", "pm3", "pm6",
        "pm7", "am1", "mndo", "dftb", "dftb2", "dftb3",
    ];
    let strip = |k: &str| -> String {
        let mut k = k.to_string();
        loop {
            match LOCAL
                .iter()
                .find(|p| k.len() > p.len() && k.starts_with(**p))
            {
                Some(p) => k = k[p.len()..].to_string(),
                None => return k,
            }
        }
    };
    let base = strip(&key);
    let what = if EXCITED.contains(&key.as_str()) || EXCITED.contains(&base.as_str()) {
        "excited states (TDDFT, TDA, CIS, EOM)"
    } else if CORRELATED.contains(&base.as_str()) {
        "correlated wavefunction methods (MP2, coupled cluster, CI, RPA)"
    } else if MULTIREFERENCE.contains(&base.as_str()) {
        "multireference methods (CASSCF, NEVPT2, CASPT2, MRCI)"
    } else if DOUBLE_HYBRIDS.contains(&key.as_str())
        || key.starts_with("dsd")
        || key.starts_with("revdsd")
    {
        "double-hybrid functionals (their MP2-like correlation)"
    } else if key.ends_with("3c") && key.len() > 2 {
        "the composite 3c methods (HF-3c, PBEh-3c, B97-3c, r2SCAN-3c, wB97X-3c)"
    } else if SEMIEMPIRICAL.contains(&key.as_str()) {
        "semiempirical and tight-binding methods (xTB, GFN-FF, PM6, DFTB)"
    } else {
        return None;
    };
    Some(LinusError::Unsupported(format!(
        "method '{method}' is not implemented: linus computes Hartree-Fock and Kohn-Sham DFT \
         (energies, gradients, Hessians), not {what}. Ask for it on the feature-request form, \
         {FEATURE_REQUEST_URL}"
    )))
}

/// The message of an unknown functional: the closest linus names and where to look.
fn unknown_functional(name: &str) -> String {
    let names = available_functionals();
    let key = linus_xc::spec::normalize(name);
    let mut best: Vec<(usize, &str)> = names
        .iter()
        .map(|n| (edit_distance(&key, &linus_xc::spec::normalize(n)), *n))
        .filter(|(d, _)| *d <= 2)
        .collect();
    best.sort();
    let hint = match best.first() {
        Some((_, n)) => format!(" Did you mean '{n}'?"),
        None => String::new(),
    };
    format!(
        "unknown functional '{name}' (not a linus alias, libxc name or libxc id).{hint} Dispersion goes in `dispersion` or as a suffix \
         (b3lyp-d3bj); linus.available_functionals() lists the names in Python, `linus --list-functionals` on the \
         command line"
    )
}

/// The functional names linus defines (libxc names and mixtures such as "0.5*b3lyp + 0.5*hf"
/// work too).
pub fn available_functionals() -> Vec<&'static str> {
    linus_xc::spec::ALIASES
        .iter()
        .flat_map(|a| a.names.iter().copied())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The well-known methods linus lacks are `unsupported` (`not_implemented`) with the form's
    /// address; functionals, including their libxc and mixture names, are not caught.
    #[test]
    fn not_implemented_methods() {
        for m in [
            "mp2",
            "RI-MP2",
            "scs-mp2",
            "CCSD(T)",
            "dlpno-ccsd(t)",
            "ccsd",
            "cisd",
            "tddft",
            "TDA",
            "eom-ccsd",
            "casscf",
            "nevpt2",
            "b2plyp",
            "dsd-pbep86",
            "revdsd-pbep86",
            "r2scan-3c",
            "pbeh-3c",
            "hf-3c",
            "gfn2-xtb",
            "GFN-FF",
            "pm7",
            "dftb3",
        ] {
            let e = not_implemented_method(m).unwrap_or_else(|| panic!("{m}"));
            assert_eq!(
                (e.kind(), e.code()),
                ("unsupported", Some("not_implemented"))
            );
            assert!(e.to_string().contains(FEATURE_REQUEST_URL) && e.to_string().contains(m));
        }
        for m in [
            "hf",
            "b3lyp",
            "pbe",
            "r2scan",
            "wb97x-v",
            "scan",
            "tpss",
            "m06-2x",
            "pw6b95",
            "0.5*b3lyp + 0.5*hf",
            "rpbe",
            "revpbe",
            "sogga11",
            "b97-3",
        ] {
            assert!(not_implemented_method(m).is_none(), "{m} is a functional");
        }
    }

    /// Every error has a code.
    #[test]
    fn every_error_has_a_code() {
        let errors = [
            LinusError::Input("x".into()),
            LinusError::Unsupported("x".into()),
            LinusError::Numerical("x".into()),
            LinusError::Internal("x".into()),
            LinusError::resource("x"),
            LinusError::Backend {
                kernel: "jk",
                message: "x".into(),
            },
            LinusError::stopped("scf", None),
        ];
        for e in errors {
            assert!(e.code().is_some(), "{e:?}");
        }
    }
}
