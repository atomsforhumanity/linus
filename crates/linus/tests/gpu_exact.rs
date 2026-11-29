//! `jk: exact` on the GPU (feature `gpu`): the integral-direct J/K (linus-gpu's `direct`: the
//! J-engine and screened quartets) on the host loop and the device loop against the CPU's
//! `FastJk` (energies within 1e-10 Eh, the same iterations, the device loop bitwise run to run),
//! the two-electron gradient on the device against the CPU's exact gradient (global and
//! range-separated hybrids, with C-PCM, s-f shells), global and range-separated hybrids'
//! energies, f shells (def2-TZVP).
//! Without a usable device the tests skip, unless `LINUS_GPU_REQUIRED=1`.
#![cfg(feature = "gpu")]

use linus::driver::report::Report;
use linus::{CalcOptions, CalcType, LinusError, Session, Structure};
use serde_json::{json, Value};

const WATER: &str = "3\nwater\nO 0.02 -0.01 0.12\nH 0.03 0.78 -0.47\nH -0.01 -0.74 -0.49\n";

/// The session of `opts` on `backend` (`cpu`, `gpu`, or the GPU with the loop `host` or
/// `device`); None without a usable device.
fn session(charge: i32, mult: u32, opts: &Value, backend: &str) -> Option<Session> {
    let mol = Structure::from_xyz_str(WATER, charge, mult).unwrap();
    let mut o = opts.clone();
    if o["method"] == "hf" {
        o.as_object_mut().unwrap().remove("grid");
    }
    o["backend"] = match backend {
        "cpu" | "gpu" => json!(backend),
        l => json!({"kind": "gpu", "scf_loop": l}),
    };
    o["threads"] = json!(4);
    try_session(mol, o).map(|r| r.unwrap_or_else(|e| panic!("{e}")))
}

/// The session of the request `o` (its error, if any); None without a usable device.
fn try_session(mol: Structure, o: Value) -> Option<Result<Session, LinusError>> {
    match Session::new(mol, CalcOptions::from_json(o).unwrap()) {
        Err(LinusError::Backend { message, .. })
            if std::env::var("LINUS_GPU_REQUIRED").as_deref() != Ok("1") =>
        {
            eprintln!("no usable GPU, skipping: {message}");
            None
        }
        r => Some(r),
    }
}

fn opts(method: &str) -> Value {
    opts_in(method, "def2-svp")
}

fn opts_in(method: &str, basis: &str) -> Value {
    json!({"method": method, "basis": basis, "grid": "pyscf:3", "jk": "exact",
           "scf": {"e_tol": 1e-11, "g_tol": 1e-8}})
}

fn backend_json(c: &Session) -> Value {
    serde_json::to_value(c.backend_used()).unwrap()
}

/// The largest |a - b| of two arrays (a gradient's: `as_flattened`).
fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The GPU's host and device loops against the CPU: energies within 1e-10 Eh, the same
/// iterations, J/K on the device; the device loop bitwise run to run.
fn against_cpu(case: &str, charge: i32, mult: u32, method: &str) -> Option<[Report; 3]> {
    against_cpu_with(case, charge, mult, opts(method))
}

/// [`against_cpu`] for the request `o`.
fn against_cpu_with(case: &str, charge: i32, mult: u32, o: Value) -> Option<[Report; 3]> {
    let c = session(charge, mult, &o, "cpu")?
        .run(CalcType::Energy)
        .unwrap();
    let mut out = Vec::new();
    for l in ["host", "device"] {
        let mut s = session(charge, mult, &o, l)?;
        let g = s.run(CalcType::Energy).unwrap();
        eprintln!(
            "{case} {l}: E {:.12} ({} it) cpu {:.12} ({} it)",
            g.energy, g.iterations, c.energy, c.iterations
        );
        assert!((g.energy - c.energy).abs() < 1e-10, "{case} {l}");
        assert_eq!(g.iterations, c.iterations, "{case} {l}");
        let b = backend_json(&s);
        assert_eq!(b["jk"], "gpu", "{case} {l}: {b}");
        assert_eq!(b["scf_loop"], l, "{case} {l}: {b}");
        if l == "device" {
            s.reset_all();
            let again = s.run(CalcType::Energy).unwrap();
            assert_eq!(again.energy.to_bits(), g.energy.to_bits(), "{case}");
        }
        out.push(g);
    }
    let d = out.pop().unwrap();
    let h = out.pop().unwrap();
    Some([c, h, d])
}

/// The SCF's device J/K setup runs beside the host's setup, each on its share of the threads;
/// the kernels the J/K setup queues compile after both, on all of them (`jk_setup_kernels`, their
/// count `jk_setup_kernels_compiled`).
/// With empty kernel caches, a run at 4 threads (the compile deferred) leaves the same modules,
/// the same image bytes, as one at 1 thread (no split), and the same energy bits.
#[test]
fn the_jk_setup_kernels_compile_after_the_host_setup() {
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut runs = Vec::new();
    for threads in [1, 4] {
        let dir = tmp.join(format!("linus-kcache-{}-{threads}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut o = opts("b3lyp");
        o["backend"] = json!({"kind": "gpu", "kernel_cache": dir.to_str().unwrap()});
        o["threads"] = json!(threads);
        let mol = Structure::from_xyz_str(WATER, 0, 1).unwrap();
        let Some(s) = try_session(mol, o) else { return };
        let r = s.unwrap().run(CalcType::Energy).unwrap();
        assert_eq!(
            r.timings.contains_key("jk_setup_kernels"),
            threads > 1,
            "{threads} threads: {:?}",
            r.timings.keys()
        );
        // the deferred compile compiled the J/K setup's modules (an empty cache)
        let compiled = r.resources.get("jk_setup_kernels_compiled").copied();
        if threads > 1 {
            assert!(compiled.is_some_and(|n| n >= 20.0), "{compiled:?}");
        } else {
            assert_eq!(compiled, None);
        }
        let mut images = std::collections::BTreeMap::new();
        for target in std::fs::read_dir(&dir).unwrap() {
            for f in std::fs::read_dir(target.unwrap().path()).unwrap() {
                let f = f.unwrap();
                images.insert(f.file_name(), std::fs::read(f.path()).unwrap());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        runs.push((r.energy, images));
    }
    assert!(!runs[0].1.is_empty());
    assert_eq!(runs[0].1, runs[1].1, "the kernel caches differ");
    assert_eq!(runs[0].0.to_bits(), runs[1].0.to_bits());
}

#[test]
fn exact_on_the_gpu_matches_the_cpu() {
    if against_cpu("hf rhf", 0, 1, "hf").is_none() {
        return;
    }
    against_cpu("b3lyp rks", 0, 1, "b3lyp");
    // J alone (the J-engine)
    against_cpu("pbe rks", 0, 1, "pbe");
    against_cpu("b3lyp uks cation", 1, 2, "b3lyp");
}

/// Incremental builds (`jk.incremental_reset` 2: full builds every third) on both loops, against
/// the CPU's: the same energies within 1e-10 Eh, the same iterations and the same incremental
/// builds; the CPU's incremental rule (the device loop's own bookkeeping, as the CPU's Fock
/// evaluator) actually exercised.
#[test]
fn incremental_builds_on_both_loops_match_the_cpu() {
    let mut o = opts("b3lyp");
    o["jk"] = json!({"kind": "exact", "incremental_reset": 2});
    let Some(mut c) = session(1, 2, &o, "cpu") else {
        return;
    };
    let c = c.run(CalcType::Energy).unwrap();
    assert!(c.scf.incremental_builds > 0, "{}", c.scf.incremental_builds);
    for l in ["host", "device"] {
        let mut s = session(1, 2, &o, l).unwrap();
        let g = s.run(CalcType::Energy).unwrap();
        eprintln!(
            "incremental {l}: E {:.12} ({} it, {} incremental) cpu {:.12} ({} it, {} incremental)",
            g.energy,
            g.iterations,
            g.scf.incremental_builds,
            c.energy,
            c.iterations,
            c.scf.incremental_builds
        );
        assert!((g.energy - c.energy).abs() < 1e-10, "{l}");
        assert_eq!(g.iterations, c.iterations, "{l}");
        assert_eq!(g.scf.incremental_builds, c.scf.incremental_builds, "{l}");
        assert_eq!(backend_json(&s)["scf_loop"], l);
    }
}

/// The closed-shell probe (D36) with the exact J/K in the device loop: its trial builds are full
/// builds that leave the SCF's incremental state alone, so the probe's eigenvalue and the energy
/// agree with the CPU's, and the device result is bitwise run to run.
#[test]
fn closed_shell_probe_with_exact_on_the_device() {
    let mut o = opts("b3lyp");
    o["scf"]["stability_closed_probe"] = json!(4);
    o["scf"]["stability_closed_gap"] = json!(10.0);
    let Some(mut c) = session(0, 1, &o, "cpu") else {
        return;
    };
    let c = c.run(CalcType::Energy).unwrap();
    let mut s = session(0, 1, &o, "device").unwrap();
    let g = s.run(CalcType::Energy).unwrap();
    let probe = |r: &Report| {
        serde_json::to_value(r.resolved.record.scf.closed_shell_probe).unwrap()["eigenvalue"]
            .as_f64()
    };
    let (pc, pg) = (probe(&c), probe(&g));
    eprintln!("probe: device {pg:?} cpu {pc:?}");
    let (pc, pg) = (
        pc.expect("the CPU's probe ran"),
        pg.expect("the device's probe ran"),
    );
    assert!((pc - pg).abs() < 1e-8, "{pg} vs {pc}");
    assert!((g.energy - c.energy).abs() < 1e-10);
    s.reset_all();
    let again = s.run(CalcType::Energy).unwrap();
    assert_eq!(again.energy.to_bits(), g.energy.to_bits());
    assert_eq!(probe(&again).map(f64::to_bits), Some(pg.to_bits()));
}

/// The gradient's two-electron term on the device (the J-engine's derivative pass and the
/// derivative quartets) against the CPU's exact gradient: HF and B3LYP closed shells, PBE (J
/// alone), a B3LYP open shell; gradients within validate_gpu's 1e-9, the device's term recorded,
/// bitwise run to run.
#[test]
fn exact_gradient_on_the_gpu_matches_the_cpu() {
    exact_gradients_match_the_cpu(&[
        ("hf rhf", 0, 1, opts("hf")),
        ("b3lyp rks", 0, 1, opts("b3lyp")),
        ("pbe rks", 0, 1, opts("pbe")),
        ("b3lyp uks cation", 1, 2, opts("b3lyp")),
    ]);
}

/// Range-separated hybrids' gradients (the derivative quartets of the attenuated operator):
/// wB97X-D3BJ closed and open shell, CAM-B3LYP (Schwarz factor 0.65: the operator's threshold),
/// wB97M-V (VV10's gradient beside it), as [`exact_gradient_on_the_gpu_matches_the_cpu`].
#[test]
fn range_separated_exact_gradient_on_the_gpu_matches_the_cpu() {
    exact_gradients_match_the_cpu(&[
        ("wb97x-d3bj rks", 0, 1, opts("wb97x-d3bj")),
        ("wb97x-d3bj uks cation", 1, 2, opts("wb97x-d3bj")),
        ("cam-b3lyp rks", 0, 1, opts("cam-b3lyp")),
        ("wb97m-v rks", 0, 1, opts("wb97m-v")),
    ]);
}

/// An implicit solvent's gradient (C-PCM water: the PCM's gradient terms on the device as its own
/// family, the two-electron term by the derivative passes): B3LYP and wB97X-D3BJ, closed and open
/// shells, as [`exact_gradient_on_the_gpu_matches_the_cpu`], the PCM's term on the device.
#[test]
fn exact_gradient_with_an_implicit_solvent_matches_the_cpu() {
    let pcm = |m: &str| {
        let mut o = opts(m);
        o["solvent"] = json!("water");
        o
    };
    exact_gradients_match_the_cpu(&[
        ("b3lyp rks c-pcm", 0, 1, pcm("b3lyp")),
        ("b3lyp uks cation c-pcm", 1, 2, pcm("b3lyp")),
        ("wb97x-d3bj rks c-pcm", 0, 1, pcm("wb97x-d3bj")),
        ("wb97x-d3bj uks cation c-pcm", 1, 2, pcm("wb97x-d3bj")),
    ]);
}

/// Each case's gradient on the GPU against the CPU's: within 1e-9, energies within 1e-10 Eh,
/// `gradient_jk` (with a solvent `pcm`, with a -V functional `vv10`) on the device, bitwise run to
/// run.
fn exact_gradients_match_the_cpu(cases: &[(&str, i32, u32, Value)]) {
    for (case, charge, mult, o) in cases {
        let (case, charge, mult) = (*case, *charge, *mult);
        let Some(mut g) = session(charge, mult, o, "gpu") else {
            return;
        };
        let c = session(charge, mult, o, "cpu")
            .unwrap()
            .run(CalcType::Gradient)
            .unwrap();
        let r = g.run(CalcType::Gradient).unwrap();
        let (gg, gc) = (r.gradient.clone().unwrap(), c.gradient.unwrap());
        let d = max_abs_diff(gg.as_flattened(), gc.as_flattened());
        eprintln!("{case}: gradient max |gpu - cpu| {d:.2e}");
        assert!(d < 1e-9, "{case}: {d:e}");
        assert!((r.energy - c.energy).abs() < 1e-10, "{case}");
        let b = backend_json(&g);
        assert_eq!(b["gradient_jk"], "gpu", "{case}: {b}");
        assert!(
            !b["fallbacks"]
                .as_array()
                .is_some_and(|f| f.iter().any(|f| f["kernel"] == "gradient_jk")),
            "{case}: {b}"
        );
        if o.get("solvent").is_some() {
            assert_eq!(b["pcm"], "gpu", "{case}: {b}");
        }
        if o["method"].as_str().is_some_and(|m| m.ends_with("-v")) {
            assert_eq!(b["vv10"], "gpu", "{case}: {b}");
        }
        g.reset_all();
        let again = g.run(CalcType::Gradient).unwrap().gradient.unwrap();
        assert!(
            again
                .iter()
                .flatten()
                .zip(gg.iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "{case}: not bitwise run to run"
        );
    }
}

/// f shells (def2-TZVP): the gradient's two-electron term on the device too (the f-shell
/// derivative kernels; no fallback), B3LYP closed shell, as
/// [`exact_gradient_on_the_gpu_matches_the_cpu`].
#[test]
fn exact_gradient_with_f_shells_on_the_gpu_matches_the_cpu() {
    exact_gradients_match_the_cpu(&[("b3lyp rks tzvp", 0, 1, opts_in("b3lyp", "def2-tzvp"))]);
}

/// f shells (def2-TZVP), the other methods: HF, a B3LYP open shell and wB97X-D3BJ (the
/// attenuated operator's f class pairs).
#[test]
#[ignore = "slow (def2-TZVP CPU references): cargo test -- --ignored, as the H200 gate's kernel tests run it"]
fn exact_gradient_with_f_shells_more_methods_on_the_gpu_match_the_cpu() {
    let tzvp = |m: &str| opts_in(m, "def2-tzvp");
    exact_gradients_match_the_cpu(&[
        ("hf rhf tzvp", 0, 1, tzvp("hf")),
        ("b3lyp uks cation tzvp", 1, 2, tzvp("b3lyp")),
        ("wb97x-d3bj rks tzvp", 0, 1, tzvp("wb97x-d3bj")),
    ]);
}

/// An implicit solvent (C-PCM water; with jk exact its SCF terms are the PCM's exact ones, on the
/// device beside the device J/K): B3LYP closed and open shell against the CPU.
#[test]
fn exact_with_an_implicit_solvent_matches_the_cpu() {
    let mut o = opts("b3lyp");
    o["solvent"] = json!("water");
    if against_cpu_with("b3lyp rks c-pcm", 0, 1, o.clone()).is_none() {
        return;
    }
    against_cpu_with("b3lyp uks cation c-pcm", 1, 2, o);
}

/// Range-separated hybrids (the attenuated exchange operator on the device): wB97X-D3BJ and
/// CAM-B3LYP closed shell, wB97X-D3BJ open shell, against the CPU as the global hybrids.
#[test]
fn range_separated_exact_on_the_gpu_matches_the_cpu() {
    if against_cpu("wb97x-d3bj rks", 0, 1, "wb97x-d3bj").is_none() {
        return;
    }
    against_cpu("cam-b3lyp rks", 0, 1, "cam-b3lyp");
    against_cpu("wb97x-d3bj uks cation", 1, 2, "wb97x-d3bj");
}

/// f shells (def2-TZVP: the exchange's f class pairs, the J-engine to degree 6): B3LYP closed and
/// open shell and wB97X-D3BJ closed shell, against the CPU as the def2-SVP cases.
#[test]
fn exact_with_f_shells_on_the_gpu_matches_the_cpu() {
    let tzvp = |m| opts_in(m, "def2-tzvp");
    if against_cpu_with("b3lyp rks tzvp", 0, 1, tzvp("b3lyp")).is_none() {
        return;
    }
    against_cpu_with("wb97x-d3bj rks tzvp", 0, 1, tzvp("wb97x-d3bj"));
    against_cpu_with("b3lyp uks cation tzvp", 1, 2, tzvp("b3lyp"));
}

const U1AN39: &str = include_str!("../../../bench/molecules/u1an39.xyz");

/// The plan's device estimate sizes `jk: exact`'s parts on the code path the run takes
/// (`CalcContext::device_sized`): for a Hartree-Fock energy (no XC engines) its
/// part beyond the card class's overhead (the `O = ` the model states) is the engine with a host loop's build and the device
/// loop, at or above what the run's engine and loop hold (`jk_setup_direct_device_gib`,
/// `scf_loop_device_mib`), by at most the host loop's build and the lowest iterate's orbitals
/// (four nbf^2 matrices) and 5 % (the loop's workspaces sized at their largest; u1an39/def2-SVP
/// on an RTX PRO 6000: 0.1389 GiB planned for 0.1315 held, 0.0070 of it the four matrices).
#[test]
fn the_plans_device_estimate_sizes_exact_jk() {
    let o = json!({"method": "hf", "basis": "def2-svp", "jk": "exact", "threads": 4,
                   "backend": "gpu"});
    let mol = Structure::from_xyz_str(U1AN39, -1, 1).unwrap();
    let Some(r) = try_session(mol, o) else {
        return;
    };
    let mut s = r.unwrap();
    let plan = s.plan(CalcType::Energy).unwrap();
    let d = plan.estimates.device_memory_gib.unwrap();
    assert!(d.model.starts_with("O + X + max(E + L"), "{}", d.model);
    // the card class's overhead O, as the plan states it in the model
    let o: f64 = d
        .model
        .rsplit("O = ")
        .next()
        .and_then(|x| x.strip_suffix(" GiB"))
        .and_then(|x| x.parse().ok())
        .unwrap_or_else(|| panic!("no overhead in {}", d.model));
    let sized = d.value - o;
    let r = s.run(CalcType::Energy).unwrap();
    let held =
        r.resources["jk_setup_direct_device_gib"] + r.resources["scf_loop_device_mib"] / 1024.0;
    let n = r.nbf as f64;
    let slack = 4.0 * 8.0 * n * n / 1073741824.0 + 0.05 * held;
    eprintln!("planned {sized:.4} GiB, held {held:.4} GiB, slack {slack:.4} GiB");
    assert!(sized >= held && sized <= held + slack, "{sized} for {held}");
}

/// The default J/K (`jk` unset) where density fitting cannot run: u1an39 B3LYP/def2-SVP with its
/// DF tensors beyond the device cap and the host limit takes the device's exact J/K, the reason
/// in `resolved.reasons["jk.kind"]` and `jk.kind` resolved to `exact`, at the CPU's exact energy;
/// `jk: "df"` set explicitly is refused (host memory), as before.
#[test]
fn the_default_jk_is_exact_where_df_cannot_run() {
    let mol = || Structure::from_xyz_str(U1AN39, -1, 1).unwrap();
    let base = json!({"method": "b3lyp", "basis": "def2-svp", "grid": "pyscf:3", "threads": 4,
                      "scf": {"e_tol": 1e-11, "g_tol": 1e-8},
                      "memory_gib": 1.5, "device_memory_gib": 0.5});
    let mut o = base.clone();
    o["backend"] = json!("gpu");
    let Some(r) = try_session(mol(), o) else {
        return;
    };
    let mut s = r.unwrap();
    let g = s.run(CalcType::Energy).unwrap();
    let resolved = serde_json::to_value(&g.resolved).unwrap();
    assert_eq!(
        resolved["settings"]["jk"]["kind"], "exact",
        "{}",
        resolved["settings"]["jk"]
    );
    let why = resolved["reasons"]["jk.kind"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(why.contains("fit neither"), "{why}");
    assert_eq!(backend_json(&s)["jk"], "gpu");
    let mut c = base.clone();
    c["backend"] = json!("cpu");
    c["jk"] = json!("exact");
    c.as_object_mut().unwrap().remove("device_memory_gib");
    c["memory_gib"] = json!(8.0);
    let c = Session::new(mol(), CalcOptions::from_json(c).unwrap())
        .unwrap()
        .run(CalcType::Energy)
        .unwrap();
    eprintln!(
        "default jk: E {:.12} cpu exact {:.12}; {why}",
        g.energy, c.energy
    );
    assert!((g.energy - c.energy).abs() < 1e-10);
    // the same run with jk exact set: the same canonical J/K settings and the same bits
    let mut x = base.clone();
    x["backend"] = json!("gpu");
    x["jk"] = json!("exact");
    let e = try_session(mol(), x)
        .unwrap()
        .unwrap()
        .run(CalcType::Energy)
        .unwrap();
    let explicit = serde_json::to_value(&e.resolved).unwrap();
    assert_eq!(
        resolved["settings"]["jk"], explicit["settings"]["jk"],
        "switched against explicit"
    );
    assert!(resolved["reasons"]["jk.exact_storage"].is_string());
    assert_eq!(g.energy.to_bits(), e.energy.to_bits());
    let mut d = base;
    d["backend"] = json!("gpu");
    d["jk"] = json!("df");
    let e = match Session::new(mol(), CalcOptions::from_json(d).unwrap()) {
        Err(e) => e,
        Ok(mut s) => s.run(CalcType::Energy).unwrap_err(),
    };
    assert!(e.to_string().contains("memory"), "{e}");
}

/// The default J/K's switch places a gradient by the exact gradient's own rule: u1an39 with
/// `jk` unset under the device cap above and `memory_gib` 2 (the device's exact gradient needs
/// 1.7 GiB with its kernels' host copies and a compile; density fitting's SCF 3.0-3.2),
/// B3LYP's and wB97X-D3BJ's gradients (def2-SVP) on the device with the SCF's J/K; each gradient
/// within 1e-9 of the CPU's exact gradient.
#[test]
fn the_default_jk_switch_places_the_gradient() {
    let mol = || Structure::from_xyz_str(U1AN39, -1, 1).unwrap();
    for method in ["b3lyp", "wb97x-d3bj"] {
        // the two SCFs converged tightly (the gradients follow the densities: at g_tol 1e-8 they
        // differ by 3e-8 at u1an39 between any two converged SCFs)
        let base = json!({"method": method, "basis": "def2-svp", "grid": "pyscf:3", "threads": 4,
                          "scf": {"e_tol": 1e-12, "g_tol": 1e-10}});
        let mut o = base.clone();
        o["backend"] = json!("gpu");
        o["memory_gib"] = json!(2.0);
        o["device_memory_gib"] = json!(0.5);
        let Some(r) = try_session(mol(), o) else {
            return;
        };
        let mut s = r.unwrap();
        let g = s.run(CalcType::Gradient).unwrap();
        let resolved = serde_json::to_value(&g.resolved).unwrap();
        assert_eq!(resolved["settings"]["jk"]["kind"], "exact", "{method}");
        let b = backend_json(&s);
        assert_eq!(b["jk"], "gpu", "{method}: {b}");
        assert_eq!(b["gradient_jk"], "gpu", "{method}: {b}");
        let mut c = base;
        c["backend"] = json!("cpu");
        c["jk"] = json!("exact");
        let c = Session::new(mol(), CalcOptions::from_json(c).unwrap())
            .unwrap()
            .run(CalcType::Gradient)
            .unwrap();
        let (gg, gc) = (g.gradient.unwrap(), c.gradient.unwrap());
        let d = max_abs_diff(gg.as_flattened(), gc.as_flattened());
        eprintln!("{method} gradient with jk unset: max |gpu - cpu exact| {d:.2e}");
        assert!(d < 1e-9, "{method}: {d:e}");
    }
}

/// `backend.df_j` is the engine of a density-fitted J: with `jk: exact` on the device it is an
/// input error (D41), not a setting that silently does nothing.
#[test]
fn df_j_with_exact_is_an_input_error() {
    let mol = Structure::from_xyz_str(WATER, 0, 1).unwrap();
    let mut o = opts("b3lyp");
    o["backend"] = json!({"kind": "gpu", "df_j": "direct"});
    o["threads"] = json!(4);
    match try_session(mol, o) {
        None => {}
        Some(Err(e)) => {
            let m = e.to_string();
            assert!(m.contains("backend.df_j") && m.contains("jk exact"), "{m}");
        }
        // D41 refuses it when the session is made, before any run
        Some(Ok(_)) => panic!("backend.df_j with jk exact made a session"),
    }
}

/// A setting that needs density fitting keeps the default J/K where DF cannot run (decision
/// D41: the switch must not drop what the user set): u1an39 under the caps of
/// [`the_default_jk_is_exact_where_df_cannot_run`] with `precision.response` or
/// `solvent.scf_terms: predicted` is refused for its memory, before any work, the refusal saying
/// why the device's exact J/K did not take it.
#[test]
fn a_setting_that_needs_df_keeps_the_default_jk() {
    let mol = || Structure::from_xyz_str(U1AN39, -1, 1).unwrap();
    for (extra, says) in [
        (
            json!({"precision": {"response": "fp32"}}),
            "precision.response would take no effect",
        ),
        (
            json!({"solvent": {"name": "water", "scf_terms": "predicted"}}),
            "solvent.scf_terms predicted needs density-fitted J",
        ),
    ] {
        let mut o = json!({"method": "b3lyp", "basis": "def2-svp", "grid": "pyscf:3",
                           "threads": 4, "backend": "gpu",
                           "memory_gib": 1.5, "device_memory_gib": 0.5});
        for (k, v) in extra.as_object().unwrap() {
            o[k] = v.clone();
        }
        let Some(r) = try_session(mol(), o) else {
            return;
        };
        let e = match r {
            Err(e) => e,
            Ok(mut s) => s.run(CalcType::Energy).unwrap_err(),
        };
        assert_eq!(e.code(), Some("host_memory"), "{extra}: {e}");
        assert!(e.to_string().contains(says), "{extra}: {e}");
    }
}

/// A Hessian with `jk: exact` on the GPU (docs/gpu.md's example): the SCF's J/K on the device,
/// the Hessian's two-electron terms and the response J/K on the CPU with the plan's reasons (no
/// four-center second-derivative or response kernels), the XC terms on the device; a closed shell
/// and an open shell, whose zero-mode check (`scf.stability_hessian_check`) takes its products
/// through the exact builder. Against the CPU's: energies within 1e-10 Eh, Hessians within 1e-7.
#[test]
fn exact_hessian_on_the_gpu_matches_the_cpu() {
    for (case, charge, mult) in [("b3lyp rks", 0, 1), ("b3lyp uks cation", 1, 2)] {
        let o = opts("b3lyp");
        let mut og = o.clone();
        // FP64 throughout (the XC terms' FP32 paths aside), so the device's terms are compared
        og["precision"] = json!({"fp32": "off"});
        let Some(mut g) = session(charge, mult, &og, "gpu") else {
            return;
        };
        let r = g.run(CalcType::Hessian).unwrap();
        let c = session(charge, mult, &o, "cpu")
            .unwrap()
            .run(CalcType::Hessian)
            .unwrap();
        let b = backend_json(&g);
        assert_eq!(b["jk"], "gpu", "{case}: {b}");
        for k in ["hessian_jk", "response_jk"] {
            assert_eq!(b[k], "cpu", "{case}: {b}");
            let reason = b["fallbacks"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["kernel"] == k)
                .map(|f| f["reason"].as_str().unwrap().to_string())
                .unwrap_or_default();
            assert!(reason.contains("second derivatives"), "{case} {k}: {b}");
        }
        let (hg, hc) = (r.hessian.unwrap(), c.hessian.unwrap());
        let d = max_abs_diff(&hg, &hc);
        eprintln!(
            "{case} hessian: max |gpu - cpu| {d:.2e}, E {:.12} cpu {:.12}",
            r.energy, c.energy
        );
        assert!((r.energy - c.energy).abs() < 1e-10, "{case}");
        assert!(d < 1e-7, "{case}: {d:e}");
    }
}

/// The device's arithmetic with `jk: exact` (native FP64, no emulated path): `precision.fp64:
/// "emulated"` given is an input error (D41 no_effect); `auto` resolves to `native` whatever the
/// card's policy, and the record's precision is `double`.
#[test]
fn exact_runs_native_fp64() {
    let mut o = opts("hf");
    // (Hartree-Fock has no XC grid to set)
    o.as_object_mut().unwrap().remove("grid");
    o["precision"] = json!({"fp64": "emulated"});
    o["backend"] = json!("gpu");
    o["threads"] = json!(4);
    let mol = || Structure::from_xyz_str(WATER, 0, 1).unwrap();
    let Some(r) = try_session(mol(), o) else {
        return;
    };
    // an input error (D41) before any work
    let Err(e) = r else {
        panic!("precision.fp64 emulated taken with jk exact's J/K alone on the device")
    };
    let m = e.to_string();
    assert!(
        m.contains("precision.fp64") && m.contains("emulated"),
        "{m}"
    );
    let Some(mut s) = session(0, 1, &opts("hf"), "gpu") else {
        return;
    };
    let r = s.run(CalcType::Energy).unwrap();
    let resolved = serde_json::to_value(&r.resolved).unwrap();
    assert_eq!(
        resolved["settings"]["precision"]["fp64"], "native",
        "{resolved}"
    );
    assert_eq!(backend_json(&s)["precision"], "double");
}

/// The memory plan counts what the device keeps in host memory: water ωB97X-D3BJ/def2-TZVP's
/// gradient with `jk: exact` (f shells: every class up to l 3 of the J-engine, the exchange of
/// both operators and the exchange gradient) and with density fitting (its three-center kernels)
/// loads at most the images the gradient phase's `device kernels` part holds
/// (`resources.kernel_images_gib` times the driver's host copies' factor; with `jk: exact`
/// beside the XC, grid and SCF-loop kernels' 5 MiB, which `DEVICE_HOST_BYTES` holds), and density
/// fitting's data handed to the gradient (`resources.df_host_gib`, linus-gpu's `DfShared` with its
/// page-locked copies) is at most the `device DF data` part. A kernel family that grows past its
/// entry fails here, on the card class the test runs on (the gate's RTX PRO 6000: the FP64-poor
/// entries; the FP64-rich ones are the same modules' sm_90 images, measured offline, needs.rs).
#[test]
fn the_plans_device_kernels_hold_what_the_run_loads() {
    use linus_base::memory::MODULE_HOST_PER_IMAGE;
    const G: f64 = 1073741824.0;
    for jk in ["exact", "df"] {
        let o = json!({"method": "wb97x-d3bj", "basis": "def2-tzvp", "jk": jk, "threads": 4,
                       "backend": "gpu"});
        let Some(s) = try_session(Structure::from_xyz_str(WATER, 0, 1).unwrap(), o) else {
            return;
        };
        let mut s = s.unwrap();
        let plan = s.plan(CalcType::Gradient).unwrap();
        let part = |what: &str| {
            plan.memory
                .phases
                .iter()
                .find(|p| p.phase == "gradient")
                .and_then(|p| p.parts.iter().find(|q| q.what.starts_with(what)))
                .map(|q| q.bytes as f64)
        };
        let held = part("device kernels").expect("the gradient's device kernels part");
        let r = s.run(CalcType::Gradient).unwrap();
        let loaded = r.resources["kernel_images_gib"] * G;
        eprintln!(
            "jk {jk}: loaded {:.1} MiB of images, the plan holds {:.1} MiB for their copies",
            loaded / 1048576.0,
            held / 1048576.0
        );
        assert!(loaded > 0.0, "jk {jk}: no kernel images reported");
        // the small kernels beside jk exact's integral families (density fitting's part counts
        // its own)
        let small = if jk == "exact" { 5.0 * 1048576.0 } else { 0.0 };
        assert!(
            (loaded - small) * MODULE_HOST_PER_IMAGE <= held,
            "jk {jk}: {loaded} bytes of images loaded, {held} bytes held for their copies"
        );
        if jk == "df" {
            let sized = part("device DF data").expect("the gradient's device DF data part");
            let kept = r.resources["df_host_gib"] * G;
            eprintln!("jk df: the session kept {kept:.0} bytes, the plan sized {sized:.0}");
            assert!(
                kept > 0.0 && kept <= sized,
                "{kept} bytes kept, {sized} sized"
            );
        }
    }
}
