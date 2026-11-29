//! The device SCF loop on molecules whose overlap has degenerate eigenvalues (a linear molecule,
//! an atom): it takes the host loop's orthogonalizer there (`linus_gpu::scf::ScfInput::
//! host_orthogonalizer`), so its orbital-gradient measure, on which the SCF's switches decide, is
//! the CPU's to rounding. Before, cuSOLVER's basis within the degenerate groups differed from the
//! host's: N2O r2SCAN/def2-SVP had the device loop's measure at 1.005e-1 against the CPU's
//! 1.029e-1 at iteration 2 and 9.88e-3 against 1.012e-2 at iteration 5, where it dropped the
//! level shift one iteration early (the gradients then differed by 5.6e-7 Eh/bohr). Without a
//! usable device the tests skip, unless `LINUS_GPU_REQUIRED=1`.
#![cfg(feature = "gpu")]

use faer::{Mat, Par};
use linus::driver::report::Report;
use linus::{CalcOptions, CalcType, LinusError, Session, Structure};
use linus_base::linalg::{canonical_orthogonalizer, eigh};
use linus_gpu::solver::Solver;
use serde_json::{json, Value};

/// GMTKN55 W4-11 N2O (the exact-J/K sweep's `gmtkn55.W4-11.n2o`), Angstrom.
const N2O: &str = "3\nN2O\nN -1.2012680747108315 0.0 0.0\nN -0.07216815554925295 0.0 0.0\n\
                   O 1.1148317590137435 0.0 0.0\n";
const NE: &str = "1\nNe\nNe 0.0 0.0 0.0\n";
/// The sweep's `hard.LiF_r1.56` and `heavy_built.RbF` (Rb: def2 ECP).
const LIF: &str = "2\nLiF\nLi 0.0 0.0 0.0\nF 0.0 0.0 1.56\n";
const RBF: &str = "2\nRbF\nRb 0.0 0.0 0.03483225625725\nF 0.0 0.0 2.23516774374275\n";
const CH3SH: &str = include_str!("../../../tests/molecules/ch3sh.xyz");

fn required() -> bool {
    std::env::var("LINUS_GPU_REQUIRED").as_deref() == Ok("1")
}

/// The run of `xyz` with the settings `opts` on `backend` (`cpu`, or the GPU with the loop `host`
/// or `device`); None without a usable device.
fn run(xyz: &str, opts: &Value, backend: &str, calc: CalcType) -> Option<Report> {
    let mol = Structure::from_xyz_str(xyz, 0, 1).unwrap();
    let mut o = opts.clone();
    o["backend"] = match backend {
        "cpu" => json!("cpu"),
        l => json!({"kind": "gpu", "scf_loop": l}),
    };
    o["threads"] = json!(4);
    let mut s = match Session::new(mol, CalcOptions::from_json(o).unwrap()) {
        Ok(s) => s,
        Err(e @ LinusError::Backend { .. }) if !required() => {
            eprintln!("no usable GPU, skipping: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    Some(s.run(calc).unwrap_or_else(|e| panic!("{backend}: {e}")))
}

/// The overlap's kept eigenvalues (above `scf.lindep`'s 1e-8, ascending) from the host's
/// eigensolver and from the device's (cuSOLVER `syevd`, the device loop's); None without a
/// usable device.
fn kept_host_device(s: &Mat<f64>) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = s.nrows();
    let (w_host, _) = eigh(s.as_ref(), Par::Seq);
    let gpu = match linus_gpu::Gpu::new(0) {
        Ok(g) => g,
        Err(e) if !required() => {
            eprintln!("no usable GPU, skipping: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    let col: Vec<f64> = (0..n * n).map(|k| s[(k % n, k / n)]).collect();
    let mut a = gpu.upload(&col).unwrap();
    let mut w = gpu.alloc_zeros::<f64>(n).unwrap();
    Solver::new(&gpu)
        .unwrap()
        .syevd(&gpu, &mut a, n, &mut w)
        .unwrap();
    let keep = |w: Vec<f64>| w.into_iter().filter(|&v| v > 1e-8).collect::<Vec<_>>();
    Some((keep(w_host), keep(gpu.download(&w).unwrap())))
}

/// Both eigensolvers' eigenvalues give the same degenerate groups (`linus_num::degenerate`): N2O's
/// and LiF's pi and delta pairs, the Ne atom's p and d sets; none for CH3SH, whose device loop
/// keeps its own orthogonalizer.
#[test]
fn host_and_device_eigenvalues_give_the_same_groups() {
    let opts = json!({"method": "hf", "basis": "def2-svp", "output": {"overlap": true}});
    for (xyz, degenerate) in [(N2O, true), (NE, true), (LIF, true), (CH3SH, false)] {
        let r = run(xyz, &opts, "cpu", CalcType::Energy).unwrap();
        let s = r.ao.overlap.expect("output.overlap");
        let Some((host, device)) = kept_host_device(&s) else {
            return;
        };
        assert_eq!(host.len(), device.len(), "{xyz}");
        let (gh, gd) = (
            linus_num::degenerate::groups(&host),
            linus_num::degenerate::groups(&device),
        );
        assert_eq!(gh, gd, "{xyz}");
        assert_eq!(gh.is_some(), degenerate, "{xyz}: {gh:?}");
        if let Some(b) = gh {
            let sizes: Vec<usize> = b
                .windows(2)
                .map(|w| w[1] - w[0])
                .filter(|&m| m > 1)
                .collect();
            assert!(
                sizes.iter().all(|&m| m == 2 || m == 3 || m == 5),
                "{xyz}: {sizes:?}"
            );
        }
    }
}

/// The device loop takes the CPU's orthogonalizer bit for bit where the overlap is degenerate
/// (N2O, Ne, LiF): the device run's overlap is the CPU run's, bit for bit, and its X the same
/// function of it (`canonical_orthogonalizer` at `scf.lindep`, as linus_scf's run builds it), and
/// the run records the host's eigendecomposition (`timings.orthogonalizer`); CH3SH keeps the
/// device's own.
#[test]
fn degenerate_overlaps_take_the_cpu_orthogonalizer() {
    let opts =
        json!({"method": "hf", "basis": "def2-svp", "jk": "exact", "output": {"overlap": true}});
    for (xyz, degenerate) in [(N2O, true), (NE, true), (LIF, true), (CH3SH, false)] {
        let Some(dev) = run(xyz, &opts, "device", CalcType::Energy) else {
            return;
        };
        let cpu = run(xyz, &opts, "cpu", CalcType::Energy).unwrap();
        let (sd, sc) = (dev.ao.overlap.clone().unwrap(), cpu.ao.overlap.unwrap());
        let bits = |m: &Mat<f64>| -> Vec<u64> {
            (0..m.ncols())
                .flat_map(|j| (0..m.nrows()).map(move |i| (i, j)))
                .map(|(i, j)| m[(i, j)].to_bits())
                .collect()
        };
        assert_eq!(bits(&sd), bits(&sc), "{xyz}: the overlap");
        let x = |s: &Mat<f64>| canonical_orthogonalizer(s.as_ref(), 1e-8, Par::Seq);
        assert_eq!(bits(&x(&sd)), bits(&x(&sc)), "{xyz}: the orthogonalizer");
        assert_eq!(
            dev.timings.contains_key("orthogonalizer"),
            degenerate,
            "{xyz}: {:?}",
            dev.timings
        );
        assert_eq!(
            dev.to_json()["resolved"]["record"]["backend"]["scf_loop"],
            "device",
            "{xyz}"
        );
    }
}

/// The sweep's closed shells whose device loop took another path than the CPU (N2O r2SCAN, LiF
/// PBE, RbF HF; def2-SVP gradients, `jk: "exact"`): the GPU's host loop and its device loop now
/// take the CPU's path, the same steps, every iteration's energy and measure within rounding of
/// the CPU's, and end at the same energy and gradient.
#[test]
fn n2o_lif_rbf_take_the_cpu_path() {
    for (xyz, method) in [(N2O, "r2scan"), (LIF, "pbe"), (RBF, "hf")] {
        let opts = json!({"method": method, "basis": "def2-svp", "jk": "exact"});
        let mut out = Vec::new();
        for b in ["cpu", "host", "device"] {
            let Some(r) = run(xyz, &opts, b, CalcType::Gradient) else {
                return;
            };
            out.push((b, r));
        }
        let (_, cpu) = &out[0];
        let g0: Vec<f64> = cpu
            .gradient
            .as_ref()
            .unwrap()
            .iter()
            .flatten()
            .copied()
            .collect();
        for (b, r) in &out[1..] {
            let what = format!("{method} {b}");
            assert_eq!(r.scf.iterations, cpu.scf.iterations, "{what}");
            for (k, (x, y)) in r.scf.history.iter().zip(&cpu.scf.history).enumerate() {
                assert_eq!(x.step, y.step, "{what} iteration {}", k + 1);
                assert!(
                    (x.energy - y.energy).abs() < 1e-9,
                    "{what} iteration {}",
                    k + 1
                );
                // within 1e-6 relative, or the gradient's rounding near convergence
                let tol = 1e-6 * y.gmax + 1e-11;
                assert!(
                    (x.gmax - y.gmax).abs() < tol,
                    "{what} iteration {}: {:e} against {:e}",
                    k + 1,
                    x.gmax,
                    y.gmax
                );
            }
            assert!(
                (r.energy - cpu.energy).abs() < 1e-10,
                "{what}: {:e}",
                r.energy - cpu.energy
            );
            let g: Vec<f64> = r
                .gradient
                .as_ref()
                .unwrap()
                .iter()
                .flatten()
                .copied()
                .collect();
            let dg = g
                .iter()
                .zip(&g0)
                .fold(0.0f64, |m, (a, c)| m.max((a - c).abs()));
            assert!(dg < 1e-9, "{what}: gradient {dg:e}");
        }
    }
}
