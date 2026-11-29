//! The integral-direct J/K's gradient per call (`linus_gpu::direct::GpuDirectGrad`): the host
//! packing (J-engine and exchange derivative pairs), the device setup, then the gradient of one
//! closed-shell density (B3LYP's exact-exchange fraction unless `--ax`), repeated, J and K
//! separately (device events). One JSON line.
//!
//! ```text
//! direct_grad_bench --xyz FILE [--basis def2-svp] [--thresh 1e-12] [--reps 3]
//!                   [--ax 0.2 | --rsh COULOMB,LONG_RANGE,OMEGA] [--orbitals FILE --nocc N] [--profile]
//! ```
//!
//! `--rsh`: a range-separated hybrid's exchange, the attenuated operator
//! coulomb / r + long_range erf(omega r) / r (wB97X: 0.157706,0.842294,0.3) with a_x 1 (not
//! with `--ax`).
//!
//! `--profile`: the exchange's device seconds per ordered class pair (`k_classes`, summed over
//! the calls; the launches then separated by device events).
//!
//! The density: 2 C C^T of N occupied orbitals (`--orbitals`: nbf x N column-major f64, little
//! endian, e.g. converged orbitals from linus's `output.orbitals`), else the overlap matrix with
//! a small random perturbation (a density's decay, steeper than a converged one's).

mod common;

use common::{arg, flag, median_warm};
use linus_gpu::cpu::{DerivOrder, Operator, PairOptions, PairSet};
use linus_gpu::direct::{DirectGradHost, DirectGradOptions, GpuDirectGrad, GradExchange, Profile};
use linus_gpu::harness;
use serde_json::json;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let xyz = arg(&args, "--xyz").ok_or("--xyz FILE")?;
    let basis_name = arg(&args, "--basis").unwrap_or_else(|| "def2-svp".into());
    let thresh: f64 = arg(&args, "--thresh").map_or(Ok(1e-12), |v| v.parse())?;
    let reps: usize = arg(&args, "--reps").map_or(Ok(3), |v| v.parse())?;
    let mut a_x: f64 = arg(&args, "--ax").map_or(Ok(0.2), |v| v.parse())?;
    let mut op = Operator::Coulomb;
    if let Some(v) = arg(&args, "--rsh") {
        if arg(&args, "--ax").is_some() {
            return Err("--rsh carries its coefficients (a_x 1): not with --ax".into());
        }
        let x = v
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?;
        let [coulomb, long_range, omega] = x[..] else {
            return Err("--rsh COULOMB,LONG_RANGE,OMEGA".into());
        };
        op = Operator::Attenuated {
            coulomb,
            long_range,
            omega,
        };
        a_x = 1.0;
    }
    let mol = harness::load_xyz(std::path::Path::new(&xyz))?;
    let basis = harness::basis(&mol, &basis_name)?;
    let n = basis.nbf;
    let gpu = harness::gpu().ok_or("no GPU")?;
    let d = common::bench_density(&args, &basis, 2.0)?;
    let t = Instant::now();
    let pairs = PairSet::build(&basis, PairOptions::with_order(DerivOrder::One));
    let _ = pairs.deriv_bounds();
    let t_pairs = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let opts = DirectGradOptions {
        profile: if flag(&args, "--profile") {
            Profile::Stats
        } else {
            Profile::Off
        },
        ..DirectGradOptions::new(thresh)
    };
    let host = DirectGradHost::new(&basis, &pairs, opts, Some(GradExchange { a_x, op }))?;
    let t_pack = t.elapsed().as_secs_f64();
    let host_mib = |v: usize| v as f64 / 1048576.0;
    let k_bytes = host.k.as_ref().map_or(0, |k| {
        8 * (k.rec.len() + k.prim.len() + k.pq.len() + k.pqd.len() + k.peo.len() + k.gkey.len())
            + 4 * (k.pinfo.len() + k.gperm.len() + k.ginfo.len())
    });
    let k_pairs = host.k.as_ref().map_or(0, |k| k.npairs());
    let t = Instant::now();
    let mut eng = GpuDirectGrad::new(&gpu, &host)?;
    gpu.synchronize()?;
    let t_device = t.elapsed().as_secs_f64();
    let dd = gpu.upload(&d)?;
    let (mut tj, mut tk, mut tw) = (Vec::new(), Vec::new(), Vec::new());
    let mut first: Option<Vec<[f64; 3]>> = None;
    let mut bitwise = true;
    for _ in 0..reps.max(1) {
        let (j0, k0) = (eng.times().j, eng.times().k);
        let t = Instant::now();
        let g = eng.gradient(&gpu, &dd, true)?;
        tw.push(t.elapsed().as_secs_f64());
        tj.push(eng.times().j - j0);
        tk.push(eng.times().k - k0);
        match &first {
            None => first = Some(g),
            Some(f) => {
                bitwise &= f
                    .iter()
                    .flatten()
                    .zip(g.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            }
        }
    }
    let gmax = first.as_ref().map_or(0.0, |g| {
        g.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()))
    });
    let k_classes = opts.profile.on().then(|| {
        eng.k_class_seconds()
            .iter()
            .filter(|(_, t)| *t > 0.0)
            .map(|(n, t)| json!([n, t]))
            .collect::<Vec<_>>()
    });
    let row = json!({
        "xyz": xyz,
        "basis": basis_name,
        "nbf": n,
        "natom": mol.positions.len(),
        "thresh": thresh,
        "a_x": a_x,
        "t_pairs": t_pairs,
        "t_pack": t_pack,
        "t_device": t_device,
        "k_pairs": k_pairs,
        "k_host_mib": host_mib(k_bytes),
        "device_mib": host_mib(eng.device_bytes()),
        "j_s": median_warm(&tj),
        "k_s": median_warm(&tk),
        "wall_s": median_warm(&tw),
        "j_all": tj,
        "k_all": tk,
        "bitwise": bitwise,
        "gmax": gmax,
        "k_classes": k_classes,
    });
    println!("{row}");
    Ok(())
}
