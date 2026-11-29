//! The integral-direct J/K per build (`linus_gpu::direct`): setup, then J and K of one density,
//! each repeated, with the exchange's time per class pair (device events) and its statistics
//! (the engine's profiling, `DirectJkOptions::profile`: kets scanned and quartets kept; with
//! `--profile additions` the most additions to one accumulator element against the setup's
//! bound, at the cost of an atomic per addition in the times). One JSON line, with a hash of J's
//! and K's bits (`j_bits`, `k_bits`: two builds or versions with equal hashes are bitwise equal).
//!
//! ```text
//! direct_bench --xyz FILE [--basis def2-svp] [--thresh 1e-12] [--reps 3]
//!              [--orbitals FILE --nocc N] [--jfactors 1,0.1,0.01,0.001] [--build-thresh T]
//!              [--profile off|stats|additions] [--k-operator c,l,omega]
//!              [--block-form rich|lean]
//! ```
//!
//! `--block-form`: the exchange's block form of that device class instead of the card's own
//! (`BlockForm::of_device`, as linus's device policy chooses it; the same K bit for bit, another
//! speed).
//!
//! `--k-operator 0.157706,0.842294,0.3`: K of the attenuated operator c / r + l erf(omega r) / r
//! (wB97X's here; the kernels compiled with `DK_ATTEN`), J of 1/r.
//!
//! `--profile off`: the engine without profiling (the production kernels, no statistics atomics and
//! no events per launch): the J and K times as a build takes them, no per-class-pair table.
//! `stats` (the default) and `additions` as described above.
//!
//! `--build-thresh`: the builds at T instead of `--thresh` (the layout's): a T no quartet passes
//! times the exchange's screening scan alone. `--prim-factors 0.01,0.001,0`: K again with each
//! primitive-quartet factor (`DirectJkOptions::quartet_prim_factor`), its time and its difference from the
//! last factor's K (max |dK| over max |K|, and in tr(D K)).
//!
//! `--jfactors`: J again with each J-engine threshold factor (`DirectJkOptions::j_factor`), built
//! at `--thresh` (not `--build-thresh`), its time and its difference from the last factor's J
//! (max |dJ| over max |J|, and in tr(D J)).
//!
//! The density: C C^T of N occupied orbitals (`--orbitals`: nbf x N column-major f64, little
//! endian, e.g. converged orbitals from linus's `output.orbitals`), else the overlap matrix with
//! a small random perturbation (it decays as a density does, so screening has work to do, but
//! more steeply than a converged density: the converged orbitals are the measure).

mod common;

use common::{arg, device_ms, median_warm};
use linus_gpu::direct::{
    BlockForm, DirectJkHost, DirectJkOptions, GpuDirectJk, MatMut, MatRef, Profile,
};
use linus_gpu::harness;
use serde_json::{json, Map, Value};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let xyz = arg(&args, "--xyz").ok_or("--xyz FILE")?;
    let basis_name = arg(&args, "--basis").unwrap_or_else(|| "def2-svp".into());
    let thresh: f64 = arg(&args, "--thresh").map_or(Ok(1e-12), |v| v.parse())?;
    let reps: usize = arg(&args, "--reps").map_or(Ok(3), |v| v.parse())?;
    let bthresh: f64 = arg(&args, "--build-thresh").map_or(Ok(thresh), |v| v.parse())?;
    let mol = harness::load_xyz(std::path::Path::new(&xyz))?;
    let basis = harness::basis(&mol, &basis_name)?;
    let n = basis.nbf;
    let gpu = harness::gpu().ok_or("no GPU")?;
    let t = Instant::now();
    let d = common::bench_density(&args, &basis, 1.0)?;
    let t_density = t.elapsed().as_secs_f64();
    let t = Instant::now();
    // the statistics, and with --profile additions the additions per accumulator element (their
    // atomics change the times)
    let profile = match arg(&args, "--profile").as_deref() {
        Some("off") => Profile::Off,
        Some("additions") => Profile::Additions,
        Some("stats") => Profile::Stats,
        None => Profile::Stats,
        Some(x) => return Err(format!("--profile {x}: off, stats or additions").into()),
    };
    let block_form = match arg(&args, "--block-form").as_deref() {
        None => BlockForm::of_device(gpu.info()),
        Some("rich") => BlockForm::Rich,
        Some("lean") => BlockForm::Lean,
        Some(x) => return Err(format!("--block-form {x}: rich or lean").into()),
    };
    let opts = DirectJkOptions {
        profile,
        block_form,
        ..DirectJkOptions::new(thresh)
    };
    let host = DirectJkHost::new(&basis, None, opts)?;
    let t_pack = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut e = GpuDirectJk::new(&gpu, &host)?;
    if let Some(v) = arg(&args, "--k-operator") {
        let c: Vec<f64> = v.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let [coulomb, long_range, omega] = c[..] else {
            return Err("--k-operator coulomb,long_range,omega".into());
        };
        e.set_k_operator(
            &gpu,
            linus_gpu::cpu::Operator::Attenuated {
                coulomb,
                long_range,
                omega,
            },
        )?;
    }
    gpu.synchronize()?;
    let t_device = t.elapsed().as_secs_f64();
    let dd = gpu.upload(&d)?;
    let mut j = gpu.alloc_zeros::<f64>(n * n)?;
    let mut k = gpu.alloc_zeros::<f64>(n * n)?;
    let (mut tj, mut tk) = (Vec::new(), Vec::new());
    for _ in 0..reps.max(1) {
        tj.push(device_ms(&gpu, || {
            e.build(
                &gpu,
                MatRef::new(&dd, 0, n),
                bthresh,
                Some(MatMut::new(&mut j, 0, n)),
                None,
            )
        })?);
        tk.push(device_ms(&gpu, || {
            e.build(
                &gpu,
                MatRef::new(&dd, 0, n),
                bthresh,
                None,
                Some(MatMut::new(&mut k, 0, n)),
            )
        })?);
    }
    // J and K of the timed builds (before --prim-factors reuses k)
    let jv = gpu.download(&j)?;
    let kv = gpu.download(&k)?;
    let ej: f64 = jv.iter().zip(&d).map(|(a, b)| a * b).sum::<f64>();
    let ek: f64 = kv.iter().zip(&d).map(|(a, b)| a * b).sum::<f64>();
    // the matrices' bits (FNV-1a over each element's f64 bits): equal hashes, bitwise equal J or K
    let bits = |v: &[f64]| {
        v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
            x.to_bits()
                .to_le_bytes()
                .iter()
                .fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
        })
    };
    let (hj, hk) = (bits(&jv), bits(&kv));
    let mut pf_rows = Vec::new();
    if let Some(list) = arg(&args, "--prim-factors") {
        let factors: Vec<f64> = list
            .split(',')
            .map(|x| x.parse())
            .collect::<Result<_, _>>()?;
        let mut ks = Vec::new();
        for &f in &factors {
            let mut h = host.clone();
            h.opts.quartet_prim_factor = f;
            let mut ef = GpuDirectJk::new(&gpu, &h)?;
            let mut ts = Vec::new();
            for _ in 0..2 {
                ts.push(device_ms(&gpu, || {
                    ef.build(
                        &gpu,
                        MatRef::new(&dd, 0, n),
                        bthresh,
                        None,
                        Some(MatMut::new(&mut k, 0, n)),
                    )
                })?);
            }
            ks.push((f, median_warm(&ts), gpu.download(&k)?));
        }
        let (_, _, kref) = ks.last().ok_or("no factors")?;
        let scale = kref.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (f, ms, kv) in &ks {
            let err = kv
                .iter()
                .zip(kref)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            let de: f64 = kv
                .iter()
                .zip(kref)
                .zip(&d)
                .map(|((a, b), x)| (a - b) * x)
                .sum();
            pf_rows.push(json!({
                "prim_factor": f,
                "k_ms": ms,
                "rel_err": err / scale,
                "d_tr_dk": de,
            }));
        }
    }
    let builds = tk.len() as f64;
    let classes: Map<String, Value> = e
        .k_class_seconds()
        .iter()
        .filter(|(_, s)| *s > 0.0)
        .map(|(name, s)| (name.to_string(), json!(s / builds)))
        .collect();
    let class_counts = e.k_class_counts(&gpu)?;
    let counts: Map<String, Value> = class_counts
        .iter()
        .filter(|c| c.scanned > 0)
        .map(|c| (c.name.to_string(), json!([c.scanned, c.kept])))
        .collect();
    // --profile additions: the most additions to one element of the exchange's accumulator per
    // class pair (the last build) against the setup's bound (ExchangeHost::adds_bound, in the
    // launches' order)
    let adds: Map<String, Value> = class_counts
        .iter()
        .zip(&host.k.adds_bound)
        .filter(|(c, _)| c.most_adds > 0)
        .map(|(c, b)| (c.name.to_string(), json!([c.most_adds, b])))
        .collect();
    let regs: Map<String, Value> = e
        .k_kernel_resources()
        .iter()
        .map(|(name, r, l)| (name.to_string(), json!([r, l])))
        .collect();
    let jprims: Vec<usize> = (0..=linus_gpu::kernels::jengine_gen::MAX_K)
        .map(|l| host.j.nprim(l))
        .collect();
    let mut jf_rows = Vec::new();
    if let Some(list) = arg(&args, "--jfactors") {
        let factors: Vec<f64> = list
            .split(',')
            .map(|x| x.parse())
            .collect::<Result<_, _>>()?;
        let mut js = Vec::new();
        for &f in &factors {
            let mut h = host.clone();
            h.opts.j_factor = f;
            let mut ef = GpuDirectJk::new(&gpu, &h)?;
            let mut ts = Vec::new();
            for _ in 0..2 {
                ts.push(device_ms(&gpu, || {
                    ef.build(
                        &gpu,
                        MatRef::new(&dd, 0, n),
                        thresh,
                        Some(MatMut::new(&mut j, 0, n)),
                        None,
                    )
                })?);
            }
            js.push((f, median_warm(&ts), gpu.download(&j)?));
        }
        let (_, _, jref) = js.last().ok_or("no factors")?;
        let scale = jref.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (f, ms, jv) in &js {
            let err = jv
                .iter()
                .zip(jref)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            let de: f64 = jv
                .iter()
                .zip(jref)
                .zip(&d)
                .map(|((a, b), x)| (a - b) * x)
                .sum();
            jf_rows.push(json!({
                "j_factor": f,
                "j_ms": ms,
                "rel_err": err / scale,
                "d_tr_dj": de,
            }));
        }
    }
    let row = json!({
        "xyz": xyz,
        "basis": basis_name,
        "nbf": n,
        "pairs": host.k.npairs(),
        "thresh": thresh,
        "gpu": gpu.info().name,
        "setup_s": {"density": t_density, "pack": t_pack, "device": t_device},
        "device_gib": e.device_bytes() as f64 / 1073741824.0,
        "j_ms": tj,
        "k_ms": tk,
        "j_ms_median": median_warm(&tj),
        "k_ms_median": median_warm(&tk),
        "k_class_s": classes,
        "tr_dj": ej,
        "tr_dk": ek,
        "j_bits": format!("{hj:016x}"),
        "k_bits": format!("{hk:016x}"),
        "j_factors": jf_rows,
        "k_regs_local": regs,
        "k_scanned_kept": counts,
        "k_most_adds": adds,
        "j_prims_by_degree": jprims,
        "prim_factors": pf_rows,
    });
    println!("{row}");
    Ok(())
}
