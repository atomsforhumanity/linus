//! What the linus-gpu examples share: the command line's options, the median of repeated
//! timings, orthonormal test orbitals and their densities, device timing.
#![allow(
    dead_code,
    reason = "each example compiles this module as its own and uses a part"
)]

use linus_gpu::{Gpu, GpuError};

/// Device milliseconds of the work `f` queues on `gpu`'s stream, from timing marks around it
/// (waits for the work).
pub fn device_ms(gpu: &Gpu, f: impl FnOnce() -> Result<(), GpuError>) -> Result<f64, GpuError> {
    let start = gpu.mark()?;
    f()?;
    Ok(start.seconds_until(&gpu.mark()?)? * 1e3)
}

/// The value after `name` on the command line (`name value`), if given.
pub fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// Whether the switch `name` is on the command line.
pub fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// The median of `v` (the upper of the two middle values for an even count).
pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The median of repeated calls after the first (which compiles and warms up), or the first
/// alone.
pub fn median_warm(v: &[f64]) -> f64 {
    median(if v.len() > 1 { &v[1..] } else { v }.to_vec())
}

/// n x o column-major orbitals: a deterministic pseudo-random matrix, columns made orthonormal
/// (Gram-Schmidt) so the magnitudes are those of a molecule's orbitals (the engines' work
/// depends on the sizes, not on the values).
pub fn orbitals(n: usize, o: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut c: Vec<f64> = (0..n * o)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
        .collect();
    for j in 0..o {
        for k in 0..j {
            let d: f64 = (0..n).map(|i| c[i + j * n] * c[i + k * n]).sum();
            for i in 0..n {
                c[i + j * n] -= d * c[i + k * n];
            }
        }
        let nrm = (0..n).map(|i| c[i + j * n].powi(2)).sum::<f64>().sqrt();
        for i in 0..n {
            c[i + j * n] /= nrm;
        }
    }
    c
}

/// f C C^T of the first `o` columns of `c` (n x n, column-major). Each element sums over k in
/// order, so the bits do not depend on the threads (the rows of C are copied out contiguous
/// first: a large system's density took minutes with C's strided columns).
pub fn density(c: &[f64], n: usize, o: usize, f: f64) -> Vec<f64> {
    use rayon::prelude::*;
    let mut ct = vec![0.0; n * o];
    for k in 0..o {
        for i in 0..n {
            ct[i * o + k] = c[i + k * n];
        }
    }
    let mut d = vec![0.0; n * n];
    d.par_chunks_mut(n).enumerate().for_each(|(j, col)| {
        let cj = &ct[j * o..(j + 1) * o];
        for (i, x) in col.iter_mut().enumerate() {
            let ci = &ct[i * o..(i + 1) * o];
            *x = f * ci.iter().zip(cj).map(|(a, b)| a * b).sum::<f64>();
        }
    });
    d
}

/// The density of the integral-direct benchmarks (row-major, symmetric, of `basis`): with
/// `--orbitals FILE --nocc N` on the command line, `f` C C^T of the N orbitals in FILE (nbf x N
/// column-major f64, little endian, e.g. converged orbitals from linus's `output.orbitals`);
/// else the overlap matrix with a small fixed random perturbation (a density's decay, steeper
/// than a converged one's; `f` not applied).
pub fn bench_density(
    args: &[String],
    basis: &linus_gpu::cpu::BasisSet,
    f: f64,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let n = basis.nbf;
    if let Some(file) = arg(args, "--orbitals") {
        let nocc: usize = arg(args, "--nocc").ok_or("--nocc N")?.parse()?;
        let raw = std::fs::read(file)?;
        if raw.len() != 8 * n * nocc {
            return Err(format!("{} bytes, expected {}", raw.len(), 8 * n * nocc).into());
        }
        let c: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        return Ok(density(&c, n, nocc, f));
    }
    let (s, _) = linus_ints::reference::oneshot::overlap_kinetic(basis);
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / 9.0072e15;
            let v = s[i * n + j] * (1.0 + 0.3 * (r - 0.5));
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    Ok(d)
}
