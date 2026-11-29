#![allow(dead_code)]

/// Device 0, or None (test skipped) when this machine has no usable GPU. With
/// LINUS_GPU_REQUIRED=1 a missing GPU fails the test instead.
#[cfg(feature = "gpu")]
pub fn gpu() -> Option<linus_gpu::Gpu> {
    linus_gpu::harness::gpu()
}

/// Deterministic pseudo-random numbers (xorshift64*).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Signed values spread over many decades, as quadrature contributions are.
    pub fn wide(&mut self) -> f64 {
        let mag = 10f64.powf(-14.0 + 17.0 * self.uniform());
        if self.uniform() < 0.5 {
            -mag
        } else {
            mag
        }
    }
}

/// The water dimer: a small system with little to screen (with a dense density, every class
/// pair of its basis contributes).
pub const WATER2: &str = "6\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\nO 2.9 0.1 0.2\nH 3.3 0.9 0.5\nH 3.4 -0.6 0.6\n";

/// A density-like symmetric matrix (row-major): the overlap matrix of `basis` (decaying as a
/// density does) with a relative random perturbation, so that screening by density has
/// something to do.
pub fn density(basis: &linus_gpu::cpu::BasisSet, seed: u64) -> Vec<f64> {
    let n = basis.nbf;
    let (s, _) = linus_ints::reference::oneshot::overlap_kinetic(basis);
    let mut rng = Rng(seed);
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = s[i * n + j] * (1.0 + 0.3 * (rng.uniform() - 0.5));
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    d
}

/// A dense random symmetric matrix (entries uniform in [-0.5, 0.5)) as a density of `basis`:
/// nothing screens, every class pair contributes.
pub fn dense_density(basis: &linus_gpu::cpu::BasisSet, seed: u64) -> Vec<f64> {
    let n = basis.nbf;
    let mut rng = Rng(seed);
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = rng.uniform() - 0.5;
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    d
}

/// The largest |a - b| over the largest |b|, and that largest |b|.
pub fn rel(a: &[f64], b: &[f64]) -> (f64, f64) {
    let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let err = a
        .iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    (err / scale, scale)
}

/// Whether `a` and `b` are the same bit for bit.
pub fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
