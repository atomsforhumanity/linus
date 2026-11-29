//! The device accumulators: detsum's against the CPU's (linus-num's `FixedAcc`), the same bits in any
//! order; the integral-direct exchange's two-word one against its host halves.
#![cfg(feature = "gpu")]

mod common;

use common::Rng;
use linus_gpu::detsum::DetAcc;
use linus_num::det::FixedAcc;

#[test]
fn scatter_add_matches_cpu_bits_in_any_order() {
    let Some(gpu) = common::gpu() else { return };
    let (n, count) = (1000usize, 400_000usize);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let idx: Vec<i64> = (0..count)
        .map(|_| (rng.next_u64() % n as u64) as i64)
        .collect();
    let v: Vec<f64> = (0..count).map(|_| rng.wide()).collect();

    let mut cpu = FixedAcc::new(n);
    for (&i, &x) in idx.iter().zip(&v) {
        cpu.add1(i as usize, x);
        cpu.tick(1);
    }
    let cpu = cpu.to_f64();

    let mut acc = DetAcc::new(&gpu, n).unwrap();
    acc.scatter_add(&gpu, &gpu.upload(&idx).unwrap(), &gpu.upload(&v).unwrap())
        .unwrap();
    let g1 = acc.to_f64(&gpu).unwrap();

    // reversed order, in two launches
    let (ir, vr): (Vec<i64>, Vec<f64>) = idx
        .iter()
        .rev()
        .zip(v.iter().rev())
        .map(|(&i, &x)| (i, x))
        .unzip();
    let h = count / 3;
    let mut acc2 = DetAcc::new(&gpu, n).unwrap();
    acc2.scatter_add(
        &gpu,
        &gpu.upload(&ir[..h]).unwrap(),
        &gpu.upload(&vr[..h]).unwrap(),
    )
    .unwrap();
    acc2.scatter_add(
        &gpu,
        &gpu.upload(&ir[h..]).unwrap(),
        &gpu.upload(&vr[h..]).unwrap(),
    )
    .unwrap();
    let g2 = acc2.to_f64(&gpu).unwrap();

    for i in 0..n {
        assert_eq!(
            g1[i].to_bits(),
            cpu[i].to_bits(),
            "element {i}: gpu {} cpu {}",
            g1[i],
            cpu[i]
        );
        assert_eq!(g2[i].to_bits(), cpu[i].to_bits(), "element {i}, reversed");
    }
}

#[test]
fn block_sums_match_cpu_bits_at_any_block_size() {
    let Some(gpu) = common::gpu() else { return };
    let count = 1 << 20;
    let mut rng = Rng(12345);
    let v: Vec<f64> = (0..count).map(|_| rng.wide()).collect();
    let mut cpu = FixedAcc::new(1);
    for &x in &v {
        cpu.add1(0, x);
        cpu.tick(1);
    }
    let want = cpu.value(0);
    let dv = gpu.upload(&v).unwrap();
    for block in [32u32, 128, 1024] {
        let mut acc = DetAcc::new(&gpu, 1).unwrap();
        acc.sum_into_first(&gpu, &dv, block).unwrap();
        let got = acc.to_f64(&gpu).unwrap()[0];
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "block {block}: {got} vs {want}"
        );
    }
    // the plain float sum differs in the last bits; the fixed-point sum is exact to 2^-82 per term
    let naive: f64 = v.iter().sum();
    assert!((naive - want).abs() < 1e-9 * want.abs().max(1.0));
}

#[test]
fn one_element_takes_millions_of_additions() {
    // 2^21 additions of values with large low words would overflow a two-word device
    // accumulator (2^63 / 2^52 = 2048 additions); the three-word one stays exact
    let Some(gpu) = common::gpu() else { return };
    let count = 1usize << 21;
    let mut rng = Rng(777);
    let v: Vec<f64> = (0..count)
        .map(|_| {
            0.999_999
                * (2.0f64.powi(-30))
                * (1.0 + rng.uniform())
                * if rng.uniform() < 0.3 { -1.0 } else { 1.0 }
        })
        .collect();
    let mut cpu = FixedAcc::new(1);
    for &x in &v {
        cpu.add1(0, x);
        cpu.tick(1);
    }
    let mut acc = DetAcc::new(&gpu, 1).unwrap();
    acc.scatter_add(
        &gpu,
        &gpu.upload(&vec![0i64; count]).unwrap(),
        &gpu.upload(&v).unwrap(),
    )
    .unwrap();
    assert_eq!(
        acc.to_f64(&gpu).unwrap()[0].to_bits(),
        cpu.value(0).to_bits()
    );
}

#[test]
fn an_invalid_value_poisons_the_accumulator() {
    // the CPU's FixedAcc reads NaN everywhere once a value it cannot hold was added; so must the
    // device's, instead of clamping it into a finite number
    let Some(gpu) = common::gpu() else { return };
    let n = 16usize;
    for bad in [f64::NAN, f64::INFINITY, -f64::INFINITY, 1e10, -5e9] {
        let idx: Vec<i64> = (0..64).map(|i| (i % n) as i64).collect();
        let mut v: Vec<f64> = (0..64).map(|i| 0.25 * i as f64 - 3.0).collect();
        v[37] = bad;
        let mut cpu = FixedAcc::new(n);
        for (&i, &x) in idx.iter().zip(&v) {
            cpu.add1(i as usize, x);
            cpu.tick(1);
        }
        assert!(cpu.to_f64().iter().all(|x| x.is_nan()), "the CPU's, {bad}");
        let mut acc = DetAcc::new(&gpu, n).unwrap();
        acc.scatter_add(&gpu, &gpu.upload(&idx).unwrap(), &gpu.upload(&v).unwrap())
            .unwrap();
        let got = acc.to_f64(&gpu).unwrap();
        assert!(
            got.iter().all(|x| x.is_nan()),
            "scatter_add of {bad}: {got:?}"
        );
        // zeroing clears the flag with the words
        acc.zero(&gpu).unwrap();
        assert!(acc.to_f64(&gpu).unwrap().iter().all(|&x| x == 0.0));

        // the block sum: one thread's value is invalid
        let mut w = vec![1.0f64; 4096];
        w[1234] = bad;
        let mut acc = DetAcc::new(&gpu, 1).unwrap();
        acc.sum_into_first(&gpu, &gpu.upload(&w).unwrap(), 128)
            .unwrap();
        let got = acc.to_f64(&gpu).unwrap()[0];
        assert!(got.is_nan(), "sum_into_first of {bad}: {got}");
    }
    // the largest valid magnitude stays valid
    let mut acc = DetAcc::new(&gpu, 1).unwrap();
    acc.sum_into_first(&gpu, &gpu.upload(&[4294967296.0, -1.0]).unwrap(), 32)
        .unwrap();
    assert_eq!(acc.to_f64(&gpu).unwrap()[0], 4294967295.0);
}

// ---- the two-word accumulator of the integral-direct exchange (detsum2.h)

const TWO_WORD_TESTS: &str = r#"
extern "C" __global__ void t2_scatter(long long count, const long long *idx, const double *v,
    long long n, unsigned long long *acc)
{
    const long long x = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (x < count) dk_add(acc, n, idx[x], v[x]);
}
extern "C" __global__ void t2_repeat(long long count, double v, unsigned long long *acc)
{
    const long long x = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (x < count) dk_add(acc, 1, 0, v);
}
extern "C" __global__ void t2_value(long long n, const unsigned long long *acc, double *out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dk_value(acc, n, i);
}
"#;

struct TwoWord {
    scatter: linus_gpu::Kernel,
    repeat: linus_gpu::Kernel,
    value: linus_gpu::Kernel,
}

fn two_word(gpu: &linus_gpu::Gpu) -> TwoWord {
    let src = format!("{}\n{TWO_WORD_TESTS}", linus_gpu::detsum::DEVICE_SRC2);
    let k = |e: &str| gpu.kernel("detsum2_tests", &src, e).unwrap();
    TwoWord {
        scatter: k("t2_scatter"),
        repeat: k("t2_repeat"),
        value: k("t2_value"),
    }
}

/// The words of `n` elements after adding v[x] to element idx[x] (one launch per slice).
fn scatter2(gpu: &linus_gpu::Gpu, t: &TwoWord, n: usize, parts: &[(&[i64], &[f64])]) -> Vec<u64> {
    use linus_gpu::{Arg, Launch};
    let mut acc = gpu
        .alloc_zeros::<u64>(linus_gpu::detsum::words2(n))
        .unwrap();
    for (idx, v) in parts {
        let (di, dv) = (gpu.upload(idx).unwrap(), gpu.upload(v).unwrap());
        // SAFETY: t2_scatter; idx.len() indices below n and values, 2 n + 1 words.
        unsafe {
            gpu.launch(
                &t.scatter,
                Launch::linear(idx.len(), 256),
                &[
                    Arg::I64(idx.len() as i64),
                    Arg::buf(&di),
                    Arg::buf(&dv),
                    Arg::I64(n as i64),
                    Arg::buf_mut(&mut acc),
                ],
            )
        }
        .unwrap();
    }
    gpu.download(&acc).unwrap()
}

/// The device's element values of the words `w` of `n` elements (dk_value).
fn values2(gpu: &linus_gpu::Gpu, t: &TwoWord, n: usize, w: &[u64]) -> Vec<f64> {
    use linus_gpu::{Arg, Launch};
    let acc = gpu.upload(w).unwrap();
    let mut out = gpu.alloc_zeros::<f64>(n).unwrap();
    // SAFETY: t2_value; 2 n + 1 words, n outputs.
    unsafe {
        gpu.launch(
            &t.value,
            Launch::linear(n, 256),
            &[Arg::I64(n as i64), Arg::buf(&acc), Arg::buf_mut(&mut out)],
        )
    }
    .unwrap();
    gpu.download(&out).unwrap()
}

/// The same words in any order (forward in one launch, reversed in two), equal to the host's
/// split2 word sums, and the device's values equal to value2 of them.
#[test]
fn two_word_sums_are_order_independent_and_match_the_host() {
    use linus_gpu::detsum::{split2, value2};
    let Some(gpu) = common::gpu() else { return };
    let t = two_word(&gpu);
    let (n, count) = (1000usize, 400_000usize);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let idx: Vec<i64> = (0..count)
        .map(|_| (rng.next_u64() % n as u64) as i64)
        .collect();
    // values over many decades, some above 2^-21 (both words)
    let v: Vec<f64> = (0..count).map(|_| rng.wide() * 1e3).collect();
    let w1 = scatter2(&gpu, &t, n, &[(&idx, &v)]);
    let (ir, vr): (Vec<i64>, Vec<f64>) = idx
        .iter()
        .rev()
        .zip(v.iter().rev())
        .map(|(&i, &x)| (i, x))
        .unzip();
    let h = count / 3;
    let w2 = scatter2(&gpu, &t, n, &[(&ir[..h], &vr[..h]), (&ir[h..], &vr[h..])]);
    assert_eq!(w1, w2, "the words depend on the order");
    let mut host = vec![0u64; 2 * n + 1];
    for (&i, &x) in idx.iter().zip(&v) {
        let (hh, ll) = split2(x).unwrap();
        host[i as usize] = host[i as usize].wrapping_add(hh as u64);
        host[n + i as usize] = host[n + i as usize].wrapping_add(ll as u64);
    }
    assert_eq!(w1, host, "device words differ from the host's split2 sums");
    let dv = values2(&gpu, &t, n, &w1);
    for i in 0..n {
        let hv = value2(w1[i], w1[n + i]);
        assert_eq!(dv[i].to_bits(), hv.to_bits(), "element {i}");
        // within the per-addition rounding of the exact sum
        let exact: f64 = idx
            .iter()
            .zip(&v)
            .filter(|(&j, _)| j as usize == i)
            .map(|(_, &x)| x)
            .sum();
        assert!(
            (hv - exact).abs() <= 1e-12 * exact.abs().max(1.0),
            "element {i}: {hv} vs {exact}"
        );
    }
}

/// NaN, infinite and |v| >= 2^42 poison the accumulator (every element reads NaN); the largest
/// value below 2^42 does not.
#[test]
fn two_word_invalid_values_poison() {
    use linus_gpu::detsum::split2;
    let Some(gpu) = common::gpu() else { return };
    let t = two_word(&gpu);
    let big = 4398046511104.0f64;
    for bad in [f64::NAN, f64::INFINITY, -f64::INFINITY, big, -big] {
        assert!(split2(bad).is_none(), "{bad}");
        let w = scatter2(&gpu, &t, 3, &[(&[0, 1, 2], &[1.0, bad, 2.0])]);
        assert_ne!(w[6], 0, "{bad}: no flag");
        assert!(values2(&gpu, &t, 3, &w).iter().all(|x| x.is_nan()), "{bad}");
    }
    let ok = big * (1.0 - f64::EPSILON);
    assert!(split2(ok).is_some());
    let w = scatter2(&gpu, &t, 1, &[(&[0], &[ok])]);
    assert_eq!(w[2], 0);
    assert_eq!(values2(&gpu, &t, 1, &w)[0], ok);
}

/// The split at the high word's boundary (|r| = 2^-21, ties to even) as on the host.
#[test]
fn two_word_split_at_the_boundary() {
    use linus_gpu::detsum::split2;
    let Some(gpu) = common::gpu() else { return };
    let t = two_word(&gpu);
    let q = 2f64.powi(-21);
    let vals = [
        q,
        -q,
        3.0 * q,
        -3.0 * q,
        q * (1.0 + f64::EPSILON),
        0.5,
        1e-300,
        -0.0,
    ];
    for v in vals {
        let w = scatter2(&gpu, &t, 1, &[(&[0], &[v])]);
        let (h, l) = split2(v).unwrap();
        assert_eq!((w[0] as i64, w[1] as i64), (h, l), "{v:e}");
    }
    assert_eq!(split2(q), Some((0, 1 << 35)));
    assert_eq!(split2(3.0 * q), Some((2, -(1 << 35))));
}

/// MAX_ADDITIONS2 additions of the largest residual (2^-21, l = 2^35) to one element: the low
/// word holds them (2^63 - 2^35) and the element reads their exact sum.
#[test]
fn two_word_holds_its_most_additions() {
    use linus_gpu::detsum::{value2, MAX_ADDITIONS2};
    use linus_gpu::{Arg, Launch};
    let Some(gpu) = common::gpu() else { return };
    let t = two_word(&gpu);
    let q = 2f64.powi(-21);
    let count = MAX_ADDITIONS2 as usize;
    let mut acc = gpu.alloc_zeros::<u64>(3).unwrap();
    // SAFETY: t2_repeat; count additions to element 0 of 3 words.
    unsafe {
        gpu.launch(
            &t.repeat,
            Launch::linear(count, 256),
            &[Arg::I64(count as i64), Arg::F64(q), Arg::buf_mut(&mut acc)],
        )
    }
    .unwrap();
    let w = gpu.download(&acc).unwrap();
    assert_eq!((w[0], w[1] as i64, w[2]), (0, ((1i64 << 28) - 1) << 35, 0));
    let expect = count as f64 * q;
    assert_eq!(value2(w[0], w[1]), expect);
    assert_eq!(values2(&gpu, &t, 1, &w)[0], expect);
}
