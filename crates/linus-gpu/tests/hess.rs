//! The density-fitted Hessian's two-electron terms on the device when their stored intermediates
//! do not all fit it (`linus_gpu::hess::df`): the triangular solve of H in chunks of one shape
//! gives each column the same bits wherever its chunk lies, and the split store (part of H in
//! host memory, streamed back) gives the terms of the device-resident store bit for bit.
#![cfg(feature = "gpu")]

mod common;

use common::Rng;
use linus_gpu::blas::{MatMut, MatRef, Op};
use linus_gpu::linalg::Gemm;

/// The split store solves H~ = L^-1 H in chunks of columns fixed by the problem's sizes (the
/// device's chunks in place, the host's in a buffer of their own): a chunk's columns have the
/// same bits in place and in another buffer, at any offset. (cuBLAS's triangular solve picks its
/// algorithm by the shape: a column's bits do follow the number of columns solved with it, so
/// the chunks are fixed by the problem, never by the memory.)
#[test]
fn trsm_chunks_of_one_shape_give_the_same_bits_anywhere() {
    let Some(gpu) = common::gpu() else { return };
    let gemm = Gemm::new(&gpu).unwrap();
    let mut rng = Rng(0x5eed_7a11);
    // (naux, chunk width, chunks): an odd naux puts chunks at addresses of any alignment
    for (naux, w, nch) in [(5520, 2400, 3), (2555, 1984, 3), (611, 96, 4)] {
        // a well-conditioned lower triangle, column-major
        let mut l = vec![0.0; naux * naux];
        for j in 0..naux {
            for i in j..naux {
                l[i + j * naux] = if i == j {
                    1.0 + rng.uniform()
                } else {
                    (rng.uniform() - 0.5) / (naux as f64).sqrt()
                };
            }
        }
        // the last chunk narrower
        let ncol = w * nch + 37;
        let b: Vec<f64> = (0..naux * ncol).map(|_| rng.uniform() - 0.5).collect();
        let dl = gpu.upload(&l).unwrap();
        let mut whole = gpu.upload(&b).unwrap();
        let chunks: Vec<(usize, usize)> = (0..ncol)
            .step_by(w)
            .map(|c0| (c0, w.min(ncol - c0)))
            .collect();
        for &(c0, cw) in &chunks {
            gemm.trsm_lower_left(
                Op::N,
                (naux, cw),
                MatRef::new(&dl, 0, naux),
                MatMut::new(&mut whole, c0 * naux, naux),
            )
            .unwrap();
        }
        let want = gpu.download(&whole).unwrap();
        for &(c0, cw) in &chunks {
            // the chunk alone in its own buffer (the host's chunks), and one column further
            // into a larger one
            for pad in [0, 1] {
                let mut buf = gpu.alloc_zeros::<f64>((cw + pad) * naux).unwrap();
                gpu.upload_into(&mut buf, pad * naux, &b[c0 * naux..(c0 + cw) * naux])
                    .unwrap();
                gemm.trsm_lower_left(
                    Op::N,
                    (naux, cw),
                    MatRef::new(&dl, 0, naux),
                    MatMut::new(&mut buf, pad * naux, naux),
                )
                .unwrap();
                let got = gpu.download(&buf).unwrap();
                let same = got[pad * naux..]
                    .iter()
                    .zip(&want[c0 * naux..(c0 + cw) * naux])
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same, "naux {naux}: chunk {cw} at {c0}, padded by {pad}");
            }
        }
    }
}

/// The first `n` atoms of u1an39.
fn fragment(n: usize) -> linus_gpu::harness::Structure {
    let mut m = linus_gpu::harness::structure("u1an39").unwrap();
    m.z.truncate(n);
    m.positions.truncate(n);
    m
}

/// Orbital-like columns (nbf x nc, column-major).
fn orbitals(nbf: usize, nc: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..nbf * nc).map(|_| (rng.uniform() - 0.5) * 0.5).collect()
}

/// The split store (H's rows beyond the device's in host memory, W~ and Z formed again) gives the
/// Hessian terms and F^x C of the device-resident store bit for bit, with none or some of the
/// rows on the device, at a chunk's end or within a chunk: closed and open shells, a global hybrid's call (J and K) and
/// a range-separated hybrid's polarization call (K of an operator with an erf part); and its
/// allocations stay within the workspace it granted.
#[test]
fn the_split_store_gives_the_device_stores_bits() {
    use linus_gpu::cpu::Operator;
    use linus_gpu::hess::df::{h_chunks, GpuDfHess, GpuDfHessOptions};
    let Some(gpu) = common::gpu() else { return };
    let mol = fragment(12);
    let basis = linus_gpu::harness::basis(&mol, "def2-svp").unwrap();
    let aux = linus_gpu::harness::basis(&mol, "def2-universal-jkfit").unwrap();
    let (nbf, naux) = (basis.nbf, aux.nbf);
    let (ca, cb) = (orbitals(nbf, 24, 3), orbitals(nbf, 21, 5));
    let wk = Operator::Attenuated {
        coulomb: 1.0 + 0.157706,
        long_range: 0.842294,
        omega: 0.3,
    };
    // (orbitals per channel, weights, a_x, the Coulomb terms, operator)
    type Case<'a> = (Vec<(&'a [f64], usize)>, Vec<f64>, f64, bool, Operator);
    let cases: [Case; 3] = [
        (vec![(&ca, 24)], vec![2.0], 0.2, true, Operator::Coulomb),
        (
            vec![(&ca, 24), (&cb, 21)],
            vec![1.0, 1.0],
            0.2,
            true,
            Operator::Coulomb,
        ),
        (vec![(&ca, 24)], vec![2.0], 0.25, false, wk),
    ];
    // chunks of about a third of the largest channel's H: three of them
    let chunk = 8 * 3 * nbf * 24 * naux / 3 + 8;
    assert_eq!(h_chunks(3 * nbf, 24, naux, chunk).len(), 3);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (ci, (occ, f, a_x, want_j, op)) in cases.iter().enumerate() {
        let ncols: Vec<usize> = occ.iter().map(|o| o.1).collect();
        let run = |device_rows: Option<usize>| {
            let opts = GpuDfHessOptions {
                h_chunk_bytes: chunk,
                h_device_rows: device_rows,
                ..GpuDfHessOptions::default()
            };
            let mut h = GpuDfHess::new(&gpu, &basis, &aux, &opts).unwrap();
            h.prepare_operator(&gpu, op).unwrap();
            let store = h
                .grant_calls(&gpu, &ncols, &[(*a_x != 0.0, op.has_erf())], None)
                .unwrap();
            let p = h.compute(&gpu, occ, f, *a_x, *want_j, op).unwrap();
            let violations = h.workspace_violations();
            assert!(
                violations.is_empty(),
                "case {ci}, {device_rows:?} rows on the device: {violations:?}"
            );
            (
                store,
                bits(&p.hess),
                p.fxo.iter().map(|x| bits(x)).collect::<Vec<_>>(),
            )
        };
        let (store, hess, fxo) = run(None);
        assert_eq!(store.split, None, "case {ci}");
        assert_eq!(store.host_bytes, 0, "case {ci}");
        // no row on the device; a chunk's end; within a chunk (its device rows copied into the
        // buffer of the chunks with host rows for the solve); within the last one
        let ends: Vec<usize> = h_chunks(3 * nbf, 24, naux, chunk)
            .iter()
            .map(|c| c.end)
            .collect();
        for k in [0, ends[0], ends[0] + 7, ends[1] + 1] {
            let (sp, h2, f2) = run(Some(k));
            let kd = sp.split.clone().unwrap();
            assert!(kd.iter().all(|&r| r == k), "case {ci}: {kd:?}");
            assert!(sp.host_bytes > 0, "case {ci}");
            assert!(
                h2 == hess,
                "case {ci}, {k} rows on the device: the Hessian terms"
            );
            assert!(f2 == fxo, "case {ci}, {k} rows on the device: F^x C");
        }
    }
}
