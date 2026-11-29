//! The gradient of the integral-direct J/K on the device against linus-ints' four-center
//! derivative contractions (`Eri4DerivPlan`, the CPU's exact gradient): J by the J-engine's
//! derivative pass, K by the derivative quartets (1/r and range-separated hybrids' attenuated
//! operators); bitwise run to run.
#![cfg(feature = "gpu")]

mod common;

use common::{bitwise, dense_density, density, rel, WATER2};
use linus_gpu::cpu::{BasisSet, DerivOrder, Operator, PairOptions, PairSet};
use linus_gpu::detsum::DetAcc;
use linus_gpu::direct::coulomb::GpuJEngine;
use linus_gpu::direct::exchange_grad::GpuExchangeGrad;
use linus_gpu::direct::{
    DirectGradHost, DirectGradOptions, DirectJkHost, DirectJkOptions, ExchangeGradHost,
    GpuDirectGrad, GpuDirectJk, GradExchange, JEngineHost, MatMut, MatRef, Profile,
};
use linus_gpu::harness;
use linus_ints::contract::DensityTerms;
use linus_ints::{Eri4DerivOptions, Eri4DerivPlan};

/// The CPU's four-center gradient of `terms` at `thresh` (derivative pairs of order one).
fn cpu_grad(basis: &BasisSet, terms: &DensityTerms, thresh: f64) -> Vec<f64> {
    cpu_grad_op(basis, terms, thresh, Operator::Coulomb)
}

/// [`cpu_grad`] with the two-electron operator `op`.
fn cpu_grad_op(basis: &BasisSet, terms: &DensityTerms, thresh: f64, op: Operator) -> Vec<f64> {
    let pairs = PairSet::build(basis, PairOptions::with_order(DerivOrder::One));
    let plan = Eri4DerivPlan::new(
        basis,
        &pairs,
        DerivOrder::One,
        Eri4DerivOptions { thresh, op },
    )
    .unwrap();
    let mut ws = plan.workspace(terms.coulomb.len());
    let mut g = vec![[0.0; 3]; basis.natom()];
    plan.gradient(terms, &mut g, &mut ws);
    g.iter().flatten().copied().collect()
}

/// The J-engine's gradient of E_J = 1/2 sum D_ab (ab|cd) D_cd.
fn device_j_grad(gpu: &linus_gpu::Gpu, basis: &BasisSet, d: &[f64], thresh: f64) -> Vec<f64> {
    let host = JEngineHost::new(basis, None, true).unwrap();
    let mut e = GpuJEngine::new(gpu, &host).unwrap();
    let dd = gpu.upload(d).unwrap();
    let mut acc = DetAcc::new(gpu, 3 * e.natom()).unwrap();
    e.gradient(gpu, MatRef::new(&dd, 0, basis.nbf), thresh, 1.0, &mut acc)
        .unwrap();
    acc.to_f64(gpu).unwrap()
}

/// J's gradient against the CPU's nearly unscreened one at the J-engine's thresholds; bitwise
/// run to run.
#[test]
fn j_gradient_matches_the_cpu() {
    let Some(gpu) = harness::gpu() else { return };
    for name in ["la18", "u1an39"] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, "def2-svp").unwrap();
        let d = density(&basis, 5);
        let jterms = DensityTerms::default().coulomb(0.5, &d, &d);
        let gref = cpu_grad(&basis, &jterms, 1e-16);
        // the CPU's own J screening error at its gradient threshold, for scale
        let (ecpu, _) = rel(&cpu_grad(&basis, &jterms, 1e-12), &gref);
        eprintln!("{name}/def2-svp the CPU's J gradient at thresh 1e-12: {ecpu:.2e}");
        for (thresh, tol) in [(1e-14, 1e-11), (1e-12, 1e-9)] {
            let a = device_j_grad(&gpu, &basis, &d, thresh);
            let (e, s) = rel(&a, &gref);
            eprintln!("{name}/def2-svp J gradient, thresh {thresh:e}: {e:.2e} (max {s:.3})");
            assert!(e < tol, "{name} J gradient at {thresh:e}: {e:e}");
            let b = device_j_grad(&gpu, &basis, &d, thresh);
            assert!(bitwise(&a, &b), "{name}: J gradient not bitwise run to run");
        }
    }
}

/// The exchange gradient of sum_t c_t sum (ab|cd) X_t,ac X_t,bd on the device (the CPU's
/// derivative pairs, quartets at `thresh`).
fn device_k_grad(
    gpu: &linus_gpu::Gpu,
    basis: &BasisSet,
    dens: &[&[f64]],
    coefs: &[f64],
    thresh: f64,
) -> Vec<f64> {
    device_k_grad_op(gpu, basis, dens, coefs, thresh, Operator::Coulomb)
}

/// [`device_k_grad`] with the integrals of the operator `op`.
fn device_k_grad_op(
    gpu: &linus_gpu::Gpu,
    basis: &BasisSet,
    dens: &[&[f64]],
    coefs: &[f64],
    thresh: f64,
    op: Operator,
) -> Vec<f64> {
    let pairs = PairSet::build(basis, PairOptions::with_order(DerivOrder::One));
    let host = ExchangeGradHost::new(basis, &pairs, thresh, op).unwrap();
    let mut e = gpu
        .compile_batch(|| GpuExchangeGrad::new(gpu, &host, Profile::Off))
        .unwrap();
    let dd = gpu.upload(&dens.concat()).unwrap();
    let mut acc = DetAcc::new(gpu, 3 * e.natom()).unwrap();
    e.gradient(gpu, &dd, coefs, &mut acc).unwrap();
    acc.to_f64(gpu).unwrap()
}

/// The CPU's exchange terms of `dens` with `coefs`.
fn exchange_terms<'a>(dens: &[&'a [f64]], coefs: &[f64]) -> DensityTerms<'a> {
    dens.iter()
        .zip(coefs)
        .fold(DensityTerms::default(), |t, (d, &c)| t.exchange(c, d, d))
}

/// K's gradient against the CPU's at the same threshold (the same quartets): a closed shell's
/// one density and an open shell's two, at the default threshold and a looser one; bitwise run
/// to run.
#[test]
fn k_gradient_matches_the_cpu() {
    let Some(gpu) = harness::gpu() else { return };
    for name in ["la18", "u1an39"] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, "def2-svp").unwrap();
        let (da, db) = (density(&basis, 5), density(&basis, 9));
        let closed: [&[f64]; 1] = [&da];
        let open: [&[f64]; 2] = [&da, &db];
        for (what, dens, coefs) in [
            ("closed", &closed[..], &[-0.25][..]),
            ("open", &open[..], &[-0.5, -0.5][..]),
        ] {
            for thresh in [1e-12, 1e-10] {
                let gref = cpu_grad(&basis, &exchange_terms(dens, coefs), thresh);
                let a = device_k_grad(&gpu, &basis, dens, coefs, thresh);
                let (e, s) = rel(&a, &gref);
                eprintln!(
                    "{name}/def2-svp K gradient, {what} shell, thresh {thresh:e}: {e:.2e} (max {s:.3})"
                );
                assert!(e < 1e-12, "{name} {what} K gradient at {thresh:e}: {e:e}");
                let b = device_k_grad(&gpu, &basis, dens, coefs, thresh);
                assert!(bitwise(&a, &b), "{name}: K gradient not bitwise run to run");
            }
        }
    }
}

/// A dense random density on the water dimer (little to screen): with def2-SVP every ordered
/// class pair of s, p, d shells, with def2-TZVP every one up to (ff|ff) (f shells on the
/// oxygens), the exchange's gradient against the CPU's (with def2-TZVP also of wB97X's attenuated
/// operator; tests/direct_grad's range-separated test takes the other operators at def2-SVP);
/// with def2-TZVP also J's (the J-engine's bras to degree 7); bitwise run to run.
#[test]
fn gradient_of_a_dense_density() {
    let Some(gpu) = harness::gpu() else { return };
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    for name in ["def2-svp", "def2-tzvp"] {
        let basis = harness::basis(&mol, name).unwrap();
        let d = dense_density(&basis, 11);
        let ops = if name == "def2-tzvp" {
            vec![Operator::Coulomb, rsh_operators()[0]]
        } else {
            vec![Operator::Coulomb]
        };
        for op in ops {
            let terms = DensityTerms::default().exchange(-0.25, &d, &d);
            let gref = cpu_grad_op(&basis, &terms, 1e-16, op);
            let a = device_k_grad_op(&gpu, &basis, &[&d], &[-0.25], 1e-16, op);
            let (e, s) = rel(&a, &gref);
            eprintln!("water2/{name} dense K gradient {op:?}: {e:.2e} (max {s:.3})");
            assert!(e < 1e-12, "{name} {op:?} K gradient {e:e}");
            let again = device_k_grad_op(&gpu, &basis, &[&d], &[-0.25], 1e-16, op);
            assert!(
                bitwise(&a, &again),
                "{name} {op:?} K gradient not bitwise on repeat"
            );
        }
        if name == "def2-tzvp" {
            let jref = cpu_grad(&basis, &DensityTerms::default().coulomb(0.5, &d, &d), 1e-16);
            let a = device_j_grad(&gpu, &basis, &d, 0.0);
            let (e, s) = rel(&a, &jref);
            eprintln!("water2/{name} dense J gradient: {e:.2e} (max {s:.3})");
            assert!(e < 1e-12, "{name} J gradient {e:e}");
            let again = device_j_grad(&gpu, &basis, &d, 0.0);
            assert!(
                bitwise(&a, &again),
                "{name} J gradient not bitwise on repeat"
            );
        }
    }
}

/// Every exchange-gradient kernel as this card's NVRTC compiles it (1/r): at least 64 registers and
/// at most 4 KiB of local memory per thread, so that a ptxas pathology shows. Offline ptxas for
/// sm_90 put the straight-line (fs|ps) at 32 registers with an 8.4 KiB stack (it takes the block
/// form: `cuda_directk_grad.py`'s REGISTER_PATHOLOGY); every kernel now has 96-255 registers and at
/// most 3.2 KiB of stack on sm_90 ((fs|fs) straight-line), 2.5 KiB on sm_120.
#[test]
fn the_gradient_kernels_keep_their_registers() {
    let Some(gpu) = harness::gpu() else { return };
    // compiled side by side, loaded when the batch ends
    let kernels = gpu
        .compile_batch(|| {
            let kernels = linus_gpu::kernels::directk_grad_gen::KERNELS.iter();
            kernels
                .map(|k| {
                    let src = linus_gpu::direct::exchange_grad::kernel_source(k, Operator::Coulomb);
                    Ok((k.name, gpu.kernel(k.name, &src, k.name)?))
                })
                .collect::<Result<Vec<_>, linus_gpu::GpuError>>()
        })
        .unwrap();
    let mut bad = Vec::new();
    for (name, kernel) in kernels {
        let (regs, local) = (
            kernel.registers().unwrap_or(-1),
            kernel.local_bytes().unwrap_or(-1),
        );
        if regs < 64 || local > 4096 {
            bad.push(format!("{name}: {regs} registers, {local} B local"));
        }
    }
    assert!(bad.is_empty(), "gradient kernels past the bounds: {bad:?}");
}

/// f shells (def2-TZVP) at a realistic size: the exchange's gradient against the CPU's at the
/// same threshold (the CPU's quartets), a closed shell's density, and for u1an39 an open shell's
/// two and wB97X's attenuated operator; J's against the CPU's nearly unscreened one at the
/// J-engine's thresholds; bitwise run to run.
#[test]
#[ignore = "slow (def2-TZVP CPU references): cargo test -- --ignored, as the H200 gate's kernel tests run it"]
fn gradient_with_f_shells_matches_the_cpu() {
    let Some(gpu) = harness::gpu() else { return };
    for name in ["u1an39", "ts61"] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, "def2-tzvp").unwrap();
        let (da, db) = (density(&basis, 5), density(&basis, 9));
        let closed: [&[f64]; 1] = [&da];
        let open: [&[f64]; 2] = [&da, &db];
        let coulomb = Operator::Coulomb;
        let mut cases = vec![
            ("closed", &closed[..], &[-0.25][..], 1e-12, coulomb),
            ("closed", &closed[..], &[-0.25][..], 1e-10, coulomb),
        ];
        if name == "u1an39" {
            cases.push(("open", &open[..], &[-0.5, -0.5][..], 1e-12, coulomb));
            cases.push((
                "closed",
                &closed[..],
                &[-0.25][..],
                1e-12,
                rsh_operators()[0],
            ));
        }
        for (what, dens, coefs, thresh, op) in cases {
            let gref = cpu_grad_op(&basis, &exchange_terms(dens, coefs), thresh, op);
            let a = device_k_grad_op(&gpu, &basis, dens, coefs, thresh, op);
            let (e, s) = rel(&a, &gref);
            eprintln!(
                "{name}/def2-tzvp (nbf {}) K gradient {op:?}, {what} shell, thresh {thresh:e}: \
                 {e:.2e} (max {s:.3})",
                basis.nbf
            );
            assert!(
                e < 1e-12,
                "{name} {op:?} {what} K gradient at {thresh:e}: {e:e}"
            );
            if thresh == 1e-12 {
                let b = device_k_grad_op(&gpu, &basis, dens, coefs, thresh, op);
                assert!(
                    bitwise(&a, &b),
                    "{name} {op:?}: K gradient not bitwise run to run"
                );
            }
        }
        if name == "u1an39" {
            let jterms = DensityTerms::default().coulomb(0.5, &da, &da);
            let gref = cpu_grad(&basis, &jterms, 1e-16);
            for (thresh, tol) in [(1e-14, 1e-11), (1e-12, 1e-9)] {
                let a = device_j_grad(&gpu, &basis, &da, thresh);
                let (e, s) = rel(&a, &gref);
                eprintln!("{name}/def2-tzvp J gradient, thresh {thresh:e}: {e:.2e} (max {s:.3})");
                assert!(e < tol, "{name} J gradient at {thresh:e}: {e:e}");
                let b = device_j_grad(&gpu, &basis, &da, thresh);
                assert!(bitwise(&a, &b), "{name}: J gradient not bitwise run to run");
            }
        }
    }
}

/// Range-separated hybrids' exchange operators (linus-ints' attenuated and long-range ones:
/// wB97X's, CAM-B3LYP's, erf alone, and erfc's short range, whose Schwarz factor 2 tightens the
/// threshold) as the energy's tests take them (tests/direct.rs).
fn rsh_operators() -> [Operator; 4] {
    [
        Operator::Attenuated {
            coulomb: 0.157706,
            long_range: 0.842294,
            omega: 0.3,
        },
        Operator::Attenuated {
            coulomb: 0.19,
            long_range: 0.46,
            omega: 0.33,
        },
        Operator::LongRange { omega: 0.4 },
        Operator::Attenuated {
            coulomb: 1.0,
            long_range: -1.0,
            omega: 0.4,
        },
    ]
}

/// K's gradient with range-separated operators against the CPU's of the same operator at the
/// same threshold (the CPU's quartets: the threshold over the operator's Schwarz factor): la18 and
/// u1an39 closed and open shells, and a dense density on the water dimer (every ordered class
/// pair); bitwise run to run.
#[test]
fn k_gradient_of_range_separated_operators_matches_the_cpu() {
    let Some(gpu) = harness::gpu() else { return };
    for name in ["la18", "u1an39"] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, "def2-svp").unwrap();
        let (da, db) = (density(&basis, 5), density(&basis, 9));
        let closed: [&[f64]; 1] = [&da];
        let open: [&[f64]; 2] = [&da, &db];
        for op in rsh_operators() {
            for (what, dens, coefs, thresh) in [
                ("closed", &closed[..], &[-0.25][..], 1e-12),
                ("closed", &closed[..], &[-0.25][..], 1e-10),
                ("open", &open[..], &[-0.5, -0.5][..], 1e-12),
            ] {
                let gref = cpu_grad_op(&basis, &exchange_terms(dens, coefs), thresh, op);
                let a = device_k_grad_op(&gpu, &basis, dens, coefs, thresh, op);
                let (e, s) = rel(&a, &gref);
                eprintln!(
                    "{name}/def2-svp K gradient {op:?}, {what} shell, thresh {thresh:e}: {e:.2e} \
                     (max {s:.3})"
                );
                assert!(e < 1e-12, "{name} {op:?} {what} at {thresh:e}: {e:e}");
                let b = device_k_grad_op(&gpu, &basis, dens, coefs, thresh, op);
                assert!(bitwise(&a, &b), "{name} {op:?}: not bitwise run to run");
            }
        }
    }
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    let basis = harness::basis(&mol, "def2-svp").unwrap();
    let d = dense_density(&basis, 11);
    for op in rsh_operators() {
        let gref = cpu_grad_op(
            &basis,
            &DensityTerms::default().exchange(-0.25, &d, &d),
            1e-16,
            op,
        );
        let a = device_k_grad_op(&gpu, &basis, &[&d], &[-0.25], 1e-16, op);
        let (e, s) = rel(&a, &gref);
        eprintln!("water2/def2-svp dense K gradient {op:?}: {e:.2e} (max {s:.3})");
        assert!(e < 1e-12, "{op:?}: K gradient {e:e}");
    }
}

/// E = 1/2 tr(D J[D]) - a_x/4 tr(D K[D]) of a fixed AO density D at the geometry of `basis`, by
/// the device's J/K builds without screening, K of the operator `op` (J of 1/r).
fn energy_at(gpu: &linus_gpu::Gpu, basis: &BasisSet, d: &[f64], a_x: f64, op: Operator) -> f64 {
    let n = basis.nbf;
    let opts = DirectJkOptions {
        prim_factor: 0.0,
        quartet_prim_factor: 0.0,
        j_factor: 0.0,
        ..DirectJkOptions::new(1e-16)
    };
    let host = DirectJkHost::new(basis, None, opts).unwrap();
    let mut e = GpuDirectJk::new(gpu, &host).unwrap();
    e.set_k_operator(gpu, op).unwrap();
    let dd = gpu.upload(d).unwrap();
    let mut j = gpu.alloc_zeros(n * n).unwrap();
    let mut k = gpu.alloc_zeros(n * n).unwrap();
    e.build(
        gpu,
        MatRef::new(&dd, 0, n),
        1e-16,
        Some(MatMut::new(&mut j, 0, n)),
        Some(MatMut::new(&mut k, 0, n)),
    )
    .unwrap();
    let (j, k) = (gpu.download(&j).unwrap(), gpu.download(&k).unwrap());
    let tr = |m: &[f64]| d.iter().zip(m).map(|(x, y)| x * y).sum::<f64>();
    0.5 * tr(&j) - 0.25 * a_x * tr(&k)
}

/// The device gradient (J and K, closed shell) of a fixed AO density against central
/// differences of the device's energies: the derivatives, their weights and coefficients, not
/// only their agreement with the CPU's; HF's 1/r and wB97X's attenuated operator, s, p, d shells
/// (def2-SVP) and f shells (def2-TZVP).
#[test]
fn gradient_matches_finite_differences() {
    let Some(gpu) = harness::gpu() else { return };
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    for name in ["def2-svp", "def2-tzvp"] {
        let basis = harness::basis(&mol, name).unwrap();
        let d = density(&basis, 3);
        let a_x = 1.0;
        let pairs = PairSet::build(&basis, PairOptions::with_order(DerivOrder::One));
        for op in [Operator::Coulomb, rsh_operators()[0]] {
            let x = GradExchange { a_x, op };
            let host = DirectGradHost::new(&basis, &pairs, DirectGradOptions::new(1e-16), Some(x))
                .unwrap();
            let mut eng = GpuDirectGrad::new(&gpu, &host).unwrap();
            let dd = gpu.upload(&d).unwrap();
            let g = eng.gradient(&gpu, &dd, true).unwrap();
            let h = 1e-4;
            for (atom, k) in [(0, 0), (0, 2), (1, 1), (3, 0), (5, 2)] {
                let mut e = [0.0; 2];
                for (x, s) in [1.0, -1.0].iter().enumerate() {
                    let mut m = mol.clone();
                    m.positions[atom][k] += s * h;
                    e[x] = energy_at(&gpu, &harness::basis(&m, name).unwrap(), &d, a_x, op);
                }
                let fd = (e[0] - e[1]) / (2.0 * h);
                let err = (g[atom][k] - fd).abs();
                eprintln!(
                    "{name} {op:?} atom {atom} component {k}: analytic {:.10e} finite difference \
                     {fd:.10e} ({err:.2e})",
                    g[atom][k]
                );
                assert!(
                    err < 1e-6 * fd.abs().max(1.0),
                    "{name} {op:?} atom {atom} {k}: {err:e}"
                );
            }
        }
    }
}
