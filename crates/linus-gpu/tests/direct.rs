//! The integral-direct J/K on the device against linus-ints' `JkPlan` (the CPU's `FastJk`):
//! K at the same threshold (the same pairs and quartet rule), J against a nearly unscreened CPU
//! J; bitwise run to run; a non-finite density gives NaN.
#![cfg(feature = "gpu")]

mod common;

use common::{bitwise, dense_density, density, rel, WATER2};
use linus_gpu::cpu::{BasisSet, JkOptions, JkPlan, Operator, PairOptions, PairSet, PRIM_FACTOR};
use linus_gpu::direct::{
    BlockForm, DirectJkHost, DirectJkOptions, GpuDirectJk, MatMut, MatRef, Profile,
};
use linus_gpu::harness;
use linus_ints::contract::{AoMatrix, AoMatrixMut};
use linus_ints::{JkArgs, JkOut, JkShape};

/// J and K of `d` (row-major, symmetric) by the CPU plan at `thresh` (each when wanted), K of
/// the operator `op`.
fn cpu_jk(
    basis: &BasisSet,
    d: &[f64],
    thresh: f64,
    prim_factor: f64,
    op: Operator,
    want_j: bool,
    want_k: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = basis.nbf;
    let pairs = PairSet::build(basis, PairOptions::default());
    let plan = JkPlan::new(
        basis,
        &pairs,
        JkOptions {
            thresh: 1e-12,
            prim_factor,
            k_operator: op,
            ..Default::default()
        },
    )
    .unwrap();
    let shape = JkShape {
        ndens: 1,
        j: want_j,
        k: want_k,
    };
    let mut ws = plan.workspace(shape, rayon::current_num_threads());
    let (mut j, mut k) = (vec![0.0; n * n], vec![0.0; n * n]);
    let dens = [AoMatrix::row_major(d, n)];
    let mut jv: Vec<AoMatrixMut> = if want_j {
        vec![AoMatrixMut::row_major(&mut j, n)]
    } else {
        Vec::new()
    };
    let mut kv: Vec<AoMatrixMut> = if want_k {
        vec![AoMatrixMut::row_major(&mut k, n)]
    } else {
        Vec::new()
    };
    plan.jk(
        &JkArgs {
            dens: &dens,
            thresh,
        },
        &mut JkOut {
            j: &mut jv,
            k: &mut kv,
        },
        &mut ws,
    );
    drop((jv, kv));
    (j, k)
}

struct Run {
    j: Vec<f64>,
    k: Vec<f64>,
}

fn device_jk(
    gpu: &linus_gpu::Gpu,
    basis: &BasisSet,
    d: &[f64],
    thresh: f64,
    prim_factor: f64,
    op: Operator,
) -> Run {
    let opts = DirectJkOptions {
        prim_factor,
        quartet_prim_factor: prim_factor,
        block_form: BlockForm::of_device(gpu.info()),
        ..DirectJkOptions::new(1e-12)
    };
    device_jk_with(gpu, basis, d, thresh, opts, op)
}

/// J and K of `d` by the device engine of `opts` at the build threshold `thresh`, K of `op`.
fn device_jk_with(
    gpu: &linus_gpu::Gpu,
    basis: &BasisSet,
    d: &[f64],
    thresh: f64,
    opts: DirectJkOptions,
    op: Operator,
) -> Run {
    let n = basis.nbf;
    let host = DirectJkHost::new(basis, None, opts).unwrap();
    let mut e = GpuDirectJk::new(gpu, &host).unwrap();
    e.set_k_operator(gpu, op).unwrap();
    let dd = gpu.upload(d).unwrap();
    let mut j = gpu.alloc_zeros(n * n).unwrap();
    let mut k = gpu.alloc_zeros(n * n).unwrap();
    e.build(
        gpu,
        MatRef::new(&dd, 0, n),
        thresh,
        Some(MatMut::new(&mut j, 0, n)),
        Some(MatMut::new(&mut k, 0, n)),
    )
    .unwrap();
    Run {
        j: gpu.download(&j).unwrap(),
        k: gpu.download(&k).unwrap(),
    }
}

/// K at the CPU plan's threshold, J against a nearly unscreened CPU J, at 1e-12 relative; the
/// default threshold and a looser one (more quartets screened away). Without primitive screening
/// the device keeps the CPU's quartets, K to rounding; with it, each skips primitive quartets below
/// prim_factor times the threshold (the device by each quartet's density factor, the CPU by the
/// largest of a SIMD block), K within the threshold's order. Bitwise run to run.
#[test]
fn direct_jk_matches_the_cpu_plan() {
    let Some(gpu) = harness::gpu() else { return };
    for (name, basis_name) in [("la18", "def2-svp"), ("u1an39", "def2-svp")] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, basis_name).unwrap();
        let d = density(&basis, 7);
        let (jref, _) = cpu_jk(&basis, &d, 1e-16, 0.0, Operator::Coulomb, true, false);
        for (thresh, pf, ktol) in [
            (1e-12, PRIM_FACTOR, 1e-12),
            (1e-10, PRIM_FACTOR, 1e-10),
            (1e-10, 0.0, 1e-13),
        ] {
            let (_, kref) = cpu_jk(&basis, &d, thresh, pf, Operator::Coulomb, false, true);
            let a = device_jk(&gpu, &basis, &d, thresh, pf, Operator::Coulomb);
            let (ek, sk) = rel(&a.k, &kref);
            let (ej, sj) = rel(&a.j, &jref);
            eprintln!(
                "{name}/{basis_name} thresh {thresh:e} prim_factor {pf:e}: K {ek:.2e} (max {sk:.2}), J {ej:.2e} (max {sj:.2})"
            );
            assert!(ek < ktol, "{name} K: {ek:e}");
            // J's terms are skipped below j_factor times the threshold (1e-2)
            assert!(ej < thresh, "{name} J: {ej:e} at {thresh:e}");
            let b = device_jk(&gpu, &basis, &d, thresh, pf, Operator::Coulomb);
            assert!(
                bitwise(&a.j, &b.j) && bitwise(&a.k, &b.k),
                "{name}: not bitwise run to run"
            );
        }
    }
}

/// The production options (`DirectJkOptions::new`: the layout's primitive pairs at the CPU's
/// `PRIM_FACTOR`, the exchange's primitive quartets skipped below `K_PRIM_FACTOR` times the
/// build's threshold) against the CPU plan without primitive screening at the same quartet
/// threshold: the primitive cuts' whole effect on K stays within a tenth of the threshold of K's
/// largest element and within 100 thresholds in tr(D K) (on the RTX PRO 6000: K 4.6e-15 to
/// 8.0e-15 at 1e-12 and 6.1e-13 to 8.5e-13 at 1e-10; tr(D K) up to 32 thresholds, u1an39/def2-TZVP;
/// docs/internal/h2/direct-k.md chose the factor at 7e-12 in tr(D K) for converged densities of
/// urea376 and water768). The other tests set both factors alike.
#[test]
fn production_primitive_cuts_against_unscreened_primitives() {
    let Some(gpu) = harness::gpu() else { return };
    for (name, basis_name) in [
        ("la18", "def2-svp"),
        ("u1an39", "def2-svp"),
        ("u1an39", "def2-tzvp"),
    ] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, basis_name).unwrap();
        let d = density(&basis, 7);
        for thresh in [1e-12, 1e-10] {
            let (_, kref) = cpu_jk(&basis, &d, thresh, 0.0, Operator::Coulomb, false, true);
            // the layout at 1e-12, as the CPU plan's (cpu_jk)
            let opts = DirectJkOptions::new(1e-12);
            let a = device_jk_with(&gpu, &basis, &d, thresh, opts, Operator::Coulomb);
            let (ek, sk) = rel(&a.k, &kref);
            let dtr: f64 =
                a.k.iter()
                    .zip(&kref)
                    .zip(&d)
                    .map(|((x, y), z)| (x - y) * z)
                    .sum();
            eprintln!(
                "{name}/{basis_name} thresh {thresh:e}, production primitive cuts: K {ek:.2e} (max {sk:.2}), tr(D dK) {dtr:.2e}"
            );
            assert!(ek < 0.1 * thresh, "{name}/{basis_name} K: {ek:e}");
            assert!(
                dtr.abs() < 100.0 * thresh,
                "{name}/{basis_name} tr(D dK): {dtr:e}"
            );
        }
    }
}

/// The engine's device bytes from its host data alone (`GpuDirectJk::bytes_for`, what linus's
/// plan fits `jk: exact` with before any setup) are what the engine allocates: the pool's use
/// grows by them (s, p, d and f shells; the exchange's profiling words too).
#[test]
fn the_engine_is_sized_from_its_host_data() {
    let Some(gpu) = harness::gpu() else { return };
    let sms = gpu.info().sm_count as usize;
    for (name, basis_name, profile) in [
        ("la18", "def2-svp", Profile::Off),
        ("u1an39", "def2-svp", Profile::Off),
        ("u1an39", "def2-tzvp", Profile::Off),
        ("la18", "def2-svp", Profile::Additions),
    ] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, basis_name).unwrap();
        let opts = DirectJkOptions {
            profile,
            ..DirectJkOptions::new(1e-12)
        };
        let host = DirectJkHost::new(&basis, None, opts).unwrap();
        let before = gpu.memory().in_use;
        let e = GpuDirectJk::new(&gpu, &host).unwrap();
        let held = gpu.memory().in_use - before;
        let model = GpuDirectJk::bytes_for(&host, sms);
        eprintln!(
            "{name}/{basis_name} {profile:?}: engine {:.3} GiB, model {:.3} GiB",
            held as f64 / 1073741824.0,
            model as f64 / 1073741824.0
        );
        assert_eq!(e.device_bytes(), held, "{name}/{basis_name}");
        assert_eq!(model, held, "{name}/{basis_name}");
    }
}

/// A dense random density on a small system (little to screen): every class pair of s, p, d
/// shells against the CPU, J and K.
#[test]
fn direct_jk_of_a_dense_density() {
    let Some(gpu) = harness::gpu() else { return };
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    let basis = harness::basis(&mol, "def2-svp").unwrap();
    let d = dense_density(&basis, 11);
    let (jref, kref) = cpu_jk(&basis, &d, 1e-16, 0.0, Operator::Coulomb, true, true);
    let a = device_jk(&gpu, &basis, &d, 1e-16, 0.0, Operator::Coulomb);
    let (ej, _) = rel(&a.j, &jref);
    let (ek, _) = rel(&a.k, &kref);
    eprintln!("water2/def2-svp dense: J {ej:.2e}, K {ek:.2e}");
    assert!(ej < 1e-12 && ek < 1e-12, "J {ej:e}, K {ek:e}");
}

/// A NaN in the density gives NaN matrices, not finite numbers: every element of K, every
/// element of J's retained pairs.
#[test]
fn a_nan_density_gives_nan() {
    let Some(gpu) = harness::gpu() else { return };
    let mol = harness::structure("la18").unwrap();
    let basis = harness::basis(&mol, "def2-svp").unwrap();
    let mut d = density(&basis, 3);
    d[5] = f64::NAN;
    let a = device_jk(&gpu, &basis, &d, 1e-12, PRIM_FACTOR, Operator::Coulomb);
    assert!(a.k.iter().all(|x| x.is_nan()), "K not NaN");
    // J's elements of every retained pair (the diagonal among them; the others are 0, of no
    // density) read NaN
    let n = basis.nbf;
    assert!(
        (0..n).all(|i| a.j[i * n + i].is_nan()),
        "J's diagonal not NaN"
    );
}

/// K of range-separated exchange operators (linus-ints' attenuated and long-range ones: wB97X's,
/// CAM-B3LYP's, erf alone) against the CPU plan of the same operator: without primitive
/// screening the CPU's quartets to rounding, with it within the threshold's order; J stays 1/r;
/// bitwise run to run. la18 (screened) and a dense density on the water dimer (every class pair).
#[test]
fn direct_k_of_range_separated_operators() {
    let Some(gpu) = harness::gpu() else { return };
    let dimer = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    let ops = [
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
    ];
    for (name, mol) in [
        ("la18", harness::structure("la18").unwrap()),
        ("water2", dimer),
    ] {
        let basis = harness::basis(&mol, "def2-svp").unwrap();
        let d = density(&basis, 5);
        for op in ops {
            for (thresh, pf, ktol) in [(1e-12, PRIM_FACTOR, 1e-12), (1e-10, 0.0, 1e-13)] {
                let (_, kref) = cpu_jk(&basis, &d, thresh, pf, op, false, true);
                let a = device_jk(&gpu, &basis, &d, thresh, pf, op);
                let (ek, sk) = rel(&a.k, &kref);
                eprintln!(
                    "{name} {op:?} thresh {thresh:e} prim_factor {pf:e}: K {ek:.2e} (max {sk:.2})"
                );
                assert!(ek < ktol, "{name} {op:?}: K {ek:e}");
                let b = device_jk(&gpu, &basis, &d, thresh, pf, op);
                assert!(bitwise(&a.k, &b.k), "{name}: not bitwise run to run");
            }
        }
    }
}

/// f shells (def2-TZVP; every f class pair takes the block form or straight-line code): K at the
/// CPU plan's threshold and J against a nearly unscreened CPU J at 1e-12 relative; without
/// primitive screening the device keeps the CPU's quartets, K to rounding; K of wB97X's
/// attenuated operator; bitwise run to run.
#[test]
fn direct_jk_with_f_shells_matches_the_cpu_plan() {
    let Some(gpu) = harness::gpu() else { return };
    let wb97x = Operator::Attenuated {
        coulomb: 0.157706,
        long_range: 0.842294,
        omega: 0.3,
    };
    for name in ["u1an39", "ts61"] {
        let mol = harness::structure(name).unwrap();
        let basis = harness::basis(&mol, "def2-tzvp").unwrap();
        let d = density(&basis, 7);
        let (jref, _) = cpu_jk(&basis, &d, 1e-15, 0.0, Operator::Coulomb, true, false);
        let mut cases = vec![
            (1e-12, PRIM_FACTOR, Operator::Coulomb, 1e-12),
            (1e-10, 0.0, Operator::Coulomb, 1e-13),
        ];
        if name == "u1an39" {
            cases.push((1e-10, 0.0, wb97x, 1e-13));
        }
        for (thresh, pf, op, ktol) in cases {
            let (_, kref) = cpu_jk(&basis, &d, thresh, pf, op, false, true);
            let a = device_jk(&gpu, &basis, &d, thresh, pf, op);
            let (ek, sk) = rel(&a.k, &kref);
            let (ej, sj) = rel(&a.j, &jref);
            eprintln!(
                "{name}/def2-tzvp (nbf {}) thresh {thresh:e} prim_factor {pf:e} {op:?}: K {ek:.2e} (max {sk:.2}), J {ej:.2e} (max {sj:.2})",
                basis.nbf
            );
            assert!(ek < ktol, "{name} {op:?} K: {ek:e}");
            if thresh == 1e-12 {
                assert!(ej < 1e-12, "{name} J: {ej:e}");
                let b = device_jk(&gpu, &basis, &d, thresh, pf, op);
                assert!(
                    bitwise(&a.j, &b.j) && bitwise(&a.k, &b.k),
                    "{name}: not bitwise run to run"
                );
            }
        }
    }
}

/// A dense random density on the water dimer with def2-TZVP (f shells on the oxygens; little to
/// screen): every class pair up to (ff|ff) against the CPU, J and K, and K of attenuated
/// operators.
#[test]
fn direct_jk_of_f_shells_dense() {
    let Some(gpu) = harness::gpu() else { return };
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    let basis = harness::basis(&mol, "def2-tzvp").unwrap();
    let d = dense_density(&basis, 13);
    let (jref, kref) = cpu_jk(&basis, &d, 1e-16, 0.0, Operator::Coulomb, true, true);
    let a = device_jk(&gpu, &basis, &d, 1e-16, 0.0, Operator::Coulomb);
    let (ej, _) = rel(&a.j, &jref);
    let (ek, _) = rel(&a.k, &kref);
    eprintln!("water2/def2-tzvp dense: J {ej:.2e}, K {ek:.2e}");
    assert!(ej < 1e-12 && ek < 1e-12, "J {ej:e}, K {ek:e}");
    for op in [
        Operator::Attenuated {
            coulomb: 0.19,
            long_range: 0.46,
            omega: 0.33,
        },
        Operator::LongRange { omega: 0.4 },
    ] {
        let (_, kref) = cpu_jk(&basis, &d, 1e-16, 0.0, op, false, true);
        let a = device_jk(&gpu, &basis, &d, 1e-16, 0.0, op);
        let (ek, _) = rel(&a.k, &kref);
        eprintln!("water2/def2-tzvp dense {op:?}: K {ek:.2e}");
        assert!(ek < 1e-12, "{op:?}: K {ek:e}");
    }
}

/// The accumulator's headroom: each class pair's kernel, every one to (ff|ff),
/// makes no more additions to one element of the two-word accumulator than its share of the
/// setup's bound (`ExchangeHost::adds_bound`: the classes' most pairs on one shell times the
/// kernel's `adds`, one per chunk in straight-line code and one per quartet in the block form),
/// measured by the profile's counts (`Profile::Additions`: detsum2.h's DK_COUNT) on dense densities of the water dimer
/// with def2-SVP and def2-TZVP, nothing screened (the operator does not change the digestion).
/// The sum of the bounds against the low word's `MAX_ADDITIONS2` needs no device: the unit test
/// `direct::tests::the_accumulator_headroom_bound_fits`.
#[test]
fn the_accumulator_headroom_bound_holds_per_kernel() {
    use linus_gpu::kernels::directk_gen::KERNELS;
    let Some(gpu) = harness::gpu() else { return };
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    for name in ["def2-svp", "def2-tzvp"] {
        let basis = harness::basis(&mol, name).unwrap();
        let n = basis.nbf;
        let d = dense_density(&basis, 17);
        let opts = DirectJkOptions {
            prim_factor: 0.0,
            quartet_prim_factor: 0.0,
            profile: Profile::Additions,
            block_form: BlockForm::of_device(gpu.info()),
            ..DirectJkOptions::new(1e-16)
        };
        let host = DirectJkHost::new(&basis, None, opts).unwrap();
        let mut e = GpuDirectJk::new(&gpu, &host).unwrap();
        let dd = gpu.upload(&d).unwrap();
        let mut k = gpu.alloc_zeros(n * n).unwrap();
        e.build(
            &gpu,
            MatRef::new(&dd, 0, n),
            1e-16,
            None,
            Some(MatMut::new(&mut k, 0, n)),
        )
        .unwrap();
        let counts = e.k_class_counts(&gpu).unwrap();
        assert_eq!(counts.len(), host.k.adds_bound.len());
        let mut tight = 0;
        for (c, &bound) in counts.iter().zip(&host.k.adds_bound) {
            let dk = KERNELS.iter().find(|x| x.name == c.name).unwrap();
            eprintln!(
                "{name} {}: most additions {} of the bound {bound} (adds {}, {})",
                c.name,
                c.most_adds,
                dk.adds,
                if dk.rich.smem > 0 {
                    "block"
                } else {
                    "straight-line"
                }
            );
            assert!(
                c.kept > 0 && c.most_adds > 0,
                "{name} {}: nothing ran",
                c.name
            );
            assert!(
                c.most_adds <= bound,
                "{name} {}: {} additions to one element, beyond the bound {bound}",
                c.name,
                c.most_adds
            );
            tight += usize::from(c.most_adds == bound);
        }
        eprintln!(
            "{name}: {} class pairs within their bounds, {tight} at them",
            counts.len()
        );
    }
}

/// K of `d` by the device in the block form `form` (whatever the card's class) at `thresh`.
fn device_k_form(
    gpu: &linus_gpu::Gpu,
    basis: &BasisSet,
    d: &[f64],
    thresh: f64,
    op: Operator,
    form: BlockForm,
) -> Vec<f64> {
    let n = basis.nbf;
    let opts = DirectJkOptions {
        block_form: form,
        ..DirectJkOptions::new(thresh)
    };
    let host = DirectJkHost::new(basis, None, opts).unwrap();
    let mut e = GpuDirectJk::new(gpu, &host).unwrap();
    e.set_k_operator(gpu, op).unwrap();
    let dd = gpu.upload(d).unwrap();
    let mut k = gpu.alloc_zeros(n * n).unwrap();
    e.build(
        gpu,
        MatRef::new(&dd, 0, n),
        thresh,
        None,
        Some(MatMut::new(&mut k, 0, n)),
    )
    .unwrap();
    gpu.download(&k).unwrap()
}

/// The block form's two geometries (BlockForm::Rich for cards with fast FP64, Lean for the
/// others) compute the same integrals and sums: the same K bit for bit, on the card at hand, for
/// every class pair up to (ff|ff) (the dense water dimer: each of the block form's 22 class pairs,
/// 1/r and an attenuated operator) and a molecule's screened build (u1an39/def2-TZVP).
#[test]
fn both_block_forms_give_the_same_k_bit_for_bit() {
    let Some(gpu) = harness::gpu() else { return };
    let mol = linus_core::structure::Structure::from_xyz_str(WATER2, 0, 1).unwrap();
    let water2 = harness::basis(&mol, "def2-tzvp").unwrap();
    let dense = dense_density(&water2, 19);
    let u1an39 = harness::basis(&harness::structure("u1an39").unwrap(), "def2-tzvp").unwrap();
    let du = density(&u1an39, 7);
    let wb97x = Operator::Attenuated {
        coulomb: 0.157706,
        long_range: 0.842294,
        omega: 0.3,
    };
    for (what, basis, d, thresh, op) in [
        (
            "water2 dense, 1/r",
            &water2,
            &dense,
            1e-16,
            Operator::Coulomb,
        ),
        ("water2 dense, wB97X", &water2, &dense, 1e-16, wb97x),
        ("u1an39, 1/r", &u1an39, &du, 1e-12, Operator::Coulomb),
    ] {
        let rich = device_k_form(&gpu, basis, d, thresh, op, BlockForm::Rich);
        let lean = device_k_form(&gpu, basis, d, thresh, op, BlockForm::Lean);
        let same = bitwise(&rich, &lean);
        eprintln!("{what}: rich and lean K bitwise equal: {same}");
        assert!(same, "{what}: the two block forms' K differ");
    }
}
