//! The SCF's hand-off to its consumers (docs/internal/deggrad.md): whichever solver converged it,
//! the final orbitals span the occupied space of the density the energy was evaluated at, so the
//! gradient, the Hessian and the closed-shell probe all describe the converged determinant.
//!
//! A quasi-Newton step keeps the occupied set it starts from. The escalation restarts from an
//! earlier iteration's occupied orbitals with such steps, and can converge to a stationary point
//! whose occupied set is not the aufbau set of its own Fock matrix (C2 singlet PBE: 3 sigma_g empty
//! 3.7e-4 Eh below the occupied pi pair). The final orbitals used to be the aufbau eigenvectors of
//! the last Fock matrix: another determinant, whose gradient was off by up to 0.13 Eh/bohr while
//! the energy was right. The cases are the robustness sweep's (bench/robust: PBE/def2-SVP, RI-JK,
//! ORCA's DefGrid3 with grid response, the extreme preset), with finite differences of fresh SCFs
//! (no warm start) as the reference.
//!
//! The stability analysis of a UHF/UKS state the escalation converged is such a consumer too
//! (docs/internal/scfstab.md): it analysed the aufbau eigenvectors of the converged Fock matrices,
//! so at a non-aufbau state it searched another determinant's orbital Hessian, no step along that
//! negative mode lowered the converged energy, and the saddle was returned as converged.

use linus::driver::options::{Auto, Reference, Stability};
use linus::driver::ConvergencePreset;
use linus::{
    CalcOptions, CalcType, GridChoice, JkMethod, LinusError, Report, ScfResult, Session, Structure,
};

const A: f64 = 1.0 / linus_core::units::BOHR_ANGSTROM;

/// The sweep's settings: def2-SVP, RI-JK, DefGrid3 (DFT), the extreme preset, 300 iterations, 4
/// threads; `reference` restricted or unrestricted.
fn opts(method: &str, unrestricted: bool) -> CalcOptions {
    CalcOptions {
        method: Some(method.into()),
        basis: Some("def2-svp".into()),
        jk: JkMethod::Df {
            aux: "def2-universal-jkfit".into(),
        }
        .into(),
        grid: linus::driver::options::GridSettings {
            xc: (method != "hf").then_some(GridChoice::Orca { defgrid: 3 }),
            ..Default::default()
        },
        reference: unrestricted.then_some(Reference::Unrestricted),
        threads: Some(linus::driver::options::Auto::Value(4)),
        scf: linus::driver::ScfSettings {
            convergence: Some(Auto::Value(ConvergencePreset::Extreme)),
            max_iter: Some(300),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A diatomic `z1`-`z2` at `r` Angstrom along z.
fn diatomic(z: [u32; 2], r: f64, charge: i32, mult: u32) -> Structure {
    Structure::new(z.to_vec(), vec![[0.0; 3], [0.0, 0.0, r * A]], charge, mult).unwrap()
}

fn run(mol: Structure, o: CalcOptions, calctype: CalcType) -> Report {
    Session::new(mol, o).unwrap().run(calctype).unwrap()
}

/// dE/dz of the second atom of a diatomic by central differences (step `h` bohr) of fresh SCFs.
fn fd_dz(z: [u32; 2], r: f64, charge: i32, mult: u32, o: &CalcOptions, h: f64) -> f64 {
    let e = |s: f64| {
        let mut mol = diatomic(z, r, charge, mult);
        let mut x = mol.positions().to_vec();
        x[1][2] += s * h;
        mol = Structure::new(z.to_vec(), x, charge, mult).unwrap();
        run(mol, o.clone(), CalcType::Energy).energy
    };
    (e(1.0) - e(-1.0)) / (2.0 * h)
}

/// max |C_occ C_occ^T - D| over the channels: the final orbitals against the density the SCF's
/// energy was evaluated at.
fn handoff_mismatch(r: &ScfResult) -> f64 {
    let mut m: f64 = 0.0;
    for (c, d, no) in [(&r.c_a, &r.d_a, r.nalpha), (&r.c_b, &r.d_b, r.nbeta)] {
        let co = c.subcols(0, no);
        let dd = co * co.transpose();
        for j in 0..d.ncols() {
            for i in 0..d.nrows() {
                m = m.max((dd[(i, j)] - d[(i, j)]).abs());
            }
        }
    }
    m
}

/// C2 singlet at 1.243 A, RKS PBE: DIIS stagnates, the escalation restarts from iteration 46 and
/// converges to the non-aufbau state (ORCA 6.0.0 finds the same energy, to 1.3e-10, and the
/// gradient -0.038282036). The analytic gradient agrees with the finite differences (h 5e-4: 1.2e-7
/// apart; main before the fix: -0.1667), the state is recorded as non-aufbau with the warning, and
/// the closed-shell probe sees the molecule's D2h with a plausible eigenvalue (it was -32 Eh in C2h,
/// the probe of the aufbau determinant).
#[test]
fn c2_singlet_after_the_escalation() {
    let o = opts("pbe", false);
    let rep = run(diatomic([6, 6], 1.243, 0, 1), o.clone(), CalcType::Gradient);
    let r = &rep.wavefunction;
    assert!(r.escalation.and_then(|e| e.ran().copied()).is_some());
    assert!(handoff_mismatch(r) < 1e-10, "{:e}", handoff_mismatch(r));
    let g = rep.gradient.as_ref().unwrap()[1][2];
    let fd = fd_dz([6, 6], 1.243, 0, 1, &o, 5e-4);
    assert!((g - fd).abs() < 1e-6, "analytic {g} FD {fd}");
    assert!((g - -0.038282036).abs() < 1e-6, "analytic {g} vs ORCA");
    let na = &rep.resolved.record.scf.non_aufbau;
    assert_eq!(na.len(), 1, "{na:?}");
    assert_eq!(
        (na[0].spin, &na[0].holes[..], &na[0].particles[..]),
        ("restricted", &[4][..], &[6][..])
    );
    assert!((na[0].inversion - 3.687e-4).abs() < 1e-6, "{na:?}");
    let w = rep
        .warnings
        .iter()
        .find(|w| w.code == "non_aufbau")
        .unwrap();
    assert!(
        w.message.contains("1 empty orbital(s) lie below occupied ones (the highest occupied orbital energy is 3.7e-4 Eh"),
        "{}",
        w.message
    );
    // the gap of the reported orbitals: the lowest empty (3 sigma_g) below the highest occupied
    assert!(rep.homo_lumo_gap.unwrap() < -3e-4);
    let p = rep.resolved.record.scf.closed_shell_probe.unwrap();
    assert!(p.eigenvalue.unwrap() > -1.0, "{p:?}");
    assert_eq!(p.irreps.unwrap().symmetry, "D2h", "{p:?}");
}

/// LiF at 4.0 A, PBE, restricted and unrestricted (the UKS singlet keeps alpha = beta from the
/// guess): DIIS blows up, the escalation restarts from iteration 12 and converges to the
/// non-aufbau state (the hole 1.1e-2 Eh below the occupied pair), in both channels for UKS. The
/// analytic gradients agree with the finite differences (main before the fix: off by 1.4e-2).
/// For UKS the stability analysis at that state finds the state's own negative mode (-3.2e-2) and
/// descends from it to a broken-symmetry aufbau minimum 6.3e-3 Eh lower (docs/internal/scfstab.md;
/// before, it analysed the aufbau determinant, -0.27, took no step and returned the saddle).
#[test]
fn lif_after_the_blowup_restricted_and_unrestricted() {
    let mut e_restricted = f64::NAN;
    for unrestricted in [false, true] {
        let o = opts("pbe", unrestricted);
        let rep = run(diatomic([3, 9], 4.0, 0, 1), o.clone(), CalcType::Gradient);
        let r = &rep.wavefunction;
        let esc = r.escalation.and_then(|e| e.ran().copied()).unwrap();
        assert_eq!(esc.trigger, "blowup");
        assert!(handoff_mismatch(r) < 1e-10, "{:e}", handoff_mismatch(r));
        let g = rep.gradient.as_ref().unwrap()[1][2];
        let fd = fd_dz([3, 9], 4.0, 0, 1, &o, 5e-4);
        assert!(
            (g - fd).abs() < 1e-7,
            "UKS {unrestricted}: analytic {g} FD {fd}"
        );
        let spins: Vec<_> = rep
            .resolved
            .record
            .scf
            .non_aufbau
            .iter()
            .map(|v| v.spin)
            .collect();
        if !unrestricted {
            assert_eq!(spins, ["restricted"]);
            e_restricted = rep.energy;
            continue;
        }
        assert!(spins.is_empty(), "{spins:?}");
        let first = &r.stability[0];
        assert!(first.eigenvalue < -1e-2 && first.step > 0.0, "{first:?}");
        assert!(
            rep.energy < e_restricted - 6e-3,
            "UKS {} RKS {e_restricted}",
            rep.energy
        );
    }
}

/// The C2 Hessian at the non-aufbau state: the CPHF converges with the hole pair's negative
/// e_a - e_i, and the analytic Hessian is the derivative of the gradient without grid response
/// (the grid moving with the atoms) as for any state: central differences of those gradients agree
/// to 1.2e-6 (C2 B3LYP, an aufbau state, also 1.2e-6). Main before the fix: H_zz +1.09 for 0.915.
#[test]
fn c2_singlet_hessian_after_the_escalation() {
    let o = opts("pbe", false);
    let rep = run(diatomic([6, 6], 1.243, 0, 1), o.clone(), CalcType::Hessian);
    let n3 = 6;
    let h_zz = rep.hessian.as_ref().unwrap()[5 * n3 + 5];
    let mut og = o.clone();
    og.grid.response = Some(false);
    let g = |s: f64| {
        let mol =
            Structure::new(vec![6, 6], vec![[0.0; 3], [0.0, 0.0, 1.243 * A + s]], 0, 1).unwrap();
        run(mol, og.clone(), CalcType::Gradient).gradient.unwrap()[1][2]
    };
    let h = 1e-3;
    let fd = (g(h) - g(-h)) / (2.0 * h);
    assert!((h_zz - fd).abs() < 5e-6, "analytic {h_zz} FD {fd}");
}

/// The two-cycle rule's quasi-Newton steps (CN UHF, the stagnation's escalation off so the
/// two-cycle reaction comes first) and a stability step (H2 at 2.0 A, UKS with `scf.stability:
/// always`: a rotation along the negative mode, then quasi-Newton steps to the broken-symmetry
/// minimum) end on rotated orbitals as the escalation does: the hand-off is the canonical orbitals
/// of the converged occupied space (an aufbau one here, so no record), and the gradients agree with
/// the finite differences.
#[test]
fn two_cycle_and_stability_steps_hand_off_their_occupied_space() {
    let mut cn = opts("hf", true);
    cn.scf.stagnation_window = Some(0);
    let mut h2 = opts("b3lyp", true);
    h2.scf.stability = Some(Stability::Always);
    for (z, r, mult, o, h) in [([6, 7], 1.172, 2, cn, 5e-4), ([1, 1], 2.0, 1, h2, 1e-3)] {
        let rep = run(diatomic(z, r, 0, mult), o.clone(), CalcType::Gradient);
        let w = &rep.wavefunction;
        let rotated = w.two_cycle_at.is_some() || w.stability.iter().any(|s| s.eigenvalue < 0.0);
        assert!(rotated, "{z:?}: neither a two-cycle nor a stability step");
        assert!(
            handoff_mismatch(w) < 1e-10,
            "{z:?}: {:e}",
            handoff_mismatch(w)
        );
        assert!(rep.resolved.record.scf.non_aufbau.is_empty());
        let g = rep.gradient.as_ref().unwrap()[1][2];
        let fd = fd_dz(z, r, 0, mult, &o, h);
        assert!((g - fd).abs() < 1e-6, "{z:?}: analytic {g} FD {fd}");
    }
}

/// IrCl6 2- (doublet), PBE/def2-SVP with exact J/K and the defaults (the GPU sweep's case;
/// docs/internal/scfstab.md): DIIS stagnates, and the escalation converges to a non-aufbau state, a
/// beta orbital empty 1.0e-3 Eh below an occupied one. The stability analysis there now finds that
/// state's own negative mode (-2.8e-3), steps along it and reaches the aufbau minimum 4.7e-4 Eh
/// lower, the state the GPU's device loop converges to directly (-2863.8335641 Eh). Before the fix
/// it analysed the aufbau determinant of the converged Fock matrices (-1.9e-2, in C2h), no step
/// lowered the energy, and the saddle at -2863.8330898 was returned as converged.
#[test]
fn ircl6_stability_after_the_escalation_leaves_the_saddle() {
    // bohr, octahedral (bench/robust/molecules: tm_built.Ir_cl6_2m)
    let x = vec![
        [
            -8.85351429851578e-08,
            -2.8385674403019344e-07,
            -1.1495770941734812e-09,
        ],
        [
            4.448767134797907,
            2.1313538782982424e-07,
            8.630757162246022e-10,
        ],
        [
            -4.448767312154695,
            2.131353500353017e-07,
            8.630757162246022e-10,
        ],
        [
            6.647716360240915e-08,
            4.4487669392270135,
            -1.64121920350118e-07,
        ],
        [
            6.647712580788662e-08,
            -4.448767507858758,
            1.65848204063396e-07,
        ],
        [
            6.646881101293263e-08,
            4.812382221415136e-08,
            4.448767222296479,
        ],
        [
            6.646881101293263e-08,
            3.780939466276654e-07,
            -4.448767224599356,
        ],
    ];
    let mol = Structure::new(vec![77, 17, 17, 17, 17, 17, 17], x, -2, 2).unwrap();
    let o = CalcOptions {
        method: Some("pbe".into()),
        basis: Some("def2-svp".into()),
        jk: JkMethod::Exact.into(),
        threads: Some(linus::driver::options::Auto::Value(4)),
        // the grid this escalation path was found at (the gradient's default before numerics
        // epoch 18; the reference energy is the device loop's on that grid)
        grid: linus::driver::options::GridSettings {
            xc: Some(GridChoice::Pyscf { level: 3 }),
            ..Default::default()
        },
        ..Default::default()
    };
    let rep = run(mol, o, CalcType::Gradient);
    let r = &rep.wavefunction;
    assert!(r.converged);
    assert!(r.escalation.and_then(|e| e.ran().copied()).is_some());
    // the analysis at the escalation's state: its own negative mode, a step that lowers the energy
    let first = &r.stability[0];
    assert!(
        first.eigenvalue < -1e-3 && first.eigenvalue > -5e-3,
        "{first:?}"
    );
    assert!(first.step > 0.0 && first.de < -1e-4, "{first:?}");
    // the minimum: aufbau, no negative mode, nothing to warn about
    assert!((rep.energy - -2863.8335641).abs() < 1e-6, "{}", rep.energy);
    assert!(rep.resolved.record.scf.non_aufbau.is_empty());
    let last = r.stability.last().unwrap();
    assert!(last.eigenvalue > 0.0 && !last.no_descent, "{last:?}");
    assert!(
        rep.warnings
            .iter()
            .all(|w| w.code != "stability_unresolved"),
        "{:?}",
        rep.warnings
    );
}

/// Ni(H2O)6 2+ (triplet), HF/def2-SVP with exact J/K and the defaults: DIIS stagnates, and the
/// escalation converges at iteration 118 to an aufbau state with a -2.2e-2 mode in B1g that the
/// two-product probe, started from the irrep's lowest pair, does not reach (it reads +0.38). A point
/// the escalation converged now gets the full analysis, which finds the mode, steps along it and
/// ends 2.3e-2 Eh lower, where 0.1.3 ended (docs/internal/scfstab.md). The old analysis found it by
/// chance: its first direction was the small mismatch between the aufbau eigenvectors and the
/// state's own orbitals.
#[test]
fn ni_aq6_full_analysis_after_the_escalation_finds_the_lower_state() {
    // bohr (bench/robust/molecules: tm_built.Ni_aq6_2p)
    let x = vec![
        [
            1.8897261259077823e-14,
            1.1084097884658053e-07,
            -1.7796212331817654e-08,
        ],
        [
            4.021057802809695,
            -3.220773619952188e-09,
            3.777040961278906e-08,
        ],
        [
            5.108475513231794,
            -1.7277805653423496e-07,
            -1.4607046104450845,
        ],
        [
            5.108475463837831,
            -3.8494875807404456e-07,
            1.460704724540115,
        ],
        [
            -4.0210578028096755,
            -5.5716836274355126e-08,
            3.778669905199439e-08,
        ],
        [
            -5.108475463847053,
            -3.294869025458581e-07,
            1.4607047245494882,
        ],
        [
            -5.10847551322263,
            -4.803949696523498e-07,
            -1.4607046104356736,
        ],
        [
            3.437837011404585e-08,
            3.9848539886036463,
            -2.723711209177548e-07,
        ],
        [
            1.4660438498349202,
            5.065245587156779,
            -1.847068393204603e-07,
        ],
        [
            -1.4660437699311581,
            5.065245602549543,
            -2.0188839933256518e-07,
        ],
        [
            -3.437837011404585e-08,
            -3.984853801791633,
            -9.609540809159958e-08,
        ],
        [
            1.466043764908871,
            -5.065245423792469,
            3.0219988089737136e-07,
        ],
        [
            -1.4660438448126518,
            -5.065245408399647,
            3.1901781980832903e-07,
        ],
        [
            6.9163976208224836e-12,
            -6.878931910650235e-08,
            4.013330443668838,
        ],
        [
            1.4580437272772275,
            -1.4015879467627415e-07,
            5.10329925760003,
        ],
        [
            -1.4580437272515652,
            1.0627441786880186e-08,
            5.103299257617397,
        ],
        [
            -6.9163976208224836e-12,
            1.661143530909689e-07,
            -4.0133305019760925,
        ],
        [
            1.4580437310872933,
            3.303802327773585e-07,
            -5.103299304526597,
        ],
        [
            -1.4580437311129368,
            4.732051664556309e-07,
            -5.103299304509288,
        ],
    ];
    let mol = Structure::new(
        vec![28, 8, 1, 1, 8, 1, 1, 8, 1, 1, 8, 1, 1, 8, 1, 1, 8, 1, 1],
        x,
        2,
        3,
    )
    .unwrap();
    let o = CalcOptions {
        method: Some("hf".into()),
        basis: Some("def2-svp".into()),
        jk: JkMethod::Exact.into(),
        threads: Some(linus::driver::options::Auto::Value(4)),
        ..Default::default()
    };
    let rep = run(mol.clone(), o.clone(), CalcType::Gradient);
    let r = &rep.wavefunction;
    assert!(r.converged);
    assert!(r.escalation.and_then(|e| e.ran().copied()).is_some());
    // the full analysis at the escalation's point: the mode, and a step along it
    let first = &r.stability[0];
    assert!(
        !first.probe && first.eigenvalue < -1e-2 && first.step > 0.0,
        "{first:?}"
    );
    assert!((rep.energy - -1962.12090001).abs() < 1e-7, "{}", rep.energy);
    let last = r.stability.last().unwrap();
    assert!(last.eigenvalue > 0.0, "{last:?}");

    // a budget that ends 3 iterations after the step: the descent fails honestly (not the saddle
    // returned as converged), and the failure says what happened and that more iterations finish it
    let mut short = o;
    short.scf.max_iter = Some(first.iter + 3);
    let mut s = Session::new(mol, short).unwrap();
    match s.run(CalcType::Gradient) {
        Err(LinusError::NotConverged(f)) => {
            assert_eq!(f.iterations, first.iter + 3);
            let note = format!(
                "the stability analysis at iteration {}, where the escalation had converged",
                first.iter
            );
            assert!(f.notes.contains(&note), "{f}");
            assert!(
                f.notes.contains("a larger scf.max_iter lets it finish"),
                "{f}"
            );
        }
        r => panic!("{:?}", r.map(|r| r.energy)),
    }
    let u = s.last_unconverged().expect("the unconverged SCF");
    assert_eq!(u.outcome, linus_scf::ScfOutcome::MaxIter);
    assert_eq!(u.stability[0].iter, first.iter);
    assert!(u.stability[0].step > 0.0, "{:?}", u.stability[0]);
}
