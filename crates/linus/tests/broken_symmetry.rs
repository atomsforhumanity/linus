//! Broken-symmetry UHF/UKS solutions of closed shells (`reference: unrestricted` with
//! `scf.stability: always`): the analysis at the restricted solution searches each irrep's external
//! block (alpha and beta rotating in opposite senses) on its own, and the SCF follows a negative
//! mode down to the lower solution. Stretched H2 in a minimal basis was the blind case: the
//! sum of the B1u irrep's lowest pairs, the full analysis' start, was its internal eigenvector, and
//! the UHF stayed on the restricted solution, 190 kcal/mol up at 3.5 A. Also: B3LYP in the same
//! basis, a session's later geometries (each SCF from the previous geometry's orbitals), linear
//! H3+, and the rectangle of four hydrogen atoms (its instability in B1g).

use linus::driver::options::{Auto, GridSettings, Reference, Stability};
use linus::{CalcOptions, CalcType, GridChoice, JkMethod, Report, Session, Structure};
use linus_scf::ProbeKind;

const A: f64 = 1.0 / linus_core::units::BOHR_ANGSTROM;

/// Szabo & Ostlund 3.8.7 (and linus before the regression): H2, HF/STO-3G, the RI-JK of
/// def2-universal-jkfit; R (Angstrom), RHF and the lowest UHF energy (Eh). The Coulson-Fischer
/// point lies near 1.2 A.
const H2_TABLE: [(f64, f64, f64); 5] = [
    (0.74, -1.11678332, -1.11678332),
    (1.15, -1.02099997, -1.02099997),
    (1.30, -0.97316412, -0.98402461),
    (2.00, -0.78390523, -0.93722464),
    (3.50, -0.62996961, -0.93318218),
];

fn opts(method: &str, unrestricted: bool) -> CalcOptions {
    let mut o = CalcOptions {
        method: Some(method.into()),
        basis: Some("sto-3g".into()),
        jk: JkMethod::Df {
            aux: "def2-universal-jkfit".into(),
        }
        .into(),
        grid: GridSettings {
            xc: (method != "hf").then_some(GridChoice::Pyscf { level: 3 }),
            ..Default::default()
        },
        threads: Some(Auto::Value(1)),
        ..Default::default()
    };
    if unrestricted {
        o.reference = Some(Reference::Unrestricted);
        o.scf.stability = Some(Stability::Always);
    }
    o
}

fn h2(r: f64) -> Structure {
    Structure::new(vec![1, 1], vec![[0.0, 0.0, 0.0], [0.0, 0.0, r * A]], 0, 1).unwrap()
}

fn energy(s: Structure, o: CalcOptions) -> Report {
    Session::new(s, o).unwrap().run(CalcType::Energy).unwrap()
}

/// The first analysis ran at the restricted solution: below the Coulson-Fischer point it finds
/// no negative mode in either spin block of B1u and the UHF energy is the RHF one; beyond it a
/// negative mode of B1u's external block, which the SCF follows to the UHF energy of the table.
fn check_h2(r: f64, e_rhf: f64, e_uhf: f64, uhf: &Report) {
    let chk = &uhf.scf.stability;
    assert!(!chk.is_empty(), "{r} A: no analysis");
    let first = &chk[0];
    assert_eq!(
        (first.irreps.symmetry, first.irreps.irrep),
        ("D2h", "B1u"),
        "{r} A"
    );
    assert_eq!(first.irreps.spin_block, Some(ProbeKind::External), "{r} A");
    assert!(
        (uhf.energy - e_uhf).abs() < 1e-6,
        "{r} A: UHF {} vs {e_uhf}",
        uhf.energy
    );
    if e_uhf < e_rhf - 1e-6 {
        assert!(
            first.eigenvalue < -1e-2 && first.step > 0.0,
            "{r} A: {first:?}"
        );
        // the final state broke the inversion and the spin swap: no spin blocks
        let last = chk.last().unwrap();
        assert_eq!(
            (last.irreps.symmetry, last.irreps.spin_block),
            ("C2v", None),
            "{r} A: {last:?}"
        );
    } else {
        assert!(chk.iter().all(|c| c.step == 0.0), "{r} A: {chk:?}");
        assert!(first.eigenvalue > 0.0, "{r} A: {first:?}");
        // both blocks of B1u searched
        assert_eq!(first.irreps.irreps_searched, 2, "{r} A");
        assert!((uhf.energy - e_rhf).abs() < 1e-8, "{r} A");
    }
}

#[test]
fn stretched_h2_uhf_reaches_the_broken_symmetry_solution() {
    for (r, e_rhf, e_uhf) in H2_TABLE {
        let rhf = energy(h2(r), opts("hf", false));
        assert!(
            (rhf.energy - e_rhf).abs() < 1e-6,
            "{r} A: RHF {} vs {e_rhf}",
            rhf.energy
        );
        let uhf = energy(h2(r), opts("hf", true));
        check_h2(r, e_rhf, e_uhf, &uhf);
    }
}

/// The same from the previous geometry's orbitals (a session's lineage, as mepd's paths run):
/// out along the table and back in, each SCF from the last one's UHF orbitals. Going in, the SCF
/// starts broken and returns to the restricted solution below the Coulson-Fischer point, where the
/// analysis of the restricted point finds it stable.
#[test]
fn a_session_follows_h2_out_and_back() {
    let mut calc = Session::new(h2(H2_TABLE[0].0), opts("hf", true)).unwrap();
    let path = H2_TABLE.iter().chain(H2_TABLE.iter().rev().skip(1));
    for (k, &(r, e_rhf, e_uhf)) in path.enumerate() {
        if k > 0 {
            calc.set_positions(h2(r).positions()).unwrap();
        }
        let uhf = calc.run(CalcType::Energy).unwrap();
        assert!(
            (uhf.energy - e_uhf).abs() < 1e-6,
            "step {k}, {r} A: UHF {} vs {e_uhf} (RHF {e_rhf})",
            uhf.energy
        );
    }
}

/// B3LYP/STO-3G H2 at 2.0 A: UKS with the full analysis reaches the solution the default probe
/// (2 one-sided products from the lowest pair alone) reaches, 26 mEh below RKS.
#[test]
fn stretched_h2_uks_reaches_the_broken_symmetry_solution() {
    let rks = energy(h2(2.0), opts("b3lyp", false));
    let uks = energy(h2(2.0), opts("b3lyp", true));
    let mut o = opts("b3lyp", true);
    o.scf.stability = None;
    let probed = energy(h2(2.0), o);
    assert!(
        uks.energy < rks.energy - 2e-2,
        "{} vs {}",
        uks.energy,
        rks.energy
    );
    assert!(
        (uks.energy - probed.energy).abs() < 1e-8,
        "{} vs {}",
        uks.energy,
        probed.energy
    );
    let first = &uks.scf.stability[0];
    assert_eq!(
        (first.irreps.irrep, first.irreps.spin_block),
        ("B1u", Some(ProbeKind::External))
    );
}

/// Instabilities in other irreps and molecules, PySCF's lowest UHF energies (RI-JK of
/// def2-universal-jkfit; UHF from the RHF orbitals with the HOMO and LUMO mixed, then following
/// its internal stability analysis): linear H3+ (H-H 2.0 A; B1u, missed before like H2) and a
/// rectangle of four hydrogen atoms (1.5 x 2.0 A, D2h; the instability in B1g).
#[test]
fn instabilities_of_other_irreps_and_molecules() {
    let cases: [(&str, Structure, &str, f64, f64); 2] = [
        (
            "H3+",
            Structure::new(
                vec![1, 1, 1],
                vec![[0.0, 0.0, -2.0 * A], [0.0; 3], [0.0, 0.0, 2.0 * A]],
                1,
                1,
            )
            .unwrap(),
            "B1u",
            -0.896412920505,
            -0.993922671377,
        ),
        (
            "H4",
            Structure::new(
                vec![1, 1, 1, 1],
                vec![
                    [0.0, -0.75 * A, -A],
                    [0.0, 0.75 * A, -A],
                    [0.0, -0.75 * A, A],
                    [0.0, 0.75 * A, A],
                ],
                0,
                1,
            )
            .unwrap(),
            "B1g",
            -1.797364917928,
            -1.912761956863,
        ),
    ];
    for (name, s, irrep, e_rhf, e_uhf) in cases {
        let rhf = energy(s.clone(), opts("hf", false));
        assert!(
            (rhf.energy - e_rhf).abs() < 1e-6,
            "{name}: RHF {}",
            rhf.energy
        );
        let uhf = energy(s, opts("hf", true));
        assert!(
            (uhf.energy - e_uhf).abs() < 1e-6,
            "{name}: UHF {}",
            uhf.energy
        );
        let first = &uhf.scf.stability[0];
        assert_eq!(
            (first.irreps.symmetry, first.irreps.irrep),
            ("D2h", irrep),
            "{name}"
        );
        assert_eq!(first.irreps.spin_block, Some(ProbeKind::External), "{name}");
        assert!(
            first.eigenvalue < -1e-2 && first.step > 0.0,
            "{name}: {first:?}"
        );
    }
}
