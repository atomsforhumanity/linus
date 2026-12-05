//! The report's `timings` against their documentation (docs/timings.md): every key an energy, a
//! gradient and a Hessian (with the IR's polarizability) emit is listed there; the J/K parts
//! `<key>_j`, `<key>_k` and `<key>_shared` sum to their key; and the parts of a key (a key that
//! extends it by `_part`, or the key the documentation names) sum to at most it, for density
//! fitting and the exact and seminumerical J/K kinds on the CPU.

use linus::{CalcOptions, CalcType, Session, Structure};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// A documented key: its pattern (`{a,b}` expanded, `*` one or more of `[a-z0-9_]`) and the key
/// it is part of when its name does not say (`part of` column), if any.
struct DocKey {
    pattern: String,
    parent: Option<String>,
}

/// The keys of the tables of docs/timings.md: rows whose first cell holds backticked keys.
fn documented() -> Vec<DocKey> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/timings.md");
    let text = std::fs::read_to_string(path).expect("docs/timings.md");
    let ticked = |cell: &str| -> Vec<String> {
        cell.split('`')
            .skip(1)
            .step_by(2)
            .map(str::to_string)
            .collect()
    };
    let mut keys = Vec::new();
    for line in text.lines() {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        // | key | part of | ... |
        if cells.len() < 4 || !cells[1].starts_with('`') {
            continue;
        }
        let parent = ticked(cells[2]).into_iter().next();
        for k in ticked(cells[1]) {
            for pattern in expand(&k) {
                keys.push(DocKey {
                    pattern,
                    parent: parent.clone(),
                });
            }
        }
    }
    keys
}

/// `a_{x,y}_b` as `a_x_b` and `a_y_b` (every brace group).
fn expand(p: &str) -> Vec<String> {
    match (p.find('{'), p.find('}')) {
        (Some(i), Some(j)) if i < j => p[i + 1..j]
            .split(',')
            .flat_map(|alt| expand(&format!("{}{}{}", &p[..i], alt, &p[j + 1..])))
            .collect(),
        _ => vec![p.to_string()],
    }
}

/// Whether `key` matches `pattern` (`*`: one or more of `[a-z0-9_]`).
fn matches(pattern: &str, key: &str) -> bool {
    match pattern.find('*') {
        None => pattern == key,
        Some(i) => {
            let (head, tail) = (&pattern[..i], &pattern[i + 1..]);
            key.len() > head.len() + tail.len()
                && key.starts_with(head)
                && key.ends_with(tail)
                && key[head.len()..key.len() - tail.len()]
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        }
    }
}

fn water() -> Structure {
    Structure::new(
        vec![8, 1, 1],
        vec![
            [0.19, -0.09, 0.23],
            [1.61, 0.98, -0.06],
            [-1.29, 1.04, 0.09],
        ],
        0,
        1,
    )
    .unwrap()
}

fn timings(settings: serde_json::Value, calctype: CalcType) -> BTreeMap<String, f64> {
    let opts = CalcOptions::from_json(settings).unwrap();
    Session::new(water(), opts)
        .unwrap()
        .run(calctype)
        .unwrap()
        .timings
}

/// Seconds the parts of a key may exceed it by: the clock's resolution over the sums.
const RESOLUTION: f64 = 2e-4;

fn check(case: &str, t: &BTreeMap<String, f64>, doc: &[DocKey]) {
    let doc_of = |k: &str| doc.iter().find(|d| matches(&d.pattern, k));
    // every key is documented
    let missing: Vec<&String> = t.keys().filter(|k| doc_of(k).is_none()).collect();
    assert!(
        missing.is_empty(),
        "{case}: keys missing from docs/timings.md: {missing:?}"
    );
    // J + K + shared = the J/K key
    for p in t.keys().filter_map(|k| k.strip_suffix("_shared")) {
        let Some(&total) = t.get(p) else { continue };
        let sum = t[&format!("{p}_j")] + t[&format!("{p}_k")] + t[&format!("{p}_shared")];
        assert!(
            (sum - total).abs() <= 1e-9 * total.max(1.0),
            "{case}: {p}_j + {p}_k + {p}_shared = {sum} s, {p} = {total} s"
        );
    }
    // the parts of a key: the longest emitted key its name extends, else the documented one
    let parent = |k: &str| -> Option<String> {
        let mut name = k;
        while let Some(i) = name.rfind('_') {
            name = &name[..i];
            if t.contains_key(name) {
                return Some(name.to_string());
            }
        }
        doc_of(k).and_then(|d| d.parent.clone())
    };
    let mut parts: BTreeMap<String, Vec<&String>> = BTreeMap::new();
    for k in t.keys() {
        if let Some(p) = parent(k).filter(|p| t.contains_key(p)) {
            parts.entry(p).or_default().push(k);
        }
    }
    for (p, ks) in &parts {
        let sum: f64 = ks.iter().map(|k| t[*k]).sum();
        assert!(
            sum <= t[p] + RESOLUTION,
            "{case}: the parts of {p} ({} s) sum to {sum} s: {ks:?}",
            t[p]
        );
    }
}

#[test]
fn timings_are_documented_and_nest() {
    let doc = documented();
    assert!(doc.len() > 100, "docs/timings.md lists its keys in tables");
    let base = |method: &str, jk: &str| json!({"method": method, "basis": "def2-svp", "jk": jk, "threads": 4});
    let mut seen = BTreeSet::new();
    let mut run = |name: &str, s: serde_json::Value, c: CalcType| {
        let t = timings(s, c);
        check(name, &t, &doc);
        seen.extend(t.keys().cloned());
        t
    };
    // density fitting: energy, gradient, Hessian with IR (the polarizability's response)
    run("df energy", base("b3lyp", "df"), CalcType::Energy);
    let g = run("df gradient", base("b3lyp", "df"), CalcType::Gradient);
    let mut ir = base("b3lyp", "df");
    ir["freq"] = json!({"ir": true});
    let h = run("df hessian", ir, CalcType::Hessian);
    // a pure functional (J alone) and a range-separated hybrid (a Coulomb call and exchange calls)
    run("df pbe hessian", base("pbe", "df"), CalcType::Hessian);
    run(
        "df wb97x hessian",
        base("wb97x-d3bj", "df"),
        CalcType::Hessian,
    );
    // exact integrals, Hartree-Fock and a range-separated hybrid (J and K in passes of their own)
    run("exact hf hessian", base("hf", "exact"), CalcType::Hessian);
    run(
        "exact wb97x gradient",
        base("wb97x-d3bj", "exact"),
        CalcType::Gradient,
    );
    // RI-J with seminumerical and compensated grid exchange: J and K apart
    let snk = run(
        "rij_snk gradient",
        base("b3lyp", "rij_snk"),
        CalcType::Gradient,
    );
    run(
        "rij_cgk gradient",
        base("hf", "rij_cgk"),
        CalcType::Gradient,
    );
    // the stages and J/K keys a tool reads
    for k in [
        "total",
        "energy",
        "jk",
        "jk_j",
        "jk_k",
        "jk_shared",
        "gradient",
    ] {
        assert!(g.contains_key(k), "gradient: {k}");
    }
    for k in [
        "hessian",
        "hess_2e_shared",
        "hess_cphf_jk_k",
        "pol_cphf_jk_shared",
        "polarizability",
    ] {
        assert!(h.contains_key(k), "hessian: {k}");
    }
    // RI-J + COSX: J and K each a pass of their own, none shared
    assert!(snk["grad_2e_j"] > 0.0 && snk["grad_2e_k"] > 0.0);
    assert!(snk["jk_j"] > 0.0 && snk["jk_k"] > 0.0);
    assert!(seen.len() > 60, "{} keys", seen.len());
}
