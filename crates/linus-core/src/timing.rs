//! Timings: wall-clock phase times accumulated by name ([`Timers`]), with the `resources` that
//! travel with them (sizes, counts and memory marks, not seconds), and the phase paths that name
//! them ([`Span`]).
//!
//! The report's `timings` are flat keys (`jk`, `hess_xc`, `grad_2e_j`); a key that extends
//! another by `_part` is a part of it (`hess_xc_grid_response` of `hess_xc`). A [`Span`] is the
//! path behind such a key (`hess` / `xc`), so a caller can hand a sub-calculation its prefix
//! instead of renaming the sub-calculation's keys afterwards. A J/K phase is split into the
//! seconds of J alone, of K alone and of the work both share ([`JkSplit`], [`Timers::add_jk`]).
//! Every key is listed, with its nesting, in docs/timings.md. What a calculation decided on the
//! way is not carried here: it is typed in the run record ([`crate::record`]).

use serde_json::Value;

/// A phase path; its key is the parts joined by `_` (`Span::new("hess").child("xc")` is
/// `hess_xc`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    key: String,
}

impl Span {
    /// The top-level phase `name`.
    pub fn new(name: &str) -> Self {
        Span { key: name.into() }
    }

    /// The phase `name` inside this one.
    pub fn child(&self, name: &str) -> Span {
        Span {
            key: format!("{}_{name}", self.key),
        }
    }

    /// The flat key of the report's timings.
    pub fn key(&self) -> &str {
        &self.key
    }
}

/// The seconds of a J/K pass that went to J alone (`j`) and to K alone (`k`), measured around
/// whole J or K builds; the rest of the pass (one pass that produces both, setup and transfers
/// they share) is the pass's shared time ([`Timers::add_jk`]). A pass that computes J only counts
/// as J, one that computes K only as K.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JkSplit {
    pub j: f64,
    pub k: f64,
}

impl JkSplit {
    /// All of `secs` to J.
    pub fn j(secs: f64) -> Self {
        JkSplit { j: secs, k: 0.0 }
    }
    /// All of `secs` to K.
    pub fn k(secs: f64) -> Self {
        JkSplit { j: 0.0, k: secs }
    }
    /// The split of a pass that computed J when `want_j` and K when `want_k` in `secs`: all of
    /// it to the one asked for when only one was, else `self` (the pass's own measurement).
    pub fn of_request(self, want_j: bool, want_k: bool, secs: f64) -> Self {
        match (want_j, want_k) {
            (true, false) => JkSplit::j(secs),
            (false, true) => JkSplit::k(secs),
            _ => self,
        }
    }
}

impl std::ops::AddAssign for JkSplit {
    fn add_assign(&mut self, o: JkSplit) {
        self.j += o.j;
        self.k += o.k;
    }
}

/// Phase times (wall clock) by name, in first-use order, and the resources set along the way.
#[derive(Clone, Debug, Default)]
pub struct Timers {
    /// (name, seconds, calls)
    pub entries: Vec<(String, f64, usize)>,
    /// (name, value): storage sizes (GiB), bytes per element, block counts, peak memory (GB);
    /// the last value set wins.
    pub resources: Vec<(String, f64)>,
}

impl Timers {
    pub fn add(&mut self, name: &str, secs: f64) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.0 == name) {
            e.1 += secs;
            e.2 += 1;
        } else {
            self.entries.push((name.to_string(), secs, 1));
        }
    }
    /// Add `secs` to the J/K phase `parent` and its parts: `<parent>_j` (J alone), `<parent>_k`
    /// (K alone) and `<parent>_shared` (the rest: `secs - j - k`), which sum to `secs`.
    pub fn add_jk(&mut self, parent: &str, secs: f64, split: JkSplit) {
        let shared = (secs - split.j - split.k).max(0.0);
        self.add(parent, secs);
        self.add(&format!("{parent}_j"), split.j);
        self.add(&format!("{parent}_k"), split.k);
        self.add(&format!("{parent}_shared"), shared);
    }
    pub fn time<T>(&mut self, name: &str, f: impl FnOnce() -> T) -> T {
        let t = std::time::Instant::now();
        let r = f();
        self.add(name, t.elapsed().as_secs_f64());
        r
    }
    /// Set a resource value (not a time).
    pub fn resource(&mut self, name: &str, value: f64) {
        match self.resources.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 = value,
            None => self.resources.push((name.to_string(), value)),
        }
    }
    /// The seconds of `name` (None if never timed).
    pub fn get(&self, name: &str) -> Option<f64> {
        self.entries.iter().find(|e| e.0 == name).map(|e| e.1)
    }
    pub fn merge(&mut self, other: &Timers) {
        for (n, s, c) in &other.entries {
            if let Some(e) = self.entries.iter_mut().find(|e| &e.0 == n) {
                e.1 += s;
                e.2 += c;
            } else {
                self.entries.push((n.clone(), *s, *c));
            }
        }
        for (n, v) in &other.resources {
            self.resource(n, *v);
        }
    }
    /// [`Timers::merge`] with every phase of `other` placed under `span` (`x` becomes
    /// `<span>_x`); the resources keep their names (they are not phases).
    pub fn merge_under(&mut self, span: &Span, other: &Timers) {
        for (n, s, c) in &other.entries {
            let key = span.child(n);
            match self.entries.iter_mut().find(|e| e.0 == key.key()) {
                Some(e) => {
                    e.1 += s;
                    e.2 += c;
                }
                None => self.entries.push((key.key, *s, *c)),
            }
        }
        for (n, v) in &other.resources {
            self.resource(n, *v);
        }
    }
    /// Make `total` the wall time of a whole call (replacing any `total` set before).
    pub fn set_total(&mut self, secs: f64) {
        self.entries.retain(|e| e.0 != "total");
        self.entries.push(("total".into(), secs, 1));
    }
    /// The seconds per phase.
    pub fn to_json(&self) -> Value {
        Value::Object(
            self.entries
                .iter()
                .map(|(n, s, _)| (n.clone(), serde_json::json!(s)))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_name_flat_keys() {
        let hess = Span::new("hess");
        assert_eq!(
            hess.child("xc").child("grid_response").key(),
            "hess_xc_grid_response"
        );
        let mut sub = Timers::default();
        sub.add("jk", 1.0);
        sub.add("jk", 2.0);
        sub.resource("blocks", 4.0);
        let mut t = Timers::default();
        t.add("hess_jk", 0.5);
        t.merge_under(&hess, &sub);
        assert_eq!(t.entries, [("hess_jk".to_string(), 3.5, 3)]);
        assert_eq!(t.resources, [("blocks".to_string(), 4.0)]);
    }

    #[test]
    fn jk_parts_sum_to_the_phase() {
        let mut t = Timers::default();
        t.add_jk("jk", 3.0, JkSplit { j: 1.0, k: 1.5 });
        t.add_jk("jk", 1.0, JkSplit::default().of_request(false, true, 1.0));
        let g = |k| t.get(k).unwrap();
        assert_eq!(
            (g("jk"), g("jk_j"), g("jk_k"), g("jk_shared")),
            (4.0, 1.0, 2.5, 0.5)
        );
    }
}
