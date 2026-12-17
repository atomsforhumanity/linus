//! The symmetry of a converged state's orbital rotations: the per-irrep searches of the stability
//! analyses (decision D45).
//!
//! At a point with symmetry the orbital Hessian is block-diagonal by irreducible
//! representation, so a Davidson search started in one block reaches another only through
//! whatever breaks the symmetry in its arithmetic: round-off, the one-sided products' O(h) term,
//! a grid. Whether a negative mode of another block is found then depends on the last bits
//! (triplet O3: a last-bit change of the SAD guess turned a caught saddle into a missed one).
//! The analyses therefore search each irrep of the state's abelian point group on its own, from
//! its lowest-gap pair, with every product projected onto the irrep: the search cannot drift,
//! and the Ritz value is a Rayleigh quotient of the full Hessian, an upper bound of its lowest
//! eigenvalue.
//!
//! The group is the largest D2h-family subgroup of the molecule's point group acting on its basis
//! ([`AoGroup`], linus-base) reduced to the elements the converged state keeps: an element whose
//! image of the occupied space leaves it by more than [`BROKEN`] is dropped (a symmetry-broken
//! state, a distorted geometry), and the largest subgroup of the rest is used. Its action on a
//! rotation kappa (virtual x occupied, per spin) is kappa -> U_v kappa U_o^T, with U = C^T S R C
//! the element's matrix over the orbitals; the projector onto irrep b is the product over the
//! generators k of (1 + chi_b(k) T_k) / 2. Nothing needs the orbitals to be symmetry-adapted: a
//! degenerate set that the eigensolver returned in an arbitrary basis projects the same.
//!
//! A spin-symmetric state (as many alpha as beta electrons in the same occupied space: an
//! UHF/UKS determinant at a restricted solution, and the closed-shell probe's reference) has one
//! more symmetry, the exchange of alpha and beta (`SpinSwap`): its orbital Hessian splits into
//! the internal block (alpha and beta rotating in the same sense, kappa_a = kappa_b: towards
//! another restricted solution) and the external one (opposite senses: towards a broken-symmetry
//! UHF/UKS solution, the stretched bond's instability), within each spatial irrep. The swap is a
//! generator of the searches' group like the spatial ones, its bit above theirs (irrep b's
//! spatial part b mod |G|, external when b >= |G|), kept under the same [`BROKEN`] rule (beta's
//! occupied orbitals leaving alpha's occupied space). A search must run in each block on its own
//! for the reason the irreps do: a start that lies in one block never leaves it but through
//! round-off, and the sum of an irrep's lowest pairs (the wide start) at such a state pairs each
//! alpha pair with its beta partner, equal in gap and sign: the internal block alone (H2 in a
//! minimal basis: the internal eigenvector itself, and the external mode at -0.61 Eh, 3.5 A,
//! never seen). A beta pair projects onto either block as its alpha partner does, so the starts
//! read the alpha pairs alone.
//!
//! An irrep's start is its lowest-gap pair: the first pair, in the order of eps_a - eps_i (ties in
//! the vectors' order), with at least [`START_WEIGHT`] of its weight in the irrep, projected. A
//! pair of non-degenerate orbitals lies in one irrep and is its own start, signed by D29's phase
//! rule, so the first irrep's start is exactly the single start of a structure without symmetry.
//! A projected start (orbitals of a degenerate set) is signed by its AO form C_v kappa C_o^T: the
//! largest element positive, which is a property of the rotation, not of the eigensolver's basis.
//! Where the irrep's share of the pairs between the two orbitals' degenerate sets
//! ([`super::DEGENERATE`]) has more than one dimension, one pair's projection is a direction in
//! that share that the eigensolver's basis chose (Te2's pi pairs in A_u: the device loop's probe
//! started almost orthogonal to the saddle's mode and missed it). The start is then the whole
//! share, an orthonormal basis of it (each vector signed by its AO form), and each of its vectors
//! gets a product: the subspace it spans is the same whatever the rotation within a degenerate
//! set, though its basis is not (one-sided products' O(h) term, which depends on the basis, stays
//! at the finite difference's accuracy).
//!
//! A search of [`super::WIDE_START_PRODUCTS`] or more products (the full analysis, the zero-mode
//! check of a Hessian SCF) starts from the irrep's wide start instead ([`IrrepStart::wide_start`]):
//! its lowest units by gap until they span [`super::WIDE_PAIRS`] dimensions, a unit being a pair or
//! a degenerate block whole (its share, counted by its dimension, as the start); a share of more
//! than one dimension enters as its vectors, the other units are summed and normalized, each signed
//! as above. Summing single pairs of a block, as the wide start did, depended on the rotation as
//! the start did (which of the block's pairs pass [`START_WEIGHT`], and so which pairs beyond the
//! block enter). The orbital-energy gap can misrank a pair's curvature by 0.2 Eh in a transition
//! metal's d shell (FeH, B3LYP/def2-SVP: a dxy -> sigma pair third in its irrep by gap, 0.19 Eh,
//! carries a -1.1e-3 mode that a search from the lowest pair alone never reaches); a two-product
//! probe keeps the start alone, which a sum dilutes.

use super::phase;
use faer::{Mat, MatRef, Par};
use linus_base::get_or_build;
use linus_base::linalg::mm;
use linus_base::symmetry::abelian::AbelianGroup;
use linus_base::symmetry::ao::AoGroup;
use linus_base::symmetry::DEFAULT_TOLERANCE;
use linus_ints::BasisSet;
use std::sync::OnceLock;

/// An element of the group is broken at a converged point when it maps an occupied orbital onto
/// virtual ones by more than this (the largest |(C_v^T S R C_o)_ai| of either spin).
pub const BROKEN: f64 = 0.05;

/// A pair is an irrep's start when at least this fraction of it lies in the irrep.
pub const START_WEIGHT: f64 = 0.1;

/// A pair this close to lying wholly in one irrep is its own start (unprojected).
const PURE: f64 = 1.0 - 1e-6;

/// A degenerate pair whose projection onto an irrep keeps less than this norm beyond the share's
/// vectors before it adds nothing to the share's basis ([`PairSymmetry::block_start`]).
const BLOCK_DROP: f64 = 1e-6;

/// The structure and basis set an SCF's analyses read the molecule's symmetry from
/// (`ScfInput::geometry`); the group is built once, when an analysis first needs it.
pub struct Geometry<'a> {
    pub z: &'a [u32],
    pub positions: &'a [[f64; 3]],
    pub basis: &'a BasisSet,
    group: OnceLock<AoGroup>,
}

impl<'a> Geometry<'a> {
    pub fn new(z: &'a [u32], positions: &'a [[f64; 3]], basis: &'a BasisSet) -> Self {
        Geometry {
            z,
            positions,
            basis,
            group: OnceLock::new(),
        }
    }

    /// The molecule's abelian point group on its basis functions (built on first use).
    pub fn group(&self) -> &AoGroup {
        get_or_build(&self.group, || {
            AoGroup::new(self.z, self.positions, self.basis, DEFAULT_TOLERANCE)
        })
    }
}

/// One irrep's start: the irrep, its lowest gap eps_a - eps_i and the start vectors (flattened as
/// the Davidson vectors, orthonormal): its lowest pair's, or, where that pair's orbitals are
/// degenerate and the irrep's share of the pairs between their degenerate sets has more than one
/// dimension, a basis of that share ([`PairSymmetry::starts`]).
#[derive(Clone, Debug)]
pub struct IrrepStart {
    pub irrep: usize,
    pub gap: f64,
    pub vectors: Vec<Vec<f64>>,
    /// What the wide start ([`Self::wide_start`]) holds beyond `vectors` where they are a share:
    /// the further shares' vectors and the normalized sum.
    wide: Vec<Vec<f64>>,
}

impl IrrepStart {
    /// The wide start of a search of [`super::WIDE_START_PRODUCTS`] or more products: the irrep's
    /// lowest units in the order of their gaps, until they span [`super::WIDE_PAIRS`] dimensions
    /// (a pair, or a degenerate block whole, counted by its share's dimension); the vectors of each
    /// share of more than one dimension (the start's first), then the normalized sum of the other
    /// units (pairs, one-dimensional shares), each signed as a start is. No rotation within a
    /// degenerate set changes the subspace it spans.
    pub fn wide_start(&self) -> Vec<Vec<f64>> {
        let share: &[Vec<f64>] = if self.vectors.len() > 1 {
            &self.vectors
        } else {
            &[]
        };
        share.iter().chain(&self.wide).cloned().collect()
    }
}

/// The exchange of alpha and beta at a spin-symmetric state (see the module docs): on a rotation
/// (kappa_a, kappa_b) it gives (U_v kappa_b U_o^T, U_v^T kappa_a U_o), with U = C_a^T S C_b over
/// the occupied (U_o) and the virtual (U_v) orbitals: the swap itself where the two spins'
/// orbitals are the same, whatever their phases or the basis within a degenerate set.
struct SpinSwap {
    occ: Mat<f64>,
    vir: Mat<f64>,
}

/// The symmetry group of a converged state acting on its orbital rotations (see the module
/// docs): the spatial group, and the spin swap where the state keeps it.
pub struct PairSymmetry {
    group: AbelianGroup,
    /// Per spin and generator: U_o (nocc x nocc) and U_v (nvir x nvir).
    occ: Vec<Vec<Mat<f64>>>,
    vir: Vec<Vec<Mat<f64>>>,
    /// Per spin and element: the diagonals of U over the occupied and the virtual orbitals.
    occ_diag: Vec<Vec<Vec<f64>>>,
    vir_diag: Vec<Vec<Vec<f64>>>,
    nmo: usize,
    nocc: Vec<usize>,
    swap: Option<SpinSwap>,
}

impl PairSymmetry {
    /// The group `ao` at the orbitals `c` (per spin, nbf x nmo, `nocc` occupied; overlap `s`),
    /// reduced to the elements the state keeps.
    pub fn at(ao: &AoGroup, c: &[MatRef<'_, f64>], nocc: &[usize], s: MatRef<'_, f64>) -> Self {
        let par = Par::Seq;
        let nmo = c[0].ncols();
        let order = ao.group.order();
        // per spin: S C, and R_e C for every element e (R_e = the product of its generators)
        let sc: Vec<Mat<f64>> = c.iter().map(|cs| mm(s, *cs, par)).collect();
        let images: Vec<Vec<Mat<f64>>> = c
            .iter()
            .map(|cs| {
                let mut im: Vec<Mat<f64>> = vec![cs.to_owned()];
                for e in 1..order {
                    let low = e & e.wrapping_neg();
                    let k = low.trailing_zeros() as usize;
                    let r = ao.generators[k].apply(im[e ^ low].as_ref());
                    im.push(r);
                }
                im
            })
            .collect();
        // an element is kept when no occupied orbital's image leaves the occupied space
        let leak = |e: usize| -> f64 {
            let mut m: f64 = 0.0;
            for (sp, &no) in nocc.iter().enumerate() {
                let u = mm(
                    sc[sp].as_ref().subcols(no, nmo - no).transpose(),
                    images[sp][e].as_ref().subcols(0, no),
                    par,
                );
                for i in 0..no {
                    for a in 0..nmo - no {
                        m = m.max(u[(a, i)].abs());
                    }
                }
            }
            m
        };
        let kept: Vec<bool> = (0..order).map(|e| e == 0 || leak(e) < BROKEN).collect();
        let group = if kept.iter().all(|&k| k) {
            ao.group.clone()
        } else {
            ao.group.subgroup(|e| kept[e])
        };
        // the kept group's elements as elements of `ao`'s (matched by their matrices)
        let old_element = |m: &[[f64; 3]; 3]| -> usize {
            (0..order)
                .find(|&e| {
                    let x = ao.group.element(e).matrix;
                    (0..3).all(|i| (0..3).all(|j| (x[i][j] - m[i][j]).abs() < 1e-8))
                })
                .expect("a subgroup's element is an element of the group")
        };
        let elems: Vec<usize> = (0..group.order())
            .map(|e| old_element(&group.element(e).matrix))
            .collect();
        let gens: Vec<usize> = (0..group.generators.len()).map(|k| elems[1 << k]).collect();
        let block = |sp: usize, e: usize, off: usize, len: usize| -> Mat<f64> {
            mm(
                sc[sp].as_ref().subcols(off, len).transpose(),
                images[sp][e].as_ref().subcols(off, len),
                par,
            )
        };
        let diag = |sp: usize, e: usize, off: usize, len: usize| -> Vec<f64> {
            (off..off + len)
                .map(|p| {
                    (0..sc[sp].nrows())
                        .map(|mu| sc[sp][(mu, p)] * images[sp][e][(mu, p)])
                        .sum()
                })
                .collect()
        };
        let mut occ = Vec::new();
        let mut vir = Vec::new();
        let mut occ_diag = Vec::new();
        let mut vir_diag = Vec::new();
        for (sp, &no) in nocc.iter().enumerate() {
            occ.push(gens.iter().map(|&e| block(sp, e, 0, no)).collect());
            vir.push(gens.iter().map(|&e| block(sp, e, no, nmo - no)).collect());
            occ_diag.push(elems.iter().map(|&e| diag(sp, e, 0, no)).collect());
            vir_diag.push(elems.iter().map(|&e| diag(sp, e, no, nmo - no)).collect());
        }
        // the spin swap: as many electrons of each spin, and neither spin's occupied orbitals
        // leaving the other's occupied space by more than BROKEN
        let swap = match nocc {
            &[na, nb] if na == nb && na > 0 && na < nmo => {
                let u = mm(sc[0].transpose(), c[1], par);
                let mut leak: f64 = 0.0;
                for i in 0..na {
                    for a in na..nmo {
                        leak = leak.max(u[(a, i)].abs()).max(u[(i, a)].abs());
                    }
                }
                (leak < BROKEN).then(|| SpinSwap {
                    occ: u.as_ref().submatrix(0, 0, na, na).to_owned(),
                    vir: u.as_ref().submatrix(na, na, nmo - na, nmo - na).to_owned(),
                })
            }
            _ => None,
        };
        PairSymmetry {
            group,
            occ,
            vir,
            occ_diag,
            vir_diag,
            nmo,
            nocc: nocc.to_vec(),
            swap,
        }
    }

    /// The converged state's spatial group.
    pub fn group(&self) -> &AbelianGroup {
        &self.group
    }

    /// The number of irreps searched over: the spatial group's, twice at a spin-symmetric state
    /// (each spatial irrep's internal and external blocks).
    pub fn order(&self) -> usize {
        self.group.order() << usize::from(self.swap.is_some())
    }

    /// The spatial irrep of irrep `b`.
    pub fn spatial(&self, b: usize) -> usize {
        b % self.group.order()
    }

    /// The spin block of irrep `b` at a spin-symmetric state (None at any other).
    pub fn spin_block(&self, b: usize) -> Option<super::ProbeKind> {
        self.swap.as_ref().map(|_| {
            if b >= self.group.order() {
                super::ProbeKind::External
            } else {
                super::ProbeKind::Internal
            }
        })
    }

    /// The irreps in the order a pair's are taken: at a spin-symmetric state each spatial irrep's
    /// external block first (the instability a restricted solution of a UHF/UKS calculation is
    /// analysed for), then the internal ones.
    fn irreps(&self) -> Vec<usize> {
        let n = self.group.order();
        if self.swap.is_some() {
            (n..2 * n).chain(0..n).collect()
        } else {
            (0..n).collect()
        }
    }

    /// Project the rotation `v` (flattened per spin as (a, i) blocks) onto irrep `b`: its spatial
    /// irrep, then, at a spin-symmetric state, its spin block.
    pub fn project(&self, b: usize, v: &mut [f64]) {
        let bs = self.spatial(b);
        let mut off = 0;
        for (sp, &no) in self.nocc.iter().enumerate() {
            let nv = self.nmo - no;
            let len = nv * no;
            if len > 0 {
                let mut k = MatRef::from_column_major_slice(&v[off..off + len], nv, no).to_owned();
                for (j, (uo, uv)) in self.occ[sp].iter().zip(&self.vir[sp]).enumerate() {
                    let chi = AbelianGroup::character(bs, 1 << j);
                    let t = mm(
                        mm(uv.as_ref(), k.as_ref(), Par::Seq).as_ref(),
                        uo.transpose(),
                        Par::Seq,
                    );
                    k = Mat::from_fn(nv, no, |a, i| 0.5 * (k[(a, i)] + chi * t[(a, i)]));
                }
                for i in 0..no {
                    for a in 0..nv {
                        v[off + i * nv + a] = k[(a, i)];
                    }
                }
            }
            off += len;
        }
        // the spin block: (1 + chi T) / 2, T the swap (both spins have nv x no rotations)
        if let Some(sw) = &self.swap {
            let chi = if b >= self.group.order() { -1.0 } else { 1.0 };
            let no = self.nocc[0];
            let nv = self.nmo - no;
            let len = nv * no;
            let ka = MatRef::from_column_major_slice(&v[..len], nv, no).to_owned();
            let kb = MatRef::from_column_major_slice(&v[len..2 * len], nv, no).to_owned();
            // the swap's images: alpha's from beta's rotation, beta's from alpha's
            let ta = mm(
                mm(sw.vir.as_ref(), kb.as_ref(), Par::Seq).as_ref(),
                sw.occ.transpose(),
                Par::Seq,
            );
            let tb = mm(
                mm(sw.vir.transpose(), ka.as_ref(), Par::Seq).as_ref(),
                sw.occ.as_ref(),
                Par::Seq,
            );
            for i in 0..no {
                for a in 0..nv {
                    let p = i * nv + a;
                    v[p] = 0.5 * (ka[(a, i)] + chi * ta[(a, i)]);
                    v[len + p] = 0.5 * (kb[(a, i)] + chi * tb[(a, i)]);
                }
            }
        }
    }

    /// The fraction of the pair (spin `sp`, occupied `i`, virtual `a` counted from the first
    /// virtual) that lies in the spatial irrep of `b`: (1/|G|) sum_e chi_b(e) (U_v,e)_aa
    /// (U_o,e)_ii. At a spin-symmetric state every pair lies half in each spin block, which ranks
    /// no pair against another: the weight is the spatial one.
    fn weight(&self, b: usize, sp: usize, i: usize, a: usize) -> f64 {
        let n = self.group.order();
        let bs = self.spatial(b);
        (0..n)
            .map(|e| {
                AbelianGroup::character(bs, e) * self.vir_diag[sp][e][a] * self.occ_diag[sp][e][i]
            })
            .sum::<f64>()
            / n as f64
    }

    /// One start per irrep that has a pair (see the module docs), in the order of their gaps
    /// (ties: the irrep found first, [`Self::irreps`]; a degenerate block's irreps in their order,
    /// the block weighed as a whole), for the orbitals `c` (per spin) with energies `eps`. At a
    /// spin-symmetric state from the alpha pairs alone (a beta pair's projection is its alpha
    /// partner's).
    pub fn starts(&self, c: &[MatRef<'_, f64>], eps: &[&[f64]]) -> Vec<IrrepStart> {
        let mut pairs: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
        let mut off = 0;
        for (sp, &no) in self.nocc.iter().enumerate() {
            let nv = self.nmo - no;
            if sp == 0 || self.swap.is_none() {
                for i in 0..no {
                    for a in 0..nv {
                        pairs.push((eps[sp][no + a] - eps[sp][i], off + i * nv + a, sp, i, a));
                    }
                }
            }
            off += nv * no;
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        let n = self.order();
        let irreps = self.irreps();
        let mut out: Vec<IrrepStart> = Vec::new();
        // a degenerate block (the pairs between two degenerate sets) is taken at its first pair,
        // whole: the irreps it has weight in, in their order, each from its share of the block
        let mut blocks: Vec<Vec<(usize, usize, usize)>> = Vec::new();
        for &(gap, p, sp, i, a) in &pairs {
            if out.len() == n {
                break;
            }
            let block = super::degenerate_pairs(eps, &self.nocc, (sp, i, a));
            if block.len() > 1 {
                if blocks.contains(&block) {
                    continue;
                }
                blocks.push(block.clone());
            }
            for &b in &irreps {
                if out.iter().any(|s| s.irrep == b) {
                    continue;
                }
                let w = self.weight(b, sp, i, a);
                if self.block_weight(b, &block, w) < START_WEIGHT {
                    continue;
                }
                let vectors = self.block_start(c, eps, b, w, (p, sp, i, a), off);
                out.push(IrrepStart {
                    irrep: b,
                    gap,
                    vectors,
                    wide: Vec::new(),
                });
            }
        }
        // the wide starts: each irrep's units by gap, as its start is found (a degenerate block
        // whole), until they span WIDE_PAIRS dimensions
        for st in out.iter_mut() {
            let b = st.irrep;
            let mut sum = vec![0.0; off];
            let mut wide: Vec<Vec<f64>> = Vec::new();
            let mut seen: Vec<Vec<(usize, usize, usize)>> = Vec::new();
            let mut taken = 0;
            for &(_, p, sp, i, a) in &pairs {
                if taken >= super::WIDE_PAIRS {
                    break;
                }
                let block = super::degenerate_pairs(eps, &self.nocc, (sp, i, a));
                if block.len() > 1 {
                    if seen.contains(&block) {
                        continue;
                    }
                    seen.push(block.clone());
                }
                let w = self.weight(b, sp, i, a);
                if self.block_weight(b, &block, w) < START_WEIGHT {
                    continue;
                }
                // the first unit is the irrep's start (the same block from the same pair)
                let unit = (taken > 0).then(|| self.block_start(c, eps, b, w, (p, sp, i, a), off));
                let vs = unit.as_ref().unwrap_or(&st.vectors);
                taken += vs.len();
                if vs.len() == 1 {
                    sum.iter_mut().zip(&vs[0]).for_each(|(x, y)| *x += y);
                } else if let Some(vs) = unit {
                    wide.extend(vs);
                }
            }
            let nrm = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm > 0.0 {
                sum.iter_mut().for_each(|x| *x /= nrm);
                wide.push(sum);
            }
            st.wide = wide;
        }
        out
    }

    /// The weight in irrep `b` of a pair's degenerate block `block` ([`super::degenerate_pairs`];
    /// `w`: the pair's own): a block of more than one pair weighs its share's dimension, whatever
    /// the basis of its degenerate sets.
    fn block_weight(&self, b: usize, block: &[(usize, usize, usize)], w: f64) -> f64 {
        if block.len() > 1 {
            block
                .iter()
                .map(|&(sp, i, a)| self.weight(b, sp, i, a))
                .sum()
        } else {
            w
        }
    }

    /// The start of irrep `b` from its lowest pair (index `p`, spin `sp`, occupied `i`, virtual `a`
    /// counted from the first virtual; weight `w` in the irrep) over `n` rotations: the pair's
    /// start ([`Self::pair_start`]) when the irrep's share of the pairs between the degenerate
    /// sets of its orbitals ([`super::degenerate_pairs`]) is one-dimensional (always for
    /// non-degenerate orbitals), else an orthonormal basis of that share, each vector signed by its
    /// AO form. The share is a subspace that no rotation within a degenerate set changes (its basis
    /// here does); a single pair's projection is not one when the share has more dimensions (Te2's
    /// pi pairs in A_u).
    fn block_start(
        &self,
        c: &[MatRef<'_, f64>],
        eps: &[&[f64]],
        b: usize,
        w: f64,
        (p, sp, i, a): (usize, usize, usize, usize),
        n: usize,
    ) -> Vec<Vec<f64>> {
        let pairs = super::degenerate_pairs(eps, &self.nocc, (sp, i, a));
        let mut basis: Vec<Vec<f64>> = Vec::new();
        if pairs.len() > 1 {
            let nv = self.nmo - self.nocc[sp];
            let off = p - (i * nv + a);
            for &(_, i2, a2) in &pairs {
                let mut v = vec![0.0; n];
                v[off + i2 * nv + a2] = 1.0;
                self.project(b, &mut v);
                for _ in 0..2 {
                    for u in &basis {
                        let d: f64 = u.iter().zip(&v).map(|(x, y)| x * y).sum();
                        v.iter_mut().zip(u).for_each(|(y, x)| *y -= d * x);
                    }
                }
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if nrm > BLOCK_DROP {
                    v.iter_mut().for_each(|x| *x /= nrm);
                    let sign = self.ao_sign(c, &v);
                    v.iter_mut().for_each(|x| *x *= sign);
                    basis.push(v);
                }
            }
        }
        // a one-dimensional share: the pair's own start where the pair has its weight there (as
        // without degeneracy), else the share's vector
        if basis.len() > 1 || (basis.len() == 1 && w < START_WEIGHT) {
            basis
        } else {
            vec![self.pair_start(c, b, w, (p, sp, i, a), n)]
        }
    }

    /// The start vector over `n` rotations of the pair (index `p`, spin `sp`, occupied `i`,
    /// virtual `a`) with weight `w` in irrep `b`: a pure pair D29-signed, else projected onto the
    /// irrep and signed by its AO form.
    fn pair_start(
        &self,
        c: &[MatRef<'_, f64>],
        b: usize,
        w: f64,
        (p, sp, i, a): (usize, usize, usize, usize),
        n: usize,
    ) -> Vec<f64> {
        let no = self.nocc[sp];
        let mut v = vec![0.0; n];
        // (at a spin-symmetric state no pair is pure: it lies half in each spin block)
        if w > PURE && self.swap.is_none() {
            // D29: the sign of the pair's two orbitals' phases
            let col = |q: usize| (0..c[sp].nrows()).map(move |mu| c[sp][(mu, q)]);
            v[p] = phase(col(i)) * phase(col(no + a));
        } else {
            v[p] = 1.0;
            self.project(b, &mut v);
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= nrm);
            let sign = self.ao_sign(c, &v);
            v.iter_mut().for_each(|x| *x *= sign);
        }
        v
    }

    /// The sign that makes the largest element (the first of those within 1e-8 relative, in
    /// column-major order, per spin in turn) of the AO form C_v kappa C_o^T of the rotation `v`
    /// positive.
    fn ao_sign(&self, c: &[MatRef<'_, f64>], v: &[f64]) -> f64 {
        let mut best: Option<f64> = None;
        let mut big: f64 = 0.0;
        let mut forms = Vec::new();
        let mut off = 0;
        for (sp, &no) in self.nocc.iter().enumerate() {
            let nv = self.nmo - no;
            let k = MatRef::from_column_major_slice(&v[off..off + nv * no], nv, no);
            let f = mm(
                mm(c[sp].subcols(no, nv), k, Par::Seq).as_ref(),
                c[sp].subcols(0, no).transpose(),
                Par::Seq,
            );
            big = (0..f.ncols()).fold(big, |m, j| {
                (0..f.nrows()).fold(m, |m, i| m.max(f[(i, j)].abs()))
            });
            forms.push(f);
            off += nv * no;
        }
        'find: for f in &forms {
            for j in 0..f.ncols() {
                for i in 0..f.nrows() {
                    if f[(i, j)].abs() >= big * (1.0 - 1e-8) {
                        best = Some(f[(i, j)].signum());
                        break 'find;
                    }
                }
            }
        }
        best.unwrap_or(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{lowest_hessian_mode, RotatedGradient, Search, Starts};
    use super::*;
    use faer::Mat;
    use linus_base::linalg::{canonical_orthogonalizer, eigh, mat_from_rowmajor};
    use linus_ints::{AoMatrixMut, BasisDef, DerivOrder, OneEPlan, PairOptions, PairSet};

    /// A model orbital Hessian on the rotations of `c` (per spin, `nocc` occupied): A = sum_b P_b
    /// A0 P_b over the irreps of `sym` (A0: the gaps on the diagonal plus a seeded symmetric
    /// coupling), so A commutes with the group exactly; its "gradient" is linear, h A v.
    struct Model<'a> {
        c: Vec<Mat<f64>>,
        nocc: [usize; 2],
        sym: &'a PairSymmetry,
        a0: Mat<f64>,
    }

    impl Model<'_> {
        fn apply(&self, v: &[f64]) -> Vec<f64> {
            let mut out = vec![0.0; v.len()];
            for b in 0..self.sym.order() {
                let mut pv = v.to_vec();
                self.sym.project(b, &mut pv);
                let mut apv: Vec<f64> = (0..v.len())
                    .map(|i| (0..v.len()).map(|j| self.a0[(i, j)] * pv[j]).sum())
                    .collect();
                self.sym.project(b, &mut apv);
                out.iter_mut().zip(&apv).for_each(|(o, x)| *o += x);
            }
            out
        }
    }

    impl RotatedGradient for Model<'_> {
        type Error = ();
        fn nmo(&self) -> usize {
            self.c[0].ncols()
        }
        fn nocc(&self) -> [usize; 2] {
            self.nocc
        }
        fn orbital(&mut self, s: usize, p: usize) -> Vec<f64> {
            (0..self.c[s].nrows()).map(|r| self.c[s][(r, p)]).collect()
        }
        fn gradient(&mut self, v: &[f64], h: f64) -> Vec<f64> {
            self.apply(v).iter().map(|x| h * x).collect()
        }
        fn failure(&mut self) -> Option<()> {
            None
        }
        fn settle(&mut self) -> Result<bool, ()> {
            Ok(false)
        }
    }

    /// At an exactly symmetric point (water cation, C2v, the core Hamiltonian's orbitals) with an
    /// orbital Hessian that commutes with the group, the per-irrep search of the lowest pair's
    /// irrep (its products projected, the rest of the space at the shifted curvature) and the
    /// unprojected search from the same start (the irrep's wide start, which lies in the irrep)
    /// build the same Krylov space: the same eigenvalue to round-off. Both equal the block's dense
    /// lowest eigenvalue: the shift moves no real one.
    #[test]
    fn the_projected_search_equals_the_unprojected_one_at_exact_symmetry() {
        let z = [8, 1, 1];
        let pos = [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]];
        let def = BasisDef::load("def2-svp", None).unwrap();
        let basis = BasisSet::new(&def, &z, &pos, true).unwrap();
        let n = basis.nbf;
        let pairs = PairSet::build(&basis, PairOptions::default());
        let one = OneEPlan::new(&basis, DerivOrder::Zero);
        let (mut s, mut t, mut v) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]);
        one.overlap_kinetic(
            &mut AoMatrixMut::row_major(&mut s, n),
            &mut AoMatrixMut::row_major(&mut t, n),
        );
        let charges: Vec<(f64, [f64; 3])> =
            z.iter().zip(&pos).map(|(&q, &r)| (q as f64, r)).collect();
        one.with_charges(&pairs, &charges)
            .unwrap()
            .potential(&mut AoMatrixMut::row_major(&mut v, n));
        let s = mat_from_rowmajor(n, n, &s);
        let h = mat_from_rowmajor(n, n, &t) + mat_from_rowmajor(n, n, &v);
        let x = canonical_orthogonalizer(s.as_ref(), 1e-8, Par::Seq);
        let (eps, c) = crate::diagonalize(h.as_ref(), x.as_ref(), Par::Seq);
        let nocc = [5, 4];
        let ao = AoGroup::new(&z, &pos, &basis, DEFAULT_TOLERANCE);
        assert_eq!(ao.group.name, "C2v");
        let cr = [c.as_ref(), c.as_ref()];
        let sym = PairSymmetry::at(&ao, &cr, &nocc, s.as_ref());
        assert_eq!(sym.group().name, "C2v");
        let gaps: Vec<f64> = (0..2)
            .flat_map(|sp| {
                let (no, e) = (nocc[sp], &eps);
                (0..no).flat_map(move |i| (no..e.len()).map(move |a| e[a] - e[i]))
            })
            .collect();
        let dim = gaps.len();
        let mut seed = 12345u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2000) as f64 / 1000.0 - 1.0
        };
        let mut a0 = Mat::from_fn(dim, dim, |i, j| if i == j { gaps[i] } else { 0.0 });
        for i in 0..dim {
            for j in 0..i {
                let x = 0.02 * rnd();
                a0[(i, j)] += x;
                a0[(j, i)] += x;
            }
        }
        let mut model = Model {
            c: vec![c.clone(), c.clone()],
            nocc,
            sym: &sym,
            a0,
        };
        let e: [&[f64]; 2] = [&eps, &eps];
        let with = Starts::new(&mut model, &e, Some(&ao), s.as_ref());
        let b0 = with.irreps[0].irrep;
        let start = with.irreps[0].wide_start();
        let search = |irrep: Option<usize>| Search {
            products: 40,
            g0: None,
            guess: None,
            guess_first: false,
            irrep,
            stop_below: f64::NEG_INFINITY,
        };
        let projected = lowest_hessian_mode(&mut model, &with, search(Some(b0)));
        let nmo = model.nmo();
        let mut grad = |v: &[f64], h: f64| model.gradient(v, h);
        let plain = crate::stability::davidson(&mut grad, nmo, &e, &nocc, None, 40, None, start);
        assert!(
            (projected.theta - plain.0).abs() < 1e-12,
            "{} vs {}",
            projected.theta,
            plain.0
        );
        // the dense lowest eigenvalue of A in irrep b0
        let a = Mat::from_fn(dim, dim, |i, j| {
            let mut ej = vec![0.0; dim];
            ej[j] = 1.0;
            model.apply(&ej)[i]
        });
        let (w, u) = eigh(a.as_ref(), Par::Seq);
        let lowest_b0 = (0..dim)
            .filter(|&k| {
                let mut uk: Vec<f64> = (0..dim).map(|i| u[(i, k)]).collect();
                sym.project(b0, &mut uk);
                uk.iter().map(|x| x * x).sum::<f64>() > 0.5
            })
            .map(|k| w[k])
            .fold(f64::INFINITY, f64::min);
        assert!(
            (projected.theta - lowest_b0).abs() < 1e-5,
            "{} vs dense {lowest_b0}",
            projected.theta
        );
    }

    /// Orbitals alone: what the starts read of a search's reference.
    struct Orbitals {
        c: Vec<Mat<f64>>,
        nocc: [usize; 2],
    }

    impl RotatedGradient for Orbitals {
        type Error = ();
        fn nmo(&self) -> usize {
            self.c[0].ncols()
        }
        fn nocc(&self) -> [usize; 2] {
            self.nocc
        }
        fn orbital(&mut self, s: usize, p: usize) -> Vec<f64> {
            (0..self.c[s].nrows()).map(|r| self.c[s][(r, p)]).collect()
        }
        fn gradient(&mut self, v: &[f64], _h: f64) -> Vec<f64> {
            vec![0.0; v.len()]
        }
        fn failure(&mut self) -> Option<()> {
            None
        }
        fn settle(&mut self) -> Result<bool, ()> {
            Ok(false)
        }
    }

    /// A start does not depend on how the eigensolver rotated a degenerate set (docs/internal/
    /// scfprobe.md): N2's core-Hamiltonian orbitals, occupied up to a pi pair below a pi pair
    /// (D2h; the pairs between them span two dimensions of each of their irreps). Rotating the
    /// occupied pair by 0.37 rad and the virtual one by 1.1 rad within themselves leaves every
    /// irrep's start the same subspace of rotations (as AO forms C_v kappa C_o^T): the irrep's
    /// two-dimensional share. A single pair's projection, as the starts were, is a different
    /// direction in that share for each rotation (A_u's moved by 0.91). The wide starts likewise
    /// (with the irreps' further shares), and each contains its irrep's share: summing single
    /// pairs of a block, as they did, moved them by up to 0.98.
    #[test]
    fn starts_do_not_depend_on_the_basis_of_degenerate_orbitals() {
        let z = [7, 7];
        let pos = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.074]];
        let def = BasisDef::load("def2-svp", None).unwrap();
        let basis = BasisSet::new(&def, &z, &pos, true).unwrap();
        let n = basis.nbf;
        let pairs = PairSet::build(&basis, PairOptions::default());
        let one = OneEPlan::new(&basis, DerivOrder::Zero);
        let (mut s, mut t, mut v) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]);
        one.overlap_kinetic(
            &mut AoMatrixMut::row_major(&mut s, n),
            &mut AoMatrixMut::row_major(&mut t, n),
        );
        let charges: Vec<(f64, [f64; 3])> =
            z.iter().zip(&pos).map(|(&q, &r)| (q as f64, r)).collect();
        one.with_charges(&pairs, &charges)
            .unwrap()
            .potential(&mut AoMatrixMut::row_major(&mut v, n));
        let s = mat_from_rowmajor(n, n, &s);
        let h = mat_from_rowmajor(n, n, &t) + mat_from_rowmajor(n, n, &v);
        let x = canonical_orthogonalizer(s.as_ref(), 1e-8, Par::Seq);
        let (eps, c) = crate::diagonalize(h.as_ref(), x.as_ref(), Par::Seq);
        let deg = |p: usize| (eps[p + 1] - eps[p]).abs() < 1e-10;
        // occupied up to a degenerate pair directly below another
        let no = (2..eps.len() - 2)
            .find(|&k| deg(k - 2) && deg(k))
            .expect("a pi pair below a pi pair");
        let nocc = [no, no];
        let ao = AoGroup::new(&z, &pos, &basis, DEFAULT_TOLERANCE);
        assert_eq!(ao.group.name, "D2h");
        // the same orbitals with each degenerate pair rotated within itself
        let rotate = |c: &Mat<f64>, p: usize, t: f64| {
            let mut r = c.clone();
            for mu in 0..c.nrows() {
                let (x, y) = (c[(mu, p)], c[(mu, p + 1)]);
                r[(mu, p)] = t.cos() * x - t.sin() * y;
                r[(mu, p + 1)] = t.sin() * x + t.cos() * y;
            }
            r
        };
        let c2 = rotate(&rotate(&c, no - 2, 0.37), no, 1.1);
        let e: [&[f64]; 2] = [&eps, &eps];
        // an orthonormal basis (Frobenius product) of the AO forms of the rotations `vs` of `c`,
        // both spins' side by side
        let span = |c: &Mat<f64>, vs: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let nv = c.ncols() - no;
            let mut basis: Vec<Vec<f64>> = Vec::new();
            for v in vs {
                let mut f: Vec<f64> = Vec::new();
                for sp in 0..2 {
                    let k = MatRef::from_column_major_slice(
                        &v[sp * nv * no..(sp + 1) * nv * no],
                        nv,
                        no,
                    );
                    let m = mm(
                        mm(c.subcols(no, nv), k, Par::Seq).as_ref(),
                        c.subcols(0, no).transpose(),
                        Par::Seq,
                    );
                    f.extend(
                        (0..n)
                            .flat_map(|j| (0..n).map(move |i| (i, j)))
                            .map(|(i, j)| m[(i, j)]),
                    );
                }
                for b in &basis {
                    let d: f64 = b.iter().zip(&f).map(|(x, y)| x * y).sum();
                    f.iter_mut().zip(b).for_each(|(y, x)| *y -= d * x);
                }
                let nrm = f.iter().map(|x| x * x).sum::<f64>().sqrt();
                if nrm > 1e-8 {
                    f.iter_mut().for_each(|x| *x /= nrm);
                    basis.push(f);
                }
            }
            basis
        };
        // the norm of what of `g` lies outside the orthonormal `fa`'s span
        let outside = |fa: &[Vec<f64>], g: &[f64]| -> f64 {
            let mut r = g.to_vec();
            for f in fa {
                let d: f64 = f.iter().zip(&r).map(|(x, y)| x * y).sum();
                r.iter_mut().zip(f).for_each(|(y, x)| *y -= d * x);
            }
            r.iter().map(|x| x * x).sum::<f64>().sqrt()
        };
        // per irrep: the spans of the start and of the wide start
        type Spans = Vec<(usize, Vec<Vec<f64>>, Vec<Vec<f64>>)>;
        let forms = |c: &Mat<f64>| -> Spans {
            let mut orb = Orbitals {
                c: vec![c.clone(), c.clone()],
                nocc,
            };
            let st = Starts::new(&mut orb, &e, Some(&ao), s.as_ref());
            st.irreps
                .iter()
                .map(|irr| (irr.irrep, span(c, &irr.vectors), span(c, &irr.wide_start())))
                .collect()
        };
        let (a, b) = (forms(&c), forms(&c2));
        assert_eq!(a.len(), b.len());
        let (mut shared, mut further) = (0, 0);
        for ((ia, fa, wa), (ib, fb, wb)) in a.iter().zip(&b) {
            assert_eq!(
                (ia, fa.len(), wa.len()),
                (ib, fb.len(), wb.len()),
                "irrep {ia}"
            );
            shared += usize::from(fa.len() > 1);
            further += usize::from(wa.len() > fa.len() + 1);
            // each of b's forms lies in a's span: the start's, and the wide start's
            for g in fb {
                let r = outside(fa, g);
                assert!(r < 1e-10, "irrep {ia}: start {r:e}");
            }
            for g in wb {
                let r = outside(wa, g);
                assert!(r < 1e-10, "irrep {ia}: wide start {r:e}");
            }
            // the wide start contains a start of more than one dimension (one vector of its own
            // is in the wide start's sum)
            for g in fa.iter().filter(|_| fa.len() > 1) {
                let r = outside(wa, g);
                assert!(
                    r < 1e-10,
                    "irrep {ia}: the start outside the wide start {r:e}"
                );
            }
        }
        assert!(shared > 0, "no irrep with a degenerate share");
        assert!(further > 0, "no irrep's wide start with a further share");
    }

    /// The core Hamiltonian's orbitals of H2 in a minimal basis at `r` bohr: S, the orbital
    /// energies and coefficients (sigma_g, sigma_u), the basis' group.
    fn h2_minimal(r: f64) -> (Mat<f64>, Vec<f64>, Mat<f64>, AoGroup) {
        let z = [1, 1];
        let pos = [[0.0, 0.0, 0.0], [0.0, 0.0, r]];
        let def = BasisDef::load("sto-3g", None).unwrap();
        let basis = BasisSet::new(&def, &z, &pos, true).unwrap();
        let n = basis.nbf;
        let pairs = PairSet::build(&basis, PairOptions::default());
        let one = OneEPlan::new(&basis, DerivOrder::Zero);
        let (mut s, mut t, mut v) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]);
        one.overlap_kinetic(
            &mut AoMatrixMut::row_major(&mut s, n),
            &mut AoMatrixMut::row_major(&mut t, n),
        );
        let charges: Vec<(f64, [f64; 3])> =
            z.iter().zip(&pos).map(|(&q, &r)| (q as f64, r)).collect();
        one.with_charges(&pairs, &charges)
            .unwrap()
            .potential(&mut AoMatrixMut::row_major(&mut v, n));
        let s = mat_from_rowmajor(n, n, &s);
        let h = mat_from_rowmajor(n, n, &t) + mat_from_rowmajor(n, n, &v);
        let x = canonical_orthogonalizer(s.as_ref(), 1e-8, Par::Seq);
        let (eps, c) = crate::diagonalize(h.as_ref(), x.as_ref(), Par::Seq);
        let ao = AoGroup::new(&z, &pos, &basis, DEFAULT_TOLERANCE);
        (s, eps, c, ao)
    }

    /// Stretched H2 in a minimal basis (issue: UHF with `scf.stability: always` stayed on the
    /// restricted solution): its one pair per spin, sigma_g -> sigma_u, both in B1u. At the
    /// restricted point the UHF orbital Hessian is [[g, K], [K, g]] over (alpha, beta): internal
    /// g + K, external g - K < 0 (a model here, commuting with D2h and the spin swap). The B1u
    /// wide start, the sum of the irrep's lowest pairs, was (alpha + beta) / sqrt(2): the internal
    /// eigenvector itself, so the search ended on g + K at once. The spin blocks search each
    /// irrep's external block first: the full analysis and the probe find g - K there, and the
    /// external projection of the alpha pair is (alpha - beta) / 2.
    #[test]
    fn a_spin_symmetric_state_searches_its_external_block() {
        let (s, eps, c, ao) = h2_minimal(3.5 / 0.529177210544);
        assert_eq!(ao.group.name, "D2h");
        let nocc = [1, 1];
        let cr = [c.as_ref(), c.as_ref()];
        let sym = PairSymmetry::at(&ao, &cr, &nocc, s.as_ref());
        assert_eq!((sym.group().name, sym.order()), ("D2h", 16));
        // the alpha pair's external projection
        let mut v = vec![1.0, 0.0];
        let b1u_ext = 8 + 6;
        sym.project(b1u_ext, &mut v);
        assert!(
            (v[0] - 0.5).abs() < 1e-12 && (v[1] + 0.5).abs() < 1e-12,
            "{v:?}"
        );
        let g = eps[1] - eps[0];
        let k = 1.5 * g;
        let a0 = Mat::from_fn(2, 2, |i, j| if i == j { g } else { k });
        let mut model = Model {
            c: vec![c.clone(), c.clone()],
            nocc,
            sym: &sym,
            a0,
        };
        let e: [&[f64]; 2] = [&eps, &eps];
        let starts = Starts::new(&mut model, &e, Some(&ao), s.as_ref());
        let names: Vec<(&str, Option<super::super::ProbeKind>)> = starts
            .irreps
            .iter()
            .map(|st| {
                let r = starts.record(st.irrep, 1);
                (r.irrep, r.spin_block)
            })
            .collect();
        use super::super::ProbeKind::{External, Internal};
        assert_eq!(names, [("B1u", Some(External)), ("B1u", Some(Internal))]);
        assert_eq!(starts.gated, 2);
        // the spin-symmetric sum of the irrep's pairs: the internal eigenvector, nothing else
        let nmo = model.nmo();
        let sum = vec![vec![0.5f64.sqrt(), 0.5f64.sqrt()]];
        let mut grad = |v: &[f64], h: f64| model.gradient(v, h);
        let blind = crate::stability::davidson(&mut grad, nmo, &e, &nocc, None, 8, None, sum);
        assert!((blind.0 - (g + k)).abs() < 1e-9, "{} vs {}", blind.0, g + k);
        let search = |products, g0| Search {
            products,
            g0,
            guess: None,
            guess_first: false,
            irrep: None,
            stop_below: crate::stability::PROBE_NEGATIVE,
        };
        // the full analysis (central products, the wide start) and the probe (one-sided)
        let full = lowest_hessian_mode(&mut model, &starts, search(8, None));
        assert!(
            (full.theta - (g - k)).abs() < 1e-9,
            "{} vs {}",
            full.theta,
            g - k
        );
        assert_eq!((full.irrep, full.searched), (b1u_ext, 1));
        assert_eq!(starts.record(full.irrep, 1).spin_block, Some(External));
        let zero = vec![0.0; 2];
        let probe = lowest_hessian_mode(&mut model, &starts, search(2, Some(&zero)));
        assert!((probe.theta - (g - k)).abs() < 1e-9, "{}", probe.theta);
        // the mode rotates alpha and beta in opposite senses
        assert!(full.vector[0] * full.vector[1] < 0.0, "{:?}", full.vector);
    }

    /// The spin swap is a symmetry only of a spin-symmetric state: not with more alpha than beta
    /// electrons, nor where the two spins' occupied spaces differ (a broken-symmetry solution:
    /// alpha's sigma_g turned 0.3 rad towards sigma_u, which also breaks the inversion), where the
    /// searches are as they were.
    #[test]
    fn the_spin_swap_needs_a_spin_symmetric_state() {
        let (s, _, c, ao) = h2_minimal(2.0 / 0.529177210544);
        let open = PairSymmetry::at(&ao, &[c.as_ref(), c.as_ref()], &[1, 0], s.as_ref());
        assert_eq!(open.order(), 8);
        assert_eq!(open.spin_block(6), None);
        let t: f64 = 0.3;
        let mut ca = c.clone();
        for mu in 0..c.nrows() {
            ca[(mu, 0)] = t.cos() * c[(mu, 0)] + t.sin() * c[(mu, 1)];
            ca[(mu, 1)] = -t.sin() * c[(mu, 0)] + t.cos() * c[(mu, 1)];
        }
        let broken = PairSymmetry::at(&ao, &[ca.as_ref(), c.as_ref()], &[1, 1], s.as_ref());
        assert_eq!((broken.group().name, broken.order()), ("C2v", 4));
    }
}
