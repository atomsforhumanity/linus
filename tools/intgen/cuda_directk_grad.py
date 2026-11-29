"""CUDA emitter (layer c): the exchange part of the two-electron gradient of linus-gpu's
integral-direct J/K (crates/linus-gpu/src/direct/exchange_grad.rs), McMurchie-Davidson in SHARK's
factorized form as the energy's exchange kernels (cuda_directk.py), one Hermite degree up on the bra.

The gradient of the exchange energy sum_t c_t sum_abcd (ab|cd) X_t,ac X_t,bd (X_t symmetric: the
total density of a closed shell, the spin densities of an open one) is, by the bra-ket symmetry of
the integrals, twice the bra derivatives alone, so every ordered pair of shell pairs (i, j) (bra i
with shells a, b; ket j with shells c, d; i = j once) contributes its bra's derivatives

    g_X += 4 w_i w_j sum_t c_t sum_{ab, cd} d(ab|cd)/dX G_t[ab][cd],
    G_t[ab][cd] = X_t,ac X_t,bd + X_t,ad X_t,bc,   X = A (shell a's centre) or B,

w = 1/2 for a pair of one shell twice. No ket derivatives: the ket pair's are those of its own
visits as a bra (4-fold symmetry where the energy uses 8-fold). Per bra primitive ip (exponent p,
centre P) and the chunk's ket function pairs cd:

    T[r'][cd] = sum_kq sum_s (-1)^|s| R_{r'+s}(p_ip, q_kq) E_kq[s][cd],  r' of degree <= la + lb + 1,
    g_A,k += sum_cd sum_r' (sum_ab EA_ip,k[r'][ab] G[ab][cd]) T[r'][cd],
    g_P,k += sum_cd sum_r (sum_ab E_ip[r][ab] G[ab][cd]) T[r + 1_k][cd],

with EA the Hermite expansion (degree la + lb + 1) of d/dA_k of the bra product (mdmath's
e_pattern_deriv) and P = A + B the pair's translation, which raises the Hermite index; g_B = g_P -
g_A. G (with the weights and coefficients folded in) is formed once per quartet and chunk.

Kernels: one per ordered class pair (la lb | lc ld) (every bra class against every ket class),
orbital l <= MAX_L. One block of NT threads per bra pair i:
1. Screening: the CPU's (linus-ints' four-center gradient, `grad_4c_into`), a quartet kept when
   qq = Qd_i Q_j + Q_i Qd_j >= thresh and deg qq e >= thresh, Qd the pairs' derivative Schwarz
   factors, e = max_t |c_t|/4 (m_ac m_bd + m_bc m_ad + m_ad m_bc + m_bd m_ac) over the shell-block
   maxima m of |X_t| (the pairs in the CPU's orientation), deg the CPU's 8-fold degeneracy (2 per
   pair of two shells and for i != j). The products and sums in the CPU's order without
   contraction (__dmul_rn, __dadd_rn), so that both visits of a quartet and the CPU decide alike.
   A whole bra is skipped when Qd_i Qmax + Q_i Qdmax < thresh (the CPU's bra screen). The ket
   class's pairs are scanned in groups sharing their first shell c, each group's pairs sorted by
   max(Q_j, Qd_j), largest first: the candidates are the prefix a bound keeps (deg qq e <=
   4 deg_i (Qd_i + Q_i) max(Q_j, Qd_j) max_t |c_t| max(m_ac, m_bc) M_ab, M_ab the largest m_t in
   the rows of a and b, a block reduction), found by binary search; each candidate then takes the
   CPU's test. The kept kets
   are compacted into shared-memory lists in scan order (warp ballots, block prefixes:
   deterministic), one per bucket of ket primitive counts (cuda_directk.BUCKETS).
2. Once a list holds NT kets (and at the end), its quartets are computed: one thread per
   (quartet, chunk of ket function pairs cd), the chunk's G and T within BUDGET doubles. No
   primitive screening (the CPU's gradient has none): every primitive pair of the pairs.
3. Each thread sums its g_A and g_P over its quartets in a fixed order; the block sums its threads'
   in a fixed tree, and its first thread adds g_A to shell a's atom and g_P - g_A to shell b's in
   fixed point (crate::detsum): the gradient is bitwise reproducible run to run.

Class pairs whose T step has more than TPRIME_MAX terms, or whose thread cannot hold one ket function
pair's T and G within BUDGET ((fd) and (ff) bras), take the block form (emit_block) instead of steps 2
and 3's thread per quartet: the whole block on a batch of quartets, the R tensors in shared
memory, the T step and the contraction spread over the block's threads (straight-line code per
chunk of outputs), its launches splitting a bra pair's kets over several blocks (gridDim.y). The
threads' g then take step 3's sums as before.

The operator is the energy kernels' (cuda_directk.boys_lines and operator.cuh, which linus-gpu
pastes in front): 1/r, or with DK_ATTEN defined the attenuated dk_cw / r + dk_lw erf(omega r) / r
of a range-separated hybrid's exchange (its three arguments after natom3). Only the Boys stage
changes (the R recursion is linear in the s_n, and the derivative is taken on the bra's Hermite
expansion, not the operator); the screening's threshold is the operator's (the host divides it
by the operator's Schwarz factor, as the CPU's grad_4c_into).

Device data (packed by linus-gpu from linus-ints' derivative pairs): per pair [sa, sb, first
primitive, primitives, s1, s2] (pinfo: sa the shell of higher l, the kernels' orientation; s1, s2
the CPU's), its Schwarz factor (pq) and derivative Schwarz factor (pqd), the offset of its records
(peo); per primitive [p, Px, Py, Pz] (prim); per primitive record the E nonzeros (mdmath.e_pattern
order), then those of EA_x, EA_y, EA_z (e_pattern_deriv(la, lb, 0, k) order), contraction and the
spherical transform folded in (rec); the ket groups: per group [shell, first, end] into gperm (the
group's pairs by max(Q, Qd), largest first) and gkey (those keys); per shell its first function
(ao) and atom; per density term the shell-block maxima of |X_t| (dmax, ns x ns); the densities
(row-major); the Boys table.

CLI (through intgen.py):
    intgen.py directk_grad            writes crates/linus-gpu/src/kernels/directk_grad_gen/
    intgen.py --check directk_grad    compares instead of writing
"""
import pathlib

from cuda_common import CPrinter, emit_r_nodes, lit, t_step
from cuda_directk import (BUCKETS, ERI_PREF, NT, RULE, _chunking, _rup, boys_lines, by_function,
                          chunk_rows, cube, cube_off, emit_batch, emit_chunk_store, emit_job_boys,
                          emit_r_levels, emit_scan, emit_switch, emit_t_chunk, indent, ket_bucket,
                          pair_classes, r_tables)
from ir import Graph, r_graph
from mdmath import e_pattern, e_pattern_deriv, herm_idx, herm_tuv, nfunc, nherm

# s, p, d, f (the energy's kernels' cuda_directk.MAX_L): the T step one degree up on the bra,
# (ff|ff) at degree 7 + 6
MAX_L = 3
BUDGET = 96           # doubles of T and G per thread (the chunk of ket function pairs)
# Class pairs whose T step has more terms per primitive quartet than this take the block form
# (emit_block), as do the (fd) and (ff) bras and (fs|ps) (`blocked`): 50 of the 100, (pp|dd), (ds|dd),
# (dp|dd), (dd|dp), (dd|dd) and 45 of the 64 with f shells. Straight-line, the (fd) and (ff) bras
# spilled and took 50-370 s of NVRTC each. (The table-driven form that the five s, p, d ones took
# before, R, T and G in thread-local arrays, is in the history.)
TPRIME_MAX = 5000
# Straight-line class pairs that ptxas builds pathologically take the block form too: for sm_90 (CUDA
# 13.1, NVRTC's options) (fs|ps) comes out at 32 registers with an 8.4 KiB stack (28 KB of spill stores
# per thread, every other kernel 96-255 registers), and its block form is 2.8 times faster on the H200
# (0.24 against 0.67 s per call at u1an39/def2-TZVP's converged density; on the RTX PRO 6000 0.26
# against 0.19). Spilling alone is no reason: the 16 other f class pairs whose straight-line threads
# spill 1.6-16 KB on sm_90 ran 5.7 times slower in the block form on the H200 (5.0 against 0.9 s per
# call there, together) and 1.7 times slower on the RTX PRO 6000 (the cache serves their spills; the
# block form is latency-bound for class pairs this small).
REGISTER_PATHOLOGY = {((3, 0), (1, 0))}
# The block form's own knobs (not cuda_directk's, which tune the energy's): its dynamic shared
# memory (bytes; a class pair whose one unit's T needs more takes that: (ff|ff), 46 KiB), the most
# R tensors computed at once (jobs), the doubles per thread of its T step's accumulators and of its
# contraction's G values, and the (quartet, ket function pair) lanes its contraction aims at.
BLOCK_SMEM = 36 * 1024
BLOCK_JOBS = 16
BLOCK_ACC = 64
BLOCK_LANES = 32
GEN_DIR = "crates/linus-gpu/src/kernels/directk_grad_gen"
CU_HEADER = "// @generated by tools/intgen/intgen.py directk_grad -- do not edit by hand."
PINFO = 6             # ints per pair
PREC = 4              # doubles per primitive
# The candidates' bound is a few roundings looser than exact: the slack keeps every quartet the
# CPU's test keeps a candidate
SLACK = 1.0 + 2.0 ** -40


def class_pairs():
    """Every ordered class pair: the bra class differentiated."""
    cls = pair_classes(MAX_L)
    return [(cb, ck) for cb in cls for ck in cls]


def kname(cb, ck):
    return f"dkg_{cb[0]}{cb[1]}{ck[0]}{ck[1]}"


def records(c):
    """The record of a primitive of class c: the E nonzeros, then EA_x, EA_y, EA_z's; returns
    (E pattern, [EA_k patterns], [EA_k offsets], stride)."""
    nze = e_pattern(*c)
    nza = [e_pattern_deriv(c[0], c[1], 0, k) for k in range(3)]
    off, o = [], len(nze)
    for z in nza:
        off.append(o)
        o += len(z)
    return nze, nza, off, o


def record_fingerprint(c):
    """FNV-1a (64-bit, a value per step) over the record's patterns in order (E, then EA_x, EA_y,
    EA_z: each its length, then its (Hermite, function pair) entries); exchange_grad.rs's
    `record_fingerprint` is the same fold over the host's patterns."""
    nze, nza = records(c)[:2]
    h, prime, mask = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1
    for pat in [nze] + nza:
        for v in [len(pat)] + [x for e in pat for x in e]:
            h = ((h ^ v) * prime) & mask
    return h


def tprime_terms(cb, ck):
    return nherm(cb[0] + cb[1] + 1) * len(e_pattern(*ck))


def blocked(cb, ck):
    """The class pairs of the block form (emit_block): those past TPRIME_MAX, those whose
    straight-line thread cannot hold one ket function pair's T and G within BUDGET (the (fd) and
    (ff) bras: 119 and 169 doubles), and REGISTER_PATHOLOGY's."""
    nhb1, nab = nherm(cb[0] + cb[1] + 1), nfunc(cb[0]) * nfunc(cb[1])
    return (tprime_terms(cb, ck) > TPRIME_MAX or nhb1 + nab > BUDGET
            or (tuple(cb), tuple(ck)) in REGISTER_PATHOLOGY)


def chunks(cb, ck):
    """The ket function pairs cd of each thread's chunk in straight-line code (consecutive cd, T
    and G within the budget)."""
    nhb1, nab = nherm(cb[0] + cb[1] + 1), nfunc(cb[0]) * nfunc(cb[1])
    ncd = nfunc(ck[0]) * nfunc(ck[1])
    cs = max(1, BUDGET // (nhb1 + nab))
    return [list(range(s, min(s + cs, ncd))) for s in range(0, ncd, cs)]


def quartet_head(name):
    """The quartet function's signature and its pairs' data. The pair indices are `bi` and `kj` and
    the shells `sha`..`shd`: the Boys stage's locals (`i`, `sc`, `t`) shadow nothing."""
    return [f"static __device__ __forceinline__ void {name}_quartet(int ch, long long bi, long long kj,",
            "    const int *__restrict__ pinfo, const double *__restrict__ prim,",
            "    const long long *__restrict__ peo, const double *__restrict__ rec,",
            "    const int *__restrict__ ao, int nterm, const double *__restrict__ dens, long long nbf,",
            "    const double *__restrict__ gcoef, const double *__restrict__ btab, double (&g)[6]",
            "    DK_OPERATOR_PARAMS)",
            "{",
            f"    const int sha = pinfo[{PINFO} * bi], shb = pinfo[{PINFO} * bi + 1];",
            f"    const int shc = pinfo[{PINFO} * kj], shd = pinfo[{PINFO} * kj + 1];",
            f"    const int ip0 = pinfo[{PINFO} * bi + 2], npb = pinfo[{PINFO} * bi + 3];",
            f"    const int kp0 = pinfo[{PINFO} * kj + 2], npk = pinfo[{PINFO} * kj + 3];",
            "    const long long a0 = ao[sha], b0 = ao[shb], c0 = ao[shc], d0 = ao[shd];",
            "    const double w = (sha == shb ? 0.5 : 1.0) * (shc == shd ? 0.5 : 1.0);",
            "    const long long n2 = nbf * nbf;",
            "    const double *eb0 = rec + peo[bi], *ek0 = rec + peo[kj];"]


def primitive_head(lt, ind):
    """The bra primitive's and the ket primitive's data, then the Boys stage of order lt for the
    kernel's operator (the energy's hook, cuda_directk.boys_lines: 1/r, or with DK_ATTEN defined
    the attenuated operator)."""
    o = ["    for (int ip = 0; ip < npb; ++ip) {",
         f"        const double *pb = prim + {PREC} * (long long)(ip0 + ip);",
         "        const double p = pb[0], cx = pb[1], cy = pb[2], cz = pb[3];",
         f"        const double ipref = {lit(ERI_PREF)} / p;"]
    tail = ["        for (int kq = 0; kq < npk; ++kq) {",
            f"            const double *pk = prim + {PREC} * (long long)(kp0 + kq);",
            "            const double q = pk[0];",
            "            const double px = cx - pk[1], py = cy - pk[2], pz = cz - pk[3];",
            "            const double rr = px * px + py * py + pz * pz;"]
    return o, tail + boys_lines(lt, ind)


def emit_quartet(cb, ck):
    """The device function of one quartet (i, j) and one chunk `ch` of its ket function pairs:
    G of the chunk, then per bra primitive T over the ket primitives (Boys and R shared by the
    chunks' code, the T step per chunk) and its contraction into g (the same code for every
    chunk: G and T hold the chunk's function pairs in order, zero past the last)."""
    (la, lb), (lc, ld) = cb, ck
    lab, lcd = la + lb, lc + ld
    lt = lab + 1 + lcd
    nab = nfunc(la) * nfunc(lb)
    tb1, tk = herm_tuv(lab + 1), herm_tuv(lcd)
    nhb1 = len(tb1)
    stride_b = records(cb)[3]
    nze_k, _, _, stride_k = records(ck)
    ket_by_cd = by_function(nze_k)
    chs = chunks(cb, ck)
    cs = len(chs[0])
    targets = set()
    for cds in chs:
        for cd in cds:
            for s, _ in ket_by_cd.get(cd, []):
                for r in tb1:
                    targets.add(tuple(r[q] + tk[s][q] for q in range(3)))
    targets = sorted(targets, key=lambda x: herm_idx(*x))
    g = Graph(fold=True)
    xyz = [g.inp("px"), g.inp("py"), g.inp("pz")]
    _, nodes = r_graph(g, lt, RULE, lambda n: g.inp(f"s{n}"), xyz, targets=targets)
    pr = CPrinter()
    name = kname(cb, ck)
    o = quartet_head(name)
    o.append("    double " + ", ".join(f"G{x} = 0.0" for x in range(nab * cs)) + ";")
    o += emit_gamma(cb, ck, cs, lambda ab, c: f"G{ab * cs + c}")
    ind = "            "
    head, kloop = primitive_head(lt, ind)
    o += head
    o.append("        double " + ", ".join(f"T{x} = 0.0" for x in range(nhb1 * cs)) + ";")
    o += kloop
    o += emit_r_nodes(nodes, pr, ind)
    o.append(f"{ind}const double *ek = ek0 + (long long)kq * {stride_k};")

    # T[r'][c] += sum_s (-1)^|s| R_{r'+s} E[s][cd], the chunk's ket nonzeros loaded once
    o += emit_switch(range(len(chs)), "ch", ind,
                     lambda ci, ii: t_step(chs[ci], cs, tb1, tk, ket_by_cd,
                                           lambda t: pr.ref(nodes[(0,) + t]), ii))
    o.append("        }")
    o.append(f"        const double *eb = eb0 + (long long)ip * {stride_b};")
    o += emit_contraction(cb, cs, lambda ab, c: f"G{ab * cs + c}",
                          lambda r, c: f"T{r * cs + c}")
    o += ["    }", "}"]
    return "\n".join(o)


def gamma_expr(g, ac, bd, ad, bc):
    """G[ab][cd] += w c_t (X_ac X_bd + X_ad X_bc) of one density term (`ct` = w c_t in scope), one
    order of operations for the straight-line quartets (emit_gamma) and the block form."""
    return f"{g} = fma(ct, fma({ac}, {bd}, {ad} * {bc}), {g});"


def emit_gamma(cb, ck, cs, gname):
    """G[ab][c] += w c_t (X_ac X_bd + X_ad X_bc) over the density terms, for the chunk's function
    pairs cd0 + c (none past the class's last)."""
    (la, lb), (lc, ld) = cb, ck
    na_, nb_, nd_ = nfunc(la), nfunc(lb), nfunc(ld)
    ncd = nfunc(lc) * nd_
    o = [f"    const int cd0 = ch * {cs};",
         "    for (int tm = 0; tm < nterm; ++tm) {",
         "        const double *x = dens + tm * n2;",
         "        const double ct = w * gcoef[tm];"]
    for c in range(cs):
        o += [f"        if (cd0 + {c} < {ncd}) {{",
              f"            const int ic = (cd0 + {c}) / {nd_}, id = (cd0 + {c}) - ic * {nd_};",
              "            const double *xc = x + c0 + ic, *xd = x + d0 + id;"]
        for ia in range(na_):
            o.append(f"            const double ac{ia} = xc[(a0 + {ia}) * nbf], ad{ia} = xd[(a0 + {ia}) * nbf];")
        for ib in range(nb_):
            o.append(f"            const double bc{ib} = xc[(b0 + {ib}) * nbf], bd{ib} = xd[(b0 + {ib}) * nbf];")
        for ia in range(na_):
            for ib in range(nb_):
                o.append("            " + gamma_expr(gname(ia * nb_ + ib, c), f"ac{ia}", f"bd{ib}", f"ad{ia}", f"bc{ib}"))
        o.append("        }")
    o.append("    }")
    return o


def emit_contraction(cb, cs, gname, tname):
    """g_P,k += (sum_ab E[r][ab] G[ab][c]) T[r + 1_k][c] and g_A,k += (sum_ab EA_k[r'][ab] G[ab][c])
    T[r'][c] for the bra primitive's record `eb`, straight-line."""
    la, lb = cb
    tb = herm_tuv(la + lb)
    nze, nza, off, _ = records(cb)
    by_r = {}
    for k, (r, ab) in enumerate(nze):
        by_r.setdefault(r, []).append((ab, k))
    o = []
    for c in range(cs):
        for r in range(len(tb)):
            terms = by_r.get(r, [])
            if not terms:
                continue
            e = None
            for ab, k in terms:
                e = f"eb[{k}] * {gname(ab, c)}" if e is None else f"fma(eb[{k}], {gname(ab, c)}, {e})"
            o.append(f"        {{ const double u = {e};")
            for k in range(3):
                t = list(tb[r])
                t[k] += 1
                o.append(f"          g[{3 + k}] = fma(u, {tname(herm_idx(*t), c)}, g[{3 + k}]);")
            o.append("        }")
        for k in range(3):
            by_rp = {}
            for x, (rp, ab) in enumerate(nza[k]):
                by_rp.setdefault(rp, []).append((ab, off[k] + x))
            for rp in sorted(by_rp):
                e = None
                for ab, x in by_rp[rp]:
                    e = f"eb[{x}] * {gname(ab, c)}" if e is None else f"fma(eb[{x}], {gname(ab, c)}, {e})"
                o.append(f"        g[{k}] = fma({e}, {tname(rp, c)}, g[{k}]);")
    return o


def block_geometry(cb, ck):
    """The block form's parameters for a class pair (emit_block): the R tensor's cube size
    (cuda_directk.cube, degree la + lb + 1 + lc + ld); the quartets per batch (qb: the
    contraction's lanes are (quartet, ket function pair), about BLOCK_LANES of them); the units
    per pass (u: (quartet, bra primitive) pairs, more than qb when the bra has an s or p shell,
    whose contractions give several primitives); the R tensors per round (nj); the T step's
    chunks of ket function pairs and the contraction's chunks of bra function pairs with their
    slots per thread (cuda_directk._chunking within BLOCK_ACC); the dynamic shared memory in
    doubles (BLOCK_SMEM, or one unit's T where that is more)."""
    (la, lb), (lc, ld) = cb, ck
    lt = la + lb + 1 + lc + ld
    nhb1, nab, ncd = nherm(la + lb + 1), nfunc(la) * nfunc(lb), nfunc(lc) * nfunc(ld)
    cs = cube(lt)[2]
    words = max(BLOCK_SMEM // 8, nhb1 * ncd)
    qb = max(1, BLOCK_LANES // ncd)
    u = qb * (4 if min(cb) <= 1 else 1)
    while u > 1 and (u * nhb1 * ncd > words or _chunking(ncd, u * nhb1, 1, NT, BLOCK_ACC) is None):
        u -= 1
    qb = min(qb, u)
    assert cs + lt + 4 <= words, (cb, ck)
    nj = min(BLOCK_JOBS, words // (cs + lt + 4))
    tch, tnch, tslots = _chunking(ncd, u * nhb1, 1, NT, BLOCK_ACC)
    gch, gnch, gslots = _chunking(nab, qb * ncd, 1, NT, BLOCK_ACC)
    return {"lt": lt, "cs": cs, "qb": qb, "u": u, "nj": nj,
            "tlp": _rup(u * nhb1, 32), "tch": tch, "tnch": tnch, "tslots": tslots,
            "glp": _rup(qb * ncd, 32), "gch": gch, "gnch": gnch, "gslots": gslots,
            "words": max(nj * (cs + lt + 4), u * nhb1 * ncd)}


# The contraction's record segments per chunk: E rows (into g_P, three T rows), then EA_x, EA_y, EA_z
# rows (into g_A,k, one T row)
SEGS = ("P", 0, 1, 2)


def contraction_tables(cb, ck, gch, gnch):
    """The block form's contraction tables for chunks of `gch` bra function pairs: per chunk, per
    Hermite row with a nonzero of the chunk's function pairs, a record [T row offsets (r + 1_k of
    an E row r for k = x, y, z; r' of an EA_k row, then two zeros), the bra record's position of
    each function pair's nonzero of that row (-1: zero, or past the class's last pair)], E rows
    first, then EA_x, EA_y, EA_z rows (SEGS), rows in Hermite order; and the offsets of each
    chunk's segments (records). Returns (records flat, offsets, record size)."""
    (la, lb), ncd = cb, nfunc(ck[0]) * nfunc(ck[1])
    nab = nfunc(la) * nfunc(lb)
    tb = herm_tuv(la + lb)
    nze, nza, off, _ = records(cb)
    rs = 3 + gch
    flat, offs = [], [0]
    for c in range(gnch):
        lo = c * gch
        # E rows: per Hermite index r, the positions of E[r][ab] for the chunk's ab
        rows = {}
        for kx, (r, ab) in enumerate(nze):
            if lo <= ab < lo + gch:
                rows.setdefault(r, [-1] * gch)[ab - lo] = kx
        for r in sorted(rows):
            shifted = []
            for k in range(3):
                t = list(tb[r])
                t[k] += 1
                shifted.append(herm_idx(*t) * ncd)
            flat += shifted + rows[r]
        offs.append(len(flat) // rs)
        for k in range(3):
            rows = {}
            for x, (rp, ab) in enumerate(nza[k]):
                if lo <= ab < lo + gch:
                    rows.setdefault(rp, [-1] * gch)[ab - lo] = off[k] + x
            for rp in sorted(rows):
                flat += [rp * ncd, 0, 0] + rows[rp]
            offs.append(len(flat) // rs)
        assert lo < nab
    assert max(flat) < 32768
    return flat, offs, rs


def block_smem(cb, ck):
    """Dynamic shared memory of a class pair's kernel (bytes; 0 but for the block form)."""
    return 8 * block_geometry(cb, ck)["words"] if blocked(cb, ck) else 0


def emit_block(cb, ck):
    """The block form's `{name}_flush` (emit's flush arguments): the whole block computes the
    list's quartets, qb at a time, in passes over units (quartet, bra primitive) (the bra pair is
    the block's, so the quartets of a batch share its primitives). Per pass:

    1. Rounds of jobs: the (unit, ket primitive) pairs in order, nj per round (no primitive
       screening: the CPU's gradient has none). One thread per job computes its Boys stage; then
       the block computes the jobs' R tensors level by level,
       R^(n)_h = X_d R^(n+1)_{h - 1_d} + (i - 1) R^(n+1)_{h - 2_d} (the "first" rule, a program word
       per Hermite index), in place in a cube per job (index t s2 + u s1 + v, so that the offset of
       r + s is r's plus s's).
    2. T step: T[r'][cd] += sum_s (-1)^|s| R_{r'+s} E_kq[s][cd] for r' of degree <= la + lb + 1,
       one thread per (chunk of ket function pairs, unit, Hermite index r'): the chunk's nonzeros
       (s, cd) straight-line code (the same for every unit and r', so a warp runs one code), T in
       registers across the rounds; then T to shared memory.
    3. Contraction: one thread per (chunk of bra function pairs, quartet, ket function pair cd)
       forms the chunk's G[ab][cd] in registers (emit_gamma's sums; T's accumulators are dead by
       then), then per unit of its quartet g_P,k += (sum_ab E[r][ab] G[ab][cd]) T[r + 1_k][cd] and
       g_A,k += (sum_ab EA_k[r'][ab] G[ab][cd]) T[r'][cd] over the chunk's function pairs, into the
       thread's g. Table-driven (contraction_tables): per chunk the rows with a nonzero, each the
       T rows it multiplies and the record positions of its nonzeros; a warp shares the chunk,
       so the table reads are uniform and the zeros skipped without divergence. Straight-line
       code over the nonzeros (an (ff) bra's E and EA: 11k terms) made the kernels 0.3-0.5 MB and
       their NVRTC compile 60-370 s each; the tables keep the source to the T step's.
    Every sum has a fixed order: the gradient is bitwise reproducible."""
    (la, lb), (lc, ld) = cb, ck
    lab, lcd = la + lb, lc + ld
    geo = block_geometry(cb, ck)
    lt, cs = geo["lt"], geo["cs"]
    qb, nu_max, nj = geo["qb"], geo["u"], geo["nj"]
    na_, nb_, nd_ = nfunc(la), nfunc(lb), nfunc(ld)
    nab, ncd = na_ * nb_, nfunc(lc) * nd_
    tb1, tk = herm_tuv(lab + 1), herm_tuv(lcd)
    nhb1 = len(tb1)
    stride_b = records(cb)[3]
    nze_k, _, _, stride_k = records(ck)
    name = kname(cb, ck)
    off = cube_off(lt)
    sn_off = nj * cs                 # s_n of the jobs
    xs_off = sn_off + nj * (lt + 1)  # their P - Q
    tlp, tch, tnch, tsl = geo["tlp"], geo["tch"], geo["tnch"], geo["tslots"]
    glp, gch, gnch, gsl = geo["glp"], geo["gch"], geo["gnch"], geo["gslots"]
    ctab, cofs, rs = contraction_tables(cb, ck, gch, gnch)
    o = [f"// the block form (cuda_directk_grad.emit_block): {qb} quartet(s) per batch, passes of up to",
         f"// {nu_max} (quartet, bra primitive) units, up to {nj} R tensors per round in cubes of {cs} doubles;",
         f"// T: chunks of {tch} ket function pairs, {tsl} slot(s) per thread; the contraction: chunks of",
         f"// {gch} bra function pairs, {gsl} slot(s) per thread"]
    o += r_tables(name, lt, tb1)
    o += [f"// the contraction's records per chunk of {gch} bra function pairs: [T row offsets (3; an EA_k row's",
          "// one), the record positions of the chunk's E or EA_k nonzeros (-1: none)], segments by chunk: E",
          "// rows, then EA_x, EA_y, EA_z rows",
          f"__device__ const short {name}_ct[{len(ctab)}] = {{{', '.join(str(v) for v in ctab)}}};",
          f"__device__ const int {name}_co[{len(cofs)}] = {{{', '.join(str(v) for v in cofs)}}};",
          "",
          f"static __device__ __forceinline__ void {name}_flush(int cnt, long long bi, const int *list,",
          "    const int *__restrict__ pinfo, const double *__restrict__ prim,",
          "    const long long *__restrict__ peo, const double *__restrict__ rec,",
          "    const int *__restrict__ ao, int nterm, const double *__restrict__ dens, long long nbf,",
          "    const double *__restrict__ gcoef, const double *__restrict__ btab, double (&g)[6]",
          "    DK_OPERATOR_PARAMS)",
          "{",
          "    extern __shared__ double dk_sm[];",
          f"    __shared__ long long bj[{qb}];",
          f"    __shared__ int bkp[{qb}], bnk[{qb}], boff[{qb + 1}];",
          f"    double *sn = dk_sm + {sn_off}, *xs = dk_sm + {xs_off};",
          "    const int tid = threadIdx.x;",
          f"    const int ip0 = pinfo[{PINFO} * bi + 2], npb = pinfo[{PINFO} * bi + 3];",
          f"    const int sa = pinfo[{PINFO} * bi], sb = pinfo[{PINFO} * bi + 1];",
          "    const long long a0 = ao[sa], b0 = ao[sb], n2 = nbf * nbf;",
          "    const double *eb0 = rec + peo[bi];",
          "    // the threads' slots: T (chunk of ket function pairs, unit, r'), the contraction (chunk of",
          "    // bra function pairs, quartet, cd)"]
    tcases = []
    for k in range(tsl):
        o += [f"    const int tp{k} = (tid + {k * NT}) % {tlp}, tc{k} = (tid + {k * NT}) / {tlp};",
              f"    const bool ts{k} = tp{k} < {nu_max * nhb1} && tc{k} < {tnch};",
              f"    const int tu{k} = tp{k} / {nhb1}, tr{k} = tp{k} - tu{k} * {nhb1};",
              f"    const int to{k} = ts{k} ? {name}_ro[tr{k}] : 0;"]
        tcases.append(sorted({x // tlp for x in range(k * NT, min((k + 1) * NT, tnch * tlp))}))
    for k in range(gsl):
        o += [f"    const int gl{k} = (tid + {k * NT}) % {glp}, gc{k} = (tid + {k * NT}) / {glp};",
              f"    const bool ga{k} = gl{k} < {qb * ncd} && gc{k} < {gnch};",
              f"    const int gq{k} = gl{k} / {ncd}, gd{k} = gl{k} - gq{k} * {ncd};"]

    o += emit_batch(qb, nu_max, PINFO)
    for k in range(tsl):
        o += [f"            const bool ta{k} = ts{k} && tu{k} < nu;",
              f"            const int tq{k} = ta{k} ? tu{k} / ni : 0;",
              f"            // the unit's jobs: [tj{k}, tj{k} + bnk[tq{k}]) of the pass",
              f"            const int tj{k} = ta{k} ? boff[tq{k}] * ni + (tu{k} - tq{k} * ni) * bnk[tq{k}] : 0;",
              f"            const int tn{k} = ta{k} ? bnk[tq{k}] : 0;",
              f"            const double *te{k} = rec + (ta{k} ? peo[bj[tq{k}]] : 0);",
              "            double " + ", ".join(f"t{k}_{m} = 0.0" for m in range(tch)) + ";"]
    o += [f"            for (int cur = 0; cur < total; cur += {nj}) {{",
          f"                const int nj = total - cur < {nj} ? total - cur : {nj};",
          "                // the jobs' Boys stages (one thread each)",
          "                if (tid < nj) {",
          "                    const int x = cur + tid;",
          "                    int bq = 0;",
          "                    while (bq + 1 < nq && boff[bq + 1] * ni <= x) ++bq;",
          "                    const int y = x - boff[bq] * ni, ipl = y / bnk[bq], kq = y - ipl * bnk[bq];",
          f"                    const double *pb = prim + {PREC} * (long long)(ip0 + ipc + ipl);",
          f"                    const double *pk = prim + {PREC} * (long long)(bkp[bq] + kq);"]
    o += emit_job_boys(lt, cs, "                    ")
    o += ["                }",
          "                __syncthreads();",
          "                // R level by level, in place: every read of a level before its writes"]
    ind = "                "
    o += emit_r_levels(name, lt, cs, nj, NT, ind)
    # T step
    ket_by_cd = by_function(nze_k)
    o.append(f"{ind}// T step: T[r'][cd] += sum_s (-1)^|s| R_(r'+s) E[s][cd] over the round's jobs of the thread's unit")
    for k in range(tsl):
        o += [f"{ind}if (ta{k}) {{",
              f"{ind}    const int jlo = tj{k} - cur > 0 ? tj{k} - cur : 0;",
              f"{ind}    const int jhi = tj{k} + tn{k} - cur < nj ? tj{k} + tn{k} - cur : nj;",
              f"{ind}    for (int jj = jlo; jj < jhi; ++jj) {{",
              f"{ind}        const double *cr = dk_sm + jj * {cs} + to{k};",
              f"{ind}        const double *ek = te{k} + (long long)(cur + jj - tj{k}) * {stride_k};"]
        o += emit_switch(tcases[k], f"tc{k}", ind + "        ",
                         lambda c, ii, k=k: emit_t_chunk(chunk_rows(ket_by_cd, c, tch, ncd), tk, off, ii, 1,
                                                         rv="rv", cr="cr", acc=f"t{k}_{{m}}"))
        o += [f"{ind}    }}", f"{ind}}}"]
    o += ["                __syncthreads();",
          "            }",
          "            // T to shared memory (over the R tensors), then the contraction"]
    ind = "            "
    for k in range(tsl):
        o += emit_chunk_store(ind, f"ta{k}", "tw", f"dk_sm + tu{k} * {nhb1 * ncd} + tr{k} * {ncd} + tc{k} * {tch}",
                              [f"t{k}_{m}" for m in range(tch)], 1, f"tc{k}", tnch, ncd)
    o.append(f"{ind}// G[ab][cd] of each contraction slot's chunk of bra function pairs (registers; T's")
    o.append(f"{ind}// accumulators are dead)")
    for k in range(gsl):
        o.append(f"{ind}double " + ", ".join(f"G{k}_{m} = 0.0" for m in range(gch)) + ";")
        o += [f"{ind}if (ga{k} && gq{k} < nq) {{",
              f"{ind}    const long long j = bj[gq{k}];",
              f"{ind}    const int shc = pinfo[{PINFO} * j], shd = pinfo[{PINFO} * j + 1];",
              f"{ind}    const long long c0 = ao[shc], d0 = ao[shd];",
              f"{ind}    const double w = (sa == sb ? 0.5 : 1.0) * (shc == shd ? 0.5 : 1.0);",
              f"{ind}    const int ic = gd{k} / {nd_}, id = gd{k} - ic * {nd_};",
              f"{ind}    for (int tm = 0; tm < nterm; ++tm) {{",
              f"{ind}        const double *x = dens + tm * n2;",
              f"{ind}        const double ct = w * gcoef[tm];",
              f"{ind}        const double *xc = x + c0 + ic, *xd = x + d0 + id;"]
        for m in range(gch):
            o += [f"{ind}        {{",
                  f"{ind}            const int ab = gc{k} * {gch} + {m};",
                  f"{ind}            if (ab < {nab}) {{",
                  f"{ind}                const int ia = ab / {nb_}, ib = ab - ia * {nb_};",
                  f"{ind}                const double *ra = x + (a0 + ia) * nbf, *rb = x + (b0 + ib) * nbf;",
                  f"{ind}                " + gamma_expr(f"G{k}_{m}", "ra[c0 + ic]", "rb[d0 + id]", "ra[d0 + id]",
                                                    "rb[c0 + ic]"),
                  f"{ind}            }}",
                  f"{ind}        }}"]
        o += [f"{ind}    }}", f"{ind}}}"]
    o.append(f"{ind}__syncthreads();")
    # the contraction over the chunk's records (the tables above): E rows into g_P, EA_k rows
    # into g_A,k
    for k in range(gsl):
        o += [f"{ind}if (ga{k} && gq{k} < nq) {{",
              f"{ind}    const int *co = {name}_co + {len(SEGS)} * gc{k};",
              f"{ind}    for (int ipl = 0; ipl < ni; ++ipl) {{",
              f"{ind}        const double *tv = dk_sm + (gq{k} * ni + ipl) * {nhb1 * ncd} + gd{k};",
              f"{ind}        const double *eb = eb0 + (long long)(ipc + ipl) * {stride_b};"]
        for seg, tgt in enumerate(SEGS):
            o += [f"{ind}        for (int x = co[{seg}]; x < co[{seg + 1}]; ++x) {{",
                  f"{ind}            const short *e = {name}_ct + {rs} * x;",
                  f"{ind}            double u = 0.0;"]
            for m in range(gch):
                o += [f"{ind}            {{",
                      f"{ind}                const int p = e[3 + {m}];",
                      f"{ind}                if (p >= 0) u = fma(eb[p], G{k}_{m}, u);",
                      f"{ind}            }}"]
            if tgt == "P":
                o += [f"{ind}            g[3] = fma(u, tv[e[0]], g[3]);",
                      f"{ind}            g[4] = fma(u, tv[e[1]], g[4]);",
                      f"{ind}            g[5] = fma(u, tv[e[2]], g[5]);"]
            else:
                o.append(f"{ind}            g[{tgt}] = fma(u, tv[e[0]], g[{tgt}]);")
            o.append(f"{ind}        }}")
        o += [f"{ind}    }}", f"{ind}}}"]
    o += ["        }",
          "        __syncthreads();",
          "    }",
          "}"]
    return "\n".join(o)


def emit(cb, ck):
    (la, lb), (lc, ld) = cb, ck
    name = kname(cb, ck)
    nch = len(chunks(cb, ck))
    nbk = len(BUCKETS) + 1
    nw = f"{NT} / LINUS_WARP_SIZE"
    if blocked(cb, ck):
        # the block form's flush instead of the per-thread quartets and their flush
        o = [CU_HEADER,
             f"// Exchange gradient of the shell quartets ({la}{lb}|{lc}{ld}), the bra differentiated, in "
             f"the block form (tools/intgen/cuda_directk_grad.py)",
             emit_block(cb, ck),
             ""]
    else:
        o = [CU_HEADER,
             f"// Exchange gradient of the shell quartets ({la}{lb}|{lc}{ld}), the bra differentiated: {nch} "
             f"chunk(s) of ket functions per quartet (tools/intgen/cuda_directk_grad.py)",
             emit_quartet(cb, ck),
             "",
             "// the quartets of the list (kets) of bra pair i, one thread per (quartet, chunk), chunks",
             "// outermost",
             f"static __device__ __forceinline__ void {name}_flush(int cnt, long long i, const int *list,",
             "    const int *__restrict__ pinfo, const double *__restrict__ prim,",
             "    const long long *__restrict__ peo, const double *__restrict__ rec,",
             "    const int *__restrict__ ao, int nterm, const double *__restrict__ dens, long long nbf,",
             "    const double *__restrict__ gcoef, const double *__restrict__ btab, double (&g)[6]",
             "    DK_OPERATOR_PARAMS)",
             "{",
             f"    for (int x = threadIdx.x; x < cnt * {nch}; x += {NT}) {{",
             "        const int ch = x / cnt, q = x - ch * cnt;",
             f"        {name}_quartet(ch, i, list[q], pinfo, prim, peo, rec, ao, nterm, dens, nbf, gcoef, btab, g",
             "            DK_OPERATOR_PASS);",
             "    }",
             "}",
             ""]
    flush = (f"{name}_flush(cnt[b], i, list[b], pinfo, prim, peo, rec, ao, nterm, dens, nbf, gcoef, "
             "btab, g DK_OPERATOR_PASS);")
    o += [f"extern \"C\" __global__ void __launch_bounds__({NT}) {name}(",
          "    long long ib0, const int *__restrict__ gperm, const double *__restrict__ gkey,",
          "    const int *__restrict__ ginfo, long long g0, long long g1,",
          "    const int *__restrict__ pinfo, const double *__restrict__ pq, const double *__restrict__ pqd,",
          "    const long long *__restrict__ peo, const double *__restrict__ prim,",
          "    const double *__restrict__ rec, const int *__restrict__ ao, const int *__restrict__ atom,",
          "    int nterm, const double *__restrict__ dmax, long long ns,",
          "    const double *__restrict__ dens, long long nbf, const double *__restrict__ scoef,",
          "    const double *__restrict__ gcoef, double thresh, double qmax, double qdmax,",
          "    const double *__restrict__ btab, unsigned long long *__restrict__ gacc, long long natom3",
          "    DK_OPERATOR_PARAMS)",
          "{",
          f"    __shared__ int list[{nbk}][2 * {NT}];",
          f"    __shared__ int wsumb[{nbk}][{nw}];",
          f"    __shared__ int gstart[{NT}], goff[{NT} + 1];",
          f"    __shared__ int wsum[{nw}];",
          f"    __shared__ double red[{NT}];",
          "    const int tid = threadIdx.x;",
          "    const int lane = tid % LINUS_WARP_SIZE, warp = tid / LINUS_WARP_SIZE;",
          "    const long long i = ib0 + blockIdx.x;",
          f"    const int sa = pinfo[{PINFO} * i], sb = pinfo[{PINFO} * i + 1];",
          f"    const int s1 = pinfo[{PINFO} * i + 4], s2 = pinfo[{PINFO} * i + 5];",
          "    const double qi = pq[i], qdi = pqd[i];",
          "    // the CPU's bra screen: no quartet of this bra pair can reach the threshold (the whole",
          "    // block leaves)",
          "    if (__dadd_rn(__dmul_rn(qdi, qmax), __dmul_rn(qi, qdmax)) < thresh) return;",
          "    double g[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};",
          "    const long long nn = ns * ns;",
          "    // the largest |X_t| block in the rows of the bra's shells (a block maximum)",
          "    double rm = 0.0;",
          "    for (int t = 0; t < nterm; ++t)",
          f"        for (long long s = tid; s < ns; s += {NT})",
          "            rm = fmax(rm, fmax(dmax[t * nn + sa * ns + s], dmax[t * nn + sb * ns + s]));",
          "    red[tid] = rm;",
          "    __syncthreads();",
          f"    for (int s = {NT // 2}; s > 0; s >>= 1) {{",
          "        if (tid < s) red[tid] = fmax(red[tid], red[tid + s]);",
          "        __syncthreads();",
          "    }",
          "    const double degi = sa == sb ? 1.0 : 2.0;",
          f"    const double bnd = 4.0 * degi * (qdi + qi) * red[0] * {lit(SLACK)};",
          "    int cnt[" + str(nbk) + "] = {" + ", ".join("0" for _ in range(nbk)) + "};",
          "    // the kets by their first shell c (groups of g0..g1)"]
    o += emit_scan(
        "    ", NT,
        note=["// the tile's groups: a group lists its kets by max(Q, Qd), largest first, so the",
              "// kets the bound keeps are a prefix, found by binary search; they become candidates"],
        factor=["double u = 0.0;",
                "for (int t = 0; t < nterm; ++t) {",
                "    const double *m = dmax + t * nn;",
                "    u = fmax(u, 4.0 * scoef[t] * fmax(m[sa * ns + s], m[sb * ns + s]));",
                "}",
                "const double f = bnd * u;"],
        prefix=["if (!(f * gkey[mid] < thresh)) lo = mid + 1; else hi = mid;"],
        test=["// the CPU's test (linus-ints' grad_4c_into), its products and sums in its order",
              "const double qq = __dadd_rn(__dmul_rn(qdi, pq[j]), __dmul_rn(qi, pqd[j]));",
              "if (!(qq < thresh)) {",
              f"    const int s3 = pinfo[{PINFO} * j + 4], s4 = pinfo[{PINFO} * j + 5];",
              "    double e = 0.0;",
              "    for (int t = 0; t < nterm; ++t) {",
              "        const double *m = dmax + t * nn;",
              "        double vv = __dmul_rn(m[s1 * ns + s3], m[s2 * ns + s4]);",
              "        vv = __dadd_rn(vv, __dmul_rn(m[s2 * ns + s3], m[s1 * ns + s4]));",
              "        vv = __dadd_rn(vv, __dmul_rn(m[s1 * ns + s4], m[s2 * ns + s3]));",
              "        vv = __dadd_rn(vv, __dmul_rn(m[s2 * ns + s4], m[s1 * ns + s3]));",
              "        e = fmax(e, __dmul_rn(scoef[t], vv));",
              "    }",
              "    const double deg = degi * (s3 == s4 ? 1.0 : 2.0) * (i == j ? 1.0 : 2.0);",
              "    keep = !(__dmul_rn(__dmul_rn(deg, qq), e) < thresh);"]
        + indent(ket_bucket(PINFO), "    ") + ["}"],
        store=["if (keep && bk == b) list[b][off + rank] = j;"],
        flush=[flush], gvar="gg", xvar="x0", split=blocked(cb, ck))
    o += [f"    for (int b = 0; b < {nbk}; ++b) {{",
          f"        if (cnt[b] > 0) {flush}",
          "    }",
          "    // the block's sums in a fixed order, then the atoms of a (g_A) and b (g_P - g_A)",
          "    for (int k = 0; k < 6; ++k) {",
          "        __syncthreads();",
          "        red[tid] = g[k];",
          "        __syncthreads();",
          f"        for (int s = {NT // 2}; s > 0; s >>= 1) {{",
          "            if (tid < s) red[tid] += red[tid + s];",
          "            __syncthreads();",
          "        }",
          "        g[k] = red[0];",
          "    }",
          "    if (tid == 0) {",
          "        const long long xa = 3 * (long long)atom[sa], xb = 3 * (long long)atom[sb];",
          "        for (int k = 0; k < 3; ++k) {",
          "            det_add(gacc, natom3, xa + k, g[k]);",
          "            det_add(gacc, natom3, xb + k, g[3 + k] - g[k]);",
          "        }",
          "    }",
          "}"]
    return "\n".join(o) + "\n"


def gen_rust_tables():
    o = [CU_HEADER,
         "//! Generated exchange-gradient kernels of the integral-direct J/K",
         "//! (tools/intgen/cuda_directk_grad.py): `dkg_{la}{lb}{lc}{ld}`, the screened shell quartets of",
         "//! one ordered class pair and the bra's derivatives contracted with the exchange density, summed",
         "//! per atom in fixed point. One block of `THREADS` per bra pair (the block form's: `smem` > 0,",
         "//! several, gridDim.y).",
         "#![allow(clippy::all)]",
         "",
         "/// Highest orbital l.",
         f"pub const MAX_L: usize = {MAX_L};",
         "/// Threads per block.",
         f"pub const THREADS: u32 = {NT};",
         "/// Ints per pair and doubles per primitive of the kernels' pair and primitive arrays.",
         f"pub const PINFO: usize = {PINFO};",
         f"pub const PREC: usize = {PREC};",
         "/// The pair classes (la >= lb) in the kernels' order (linus-ints' class order: by la + lb, then la).",
         "pub const CLASSES: &[(usize, usize)] = &[" + ", ".join(f"({a}, {b})" for a, b in pair_classes(MAX_L)) + "];",
         "/// Per class of `CLASSES`, the nonzeros of a primitive's record the kernels stride over: its E, then",
         "/// EA_x, EA_y, EA_z, and the patterns' fingerprint (FNV-1a over their entries in order; the generator's",
         "/// patterns: the host packs its own and checks them against these).",
         "pub const RECORDS: &[(usize, [usize; 3], u64)] = &[" + ", ".join(
             f"({len(r[0])}, [{', '.join(str(len(z)) for z in r[1])}], {record_fingerprint(c):#x})"
             for c, r in ((c, records(c)) for c in pair_classes(MAX_L))) + "];",
         "",
         "/// A class pair's kernel: (la, lb, lc, ld) with the bra (la, lb) differentiated, its name, its",
         "/// dynamic shared memory and its source.",
         "pub struct DkgKernel {",
         "    pub classes: (usize, usize, usize, usize),",
         "    pub name: &'static str,",
         "    /// Dynamic shared memory of a launch (bytes; the block form's, which splits a bra pair's",
         "    /// kets over gridDim.y blocks, else 0).",
         "    pub smem: u32,",
         "    pub source: &'static str,",
         "}",
         "",
         "/// Every ordered class pair's kernel, bra classes in class order, then ket classes.",
         "pub static KERNELS: &[DkgKernel] = &["]
    for cb, ck in class_pairs():
        n = kname(cb, ck)
        o += ["    DkgKernel {",
              f"        classes: ({cb[0]}, {cb[1]}, {ck[0]}, {ck[1]}),",
              f"        name: \"{n}\",",
              f"        smem: {block_smem(cb, ck)},",
              f"        source: include_str!(\"{n}.cu\"),",
              "    },"]
    o.append("];")
    return "\n".join(o) + "\n"


def production(root):
    gen = pathlib.Path(root) / GEN_DIR
    files = {gen / f"{kname(cb, ck)}.cu": emit(cb, ck) for cb, ck in class_pairs()}
    files[gen / "mod.rs"] = gen_rust_tables()
    return files


def add_cli(sub):
    sub.add_parser("directk_grad", help="the linus-gpu integral-direct exchange-gradient kernels")


def run_cli(args, root):
    return production(root)
