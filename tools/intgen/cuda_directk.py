"""CUDA emitter (layer c): the exchange matrix of linus-gpu's integral-direct J/K
(crates/linus-gpu/src/direct/exchange.rs) from screened shell quartets, McMurchie-Davidson in SHARK's
factorized form as linus-ints' batched four-center kernels (classes_gen.py):

    for each bra primitive ip:
        T[r][cd] = sum_kq sum_s R_{r+s}(p_ip, q_kq) (-1)^|s| E_kq[s][cd]
        I[ab][cd] += sum_r E_ip[r][ab] T[r][cd]

then the exchange digestion of the shell quartet (ab|cd) (8-fold symmetry: the ket pair j <= the
bra pair i in the pair list, linus-ints' `BatchedPairs` order):

    A_ac += w (ab|cd) D_bd,  A_ad += w (ab|cd) D_bc,  A_bc += w (ab|cd) D_ad,  A_bd += w (ab|cd) D_ac,

w = 1/2 for each of a = b, c = d and i = j, and K = A + A^T afterwards. A is a fixed-point
accumulator of 64-bit integer words (device/detsum2.h: exact integer sums), so K is bitwise
reproducible run to run whatever the order of the additions.

Kernels: one per class pair (la lb | lc ld), bra class at or above the ket class in linus-ints'
class order (by la + lb, then la), orbital l <= MAX_L. One block of NT threads (the block form: its
geometry's, RICH or LEAN) per bra pair i (shells a, b; the block form splits a bra pair's kets over
blocks):
1. Screening. A quartet is kept when Q_i Q_j >= thresh and Q_i Q_j kfac max(|D_ac|, |D_ad|,
   |D_bc|, |D_bd|) >= thresh (shell-block maxima of |D|), linus-ints' JkPlan rule for exchange,
   with j <= i (the layout's order) within the bra's own class. The ket class's pairs are scanned
   in two passes over groups of pairs sharing a shell: pass 0 by the first shell c, a ket kept
   when c is coupled to the bra (Q_i Q_j kfac max(|D_ac|, |D_bc|) >= thresh); pass 1 by the second
   shell d, kept when d is coupled and c is not, so that every quartet is kept once. A group lists
   its pairs by Schwarz factor, largest first, so the pairs its shell's density factor keeps are a
   prefix (binary search): pass 0 scans only kept kets (and, in the bra's own class, those above
   i), pass 1 those whose d is coupled. The kept
   kets are compacted into a shared-memory list in scan order (warp ballots, block prefixes:
   deterministic) with their density factors f = kfac max(|D_ac|, |D_ad|, |D_bc|, |D_bd|), one list
   per bucket of ket primitive counts (BUCKETS), so that a warp's threads loop over similar
   numbers of primitives.
2. Once the list holds as many kets as the block has threads (and at the end), its quartets are
   computed (the class pairs past TERMS_MAX: the block form, emit_block, instead): one thread per
   (quartet, chunk of ket functions cd), chunks sized so that the thread's T and I stay within
   BUDGET doubles. Per primitive quartet: skipped when Qp_ip Qp_kq f < prim_factor thresh (its
   Schwarz bound times its density factor: no skipped primitive quartet changes one integral
   times a density element, one term of an element of K, by more than prim_factor thresh, the
   CPU's bound; an element sums up to nb nd such terms of a quartet, 49 for f shells; the CPU
   takes the largest f and Qp_kq of a SIMD block of 8 ket pairs and so computes a few more);
   else Boys (the eri3c table scheme,
   cuda_common.boys_stage), the R recursion (straight-line, only the indices r + s the chunk
   uses), the T and I steps over the structural nonzeros (ordered FMA chains).
3. The thread digests its chunk: the partial sums of A per output element, each added once
   (dk_add: one 64-bit integer atomic for a contribution below 2^-21, two above).
The statistics of a build per class pair, compiled only with DK_STATS defined (linus-gpu's
profiling, `DirectJkOptions::profile`): the candidate kets scanned and the quartets kept (stats[0],
stats[1]; integer atomics per block, group tile and batch).

Device data (packed by linus-gpu from linus-ints' `BatchedPairs`): per pair [sa, sb, first
primitive, primitives] (pinfo), its Schwarz factor (pq) and the offset of its E values (peo);
per primitive [p, Px, Py, Pz, Qp] (prim); the E nonzeros in the class's pattern order
(mdmath.e_pattern, linus-ints' generated patterns), contraction coefficients and the spherical
transform folded in (pe); the shell groups: per group [shell, first, end] into gperm (the
group's pairs by Schwarz factor, largest first) and gpq (their Schwarz factors), per class its groups by first shell
(gc0..gc1) and by second shell (gd0..gd1); per shell its first function (ao); the shell-block
maxima of |D| (dmax, ns x ns); the density (nbf x nbf, row-major); the Boys table.

CLI (through intgen.py):
    intgen.py directk            writes crates/linus-gpu/src/kernels/directk_gen/
    intgen.py --check directk    compares instead of writing
"""
import pathlib

from cuda_common import CPrinter, boys_stage, boys_tstar, emit_r_nodes, erf_step, lit, t_step
from ir import Graph, r_graph
from mdmath import ERI_PREF, e_pattern, herm_idx, herm_tuv, nfunc, nherm, r_direction

MAX_L = 3             # s, p, d, f
NT = 128              # threads per block
BUDGET = 96           # doubles of T and I per thread (the chunk of ket functions)
# Class pairs with more T and I terms per primitive quartet than this take the block form
# (emit_block) instead of straight-line code: (dd|dp) and (dd|dd), 10135 and 23460 terms, which
# straight-line would make 0.8 and 1.3 MB of source, and 20 of the f class pairs. (dp|dp) and
# (dd|pp) (4270, 4674 terms) are straight-line. The table-driven form (R, T and I in thread-local
# arrays) that (dd|dp) and (dd|dd) took before was 10-25x slower per term than straight-line code
# on the H200 (urea376: (dp|dp) 53 ns per quartet tabled) and slower than the block form on the
# RTX PRO 6000 (docs/internal/h2/direct-k-f.md); its generator is in the history (directk-f).
TERMS_MAX = 5000
RULE = "first"        # direction rule of the R recursion (mdmath.r_direction)
GEN_DIR = "crates/linus-gpu/src/kernels/directk_gen"
CU_HEADER = "// @generated by tools/intgen/intgen.py directk -- do not edit by hand."
PINFO = 4             # ints per pair
# The kept kets go to one list per bucket of primitive counts (1, 2-4, more), each list computed
# when it is full: the threads of a warp then loop over similar numbers of ket primitives.
BUCKETS = (1, 4)
PREC = 5              # doubles per primitive
# The class pairs whose warps merge their additions to the scan group's column shell before the
# atomics (dk_put): a pass's kets share the group's shell (c in pass 0, d in pass 1), so the lanes
# of a warp add to the same elements of K(a, c) and K(b, c) (pass 0). The merge pays for its
# shuffles, a warp's idle lanes (they compute a repeated quartet with weight 0) and batches that
# end with each pass only where the quartets are cheap and the column shell's share of the
# additions is large: urea376 on the H200, per build, (ps|ps) 0.643 -> 0.589 s, (pp|ss) 0.331 ->
# 0.282, (ps|ss) 0.787 -> 0.743; (pp|ps) 0.567 -> 0.670 and (ds|ps) 0.389 -> 0.461 lose.
MERGE = (((1, 0), (0, 0)), ((1, 0), (1, 0)), ((1, 1), (0, 0)))
# The block form (emit_block) of the class pairs past TERMS_MAX: its dynamic shared memory (bytes)
# and the accumulators per thread of its T and I steps; and its geometry, one per device class
# (linus-gpu's `DeviceInfo::fp64_rich`, decision D27's one classification): threads per block, the
# (quartet, ket function) lanes its I step aims at, the most R tensors computed at once (jobs), and
# its register tiles: a T-step lane holds `tr` Hermite indices r of its unit, an I-step lane `ti` ket
# functions cd of its quartet, so that each coefficient it loads serves that many FMAs (the same
# FMAs in the same order per element as one index per lane), except where the ket class has at
# most `small_ket` functions (fs, ds, ps): one ket function per lane and `small_lanes` lanes.
# - RICH, the FP64-rich cards (H200 measured; H100 and A100 by D27's class, unmeasured): bound by
#   the latency of the loads and of spilled registers (L1, shared with the shared memory): 256
#   threads of 255 registers, one block per SM, hold the tiles; ptxas 13.1 for sm_90 spills 0-96
#   bytes per thread in 14 of the 22 class pairs and 188-456 in the others ((dd|dd) the most; at
#   128 threads they spilled 300-1100), none for sm_120.
# - LEAN, the others: cards with FP64 at 1/32-1/64 of FP32, bound by its throughput (RTX PRO 6000
#   measured; L40S, A40, T4 by class), and B200, B300, Thor and GB10 (D27's class: their INT8
#   tensor cores outrun their FP64; unmeasured: a measured win of the rich form there would
#   change the predicate): 128 threads, no tiles (main's geometry before the H200 tuning), except
#   the class pairs of LEAN_RICH, faster in the rich geometry on the RTX too.
# Either form gives the same integrals and sums (docs/internal/h2/direct-k-f.md section 6).
BLOCK_SMEM = 36 * 1024
BLOCK_ACC = 48
RICH = dict(nt=256, lanes=128, jobs=8, tr=2, ti=2, small_ket=7, small_lanes=64)
LEAN = dict(nt=128, lanes=32, jobs=16, tr=1, ti=1, small_ket=0, small_lanes=32)
LEAN_RICH = (((3, 1), (2, 1)), ((3, 1), (3, 1)), ((3, 1), (2, 2)), ((2, 2), (2, 1)), ((2, 2), (2, 2)))
# Shared memory per block the kernels may take: static at most 48 KiB (CUDA's limit), static plus
# dynamic at most 64 KiB (the opt-in limit of sm_75, T4, the lowest of the architectures CUDA 13
# compiles for; sm_86, sm_89 and sm_120 allow 99 KiB, sm_80 163, sm_90 227).
STATIC_SMEM_MAX = 48 * 1024
BLOCK_SMEM_MAX = 64 * 1024


def pair_classes(lmax=MAX_L):
    """Pair classes (la >= lb, orbital l <= lmax) in linus-ints' class order (by la + lb, then la)."""
    cls = [(la, lb) for la in range(lmax + 1) for lb in range(la + 1)]
    return sorted(cls, key=lambda c: (c[0] + c[1], c[0]))


def class_pairs():
    cls = pair_classes()
    return [(cb, ck) for i, cb in enumerate(cls) for ck in cls[:i + 1]]


def kname(cb, ck):
    return f"dk_{cb[0]}{cb[1]}{ck[0]}{ck[1]}"


def indent(lines, ind):
    """`lines` indented by `ind` (preprocessor lines stay at the margin)."""
    return [ln if ln.startswith("#") else ind + ln for ln in lines]


def emit_switch(cases, var, ind, body):
    """body(c, ind) for each case c (a chunk) of `cases`, under a switch on `var` where there are
    several."""
    if len(cases) == 1:
        return body(cases[0], ind)
    out = [f"{ind}switch ({var}) {{"]
    for c in cases:
        out.append(f"{ind}case {c}: {{")
        out += body(c, ind + "    ")
        out.append(f"{ind}    break;")
        out.append(f"{ind}}}")
    out.append(f"{ind}}}")
    return out


def ket_bucket(pinfo):
    """The bucket (BUCKETS) of ket pair j's primitive count, `pinfo` ints per pair."""
    return [f"const int np = pinfo[{pinfo} * j + 3];",
            "bk = " + " + ".join(f"(np > {b})" for b in BUCKETS) + ";"]


def emit_scan(ind, nt, note, factor, prefix, test, store, flush, gvar="g", xvar="c0",
              fields=(), stats=False, split=False):
    """The scan of one pass over a ket class's shell groups (g0..g1), the energy's and the
    gradient's (cuda_directk_grad) one code, at indentation `ind`, `nt` threads per block: a tile
    of nt groups at a time, each group's candidates the prefix of its pairs a binary search finds,
    their offsets by a block prefix (warp scans); then the candidates nt at a time, each tested and
    compacted into its bucket's list (warp ballots, block prefixes: scan order, deterministic), a
    full list flushed. The kernel's own lines, each relative to its place:
    - `note`: the comment on the tile's groups; `factor`: the lines giving the group's factor `f`
      from its shell `s`; `prefix`: the binary search's test of pair `mid` (lo = mid + 1 while
      kept, else hi = mid);
    - `test`: candidate j's test, setting `keep` and its bucket `bk` (ket_bucket); `fields`: the
      declarations of what else it sets; `store`: the store of a kept candidate at `off + rank` of
      list b; `flush`: the flush of the full list b.
    `gvar`, `xvar`: the names of the tile's group and of the candidates' loop variable. `stats`:
    block 0 counts the candidates (DK_STATS). `split`: the block form's launches split a bra pair's
    kets over blockIdx.y (gridDim.y blocks per bra pair): block y takes the candidates y,
    y + gridDim.y, ... of every tile."""
    nb, g = len(BUCKETS) + 1, gvar
    first = " && blockIdx.y == 0" if split else ""
    step, at = (" * gridDim.y", " * gridDim.y + blockIdx.y") if split else ("", "")
    o = [f"for (long long gt = g0; gt < g1; gt += {nt}) {{"]
    o += indent(note, "    ")
    o += [f"    const long long {g} = gt + tid;",
          "    int len = 0, start = 0;",
          f"    if ({g} < g1) {{",
          f"        const int s = ginfo[3 * {g}];"]
    o += indent(factor, "        ")
    o += [f"        start = ginfo[3 * {g} + 1];",
          f"        int lo = start, hi = ginfo[3 * {g} + 2];",
          "        while (lo < hi) {",
          "            const int mid = (lo + hi) / 2;"]
    o += indent(prefix, "            ")
    o += ["        }",
          "        len = lo - start;",
          "    }",
          "    // exclusive block prefix of len (warp scans, then the warps' totals)",
          "    int v = len;",
          "    for (int o = 1; o < LINUS_WARP_SIZE; o <<= 1) {",
          "        const int u = linus_shfl(v, lane >= o ? lane - o : lane);",
          "        if (lane >= o) v += u;",
          "    }",
          "    if (lane == LINUS_WARP_SIZE - 1) wsum[warp] = v;",
          "    __syncthreads();",
          "    int base = 0, total = 0;",
          f"    for (int w = 0; w < {nt} / LINUS_WARP_SIZE; ++w) {{",
          "        if (w < warp) base += wsum[w];",
          "        total += wsum[w];",
          "    }",
          "    gstart[tid] = start;",
          "    goff[tid] = base + v - len;",
          f"    if (tid == 0) goff[{nt}] = total;",
          "    __syncthreads();"]
    if stats:
        o += ["#ifdef DK_STATS",
              f"    if (tid == 0{first}) atomicAdd(stats, (unsigned long long)total);",
              "#endif"]
    o += [f"    for (int {xvar} = 0; {xvar} < total; {xvar} += {nt}{step}) {{",
          f"        const int x = {xvar} + tid{at};",
          "        bool keep = false;",
          "        int j = 0, bk = 0, rank = 0;"]
    o += indent(fields, "        ")
    o += ["        if (x < total) {",
          "            // the group of candidate x: the last k with goff[k] <= x",
          f"            int lo = 0, hi = {nt};",
          "            while (hi - lo > 1) {",
          "                const int mid = (lo + hi) / 2;",
          "                if (goff[mid] <= x) lo = mid; else hi = mid;",
          "            }",
          "            j = gperm[gstart[lo] + x - goff[lo]];"]
    o += indent(test, "            ")
    o += ["        }",
          f"        for (int b = 0; b < {nb}; ++b) {{",
          "            const unsigned long long m = linus_ballot(keep && bk == b);",
          "            if (lane == 0) wsumb[b][warp] = __popcll(m);",
          "            if (keep && bk == b) rank = __popcll(m & ((1ull << lane) - 1ull));",
          "        }",
          "        __syncthreads();",
          f"        for (int b = 0; b < {nb}; ++b) {{",
          "            int off = cnt[b], tot = 0;",
          f"            for (int w = 0; w < {nt} / LINUS_WARP_SIZE; ++w) {{",
          "                if (w < warp) off += wsumb[b][w];",
          "                tot += wsumb[b][w];",
          "            }"]
    o += indent(store, "            ")
    o += ["            cnt[b] += tot;",
          "        }",
          "        __syncthreads();",
          f"        for (int b = 0; b < {nb}; ++b) {{",
          f"            if (cnt[b] >= {nt}) {{"]
    o += indent(flush, "                ")
    o += ["                cnt[b] = 0;",
          "                __syncthreads();",
          "            }",
          "        }",
          "    }",
          "}"]
    return indent(o, ind)


def chunks(cb, ck):
    """The ket function pairs cd of each thread's chunk in straight-line code (consecutive cd, T
    and I within BUDGET)."""
    nhb, nab = nherm(cb[0] + cb[1]), nfunc(cb[0]) * nfunc(cb[1])
    ncd = nfunc(ck[0]) * nfunc(ck[1])
    cs = max(1, BUDGET // (nhb + nab))
    return [list(range(s, min(s + cs, ncd))) for s in range(0, ncd, cs)]


def terms(cb, ck):
    """FMA terms of the T and I steps per primitive quartet."""
    nhb, ncd = nherm(cb[0] + cb[1]), nfunc(ck[0]) * nfunc(ck[1])
    return len(e_pattern(*ck)) * nhb + len(e_pattern(*cb)) * ncd


def adds(cb, ck):
    """The most additions a kernel makes to one accumulator element per quartet and coincidence
    of its shells (a = b, c = d multiply the keys, counted by the host): one per chunk from the
    straight-line digestion (each element's terms summed first), one per quartet from the block
    form (emit_block: one addition per element and kind). linus-gpu's tests/direct.rs measures
    them (the profile's additions per element against the setup's bound)."""
    return 1 if blocked(cb, ck) else len(chunks(cb, ck))


def boys_lines(lt, ind):
    """The Boys stage of a primitive quartet: s_n = pref (-2 alpha)^n F_n(alpha rr), n = 0..lt,
    with p, q, rr, ipref = ERI_PREF / p and btab in scope, for the kernel's operator
    (operator_header): 1/r as written, or with DK_ATTEN defined the attenuated operator
    dk_cw / r + dk_lw erf(omega r) / r, whose s_n are the sum of the two terms' (the R recursion
    is linear in the s_n and independent of alpha), the erf term's with alpha -> alpha k and the
    prefactor times sqrt(k), k = omega^2 / (omega^2 + alpha) (cuda_common.erf_step, as eri3c's
    ERI3C_OPERATOR)."""
    coulomb = ["const double rs = rsqrt(p + q);",
               "const double al = p * q * (rs * rs);",
               "const double pref = ipref * rs / q;"]
    o = ["#ifndef DK_ATTEN"]
    o += boys_stage(lt, ind, coulomb, boys_tstar(lt), asym="rsqrt")
    o.append("#else")
    o.append(f"{ind}double " + ", ".join(f"s{n} = 0.0" for n in range(lt + 1)) + ";")
    o.append(f"{ind}{{")
    o += boys_stage(lt, ind + "    ", ["const double rs = rsqrt(p + q);",
                                       "const double al = p * q * (rs * rs);",
                                       "const double pref = dk_cw * ipref * rs / q;"],
                    boys_tstar(lt), asym="rsqrt", accumulate=True)
    o.append(f"{ind}}}")
    k, al, pref = erf_step("dk_w2", "ared", "kw", "dk_lw * ipref * rs / q")
    o.append(f"{ind}{{")
    o += boys_stage(lt, ind + "    ", ["const double rs = rsqrt(p + q);",
                                       "const double ared = p * q * (rs * rs);",
                                       f"const double kw = {k};",
                                       f"const double al = {al};",
                                       f"const double pref = {pref};"],
                    boys_tstar(lt), asym="rsqrt", accumulate=True)
    o.append(f"{ind}}}")
    o.append("#endif")
    return o


def operator_header():
    """operator.cuh: the operator of the generated exchange kernels (linus_ints::Operator),
    pasted by linus-gpu in front of every kernel source (crate::direct::exchange): 1/r, or with
    DK_ATTEN defined the attenuated dk_cw / r + dk_lw erf(omega r) / r with its three kernel
    arguments (dk_w2 = omega^2) after `stats`, passed down to the quartets."""
    return "\n".join([
        CU_HEADER,
        "// The two-electron operator of the generated exchange kernels (linus_ints::Operator).",
        "// Only the Boys stage depends on it (cuda_directk.boys_lines):",
        "// - 1/r (DK_ATTEN not defined): no arguments.",
        "// - DK_ATTEN defined: dk_cw / r + dk_lw erf(omega r) / r, dk_w2 = omega^2 > 0.",
        "#ifdef DK_ATTEN",
        "#define DK_OPERATOR_PARAMS , double dk_cw, double dk_lw, double dk_w2",
        "#define DK_OPERATOR_PASS , dk_cw, dk_lw, dk_w2",
        "#else",
        "#define DK_OPERATOR_PARAMS",
        "#define DK_OPERATOR_PASS",
        "#endif",
    ]) + "\n"


def emit_quartet(cb, ck):
    """The device function of one quartet (i, j) and one chunk `ch` of its ket functions: the
    integrals (Boys and R shared by the chunks, the T and I steps and the digestion per chunk)."""
    (la, lb), (lc, ld) = cb, ck
    lab, lcd = la + lb, lc + ld
    lt = lab + lcd
    nb_, nd_ = nfunc(lb), nfunc(ld)
    nab = nfunc(la) * nb_
    tb, tk = herm_tuv(lab), herm_tuv(lcd)
    nhb = len(tb)
    nzb, nzk = e_pattern(la, lb), e_pattern(lc, ld)
    ket_by_cd, bra_by_ab = by_function(nzk), by_function(nzb)
    chs = chunks(cb, ck)
    ncmax = max(len(c) for c in chs)
    # the R indices any chunk uses
    targets = set()
    for cds in chs:
        for cd in cds:
            for s, _ in ket_by_cd.get(cd, []):
                for r in tb:
                    targets.add(tuple(r[q] + tk[s][q] for q in range(3)))
    targets = sorted(targets, key=lambda x: herm_idx(*x))
    g = Graph(fold=True)
    xyz = [g.inp("px"), g.inp("py"), g.inp("pz")]
    _, nodes = r_graph(g, lt, RULE, lambda n: g.inp(f"s{n}"), xyz, targets=targets)
    pr = CPrinter()

    def switch(ind, body):
        """body(ci, cds, ind) for every chunk, under a switch on ch (none for one chunk)."""
        return emit_switch(range(len(chs)), "ch", ind, lambda ci, ii: body(ci, chs[ci], ii))

    merge = (cb, ck) in MERGE
    assert not merge or len(chs) == 1
    o = [f"static __device__ __forceinline__ void {kname(cb, ck)}_quartet(int ch, long long bi,",
         "    long long j, bool valid, int pass, const int *__restrict__ pinfo,",
         "    const double *__restrict__ prim,",
         "    const double *__restrict__ eb0, const double *__restrict__ ek0,",
         "    const int *__restrict__ ao, double cut, const double *__restrict__ dens, long long nbf,",
         "    const double *__restrict__ btab, unsigned long long *__restrict__ kacc DK_OPERATOR_PARAMS)",
         "{",
         f"    const int ip0 = pinfo[{PINFO} * bi + 2], npb = pinfo[{PINFO} * bi + 3];",
         f"    const int kp0 = pinfo[{PINFO} * j + 2], npk = pinfo[{PINFO} * j + 3];",
         "    double " + ", ".join(f"I{x} = 0.0" for x in range(nab * ncmax)) + ";",
         "    for (int ip = 0; ip < npb; ++ip) {",
         f"        const double *pb = prim + {PREC} * (long long)(ip0 + ip);",
         "        const double p = pb[0], cx = pb[1], cy = pb[2], cz = pb[3], qb = pb[4];",
         f"        const double ipref = {lit(ERI_PREF)} / p;",
         "        double " + ", ".join(f"T{x} = 0.0" for x in range(nhb * ncmax)) + ";",
         "        for (int kq = 0; kq < npk; ++kq) {",
         f"            const double *pk = prim + {PREC} * (long long)(kp0 + kq);",
         "            if (!(qb * pk[4] >= cut)) continue;",
         "            const double q = pk[0];",
         "            const double px = cx - pk[1], py = cy - pk[2], pz = cz - pk[3];",
         "            const double rr = px * px + py * py + pz * pz;"]
    ind = "            "
    o += boys_lines(lt, ind)
    o += emit_r_nodes(nodes, pr, ind)
    o.append(f"{ind}const double *ek = ek0 + (long long)kq * {len(nzk)};")
    # T[r][c] += sum_s (-1)^|s| R_{r+s} E[s][cd], the chunk's ket nonzeros loaded once
    o += switch(ind, lambda ci, cds, ii: t_step(cds, len(cds), tb, tk, ket_by_cd,
                                                lambda t: pr.ref(nodes[(0,) + t]), ii))
    o.append("        }")
    ind = "        "
    o.append(f"{ind}const double *eb = eb0 + (long long)ip * {len(nzb)};")

    def i_step(ci, cds, ind):
        nc = len(cds)
        out = []
        for ab in range(nab):
            for c in range(nc):
                acc = f"I{ab * nc + c}"
                for r, k in bra_by_ab.get(ab, []):
                    out.append(f"{ind}{acc} = fma(eb[{k}], T{r * nc + c}, {acc});")
        return out

    o += switch(ind, i_step)
    o.append("    }")
    # digestion: A_ac, A_ad, A_bc, A_bd of the chunk
    o += [f"    const int sa = pinfo[{PINFO} * bi], sb = pinfo[{PINFO} * bi + 1];",
          f"    const int sc = pinfo[{PINFO} * j], sd = pinfo[{PINFO} * j + 1];",
          "    const long long a0 = ao[sa], b0 = ao[sb], c0 = ao[sc], d0 = ao[sd];",
          "    const double w = valid ? (sa == sb ? 0.5 : 1.0) * (sc == sd ? 0.5 : 1.0) * (bi == j ? 0.5 : 1.0) : 0.0;",
          "    const long long n2 = nbf * nbf;"]

    def digest(ci, cds, ind):
        nc = len(cds)
        out, dl, outs = [], {}, {}

        def dload(r, roff, c, coff):
            key = (r, roff, c, coff)
            if key not in dl:
                nm = f"dv{len(dl)}"
                dl[key] = nm
                out.append(f"{ind}const double {nm} = dens[({r}0 + {roff}) * nbf + {c}0 + {coff}];")
            return dl[key]

        for c, cd in enumerate(cds):
            ic, id_ = divmod(cd, nd_)
            for ab in range(nab):
                ia, ib = divmod(ab, nb_)
                iv = f"I{ab * nc + c}"
                for key, dv in ((("a", ia, "c", ic), dload("b", ib, "d", id_)),
                                (("a", ia, "d", id_), dload("b", ib, "c", ic)),
                                (("b", ib, "c", ic), dload("a", ia, "d", id_)),
                                (("b", ib, "d", id_), dload("a", ia, "c", ic))):
                    outs.setdefault(key, []).append((iv, dv))
        for n, ((r, ro, c, co), terms) in enumerate(outs.items()):
            e = None
            for iv, dv in terms:
                e = f"{iv} * {dv}" if e is None else f"fma({iv}, {dv}, {e})"
            out.append(f"{ind}const double o{n} = w * ({e});")
            idx = f"({r}0 + {ro}) * nbf + {c}0 + {co}"
            if merge:
                # the column shell of the pass's scan group (c in pass 0, d in pass 1): merged
                out.append(f"{ind}if (pass == {0 if c == 'c' else 1}) dk_put(kacc, n2, {idx}, o{n});")
                out.append(f"{ind}else if (o{n} != 0.0) dk_add(kacc, n2, {idx}, o{n});")
            else:
                out.append(f"{ind}if (o{n} != 0.0) dk_add(kacc, n2, {idx}, o{n});")
        return out

    o += switch("    ", digest)
    o.append("}")
    return "\n".join(o)


def blocked(cb, ck):
    """The class pairs of the block form (emit_block): those past TERMS_MAX."""
    return terms(cb, ck) > TERMS_MAX


def block_form(cb, ck, lean=False):
    """The block form's geometry of a class pair for the device class (RICH, or LEAN with `lean`)."""
    return LEAN if lean and (cb, ck) not in LEAN_RICH else RICH


def has_lean(cb, ck):
    """Whether the lean devices take another source of the class pair's kernel."""
    return blocked(cb, ck) and block_form(cb, ck, True) is not RICH


def kernel_threads(cb, ck, lean=False):
    """Threads per block of a class pair's kernel: its block form's, or NT for straight-line code."""
    return block_form(cb, ck, lean)["nt"] if blocked(cb, ck) else NT


def _rup(x, m):
    return -(-x // m) * m


def _chunking(nout, lanes, tile, nt, acc=BLOCK_ACC):
    """(chunk size, chunks, slots) of a block-form step whose `lanes` runtime lanes each
    accumulate one chunk of the `nout` outputs for `tile` indices of the other side, a chunk's lanes
    padded to 32 (a warp runs one chunk's code), nt threads holding `slots` lanes each: the
    least work per thread (its accumulators, slots x chunk size x tile, and a slot's overhead, its
    loop and the loads a chunk's outputs share, counted as 4 accumulators) within `acc`
    accumulators (BLOCK_ACC; the gradient's block form its own); None if none fits."""
    lp = _rup(lanes, 32)
    best = None
    for nch in range(1, nout + 1):
        ch = -(-nout // nch)
        nch = -(-nout // ch)
        slots = -(-(nch * lp) // nt)
        if slots * ch * tile > acc:
            continue
        key = (slots * ch * tile + 4 * slots, slots)
        if best is None or key < best[0]:
            best = (key, (ch, nch, slots))
    return None if best is None else best[1]


def by_function(pattern):
    """Per function pair of an E pattern (mdmath.e_pattern), its (Hermite index, position)
    nonzeros in pattern order."""
    by = {}
    for x, (h, f) in enumerate(pattern):
        by.setdefault(f, []).append((h, x))
    return by


def cube(lt):
    """The block form's cube of a job's R values of degree <= lt: the strides s1, s2 and the size
    (index t s2 + u s1 + v, so that the offset of r + s is r's plus s's)."""
    s1 = lt + 1
    s2 = lt * s1 + 1
    return s1, s2, lt * s2 + 1


def cube_off(lt):
    """The cube offset of a Hermite index (t, u, v) (cube)."""
    s1, s2, _ = cube(lt)
    return lambda t: t[0] * s2 + t[1] * s1 + t[2]


def r_tables(name, lt, tb):
    """The block form's R program and offsets: per Hermite index h >= 1 of degree <= lt
    (`{name}_rp`), its cube offset, the offset of h - 1_d and the direction d (packed), the offset
    of h - 2_d (`_r2`) and the coefficient i - 1 (`_rc`; 0: one term), the "first" rule; and the
    cube offsets of the bra's Hermite indices `tb` (`_ro`)."""
    off = cube_off(lt)
    tuv = herm_tuv(lt)
    rp, r2, rc = [], [], []
    for h in range(1, len(tuv)):
        t = tuv[h]
        d, i_ = r_direction(*t, RULE)
        lo1 = list(t)
        lo1[d] -= 1
        o2, c = 0, 0
        if i_ >= 2:
            lo2 = list(t)
            lo2[d] -= 2
            o2, c = off(lo2), i_ - 1
        assert off(t) < 4096
        rp.append(off(t) | off(lo1) << 12 | d << 24)
        r2.append(o2)
        rc.append(lit(float(c)))
    return [f"__device__ const unsigned int {name}_rp[{len(rp)}] = {{{', '.join(f'{v}u' for v in rp)}}};",
            f"__device__ const short {name}_r2[{len(r2)}] = {{{', '.join(str(v) for v in r2)}}};",
            f"__device__ const double {name}_rc[{len(rc)}] = {{{', '.join(rc)}}};",
            f"__device__ const short {name}_ro[{len(tb)}] = {{{', '.join(str(off(t)) for t in tb)}}};"]


def emit_batch(qb, nu, pinfo, load=(), accs=()):
    """The block form's flush up to a pass's `total`: the loop over batches of up to qb quartets
    of the list (a thread per quartet loads its ket's pair `bj`, first primitive `bkp`, primitives
    `bnk`, and the `load` lines; then the offsets `boff` of each quartet's (unit, ket primitive)
    pairs), the `accs` declarations, the loop over the batch's passes of up to nu units (quartet,
    bra primitive): both loops left open. `pinfo`: ints per pair."""
    return ([f"    for (int x0 = 0; x0 < cnt; x0 += {qb}) {{",
             f"        const int nq = cnt - x0 < {qb} ? cnt - x0 : {qb};",
             "        if (tid < nq) {",
             "            const long long j = list[x0 + tid];",
             "            bj[tid] = j;",
             f"            bkp[tid] = pinfo[{pinfo} * j + 2];",
             f"            bnk[tid] = pinfo[{pinfo} * j + 3];"]
            + indent(load, "            ")
            + ["        }",
               "        __syncthreads();",
               "        if (tid == 0) {",
               "            int s = 0;",
               "            for (int q = 0; q < nq; ++q) {",
               "                boff[q] = s;",
               "                s += bnk[q];",
               "            }",
               "            boff[nq] = s;",
               "        }",
               f"        const int nip = {nu} / nq < npb ? ({nu} / nq > 0 ? {nu} / nq : 1) : npb;"]
            + indent(accs, "        ")
            + ["        for (int ipc = 0; ipc < npb; ipc += nip) {",
               "            const int ni = npb - ipc < nip ? npb - ipc : nip, nu = nq * ni;",
               "            __syncthreads();",
               "            const int total = boff[nq] * ni;"])


def emit_job_boys(lt, cs, ind):
    """The Boys stage of job `tid` (one thread each; its primitives `pb` and `pk` in scope,
    boys_lines: the operator hook): s_n to sn, the top order to the job's cube, P - Q to xs."""
    return ([f"{ind}const double p = pb[0], q = pk[0];",
             f"{ind}const double ipref = {lit(ERI_PREF)} / p;",
             f"{ind}const double px = pb[1] - pk[1], py = pb[2] - pk[2], pz = pb[3] - pk[3];",
             f"{ind}const double rr = px * px + py * py + pz * pz;",
             f"{ind}double *sv = sn + tid * {lt + 1};",
             f"{ind}{{"]
            + boys_lines(lt, ind + "    ")
            + [f"{ind}    sv[{n}] = s{n};" for n in range(lt + 1)]
            + [f"{ind}    dk_sm[tid * {cs}] = s{lt};",
               f"{ind}}}",
               f"{ind}xs[3 * tid] = px;",
               f"{ind}xs[3 * tid + 1] = py;",
               f"{ind}xs[3 * tid + 2] = pz;"])


def emit_r_levels(name, lt, cs, nj, nt, ind):
    """The jobs' R tensors level by level, in place in their cubes (r_tables' program; every read
    of a level before its writes), by the block's nt threads for up to nj jobs."""
    o = []
    for n in range(lt - 1, -1, -1):
        ne = nherm(lt - n) - 1
        nk = -(-(nj * ne) // nt)
        o.append(f"{ind}{{")
        o.append(f"{ind}    double " + ", ".join(f"v{k} = 0.0" for k in range(nk)) + ";")
        o.append(f"{ind}    int " + ", ".join(f"o{k} = -1" for k in range(nk)) + ";")
        for k in range(nk):
            o += [f"{ind}    if (tid + {k * nt} < nj * {ne}) {{",
                  f"{ind}        const int x = tid + {k * nt}, jj = x / {ne}, h = x - jj * {ne};",
                  f"{ind}        const unsigned int w = {name}_rp[h];",
                  f"{ind}        const double *cr = dk_sm + jj * {cs};",
                  f"{ind}        v{k} = fma(xs[3 * jj + (w >> 24)], cr[(w >> 12) & 4095u], {name}_rc[h] * cr[{name}_r2[h]]);",
                  f"{ind}        o{k} = jj * {cs} + (w & 4095u);",
                  f"{ind}    }}"]
        o.append(f"{ind}    __syncthreads();")
        for k in range(nk):
            o.append(f"{ind}    if (o{k} >= 0) dk_sm[o{k}] = v{k};")
        o.append(f"{ind}    if (tid < nj) dk_sm[tid * {cs}] = sn[tid * {lt + 1} + {n}];")
        o.append(f"{ind}    __syncthreads();")
        o.append(f"{ind}}}")
    return o


def chunk_rows(by, c, ch, n):
    """The rows of chunk c of a block-form step (its outputs c ch.. of n): per Hermite index, the
    (output in the chunk, position) nonzeros of `by` (by_function)."""
    rows = {}
    for x in range(c * ch, min((c + 1) * ch, n)):
        for h, kx in by.get(x, []):
            rows.setdefault(h, []).append((x - c * ch, kx))
    return rows


def emit_t_chunk(rows, tk, off, ind, tr, rv="rv{i}", cr="cr{i}", acc="t{i}_{m}"):
    """The block form's T step of a lane on one chunk (chunk_rows of the ket's nonzeros, its
    Hermite indices `tk`, cube offsets `off`): per row s, the lane's `tr` values (-1)^|s| R_{r+s}
    (`cr` points at the R of its r), then each E coefficient of the row loaded once for them (the
    same FMAs in the same order per element as one r per lane). `rv`, `cr`, `acc`: the names (as
    formats of the tile index i and the chunk's output m)."""
    out = []
    for s in sorted(rows):
        sg = "-" if sum(tk[s]) % 2 else ""
        out.append(f"{ind}{{")
        out += [f"{ind}    const double {rv.format(i=i)} = {sg}{cr.format(i=i)}[{off(tk[s])}];"
                for i in range(tr)]
        for m, kx in rows[s]:
            if tr == 1:
                a = acc.format(i=0, m=m)
                out.append(f"{ind}    {a} = fma({rv.format(i=0)}, ek[{kx}], {a});")
                continue
            out += [f"{ind}    {{", f"{ind}        const double e = ek[{kx}];"]
            out += [f"{ind}        {acc.format(i=i, m=m)} = fma({rv.format(i=i)}, e, {acc.format(i=i, m=m)});"
                    for i in range(tr)]
            out.append(f"{ind}    }}")
        out.append(f"{ind}}}")
    return out


def emit_chunk_store(ind, guard, ptr, at, vals, step, cvar, nch, n):
    """The store of a lane's chunk of outputs `vals` to shared memory under `guard`: output m at
    `ptr`[m step], `ptr` = `at`; in the last chunk (`cvar` = nch - 1) only the outputs below n."""
    ch = len(vals)
    o = [f"{ind}if ({guard}) {{", f"{ind}    double *{ptr} = {at};"]
    for m, v in enumerate(vals):
        st = f"{ptr}[{m * step}] = {v};"
        o.append(f"{ind}    {st}" if (nch - 1) * ch + m < n else f"{ind}    if ({cvar} < {nch - 1}) {st}")
    o.append(f"{ind}}}")
    return o


def block_geometry(cb, ck, lean=False):
    """The block form's parameters for a class pair (emit_block): the R tensor's cube size
    (cube); the quartets per batch (qb: the I step's lanes are (quartet, ket function), about the
    form's `lanes` of them); the units per pass (u: (quartet, bra primitive) pairs, more than qb
    when the bra has an s or p shell, whose contractions give several primitives); the R tensors
    per round (nj); the T step's chunks of ket functions and the I step's chunks of bra functions with
    their slots per thread (each lane the form's `tr` Hermite indices r of the bra, `ti` ket
    functions: nhg and ncdg lanes per unit and per quartet); the dynamic shared memory in doubles.
    `lean`: the geometry of the lean device class (block_form)."""
    (la, lb), (lc, ld) = cb, ck
    lt = la + lb + lc + ld
    nhb, nab, ncd = nherm(la + lb), nfunc(la) * nfunc(lb), nfunc(lc) * nfunc(ld)
    cs = cube(lt)[2]
    words = BLOCK_SMEM // 8
    f = block_form(cb, ck, lean)
    nt, tr = f["nt"], f["tr"]
    ti, lanes = (f["ti"], f["lanes"]) if ncd > f["small_ket"] else (1, f["small_lanes"])
    nhg, ncdg = -(-nhb // tr), -(-ncd // ti)
    qb = max(1, lanes // ncdg)
    u = qb * (4 if min(cb) <= 1 else 1)
    while u > 1 and (u * nhb * ncd > words or _chunking(ncd, u * nhg, tr, nt) is None):
        u -= 1
    qb = min(qb, u)
    assert u * nhb * ncd <= words and qb * nab * ncd <= words and cs + lt + 4 <= words, (cb, ck)
    nj = min(f["jobs"], words // (cs + lt + 4))
    # a thread per unit fills jb (tid <= u), a thread per job runs its Boys stage, a thread per
    # quartet of the batch loads it (tid < qb)
    assert u < nt and nj <= nt and qb <= nt, (cb, ck)
    tch, tnch, tslots = _chunking(ncd, u * nhg, tr, nt)
    ich, inch, islots = _chunking(nab, qb * ncdg, ti, nt)
    return {"lt": lt, "cs": cs, "qb": qb, "u": u, "nj": nj, "nhg": nhg,
            "ncdg": ncdg, "nt": nt, "tr": tr, "ti": ti,
            "tlp": _rup(u * nhg, 32), "tch": tch, "tnch": tnch, "tslots": tslots,
            "ilp": _rup(qb * ncdg, 32), "ich": ich, "inch": inch, "islots": islots,
            "words": max(nj * (cs + lt + 4), u * nhb * ncd, qb * nab * ncd)}


def static_smem(cb, ck, lean=False):
    """Static shared memory of a class pair's kernel (bytes, for 32-lane warps): the scan's lists
    (emit) and, in the block form, the flush's batch and round arrays (emit_block), with the 1 KiB
    the runtime reserves per block and 16 bytes of alignment (cuobjdump's count on sm_90 is within
    them)."""
    nt, nb = kernel_threads(cb, ck, lean), len(BUCKETS) + 1
    scan = 1024 + 16 + nb * 2 * nt * (4 + 8) + nb * (nt // 32) * 4 + (2 * nt + 1) * 4 + (nt // 32) * 4
    if not blocked(cb, ck):
        return scan
    g = block_geometry(cb, ck, lean)
    qb, nj, u = g["qb"], g["nj"], g["u"]
    return scan + qb * (8 + 8 + 4 + 4) + (qb + 1) * 4 + 2 * nj * 4 + (u + 1) * 4 + (nt // 32) * 4 + 4


def block_smem(cb, ck, lean=False):
    """Dynamic shared memory of a class pair's kernel (bytes; 0 but for the block form)."""
    return 8 * block_geometry(cb, ck, lean)["words"] if blocked(cb, ck) else 0


def emit_block(cb, ck, lean=False):
    """The block form's `{name}_flush` (emit's flush arguments): the whole block computes the
    list's quartets, qb at a time, in passes over units (quartet, bra primitive) (the bra pair
    is the block's, so the quartets of a batch share its primitives). Per pass:

    1. Rounds of jobs: the (unit, ket primitive) pairs that pass the primitive cut, in order, up
       to nj per round (the block tests a candidate per thread at once; ballots and a block prefix keep
       the order). One thread per job computes its Boys stage (boys_lines: the operator hook);
       then the block computes the jobs' R tensors level by level,
       R^(n)_h = X_d R^(n+1)_{h - 1_d} + (i - 1) R^(n+1)_{h - 2_d} (the "first" rule, a table per
       entry), in place in a cube per job (index t s2 + u s1 + v, so that the offset of r + s is
       r's plus s's).
    2. T step: T[r][cd] += sum_s (-1)^|s| R_{r+s} E_kq[s][cd], one lane per (chunk of ket
       functions, unit, the form's `tr` Hermite indices r): the unit and the r are the lane's, the chunk's
       nonzeros (s, cd) straight-line code (the same for every unit and r, so a warp runs one
       code; each E coefficient loaded once for the lane's r), T in registers across the rounds;
       then T to shared memory.
    3. I step: I[ab][cd] += sum_r E_ip[r][ab] T[r][cd] over the units of the thread's quartet,
       one lane per (chunk of bra functions, quartet, the form's `ti` ket functions cd), the chunk's
       nonzeros (r, ab) straight-line (each E coefficient loaded once for the lane's cd), I in
       registers across the passes.
    Then I to shared memory and the digestion: one thread per output element of A_ac, A_ad,
    A_bc, A_bd (each a sum over the two other functions with the density), one dk_add each: one
    addition per element, kind and quartet (up to 4 on one element when a = b and c = d). Every
    sum has a fixed order: the integrals and K are bitwise reproducible. The flush's bra pair and
    accumulator are `bi` and `kacc` (the Boys stage's code declares its own `i` and `acc`)."""
    (la, lb), (lc, ld) = cb, ck
    lab, lcd = la + lb, lc + ld
    geo = block_geometry(cb, ck, lean)
    lt, cs = geo["lt"], geo["cs"]
    qb, nu_max, nj = geo["qb"], geo["u"], geo["nj"]
    na_, nb_, nc_, nd_ = nfunc(la), nfunc(lb), nfunc(lc), nfunc(ld)
    nab, ncd = na_ * nb_, nc_ * nd_
    tb, tk = herm_tuv(lab), herm_tuv(lcd)
    nhb = len(tb)
    nzb, nzk = e_pattern(la, lb), e_pattern(lc, ld)
    name = kname(cb, ck)
    off = cube_off(lt)
    sn_off = nj * cs                 # s_n of the jobs
    xs_off = sn_off + nj * (lt + 1)  # their P - Q
    tlp, tch, tnch, tsl = geo["tlp"], geo["tch"], geo["tnch"], geo["tslots"]
    ilp, ich, inch, isl = geo["ilp"], geo["ich"], geo["inch"], geo["islots"]
    NB = geo["nt"]
    nwarp = f"({NB} / LINUS_WARP_SIZE)"
    o = [f"// the block form (cuda_directk.emit_block): {qb} quartet(s) per batch, passes of up to {nu_max}",
         f"// (quartet, bra primitive) units, up to {nj} R tensors per round in cubes of {cs} doubles;",
         f"// T: chunks of {tch} ket functions for {geo['tr']} Hermite indices r, {tsl} slot(s) per thread; I: chunks",
         f"// of {ich} bra functions for {geo['ti']} ket functions cd, {isl} slot(s) per thread; {NB} threads"]
    o += r_tables(name, lt, tb)
    o += ["",
          f"static __device__ __forceinline__ void {name}_flush(int cnt, int pass, long long bi, const int *list,",
          "    const double *listf, const int *__restrict__ pinfo, const double *__restrict__ prim,",
          "    const double *__restrict__ eb0, const double *__restrict__ pe,",
          "    const long long *__restrict__ peo, const int *__restrict__ ao, double pcut,",
          "    const double *__restrict__ dens, long long nbf, const double *__restrict__ btab,",
          "    unsigned long long *__restrict__ kacc DK_OPERATOR_PARAMS)",
          "{",
          "    extern __shared__ double dk_sm[];",
          f"    __shared__ long long bj[{qb}];",
          f"    __shared__ double bcut[{qb}];",
          f"    __shared__ int bkp[{qb}], bnk[{qb}], boff[{qb + 1}], jq[{nj}], jk[{nj}], jb[{nu_max + 1}], bw[{nwarp}], jnext;",
          f"    double *sn = dk_sm + {sn_off}, *xs = dk_sm + {xs_off};",
          "    const int tid = threadIdx.x, lane = tid % LINUS_WARP_SIZE, warp = tid / LINUS_WARP_SIZE;",
          f"    const int ip0 = pinfo[{PINFO} * bi + 2], npb = pinfo[{PINFO} * bi + 3];",
          f"    const int sa = pinfo[{PINFO} * bi], sb = pinfo[{PINFO} * bi + 1];",
          "    const long long a0 = ao[sa], b0 = ao[sb], n2 = nbf * nbf;",
          "    // the threads' slots: T (chunk of ket functions, unit, r), I (chunk of bra functions,",
          "    // quartet, cd)"]
    TR, TI, nhg, ncdg = geo["tr"], geo["ti"], geo["nhg"], geo["ncdg"]
    tcases = []
    for k in range(tsl):
        # the lane's Hermite indices tg, tg + nhg, ... (one past nhb computes and is not stored)
        o += [f"    const int tp{k} = (tid + {k * NB}) % {tlp}, tc{k} = (tid + {k * NB}) / {tlp};",
              f"    const bool ts{k} = tp{k} < {nu_max * nhg} && tc{k} < {tnch};",
              f"    const int tu{k} = tp{k} / {nhg}, tg{k} = tp{k} - tu{k} * {nhg};"]
        for i in range(TR):
            o += [f"    const int tr{k}_{i} = tg{k} + {i * nhg};",
                  f"    const bool tv{k}_{i} = ts{k} && tr{k}_{i} < {nhb};",
                  f"    const int to{k}_{i} = tv{k}_{i} ? {name}_ro[tr{k}_{i}] : 0;"]
        tcases.append(sorted({x // tlp for x in range(k * NB, min((k + 1) * NB, tnch * tlp))}))
    icases = []
    for k in range(isl):
        # the lane's ket functions ig, ig + ncdg, ... (one past ncd reads cd 0 and is not stored)
        o += [f"    const int il{k} = (tid + {k * NB}) % {ilp}, ic{k} = (tid + {k * NB}) / {ilp};",
              f"    const bool ia{k} = il{k} < {qb * ncdg} && ic{k} < {inch};",
              f"    const int iq{k} = il{k} / {ncdg}, ig{k} = il{k} - iq{k} * {ncdg};"]
        for i in range(TI):
            o += [f"    const bool iv{k}_{i} = ia{k} && ig{k} + {i * ncdg} < {ncd};",
                  f"    const int id{k}_{i} = iv{k}_{i} ? ig{k} + {i * ncdg} : 0;"]
        icases.append(sorted({x // ilp for x in range(k * NB, min((k + 1) * NB, inch * ilp))}))
    o += emit_batch(qb, nu_max, PINFO, load=["bcut[tid] = pcut > 0.0 ? pcut / listf[x0 + tid] : 0.0;"],
                    accs=["double " + ", ".join(f"i{k}_{i}_{m} = 0.0" for i in range(TI) for m in range(ich)) + ";"
                          for k in range(isl)])
    for k in range(tsl):
        o += [f"            const bool ta{k} = ts{k} && tu{k} < nu;",
              f"            const double *te{k} = pe + (ta{k} ? peo[bj[tu{k} / ni]] : 0);",
              "            double " + ", ".join(f"t{k}_{i}_{m} = 0.0" for i in range(TR) for m in range(tch)) + ";"]
    o += ["            for (int cur = 0; cur < total;) {",
          "                // candidates cur + tid, (unit, ket primitive) in order: the first ones",
          f"                // to pass the primitive cut, up to {nj}, are the round's jobs",
          "                const int x = cur + tid;",
          "                bool ok = false;",
          "                int ju = 0, jkq = 0;",
          "                if (x < total) {",
          "                    int q = 0;",
          "                    while (q + 1 < nq && boff[q + 1] * ni <= x) ++q;",
          "                    const int y = x - boff[q] * ni, ipl = y / bnk[q];",
          "                    jkq = y - ipl * bnk[q];",
          "                    ju = q * ni + ipl;",
          f"                    ok = prim[{PREC} * (long long)(ip0 + ipc + ipl) + 4] * prim[{PREC} * (long long)(bkp[q] + jkq) + 4] >= bcut[q];",
          "                }",
          "                const unsigned long long m = linus_ballot(ok);",
          "                if (lane == 0) bw[warp] = __popcll(m);",
          "                __syncthreads();",
          "                int rank = __popcll(m & ((1ull << lane) - 1ull)), npass = 0;",
          f"                for (int w = 0; w < {nwarp}; ++w) {{",
          "                    if (w < warp) rank += bw[w];",
          "                    npass += bw[w];",
          "                }",
          f"                if (ok && rank < {nj}) {{",
          "                    jq[rank] = ju;",
          "                    jk[rank] = jkq;",
          f"                    if (rank == {nj - 1}) jnext = x + 1;",
          "                }",
          "                __syncthreads();",
          f"                const int nj = npass < {nj} ? npass : {nj};",
          f"                cur = npass > {nj} ? jnext : cur + {NB};",
          "                if (nj > 0) {",
          "                    // each unit's jobs, and the jobs' Boys stages (one thread each)",
          f"                    if (tid <= {nu_max}) {{",
          "                        int c = 0;",
          "                        while (c < nj && jq[c] < tid) ++c;",
          "                        jb[tid] = c;",
          "                    }",
          "                    if (tid < nj) {",
          "                        const int qj = jq[tid] / ni, ipl = jq[tid] - qj * ni;",
          f"                        const double *pb = prim + {PREC} * (long long)(ip0 + ipc + ipl);",
          f"                        const double *pk = prim + {PREC} * (long long)(bkp[qj] + jk[tid]);"]
    o += emit_job_boys(lt, cs, "                        ")
    o += ["                    }",
          "                    __syncthreads();",
          "                    // R level by level, in place: every read of a level before its writes"]
    ind = "                    "
    o += emit_r_levels(name, lt, cs, nj, NB, ind)
    # T step
    ket_by_cd = by_function(nzk)
    o.append(f"{ind}// T step: T[r][cd] += sum_s (-1)^|s| R_(r+s) E[s][cd] over the jobs of the thread's unit")
    for k in range(tsl):
        o += [f"{ind}if (ta{k}) {{",
              f"{ind}    for (int jj = jb[tu{k}]; jj < jb[tu{k} + 1]; ++jj) {{"]
        o += [f"{ind}        const double *cr{i} = dk_sm + jj * {cs} + to{k}_{i};" for i in range(TR)]
        o += [f"{ind}        const double *ek = te{k} + (long long)jk[jj] * {len(nzk)};"]

        o += emit_switch(tcases[k], f"tc{k}", ind + "        ",
                         lambda c, ii, k=k: emit_t_chunk(chunk_rows(ket_by_cd, c, tch, ncd), tk, off, ii, TR,
                                                         acc=f"t{k}_{{i}}_{{m}}"))
        o += [f"{ind}    }}", f"{ind}}}"]
    o += ["                }",
          "                __syncthreads();",
          "            }",
          "            // T to shared memory (over the R tensors), then the I step"]
    ind = "            "
    for k in range(tsl):
        for i in range(TR):
            o += emit_chunk_store(ind, f"ta{k} && tv{k}_{i}", "tw",
                                  f"dk_sm + tu{k} * {nhb * ncd} + tr{k}_{i} * {ncd} + tc{k} * {tch}",
                                  [f"t{k}_{i}_{m}" for m in range(tch)], 1, f"tc{k}", tnch, ncd)
    o.append(f"{ind}__syncthreads();")
    bra_by_ab = by_function(nzb)
    for k in range(isl):
        o += [f"{ind}if (ia{k} && iq{k} < nq) {{",
              f"{ind}    for (int ipl = 0; ipl < ni; ++ipl) {{",
              ] + [f"{ind}        const double *tv{i} = dk_sm + (iq{k} * ni + ipl) * {nhb * ncd} + id{k}_{i};"
                   for i in range(TI)] + [
              f"{ind}        const double *eb = eb0 + (long long)(ipc + ipl) * {len(nzb)};"]

        def i_chunk(c, ii, k=k):
            out = []
            rows = chunk_rows(bra_by_ab, c, ich, nab)
            for r in sorted(rows):
                out.append(f"{ii}{{")
                out += [f"{ii}    const double t{i} = tv{i}[{r * ncd}];" for i in range(TI)]
                for m, kx in rows[r]:
                    if TI == 1:
                        out.append(f"{ii}    i{k}_0_{m} = fma(eb[{kx}], t0, i{k}_0_{m});")
                        continue
                    out += [f"{ii}    {{", f"{ii}        const double e = eb[{kx}];"]
                    out += [f"{ii}        i{k}_{i}_{m} = fma(e, t{i}, i{k}_{i}_{m});" for i in range(TI)]
                    out.append(f"{ii}    }}")
                out.append(f"{ii}}}")
            return out

        o += emit_switch(icases[k], f"ic{k}", ind + "        ", i_chunk)
        o += [f"{ind}    }}", f"{ind}}}"]
    o += ["        }",
          "        // I to shared memory (over T), then the digestion: one thread per output element",
          "        __syncthreads();"]
    ind = "        "
    for k in range(isl):
        for i in range(TI):
            o += emit_chunk_store(ind, f"iv{k}_{i}", "iw",
                                  f"dk_sm + iq{k} * {nab * ncd} + id{k}_{i} + ic{k} * {ich * ncd}",
                                  [f"i{k}_{i}_{m}" for m in range(ich)], ncd, f"ic{k}", inch, nab)
    e1, e2, e3, e4 = na_ * nc_, na_ * nd_, nb_ * nc_, nb_ * nd_
    ned = e1 + e2 + e3 + e4

    def iel(ia, ib, ic, id_):
        return f"iv[({ia} * {nb_} + {ib}) * {ncd} + {ic} * {nd_} + {id_}]"

    o += [f"{ind}__syncthreads();",
          f"{ind}for (int x = tid; x < nq * {ned}; x += {NB}) {{",
          f"{ind}    const int qs = x / {ned}, e = x - qs * {ned};",
          f"{ind}    const long long j = bj[qs];",
          f"{ind}    const int sc = pinfo[{PINFO} * j], sd = pinfo[{PINFO} * j + 1];",
          f"{ind}    const long long c0 = ao[sc], d0 = ao[sd];",
          f"{ind}    const double w = (sa == sb ? 0.5 : 1.0) * (sc == sd ? 0.5 : 1.0) * (bi == j ? 0.5 : 1.0);",
          f"{ind}    const double *iv = dk_sm + qs * {nab * ncd};",
          f"{ind}    double s = 0.0;",
          f"{ind}    long long idx;",
          f"{ind}    if (e < {e1}) {{",
          f"{ind}        const int ia = e / {nc_}, ic = e - ia * {nc_};",
          f"{ind}        for (int ib = 0; ib < {nb_}; ++ib)",
          f"{ind}            for (int id = 0; id < {nd_}; ++id) s = fma({iel('ia', 'ib', 'ic', 'id')}, dens[(b0 + ib) * nbf + d0 + id], s);",
          f"{ind}        idx = (a0 + ia) * nbf + c0 + ic;",
          f"{ind}    }} else if (e < {e1 + e2}) {{",
          f"{ind}        const int ia = (e - {e1}) / {nd_}, id = e - {e1} - ia * {nd_};",
          f"{ind}        for (int ib = 0; ib < {nb_}; ++ib)",
          f"{ind}            for (int ic = 0; ic < {nc_}; ++ic) s = fma({iel('ia', 'ib', 'ic', 'id')}, dens[(b0 + ib) * nbf + c0 + ic], s);",
          f"{ind}        idx = (a0 + ia) * nbf + d0 + id;",
          f"{ind}    }} else if (e < {e1 + e2 + e3}) {{",
          f"{ind}        const int ib = (e - {e1 + e2}) / {nc_}, ic = e - {e1 + e2} - ib * {nc_};",
          f"{ind}        for (int ia = 0; ia < {na_}; ++ia)",
          f"{ind}            for (int id = 0; id < {nd_}; ++id) s = fma({iel('ia', 'ib', 'ic', 'id')}, dens[(a0 + ia) * nbf + d0 + id], s);",
          f"{ind}        idx = (b0 + ib) * nbf + c0 + ic;",
          f"{ind}    }} else {{",
          f"{ind}        const int ib = (e - {e1 + e2 + e3}) / {nd_}, id = e - {e1 + e2 + e3} - ib * {nd_};",
          f"{ind}        for (int ia = 0; ia < {na_}; ++ia)",
          f"{ind}            for (int ic = 0; ic < {nc_}; ++ic) s = fma({iel('ia', 'ib', 'ic', 'id')}, dens[(a0 + ia) * nbf + c0 + ic], s);",
          f"{ind}        idx = (b0 + ib) * nbf + d0 + id;",
          f"{ind}    }}",
          f"{ind}    const double v = w * s;",
          f"{ind}    if (v != 0.0) dk_add(kacc, n2, idx, v);",
          f"{ind}}}",
          f"{ind}__syncthreads();",
          "    }",
          "}"]
    return "\n".join(o)


def emit_flush(cb, ck, lean=False):
    """The device functions before the kernel: a list's quartets (the per-thread quartets and their
    flush, or the block form's flush)."""
    (la, lb), (lc, ld) = cb, ck
    name = kname(cb, ck)
    nch = len(chunks(cb, ck))
    merge = (cb, ck) in MERGE
    if blocked(cb, ck):
        # the block form's flush instead of the per-thread quartets and their flush
        return [CU_HEADER, f"// Exchange of the shell quartets ({la}{lb}|{lc}{ld}) (tools/intgen/cuda_directk.py)",
                emit_block(cb, ck, lean), ""]
    return [CU_HEADER,
         f"// Exchange of the shell quartets ({la}{lb}|{lc}{ld}): {nch} chunk(s) of ket functions per "
         f"quartet (tools/intgen/cuda_directk.py)",
         emit_quartet(cb, ck),
         "",
         "// the quartets of the list (kets and their density factors) of bra pair i, one thread per",
         "// (quartet, chunk), chunks outermost",
         f"static __device__ __forceinline__ void {name}_flush(int cnt, int pass, long long i, const int *list,",
         "    const double *listf, const int *__restrict__ pinfo, const double *__restrict__ prim,",
         "    const double *__restrict__ eb0, const double *__restrict__ pe,",
         "    const long long *__restrict__ peo, const int *__restrict__ ao, double pcut,",
         "    const double *__restrict__ dens, long long nbf, const double *__restrict__ btab,",
         "    unsigned long long *__restrict__ acc DK_OPERATOR_PARAMS)",
         "{",
         ] + ([
         "    // every lane of a warp takes part (lanes past the list repeat its last quartet with",
         "    // weight 0): the lanes merge their additions (dk_put)",
         f"    for (int x0 = 0; x0 < cnt; x0 += {NT}) {{",
         "        const int x = x0 + threadIdx.x, q = x < cnt ? x : cnt - 1;",
         "        const long long j = list[q];",
         "        const double cut = pcut > 0.0 ? pcut / listf[q] : 0.0;",
         f"        {name}_quartet(0, i, j, x < cnt, pass, pinfo, prim, eb0, pe + peo[j], ao, cut, dens, nbf, btab, acc DK_OPERATOR_PASS);",
         "    }"] if merge else [
         f"    for (int x = threadIdx.x; x < cnt * {nch}; x += {NT}) {{",
         "        const int ch = x / cnt, q = x - ch * cnt;",
         "        const long long j = list[q];",
         "        const double cut = pcut > 0.0 ? pcut / listf[q] : 0.0;",
         f"        {name}_quartet(ch, i, j, true, pass, pinfo, prim, eb0, pe + peo[j], ao, cut, dens, nbf, btab, acc DK_OPERATOR_PASS);",
         "    }"]) + [
         "}",
         ""]


def emit(cb, ck, lean=False):
    """A class pair's kernel source (the lean device class's form with `lean`)."""
    name = kname(cb, ck)
    nt = kernel_threads(cb, ck, lean)
    nb = len(BUCKETS) + 1
    st = static_smem(cb, ck, lean)
    assert st <= STATIC_SMEM_MAX and st + block_smem(cb, ck, lean) <= BLOCK_SMEM_MAX, (cb, ck)
    merge = (cb, ck) in MERGE
    o = emit_flush(cb, ck, lean)

    def flush(pass_):
        """The flush of list b (its count in the statistics)."""
        return ["#ifdef DK_STATS",
                "if (tid == 0) atomicAdd(stats + 1, (unsigned long long)cnt[b]);",
                "#endif",
                f"{name}_flush(cnt[b], {pass_}, i, list[b], listf[b], pinfo, prim, eb0, pe, peo, ao, pcut, dens, nbf, btab, acc DK_OPERATOR_PASS);"]

    # the block form: one block per SM, all of its registers (255 per thread at 256 threads) for
    # the tiles; without the minimum the compiler may cap a kernel at 128 and spill
    bounds = f"{nt}, 1" if blocked(cb, ck) else f"{nt}"
    o += [f"extern \"C\" __global__ void __launch_bounds__({bounds}) {name}(",
          "    long long ib0, int same, const int *__restrict__ gperm, const double *__restrict__ gpq,",
          "    const int *__restrict__ ginfo, long long gc0, long long gc1, long long gd0, long long gd1,",
          "    const int *__restrict__ pinfo, const double *__restrict__ pq,",
          "    const long long *__restrict__ peo, const double *__restrict__ prim,",
          "    const double *__restrict__ pe, const int *__restrict__ ao,",
          "    const double *__restrict__ dmax, long long ns, const double *__restrict__ dens,",
          "    long long nbf, const double *__restrict__ btab, double thresh, double pcut, double kfac,",
          "    unsigned long long *__restrict__ acc, unsigned long long *__restrict__ stats DK_OPERATOR_PARAMS)",
          "{",
          f"    __shared__ int list[{nb}][2 * {nt}];",
          f"    __shared__ double listf[{nb}][2 * {nt}];",
          f"    __shared__ int wsumb[{nb}][{nt} / LINUS_WARP_SIZE];",
          f"    __shared__ int gstart[{nt}], goff[{nt} + 1];",
          f"    __shared__ int wsum[{nt} / LINUS_WARP_SIZE];",
          "    const int tid = threadIdx.x;",
          "    const int lane = tid % LINUS_WARP_SIZE, warp = tid / LINUS_WARP_SIZE;",
          "    const long long i = ib0 + blockIdx.x;",
          f"    const int sa = pinfo[{PINFO} * i], sb = pinfo[{PINFO} * i + 1];",
          "    const double qi = pq[i];",
          "    const double *ra = dmax + sa * ns, *rb = dmax + sb * ns;",
          "    const double *eb0 = pe + peo[i];",
          f"    int cnt[{nb}] = {{" + ", ".join("0" for _ in range(nb)) + "};",
          "    // pass 0: the kets by their first shell c (groups of gc0..gc1), kept when c is coupled to",
          "    // the bra; pass 1: by their second shell d (gd0..gd1), kept when d is coupled and c is not",
          "    for (int pass = 0; pass < 2; ++pass) {",
          "        const long long g0 = pass ? gd0 : gc0, g1 = pass ? gd1 : gc1;"]
    o += emit_scan(
        "        ", nt,
        note=["// the tile's groups: a group lists its kets by Schwarz factor, largest first, so",
              "// the kets its shell's density factor f keeps (Q_i Q_j f >= thresh, Q_i Q_j >=",
              "// thresh) are a prefix, found by binary search; they become candidates"],
        factor=["const double f = kfac * fmax(ra[s], rb[s]);"],
        prefix=["const double qq = qi * gpq[mid];",
                "if (!(qq < thresh) && !(qq * f < thresh)) lo = mid + 1; else hi = mid;"],
        fields=["double fq = 0.0;"],
        test=["const double qq = qi * pq[j];",
              "if ((!same || j <= i) && !(qq < thresh)) {",
              f"    const int sc = pinfo[{PINFO} * j], sd = pinfo[{PINFO} * j + 1];",
              "    const double fc = kfac * fmax(ra[sc], rb[sc]);",
              "    const double fd = kfac * fmax(ra[sd], rb[sd]);",
              "    const bool kc = !(qq * fc < thresh);",
              "    keep = pass ? !kc && !(qq * fd < thresh) : kc;",
              "    fq = fmax(fc, fd);"] + indent(ket_bucket(PINFO), "    ") + ["}"],
        store=["if (keep && bk == b) {",
               "    const int at = off + rank;",
               "    list[b][at] = j;",
               "    listf[b][at] = fq;",
               "}"],
        flush=flush("pass"), stats=True, split=blocked(cb, ck))
    if merge:
        o += ["        // a merging class's batches end with the pass (its kets share the pass's column)",
              f"        for (int b = 0; b < {nb}; ++b) {{",
              "            if (cnt[b] > 0) {"]
        o += indent(flush("pass"), "                ")
        o += ["                cnt[b] = 0;",
              "                __syncthreads();",
              "            }",
              "        }",
              "    }"]
    else:
        o += ["    }",
              f"    for (int b = 0; b < {nb}; ++b) {{",
              "        if (cnt[b] > 0) {"]
        o += indent(flush("0"), "            ")
        o += ["        }",
              "    }"]
    o.append("}")
    return "\n".join(o) + "\n"


def gen_rust_tables():
    o = [CU_HEADER,
         "//! Generated exchange kernels of the integral-direct J/K (tools/intgen/cuda_directk.py):",
         "//! `dk_{la}{lb}{lc}{ld}`, the screened shell quartets of one class pair (bra class at or above",
         "//! the ket class in linus-ints' class order) and their exchange digestion into a fixed-point",
         "//! accumulator. One block of `DkForm::threads` per bra pair (several with the block form's",
         "//! split launches).",
         "#![allow(clippy::all)]",
         "",
         "/// Highest orbital l.",
         f"pub const MAX_L: usize = {MAX_L};",
         "/// The device layout the kernels read: ints per pair ([sa, sb, first primitive, primitives])",
         "/// and doubles per primitive ([p, Px, Py, Pz, Qp]).",
         f"pub const PINFO: usize = {PINFO};",
         f"pub const PREC: usize = {PREC};",
         "",
         "/// The operator header (operator.cuh), pasted in front of every kernel source: 1/r, or the",
         "/// attenuated operator with `DK_ATTEN` defined.",
         "pub const OPERATOR: &str = include_str!(\"operator.cuh\");",
         "",
         "/// A form of a class pair's kernel: its threads per block, the dynamic shared memory of a",
         "/// launch (bytes; the block form's, else 0) and its source.",
         "pub struct DkForm {",
         "    pub threads: u32,",
         "    pub smem: u32,",
         "    pub source: &'static str,",
         "}",
         "",
         "/// A class pair's kernel: (la, lb, lc, ld), its name, the most additions it makes to one",
         "/// accumulator element per quartet and coincidence of shells (`adds`: one per chunk, the",
         "/// straight-line digestion summing each element's terms first; the block form's one per",
         "/// quartet), and its form for each device class (linus-gpu's `DeviceInfo::fp64_rich`):",
         "/// `rich` for cards with fast FP64, `lean` for the others (the same source but where the",
         "/// block form's geometry differs; the same integrals and sums either way).",
         "pub struct DkKernel {",
         "    pub classes: (usize, usize, usize, usize),",
         "    pub name: &'static str,",
         "    pub adds: usize,",
         "    pub rich: DkForm,",
         "    pub lean: DkForm,",
         "}",
         "",
         "/// Every class pair's kernel, bra classes in class order, then ket classes.",
         "pub static KERNELS: &[DkKernel] = &["]
    for cb, ck in class_pairs():
        n = kname(cb, ck)
        o += ["    DkKernel {",
              f"        classes: ({cb[0]}, {cb[1]}, {ck[0]}, {ck[1]}),",
              f"        name: \"{n}\",",
              f"        adds: {adds(cb, ck)},"]
        for form, lean in (("rich", False), ("lean", True)):
            f = f"{n}_lean" if lean and has_lean(cb, ck) else n
            o += [f"        {form}: DkForm {{",
                  f"            threads: {kernel_threads(cb, ck, lean)},",
                  f"            smem: {block_smem(cb, ck, lean)},",
                  f"            source: include_str!(\"{f}.cu\"),",
                  "        },"]
        o.append("    },")
    o.append("];")
    return "\n".join(o) + "\n"


def production(root):
    gen = pathlib.Path(root) / GEN_DIR
    files = {gen / f"{kname(cb, ck)}.cu": emit(cb, ck) for cb, ck in class_pairs()}
    files.update({gen / f"{kname(cb, ck)}_lean.cu": emit(cb, ck, True)
                  for cb, ck in class_pairs() if has_lean(cb, ck)})
    files[gen / "mod.rs"] = gen_rust_tables()
    files[gen / "operator.cuh"] = operator_header()
    return files


def add_cli(sub):
    sub.add_parser("directk", help="the linus-gpu integral-direct exchange kernels")


def run_cli(args, root):
    return production(root)
