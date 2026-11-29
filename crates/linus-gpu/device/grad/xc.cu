
// linus-gpu XC gradient (src/grad/xc.rs). Block arrays are column-major with the block's
// points as rows: collocation phi[(f ncomp + d) np + g] (d: value, x, y, z, xx, xy, xz, yy,
// yz, zz), X and B [f np + g], Y [(f 3 + k) np + g]; per-point weights vg[k np + g], vt[g].
// Grid arrays as the XC engine's: rho[P nsp + s], sigma[P] or [3 P + {aa, ab, bb}],
// tau[P nsp + s], grad[(P nsp + s) 3 + k].

// wm = vr phi_0 + sum_k vg_k phi_k for spin s (vr = w vrho_s); vg and (meta-GGA) vt of the
// block's points
extern "C" __global__ void xg_weights(int np, long long p0, int nf, int ncomp, int nsp, int s,
    int gga, int mgga, const double *__restrict__ w, const double *__restrict__ vrho,
    const double *__restrict__ vsigma, const double *__restrict__ vtau,
    const double *__restrict__ grad, const double *__restrict__ phi, double *__restrict__ wm,
    double *__restrict__ vg, double *__restrict__ vt)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)np * nf) return;
    const long long g = t % np, f = t / np;
    const long long P = p0 + g;
    const double wg = w[P];
    const double vr = wg * vrho[P * nsp + s];
    const double *ph = phi + f * ncomp * np + g;
    if (gga) {
        double v[3];
        for (int k = 0; k < 3; ++k) {
            if (nsp == 1) {
                v[k] = wg * (2.0 * vsigma[P] * grad[P * 3 + k]);
            } else {
                v[k] = wg * (2.0 * vsigma[3 * P + 2 * s] * grad[(P * 2 + s) * 3 + k]
                    + vsigma[3 * P + 1] * grad[(P * 2 + 1 - s) * 3 + k]);
            }
        }
        wm[f * np + g] = vr * ph[0] + v[0] * ph[np] + v[1] * ph[2 * np] + v[2] * ph[3 * np];
        if (f == 0) {
            vg[g] = v[0];
            vg[np + g] = v[1];
            vg[2 * np + g] = v[2];
            if (mgga) vt[g] = wg * vtau[P * nsp + s];
        }
    } else {
        wm[f * np + g] = vr * ph[0];
    }
}

// c_i(f, g) of the module docs
__device__ __forceinline__ void xg_c(int np, int gga, int mgga, const double *ph,
    const double *x, const double *b, const double *y, const double *vg, const double *vt,
    long long f, int g, double c[3])
{
    const double bb = b[f * np + g];
    c[0] = ph[np + g] * bb;
    c[1] = ph[2 * np + g] * bb;
    c[2] = ph[3 * np + g] * bb;
    if (gga) {
        const double h0 = ph[4 * np + g], h1 = ph[5 * np + g], h2 = ph[6 * np + g];
        const double h3 = ph[7 * np + g], h4 = ph[8 * np + g], h5 = ph[9 * np + g];
        const double xx = x[f * np + g];
        const double v0 = vg[g], v1 = vg[np + g], v2 = vg[2 * np + g];
        c[0] += (h0 * v0 + h1 * v1 + h2 * v2) * xx;
        c[1] += (h1 * v0 + h3 * v1 + h4 * v2) * xx;
        c[2] += (h2 * v0 + h4 * v1 + h5 * v2) * xx;
        if (mgga) {
            const double *yf = y + f * 3 * np + g;
            const double y0 = yf[0], y1 = yf[np], y2 = yf[2 * np];
            const double ht = 0.5 * vt[g];
            c[0] += ht * (h0 * y0 + h1 * y1 + h2 * y2);
            c[1] += ht * (h1 * y0 + h3 * y1 + h4 * y2);
            c[2] += ht * (h2 * y0 + h4 * y1 + h5 * y2);
        }
    }
}

// acc[funcs[f] 3 + i] += -2 sum_g c_i(f, g): one warp per function, lanes over the points,
// a fixed shuffle tree, fixed point
extern "C" __global__ void xg_contract_funcs(int np, int nf, int ncomp, int gga, int mgga,
    const int *__restrict__ funcs, const double *__restrict__ phi, const double *__restrict__ x,
    const double *__restrict__ b, const double *__restrict__ y, const double *__restrict__ vg,
    const double *__restrict__ vt, unsigned long long *acc, long long nacc)
{
    const int lane = threadIdx.x % LINUS_WARP_SIZE;
    const long long f = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / LINUS_WARP_SIZE;
    if (f >= nf) return;
    const double *ph = phi + f * ncomp * np;
    double s[3] = {0.0, 0.0, 0.0};
    for (int g = lane; g < np; g += LINUS_WARP_SIZE) {
        double c[3];
        xg_c(np, gga, mgga, ph, x, b, y, vg, vt, f, g, c);
        s[0] += c[0];
        s[1] += c[1];
        s[2] += c[2];
    }
    for (int o = LINUS_WARP_SIZE / 2; o > 0; o >>= 1) {
        s[0] += linus_shfl_down(s[0], o);
        s[1] += linus_shfl_down(s[1], o);
        s[2] += linus_shfl_down(s[2], o);
    }
    if (lane == 0) {
        const long long m = funcs[f];
        for (int i = 0; i < 3; ++i) det_add(acc, nacc, m * 3 + i, -2.0 * s[i]);
    }
}

// tp[(p0 + g) 3 + i] += 2 sum_f c_i(f, g) (one thread per point; spins in turn)
extern "C" __global__ void xg_contract_points(int np, long long p0, int nf, int ncomp, int gga,
    int mgga, const double *__restrict__ phi, const double *__restrict__ x,
    const double *__restrict__ b, const double *__restrict__ y, const double *__restrict__ vg,
    const double *__restrict__ vt, double *__restrict__ tp)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= np) return;
    double s[3] = {0.0, 0.0, 0.0};
    for (long long f = 0; f < nf; ++f) {
        double c[3];
        xg_c(np, gga, mgga, phi + f * ncomp * np, x, b, y, vg, vt, f, g, c);
        s[0] += c[0];
        s[1] += c[1];
        s[2] += c[2];
    }
    double *t = tp + (p0 + g) * 3;
    t[0] += 2.0 * s[0];
    t[1] += 2.0 * s[1];
    t[2] += 2.0 * s[2];
}

// Per-batch path (src/xc/batched.rs layout): W of spin s for batch j (vr = w vrho_s), and at
// l = 0 the point's vg (vgp[3 P + k]) and w vtau (vtp[P]); W in double or (w32) single
extern "C" __global__ void xgb_weights(int nc, int nsp, int s, int gga, int mgga,
    const long long *__restrict__ bd, int j0, const double *__restrict__ w,
    const double *__restrict__ vrho, const double *__restrict__ vsigma,
    const double *__restrict__ vtau, const double *__restrict__ grad,
    const double *__restrict__ phic, double *__restrict__ wc, float *__restrict__ wc32,
    double *__restrict__ vgp, double *__restrict__ vtp)
{
    const int j = j0 + blockIdx.y;
    const long long *d = bd + 9LL * j;
    const long long np = d[1], nf = d[2], po = d[5], xo = d[6], p0 = d[0];
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < np * nf;
         e += (long long)gridDim.x * blockDim.x) {
        const long long g = e % np, l = e / np, P = p0 + g;
        const double wg = w[P];
        const double vr = wg * vrho[P * nsp + s];
        const double *ph = phic + po + l * nc * np + g;
        double val;
        if (gga) {
            double v[3];
            for (int k = 0; k < 3; ++k) {
                if (nsp == 1) {
                    v[k] = wg * (2.0 * vsigma[P] * grad[P * 3 + k]);
                } else {
                    v[k] = wg * (2.0 * vsigma[3 * P + 2 * s] * grad[(P * 2 + s) * 3 + k]
                        + vsigma[3 * P + 1] * grad[(P * 2 + 1 - s) * 3 + k]);
                }
            }
            val = vr * ph[0] + v[0] * ph[np] + v[1] * ph[2 * np] + v[2] * ph[3 * np];
            if (l == 0) {
                vgp[3 * P] = v[0];
                vgp[3 * P + 1] = v[1];
                vgp[3 * P + 2] = v[2];
                if (mgga) vtp[P] = wg * vtau[P * nsp + s];
            }
        } else {
            val = vr * ph[0];
        }
        if (wc) wc[xo + e] = val;
        if (wc32) wc32[xo + e] = (float)val;
    }
}

// c_i(l, g) of the module docs for the per-batch layout: ph = the function's compressed values
// (nc np, with second derivatives), x and b its X and B at the point, y its three Y values at
// the point, vg and vt the point's weights
__device__ __forceinline__ void xgb_c(long long np, int gga, int mgga, const double *ph,
    double x, double b, const double *y, const double *vg, double vt, double c[3])
{
    c[0] = ph[np] * b;
    c[1] = ph[2 * np] * b;
    c[2] = ph[3 * np] * b;
    if (gga) {
        const double h0 = ph[4 * np], h1 = ph[5 * np], h2 = ph[6 * np];
        const double h3 = ph[7 * np], h4 = ph[8 * np], h5 = ph[9 * np];
        const double v0 = vg[0], v1 = vg[1], v2 = vg[2];
        c[0] += (h0 * v0 + h1 * v1 + h2 * v2) * x;
        c[1] += (h1 * v0 + h3 * v1 + h4 * v2) * x;
        c[2] += (h2 * v0 + h4 * v1 + h5 * v2) * x;
        if (mgga) {
            const double y0 = y[0], y1 = y[1], y2 = y[2];
            const double ht = 0.5 * vt;
            c[0] += ht * (h0 * y0 + h1 * y1 + h2 * y2);
            c[1] += ht * (h1 * y0 + h3 * y1 + h4 * y2);
            c[2] += ht * (h2 * y0 + h4 * y1 + h5 * y2);
        }
    }
}

// the arrays of point g of function l: X, B (double or single), Y
#define XGB_LOAD(l, g)                                                                        \
    const double *ph = phic + po + (l) * nc * np + (g);                                       \
    const long long xi = xo + (l) * np + (g);                                                 \
    const double xx = xs32 ? (double)xs32[xi] : xs[xi];                                       \
    const double bb = bw32 ? (double)bw32[xi] : bw[xi];                                       \
    double yv[3] = {0.0, 0.0, 0.0};                                                           \
    if (mgga) {                                                                               \
        const long long yi = 3 * xo + (l) * 3 * np + (g);                                     \
        for (int k = 0; k < 3; ++k) yv[k] = yw32 ? (double)yw32[yi + k * np] : yw[yi + k * np]; \
    }

// acc[gf[l] 3 + i] += -2 sum_g c_i(l, g): one warp per function of batch j0 + blockIdx.y,
// lanes over the points, a fixed shuffle tree, fixed point
extern "C" __global__ void xgb_contract_funcs(int nc, int gga, int mgga,
    const long long *__restrict__ bd, int j0, const int *__restrict__ gf,
    const double *__restrict__ phic, const double *__restrict__ xs, const double *__restrict__ bw,
    const double *__restrict__ yw, const float *__restrict__ xs32,
    const float *__restrict__ bw32, const float *__restrict__ yw32,
    const double *__restrict__ vgp, const double *__restrict__ vtp, unsigned long long *acc,
    long long nacc)
{
    const int j = j0 + blockIdx.y;
    const long long *d = bd + 9LL * j;
    const long long np = d[1], nf = d[2], fl = d[4], po = d[5], xo = d[6], p0 = d[0];
    const int lane = threadIdx.x % LINUS_WARP_SIZE;
    const long long l = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / LINUS_WARP_SIZE;
    if (l >= nf) return;
    double s[3] = {0.0, 0.0, 0.0};
    for (long long g = lane; g < np; g += LINUS_WARP_SIZE) {
        XGB_LOAD(l, g)
        double c[3];
        xgb_c(np, gga, mgga, ph, xx, bb, yv, vgp + 3 * (p0 + g), mgga ? vtp[p0 + g] : 0.0, c);
        s[0] += c[0];
        s[1] += c[1];
        s[2] += c[2];
    }
    for (int o = LINUS_WARP_SIZE / 2; o > 0; o >>= 1) {
        s[0] += linus_shfl_down(s[0], o);
        s[1] += linus_shfl_down(s[1], o);
        s[2] += linus_shfl_down(s[2], o);
    }
    if (lane == 0) {
        const long long m = gf[fl + l];
        for (int i = 0; i < 3; ++i) det_add(acc, nacc, m * 3 + i, -2.0 * s[i]);
    }
}

// tp[P 3 + i] += 2 sum_l c_i(l, g): one thread per point of batch j0 + blockIdx.y
extern "C" __global__ void xgb_contract_points(int nc, int gga, int mgga,
    const long long *__restrict__ bd, int j0, const double *__restrict__ phic,
    const double *__restrict__ xs, const double *__restrict__ bw, const double *__restrict__ yw,
    const float *__restrict__ xs32, const float *__restrict__ bw32,
    const float *__restrict__ yw32, const double *__restrict__ vgp,
    const double *__restrict__ vtp, double *__restrict__ tp)
{
    const int j = j0 + blockIdx.y;
    const long long *d = bd + 9LL * j;
    const long long np = d[1], nf = d[2], po = d[5], xo = d[6], p0 = d[0];
    const long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= np) return;
    double s[3] = {0.0, 0.0, 0.0};
    const double vt = mgga ? vtp[p0 + g] : 0.0;
    for (long long l = 0; l < nf; ++l) {
        XGB_LOAD(l, g)
        double c[3];
        xgb_c(np, gga, mgga, ph, xx, bb, yv, vgp + 3 * (p0 + g), vt, c);
        s[0] += c[0];
        s[1] += c[1];
        s[2] += c[2];
    }
    double *t = tp + (p0 + g) * 3;
    t[0] += 2.0 * s[0];
    t[1] += 2.0 * s[1];
    t[2] += 2.0 * s[2];
}

// eps[P] = rho_total[P] zk[P]
extern "C" __global__ void xg_energy_density(long long npts, int nsp,
    const double *__restrict__ rho, const double *__restrict__ zk, double *__restrict__ eps)
{
    const long long P = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= npts) return;
    const double rt = nsp == 1 ? rho[P] : rho[2 * P] + rho[2 * P + 1];
    eps[P] = rt * zk[P];
}

// Becke weight derivatives sum_k f_k dw_k/dR (points moving with their owners) plus, with tp,
// the point-motion term tp_k for the owner (linus-grid's weight_gradient_block on the device):
// with P_b = prod_c s(nu_bc), Z = sum_b P_b and w = vol P_A / Z for the owner A,
// dw/dR_X = vol sum_b (delta_bA / Z - P_A / Z^2) dP_b/dR_X; xg_becke_tiled below.

// 1/R_ij and the size adjustment a_ij of the atoms i > j as linus-grid's Partitioner computes them
// (inv_r_direct, a_ij; from its pair_params), the same operations explicitly rounded as the host
// rounds them, whatever the compiler's contraction: the host's bits, without natom^2 tables.
// light: per atom 0 hydrogen, 1 up to neon, 2 beyond; with pair_rule only the pairs of 0 and 2 are
// adjusted (TreutlerBeyondRow2).
__device__ __forceinline__ void xg_pair(int i, int j, const double *__restrict__ axyz,
    const double *__restrict__ rad, const double *__restrict__ irad, const int *__restrict__ light,
    int adjust, int pair_rule, double &inv, double &a)
{
    const double dx = __dsub_rn(axyz[3 * i], axyz[3 * j]);
    const double dy = __dsub_rn(axyz[3 * i + 1], axyz[3 * j + 1]);
    const double dz = __dsub_rn(axyz[3 * i + 2], axyz[3 * j + 2]);
    const double d = __dsqrt_rn(
        __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz)));
    inv = __ddiv_rn(1.0, d);
    a = 0.0;
    if (adjust) {
        const int li = light[i], lj = light[j];
        if (!pair_rule || (li + lj == 2 && li != 1)) {
            const double t = __dmul_rn(
                0.25, __dsub_rn(__dmul_rn(rad[j], irad[i]), __dmul_rn(rad[i], irad[j])));
            a = t < -0.5 ? -0.5 : (t > 0.5 ? 0.5 : t);
        }
    }
}

// The cell factor s of atom u against atom c at a point (distances du, dc) and ds = ds/dmu_uc,
// mu_uc = (du - dc) / R_uc, for the pair (i, j) = (max, min) of the two (hi: u is i) with
// 1/R_ij = inv and a_ij = a: Becke's s3 = p(p(p(nu))) / 2 of the size-adjusted
// nu = mu + a (1 - mu^2), mu = (d_i - d_j) / R_ij, with p(x) = (3 - x^2) x / 2 (linus-grid's
// becke_s, the same formula and order); u's factor is 0.5 - s3 when it is i, 0.5 + s3 when it is
// j, and ds/dmu_uc = -ds3/dmu_ij either way.
__device__ __forceinline__ void xg_becke_sd(double du, double dc, double inv, double a, bool hi,
    double &s, double &ds)
{
    const double mu = ((hi ? du : dc) - (hi ? dc : du)) * inv;
    const double nu = mu + a * (1.0 - mu * mu);
    const double dnu = 1.0 - 2.0 * a * mu;
    const double s1 = (3.0 - nu * nu) * nu * 0.5;
    const double s2 = (3.0 - s1 * s1) * s1 * 0.5;
    const double s3 = ((3.0 - s2 * s2) * s2 * 0.5) * 0.5;
    ds = -0.5 * (1.5 * (1.0 - s2 * s2)) * (1.5 * (1.0 - s1 * s1)) * (1.5 * (1.0 - nu * nu)) * dnu;
    s = hi ? 0.5 - s3 : 0.5 + s3;
}

// The warp's sum of v (lane 0 holds it; a fixed tree).
__device__ __forceinline__ double xg_warp_sum(double v)
{
    for (int o = LINUS_WARP_SIZE / 2; o > 0; o >>= 1) v += linus_shfl_down(v, o);
    return v;
}

// The weight derivatives with the atoms screened per group of points: O(natom) work per atom
// kept at a point. Tiles of W points (one block per tile, W = LINUS_WARP_SIZE, lane p = point p
// throughout; the points in the order perm, spatially compact tiles), each split into G = W / T
// groups of T consecutive points (lanes). Per tile: the
// distances of every atom (dt[c W + p], the block's scratch); per point its nearest atom m and
// l = P_m (the warps' partial products); per atom b and point an upper bound of P_b, the product
// of b's factors against the kn atoms nearest m (nbr; the factors are in [0, 1]); b is kept for a
// point with f != 0 when the bound reaches (eps l)^(8/7) (always the point's owner and nearest
// atom), and each group's list U_g holds the atoms kept for one of its points (index order). A
// part of a pair term, C_b L_bc with C_b = P_b (cf0 + [b = A] cf1) and L_bc = d ln s_bc / dmu_bc,
// is at most |cf0| K P_b^(7/8) (|ds/dmu| <= K s^(7/8), docs/internal/h2/xc.md) for b other than
// the owner, and |cf0| <= |f vol| / Z <= |f vol| / P_m: a dropped atom's parts are below
// K eps |f vol| (with `screen` off every atom is kept). With
// L_uc (each pair's terms split into its two atoms' parts), per group and atom u of its list (the
// warps sharing out the lists' positions j, each group of a warp taking its own list's j-th
// atom):
// - pass P, over every other atom c in index order: P_u = prod_c s_uc (the partition's product:
//   the same factors in the same order), alpha_u = sum_c L_uc / R_uc and beta_u = -sum_c L_uc (d_u - d_c) / R_uc^3
//   (R_u - R_c);
// - per point Z = sum_{U_g} P_u, then C_u, u's own terms v_u = C_u alpha_u u_u (to u and minus to
//   the owner) and C_u beta_u (to u): per group and j the group's sums (gu, the block's scratch),
//   added to the atoms by one warp in (group, j) order (a list's atoms are distinct, but one
//   atom is in several groups' lists);
// - pass B, per atom c (every atom; the warps sharing them out), over the groups' lists in
//   step: the partner's terms G = C_u L_uc, -G / R_uc u_c (to c and minus to the owner) and
//   G (d_u - d_c) / R_uc^3 (R_u - R_c) (to c).
// The pair data (1/R and a) come from xg_pair, a chunk per group at a time (W pairs of its atom in
// pass P, G per lane; T pairs in pass B, one per lane) staged in shared memory and read
// group-uniformly. Per block the atoms' sums (ga = gsc's block part, 3 natom doubles; each atom's
// written by one thread at a time: c by its warp in pass B, u and the owners by warp 0) over its
// tiles in a fixed order, added to the fixed-point accumulator at the end: bitwise run to run.
// Scratch per block: dsc n W doubles, usc 5 n W doubles (P then C, alpha, beta) and 3 G n (gu),
// msc n masks (64 bits: the points keeping each atom), isc G n ints (the lists). The steps shared
// with the partition's tiled kernel are tile.cuh's. stats (when not null): [0] +=
// |U_g| per group, [1] max |U_g|, [2] += groups, [3] += |U_g| x points, [4] += the atoms kept for
// each point itself (with f != 0).
// Shared memory: (4 nw + 4) W + 2 G (W + 1) nw doubles, (2 nw + 2) W + G ints (nw warps per
// block). 256 threads per block, two blocks resident per multiprocessor (the launcher's count).
extern "C" __global__ void __launch_bounds__(256, 2) xg_becke_tiled(long long np, int n, int kn,
    double eps, int screen,
    int T, const unsigned int *__restrict__ perm, const double *__restrict__ px,
    const double *__restrict__ py, const double *__restrict__ pz, const int *__restrict__ owner,
    const double *__restrict__ vol, const double *__restrict__ f, int with_tp,
    const double *__restrict__ tp, const double *__restrict__ axyz,
    const double *__restrict__ rad, const double *__restrict__ irad,
    const int *__restrict__ light, int adjust, int pair_rule, const int *__restrict__ nbr,
    double *__restrict__ dsc, double *__restrict__ usc, unsigned long long *__restrict__ msc,
    int *__restrict__ isc, double *__restrict__ gsc, unsigned long long *acc, long long nacc,
    unsigned long long *stats)
{
    extern __shared__ double xbt_smem[];
    const int W = LINUS_WARP_SIZE;
    const int lane = threadIdx.x % W;
    const int w = threadIdx.x / W;
    const int nw = blockDim.x / W;
    const int G = W / T;
    const int grp = lane / T, gi = lane % T;
    const int SW = W + 1;  // a staging row's stride (the groups' rows in distinct banks)
    const unsigned long long gmask = T == 64 ? ~0ull : ((1ull << T) - 1ull);
    double *wd = xbt_smem;
    double *os = wd + nw * W;
    double *pl = os + 3 * nw * W;
    double *cf = pl + W;
    double *pown = cf + 2 * W;
    double *st = pown + W + (long long)w * 2 * G * SW;
    int *wi = (int *)(pown + W + (long long)nw * 2 * G * SW);
    int *pm = wi + nw * W;
    int *pow_ = pm + W;
    int *ucnt = pow_ + W;
    int *su = ucnt + G + w * G * T;
    // the group's staging rows: 1/R and a
    double *sti = st + grp * SW, *sta = st + (G + grp) * SW;
    int *sug = su + grp * T;
    const long long nW = (long long)n * W;
    double *dt = dsc + (long long)blockIdx.x * nW;
    double *ut = usc + (long long)blockIdx.x * (5 * nW + 3LL * G * n);
    double *gu = ut + 5 * nW;
    unsigned long long *msk = msc + (long long)blockIdx.x * n;
    int *ul = isc + (long long)blockIdx.x * G * n;  // the groups' lists, n each
    double *ga = gsc + (long long)blockIdx.x * 3 * n;
    for (int i = threadIdx.x; i < 3 * n; i += blockDim.x) ga[i] = 0.0;
    unsigned long long ssum = 0, smax = 0, sgrp = 0, spts = 0, sown = 0;
    for (long long t0 = (long long)blockIdx.x * W; t0 < np; t0 += (long long)gridDim.x * W) {
        const int npt = np - t0 < W ? (int)(np - t0) : W;
        const bool live = lane < npt;
        // the point of this lane (the last one repeated past the tile's end)
        const long long k = perm[t0 + (live ? lane : npt - 1)];
        const double qx = px[k], qy = py[k], qz = pz[k];
        const double fk = live ? f[k] : 0.0;
        const int own = owner[k];
        const bool act = live && fk != 0.0;
        // distances and the warps' nearest atoms
        tile_distances(n, w, nw, lane, qx, qy, qz, axyz, dt, wd, wi);
        __syncthreads();
        if (w == 0) {
            pm[lane] = tile_nearest(nw, lane, wd, wi);
            pow_[lane] = own;
        }
        __syncthreads();
        const int m = pm[lane];
        // the warps' partial products of m's factors
        {
            const double dm = dt[(long long)m * W + lane];
            double l = 1.0;
            for (int c = w; c < n; c += nw)
                if (c != m) {
                    double inv, a, s, ds;
                    xg_pair(m > c ? m : c, m > c ? c : m, axyz, rad, irad, light, adjust, pair_rule,
                        inv, a);
                    xg_becke_sd(dm, dt[(long long)c * W + lane], inv, a, m > c, s, ds);
                    l *= s;
                }
            wd[w * W + lane] = l;
        }
        __syncthreads();
        if (w == 0) {
            double l = wd[lane];
            for (int v = 1; v < nw; ++v) l *= wd[v * W + lane];
            pl[lane] = l;
        }
        __syncthreads();
        const double thr = pow(eps * pl[lane], 8.0 / 7.0);
        // the bounds, the warps sharing out the atoms: each atom's mask of the points keeping it
        for (int b = w; b < n; b += nw) {
            bool keep = act && (b == own || b == m || !screen);
            if (act && !keep) {
                const double db = dt[(long long)b * W + lane];
                double pr = 1.0;
                keep = true;
                for (int q = 0; q < kn; ++q) {
                    const int c = nbr[m * kn + q];
                    if (c == b) continue;
                    double inv, a, s, ds;
                    xg_pair(b > c ? b : c, b > c ? c : b, axyz, rad, irad, light, adjust, pair_rule,
                        inv, a);
                    xg_becke_sd(db, dt[(long long)c * W + lane], inv, a, b > c, s, ds);
                    pr *= s;
                    if (pr < thr) {
                        keep = false;
                        break;
                    }
                }
            }
            const unsigned long long bal = linus_ballot(keep);
            if (lane == 0) msk[b] = bal;
            sown += keep;
        }
        __syncthreads();
        // the groups' lists in index order (warp 0)
        if (w == 0)
            for (int g = 0; g < G; ++g) {
                const int cnt = tile_list(n, lane, msk, g * T, gmask, ul + (long long)g * n);
                if (lane == 0) ucnt[g] = cnt;
            }
        __syncthreads();
        int cmax = 0;
        for (int g = 0; g < G; ++g) cmax = ucnt[g] > cmax ? ucnt[g] : cmax;
        const int cnt = ucnt[grp];
        const int *ulg = ul + (long long)grp * n;
        // pass P: per position j of the lists, each group's atom: its product and the sums of its
        // own terms over every atom
        for (int j = w; j < cmax; j += nw) {
            const bool has = j < cnt;
            const int u = has ? ulg[j] : -1;
            const double du = has ? dt[(long long)u * W + lane] : 0.0;
            const double rx = has ? axyz[3 * u] : 0.0, ry = has ? axyz[3 * u + 1] : 0.0,
                         rz = has ? axyz[3 * u + 2] : 0.0;
            double pu = 1.0, al = 0.0, b0 = 0.0, b1 = 0.0, b2 = 0.0;
            for (int c0 = 0; c0 < n; c0 += W) {
                if (has)
                    for (int r = gi; r < W; r += T) {
                        const int c = c0 + r;
                        if (c < n && c != u) {
                            double inv, a;
                            xg_pair(u > c ? u : c, u > c ? c : u, axyz, rad, irad, light, adjust,
                                pair_rule, inv, a);
                            sti[r] = inv;
                            sta[r] = a;
                        }
                    }
                linus_syncwarp();
                const int kk = n - c0 < W ? n - c0 : W;
                if (has)
                    for (int q = 0; q < kk; ++q) {
                        const int c = c0 + q;
                        if (c == u) continue;
                        const double inv = sti[q];
                        const double dc = dt[(long long)c * W + lane];
                        double s, ds;
                        xg_becke_sd(du, dc, inv, sta[q], u > c, s, ds);
                        pu *= s;
                        const double lq = s > 0.0 ? ds / s : 0.0;
                        al += lq * inv;
                        const double tt = lq * (du - dc) * (inv * inv * inv);
                        b0 -= tt * (rx - axyz[3 * c]);
                        b1 -= tt * (ry - axyz[3 * c + 1]);
                        b2 -= tt * (rz - axyz[3 * c + 2]);
                    }
                linus_syncwarp();
            }
            if (has) {
                ut[(long long)j * W + lane] = pu;
                ut[nW + (long long)j * W + lane] = al;
                ut[2 * nW + (long long)j * W + lane] = b0;
                ut[3 * nW + (long long)j * W + lane] = b1;
                ut[4 * nW + (long long)j * W + lane] = b2;
                if (u == own) pown[lane] = pu;
            }
        }
        __syncthreads();
        // per point Z and the coefficients
        if (w == 0) {
            double z = 0.0;
            for (int j = 0; j < cnt; ++j) z += ut[(long long)j * W + lane];
            const double pa = pown[lane];
            double c0 = 0.0, c1 = 0.0;
            if (act && pa != 0.0 && z != 0.0) {
                const double iz = 1.0 / z;
                c0 = -fk * vol[k] * pa * iz * iz;
                c1 = fk * vol[k] * iz;
            }
            cf[lane] = c0;
            cf[W + lane] = c1;
        }
        __syncthreads();
        double o0 = 0.0, o1 = 0.0, o2 = 0.0;
        // u's own terms: the groups' sums into gu
        {
            const double c0 = cf[lane], c1 = cf[W + lane];
            for (int j = w; j < cmax; j += nw) {
                const bool has = j < cnt;
                double v0 = 0.0, v1 = 0.0, v2 = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0;
                if (has) {
                    const int u = ulg[j];
                    const double cu = ut[(long long)j * W + lane] * (c0 + (u == own ? c1 : 0.0));
                    ut[(long long)j * W + lane] = cu;
                    const double du = dt[(long long)u * W + lane];
                    const double iv = du > 0.0 ? 1.0 / du : 0.0;
                    const double a = cu * ut[nW + (long long)j * W + lane];
                    v0 = a * ((axyz[3 * u] - qx) * iv);
                    v1 = a * ((axyz[3 * u + 1] - qy) * iv);
                    v2 = a * ((axyz[3 * u + 2] - qz) * iv);
                    g0 = v0 + cu * ut[2 * nW + (long long)j * W + lane];
                    g1 = v1 + cu * ut[3 * nW + (long long)j * W + lane];
                    g2 = v2 + cu * ut[4 * nW + (long long)j * W + lane];
                }
                o0 -= v0;
                o1 -= v1;
                o2 -= v2;
                for (int o = T / 2; o > 0; o >>= 1) {
                    g0 += linus_shfl_xor(g0, o);
                    g1 += linus_shfl_xor(g1, o);
                    g2 += linus_shfl_xor(g2, o);
                }
                if (has && gi == 0) {
                    double *e = gu + 3 * ((long long)grp * n + j);
                    e[0] = g0;
                    e[1] = g1;
                    e[2] = g2;
                }
            }
        }
        __syncthreads();
        // the groups' sums to their atoms in (group, position) order (a list's atoms distinct)
        if (w == 0)
            for (int g = 0; g < G; ++g) {
                const int cg = ucnt[g];
                for (int j = lane; j < cg; j += W) {
                    const int u = ul[(long long)g * n + j];
                    const double *e = gu + 3 * ((long long)g * n + j);
                    ga[3 * u] += e[0];
                    ga[3 * u + 1] += e[1];
                    ga[3 * u + 2] += e[2];
                }
                linus_syncwarp();
            }
        __syncthreads();
        // pass B: per atom, the terms of its partners' parts over the groups' lists
        if (cmax > 0)
            for (int c = w; c < n; c += nw) {
                const double dc = dt[(long long)c * W + lane];
                const double rx = axyz[3 * c], ry = axyz[3 * c + 1], rz = axyz[3 * c + 2];
                double ws = 0.0, e0 = 0.0, e1 = 0.0, e2 = 0.0;
                for (int j0 = 0; j0 < cmax; j0 += T) {
                    {
                        const int j = j0 + gi;
                        const int u = j < cnt ? ulg[j] : -1;
                        sug[gi] = u;
                        if (u >= 0 && u != c) {
                            double inv, a;
                            xg_pair(u > c ? u : c, u > c ? c : u, axyz, rad, irad, light, adjust,
                                pair_rule, inv, a);
                            sti[gi] = inv;
                            sta[gi] = a;
                        }
                    }
                    linus_syncwarp();
                    for (int q = 0; q < T; ++q) {
                        const int u = sug[q];
                        if (u < 0 || u == c) continue;
                        const double inv = sti[q];
                        const double du = dt[(long long)u * W + lane];
                        double s, ds;
                        xg_becke_sd(du, dc, inv, sta[q], u > c, s, ds);
                        const double g =
                            ut[(long long)(j0 + q) * W + lane] * (s > 0.0 ? ds / s : 0.0);
                        ws += g * inv;
                        const double tt = g * (du - dc) * (inv * inv * inv);
                        e0 += tt * (axyz[3 * u] - rx);
                        e1 += tt * (axyz[3 * u + 1] - ry);
                        e2 += tt * (axyz[3 * u + 2] - rz);
                    }
                    linus_syncwarp();
                }
                const double iv = dc > 0.0 ? 1.0 / dc : 0.0;
                const double v0 = -ws * ((rx - qx) * iv);
                const double v1 = -ws * ((ry - qy) * iv);
                const double v2 = -ws * ((rz - qz) * iv);
                o0 -= v0;
                o1 -= v1;
                o2 -= v2;
                const double g0 = xg_warp_sum(v0 + e0);
                const double g1 = xg_warp_sum(v1 + e1);
                const double g2 = xg_warp_sum(v2 + e2);
                if (lane == 0) {
                    ga[3 * c] += g0;
                    ga[3 * c + 1] += g1;
                    ga[3 * c + 2] += g2;
                }
            }
        // the owners: minus the u terms of every atom, and the point motion
        os[(0 * nw + w) * W + lane] = o0;
        os[(1 * nw + w) * W + lane] = o1;
        os[(2 * nw + w) * W + lane] = o2;
        __syncthreads();
        if (w == 0) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int v = 0; v < nw; ++v) {
                s0 += os[(0 * nw + v) * W + lane];
                s1 += os[(1 * nw + v) * W + lane];
                s2 += os[(2 * nw + v) * W + lane];
            }
            if (live && with_tp) {
                s0 += tp[3 * k];
                s1 += tp[3 * k + 1];
                s2 += tp[3 * k + 2];
            }
            os[lane] = s0;
            os[W + lane] = s1;
            os[2 * W + lane] = s2;
            linus_syncwarp();
            if (lane == 0) {
                for (int p = 0; p < npt; ++p) {
                    const int a = pow_[p];
                    ga[3 * a] += os[p];
                    ga[3 * a + 1] += os[W + p];
                    ga[3 * a + 2] += os[2 * W + p];
                }
                for (int g = 0; g < G; ++g) {
                    const int cg = ucnt[g];
                    const int pg = npt - g * T < 0 ? 0 : (npt - g * T < T ? npt - g * T : T);
                    ssum += cg;
                    smax = smax > (unsigned long long)cg ? smax : (unsigned long long)cg;
                    sgrp += pg > 0;
                    spts += (unsigned long long)cg * pg;
                }
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < 3 * n; i += blockDim.x)
        if (ga[i] != 0.0) det_add(acc, nacc, i, ga[i]);
    if (stats) {
        if (sown) atomicAdd(stats + 4, sown);
        if (threadIdx.x == 0 && sgrp) {
            atomicAdd(stats, ssum);
            atomicMax(stats + 1, smax);
            atomicAdd(stats + 2, sgrp);
            atomicAdd(stats + 3, spts);
        }
    }
}
