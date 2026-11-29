// The steps shared by linus-gpu's kernels over tiles of a warp's width of grid points, lane p =
// point p (xc/partition.cu's grid_partition_tiled, grad/xc.cu's xg_becke_tiled): pasted in front of
// both modules' sources (src/xc/partition.rs, src/grad/xc.rs). Each module compiles them with its
// own flags (the partition's without contraction).

#ifndef LINUS_TILE_CUH
#define LINUS_TILE_CUH

// Warp w of nw: the distances of the atoms c = w, w + nw, ... to the lane's point (px, py, pz) into
// dt[c W + lane], and the nearest of them (the first index on ties) into wd[w W + lane] and
// wi[w W + lane] (n when the warp has no atom).
__device__ __forceinline__ void tile_distances(int n, int w, int nw, int lane, double px, double py,
    double pz, const double *__restrict__ axyz, double *__restrict__ dt, double *wd, int *wi)
{
    const int W = LINUS_WARP_SIZE;
    double best = 1e300;
    int bi = n;
    for (int c = w; c < n; c += nw) {
        const double dx = px - axyz[3 * c];
        const double dy = py - axyz[3 * c + 1];
        const double dz = pz - axyz[3 * c + 2];
        const double dc = sqrt(dx * dx + dy * dy + dz * dz);
        dt[(long long)c * W + lane] = dc;
        if (dc < best) {
            best = dc;
            bi = c;
        }
    }
    wd[w * W + lane] = best;
    wi[w * W + lane] = bi;
}

// The lane's point's nearest atom over tile_distances' minima of nw warps (the first index on
// ties).
__device__ __forceinline__ int tile_nearest(int nw, int lane, const double *wd, const int *wi)
{
    const int W = LINUS_WARP_SIZE;
    double best = wd[lane];
    int bi = wi[lane];
    for (int v = 1; v < nw; ++v) {
        const double b2 = wd[v * W + lane];
        const int i2 = wi[v * W + lane];
        if (b2 < best || (b2 == best && i2 < bi)) {
            best = b2;
            bi = i2;
        }
    }
    return bi;
}

// One warp: the atoms c < n whose mask of points (mask[c], a ballot of the lanes keeping c) has a
// bit in (mask[c] >> shift) & sel, in index order, into out; their count.
template <class T>
__device__ __forceinline__ int tile_list(int n, int lane, const unsigned long long *mask, int shift,
    unsigned long long sel, T *out)
{
    const int W = LINUS_WARP_SIZE;
    const unsigned long long below = (1ull << lane) - 1ull;
    int cnt = 0;
    for (int base = 0; base < n; base += W) {
        const int c = base + lane;
        const bool in = c < n && ((mask[c] >> shift) & sel) != 0ull;
        const unsigned long long bal = linus_ballot(in);
        if (in) out[cnt + __popcll(bal & below)] = (T)c;
        cnt += __popcll(bal);
    }
    return cnt;
}

#endif
