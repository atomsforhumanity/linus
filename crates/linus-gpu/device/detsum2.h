// The two-word fixed-point accumulator of the integral-direct exchange (src/direct/exchange.rs);
// its host halves and format: src/detsum.rs (split2, value2, words2, MAX_ADDITIONS2). Two 64-bit
// integer words per element and a poison flag, deterministic in any order of the additions.
//
// A value v is split exactly into h 2^-20 + r, h = rint(v 2^20), |r| <= 2^-21, and r is rounded
// to l = rint(r 2^56). The words H = sum h and L = sum l are added with 64-bit integer atomics
// (exact and associative modulo 2^64), and the element is (H 2^36 + L) 2^-56. Most exchange
// contributions are below 2^-21 (h = 0), so an addition is usually one atomic; detsum's split
// (three words, bit-identical to the CPU's accumulator) is three. Resolution: 2^-56 (1.4e-17) per
// addition. Range: |element| < 2^42 (H), and L holds 2^28 - 1 additions to one element
// (|l| <= 2^35), which the engine checks at setup against its largest possible count.
//
// A value that is NaN or beyond 2^42 sets the flag word acc[2 n]: every element then reads NaN.
// Layout: H of element i at acc[i], L at acc[n + i], the flag at acc[2 n]. Profiling (DK_COUNT,
// the exchange's Profile::Additions kernels): dk_add also counts its additions to element i at
// acc[2 n + 1 + i], the measure of the setup's headroom bound.

#ifndef LINUS_DIRECT_ACC_H
#define LINUS_DIRECT_ACC_H

__device__ __forceinline__ void dk_add(unsigned long long *acc, long long n, long long i, double v)
{
    if (!(fabs(v) < 4398046511104.0)) {                     // 2^42; NaN compares false
        atomicOr(acc + 2 * n, 1ull);
        return;
    }
#ifdef DK_COUNT
    atomicAdd(acc + 2 * n + 1 + i, 1ull);
#endif
    const double hs = rint(v * 1048576.0);                   // 2^20
    const double r = fma(-hs, 9.5367431640625e-07, v);        // v - h 2^-20, exact
    const long long h = (long long)hs;
    const long long l = (long long)rint(r * 72057594037927936.0);    // 2^56
    if (h != 0) atomicAdd(acc + i, (unsigned long long)h);
    if (l != 0) atomicAdd(acc + n + i, (unsigned long long)l);
}

// The value v of a warp's lane added to element i, the lanes of each run of equal i (consecutive
// lanes; a run starts where i differs from the previous lane's) summed first in a fixed tree order
// (a segmented scan by shuffles) and added once by the run's last lane. Every lane of the warp
// calls it (convergent); a lane with nothing to add passes 0. Deterministic as dk_add is: the
// merged sums depend only on the lanes' values and order, and the words on their sums alone.
__device__ __forceinline__ void dk_put(unsigned long long *acc, long long n, long long i, double v)
{
    const int lane = threadIdx.x % LINUS_WARP_SIZE;
    const long long iprev = linus_shfl(i, lane > 0 ? lane - 1 : lane);
    const unsigned long long heads = linus_ballot(lane == 0 || iprev != i);
    const unsigned long long upto = lane + 1 >= 64 ? ~0ull : (1ull << (lane + 1)) - 1ull;
    const int seg = __popcll(heads & upto);
    for (int s = 1; s < LINUS_WARP_SIZE; s <<= 1) {
        const int src = lane >= s ? lane - s : lane;
        const double vu = linus_shfl(v, src);
        const int su = linus_shfl(seg, src);
        if (lane >= s && su == seg) v += vu;
    }
    const int snext = linus_shfl(seg, lane + 1 < LINUS_WARP_SIZE ? lane + 1 : lane);
    if ((lane + 1 == LINUS_WARP_SIZE || snext != seg) && v != 0.0) dk_add(acc, n, i, v);
}

// The value of element i: (H 2^36 + L) 2^-56 with one rounding of each part (the same words give
// the same bits); NaN once the flag is set.
__device__ __forceinline__ double dk_value(const unsigned long long *acc, long long n, long long i)
{
    if (acc[2 * n] != 0ull) return nan("");
    return (double)(long long)acc[i] * 9.5367431640625e-07
        + (double)(long long)acc[n + i] * 1.3877787807814457e-17;  // 2^-20, 2^-56
}

#endif
