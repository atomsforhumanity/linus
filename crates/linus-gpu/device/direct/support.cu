// The support kernels of the integral-direct J/K (src/direct/): the J-engine's ket bounds, the
// exchange's density screen, its symmetrized result and its profile's most additions per element.
// One writer per output (the profile's maximum by atomics). Needs detsum2.h.

// kb[i] = sum_u |h[i nh + u]| nrm[i nh + u]: the Cauchy-Schwarz bound of ket primitive i's
// Hermite density (nrm: the Coulomb norms ||Lambda_u|| of its Hermite functions); 1e300 (above
// any bound) for a NaN density, so that the J-engine computes the ket's terms and J reads NaN
extern "C" __global__ void jeng_ket_bound(long long n, int nh, const double *__restrict__ h,
    const double *__restrict__ nrm, double *__restrict__ kb)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = 0.0;
    for (int u = 0; u < nh; ++u) s = fma(fabs(h[i * nh + u]), nrm[i * nh + u], s);
    kb[i] = s == s ? s : 1e300;
}

// dmax[x ns + y] = max |D| over the shell block (x, y) (rows of shell x, columns of shell y);
// 1e300 (above any bound) when the block holds a NaN, so that no quartet is screened away and the
// exchange reads NaN (as linus-ints' JkPlan returns NaN matrices for a non-finite density)
extern "C" __global__ void dk_shell_max(long long ns, const int *__restrict__ ao,
    const int *__restrict__ nf, const double *__restrict__ dens, long long nbf,
    double *__restrict__ dmax)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ns * ns) return;
    const long long x = e / ns, y = e - x * ns;
    const long long x0 = ao[x], y0 = ao[y];
    double m = 0.0;
    bool bad = false;
    for (int u = 0; u < nf[x]; ++u)
        for (int v = 0; v < nf[y]; ++v) {
            const double d = dens[(x0 + u) * nbf + y0 + v];
            bad |= d != d;
            m = fmax(m, fabs(d));
        }
    dmax[e] = bad ? 1e300 : m;
}

// k[x nbf + y] = scale (A[x nbf + y] + A[y nbf + x]): the exchange matrix from the fixed-point
// accumulator A of the quartets' digestion (src/direct/exchange.rs), NaN once A is poisoned
extern "C" __global__ void dk_symmetrize(long long nbf, const unsigned long long *__restrict__ acc,
    double scale, double *__restrict__ k)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long n2 = nbf * nbf;
    if (e >= n2) return;
    const long long x = e / nbf, y = e - x * nbf;
    k[e] = scale * (dk_value(acc, n2, e) + dk_value(acc, n2, y * nbf + x));
}

// out[i] = a[i] + b[i] over n elements: the total density of two spin channels (the integral-direct
// J/K's one J of an open shell)
extern "C" __global__ void dk_sum2(long long n, const double *__restrict__ a,
    const double *__restrict__ b, double *__restrict__ out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

// Profiling (DK_COUNT): the most additions to one element of the exchange's accumulator in the
// last launch, from the counts dk_add keeps after the flag word (acc[2 n + 1 + i]), into *most;
// the counts are zeroed for the next launch
extern "C" __global__ void dk_count_max(long long n, unsigned long long *__restrict__ acc,
    unsigned long long *__restrict__ most)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long *c = acc + 2 * n + 1 + i;
    if (*c != 0ull) {
        atomicMax(most, *c);
        *c = 0ull;
    }
}
