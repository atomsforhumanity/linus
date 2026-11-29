# linus-gpu

GPU kernels and engines for linus. The `linus` crate's `gpu` feature wraps them behind its
builder traits (`backend: "gpu"`; [docs/gpu.md](../../docs/gpu.md)); the API of this crate is
unstable (`publish = false`).

The engines are the device counterparts of linus's CPU builders, with plain host matrices at
their boundary; linus wraps them behind its own traits (`JkBuilder`, `XcPotential`,
`ResponseJk`, `ResponseKernel`, and its gradient dispatch):

- `df::GpuDfJk`: density-fitted J and K, the same screened tensor and results as linus's CPU
  `DfJk` (to round-off), the tensor on the device or streamed from pinned host memory, K
  optionally in FP64 emulation on INT8 tensor cores: our Ozaki scheme (`emu`, the tensor
  sliced once) or cuBLAS's fixed-mantissa emulation. Range-separated hybrids
  (`set_exchange_operator`): the CPU's wK exchange with a second tensor B^omega of the erf
  operator. Both tensors are set up on the device (`eri3c` integrals, the fit in FP64 or,
  `DfFit::Ozaki`, on INT8 tensor cores at FP64 quality).
- `xc::GpuXc`: the XC energy and potential on linus's grid, closed and open shells, LDA, GGA
  and meta-GGA (the functional's derivatives on the device: libxc's own Maple code compiled by
  NVRTC, `xc::devfunc`; libxc on the host for the functionals without device code).
- `grad::df::GpuDfGrad`: the density-fitted two-electron gradient (J, a global hybrid's K and
  a range-separated hybrid's wK exchange, closed and open shells) of linus's CPU
  `df_gradient`, from the device three-center integrals and their derivatives (`eri3c`,
  Coulomb and erf, Gamma contracted inside the derivative kernels); the two-center metric term
  on the host.
- `jdirect::GpuDfJDirect`: density-fitted J without a stored three-index tensor, the
  memory-lean J of large molecules (pure functionals, the J of `rij_cgk`): per build by J-engine
  contractions or from recomputed three-center integrals.
- `direct::GpuDirectJk` and the device loop's `direct::DirectJkTerm`: the integral-direct J and
  K of `jk: exact`, linus-jk's `FastJk` over linus-ints' `JkPlan` (its pairs and quartet rule,
  with the GPU's own primitive cut), with its incremental builds on difference densities; and
  their gradient, `direct::GpuDirectGrad` (linus-ints' four-center derivative contractions).
- `gridk::GpuGridK`: the per-build part of `rij_cgk`'s compensated grid-based exchange
  (linus-jk's `gridk`): the potential integrals on the grid and the two GEMMs around them.
- `grad::xc::GpuXcGrad`: the XC gradient of linus's `XcIntegrator::gradient` (LDA, GGA,
  meta-GGA), with the grid response; Becke weight derivatives on the device.
- `hess::df::GpuDfHess`: the density-fitted two-electron terms of an analytic Hessian, linus's
  CPU `df_hessian_2e` (global and range-separated exchange, closed and open shells): the
  derivative Fock matrices F^x C of the CPHF right-hand sides for every perturbation, the RI
  cross terms of the second derivative, and the second-derivative integrals (three-center from
  the generated second-derivative kernels with a Gamma epilogue, two-center contracted on the
  host); derivative integrals per auxiliary atom block, H stored on the device, the exchange's
  cross term as the Gram of L^-1 R.
- `hess::xc::GpuXcHess`: the explicit XC terms of an analytic Hessian, linus's CPU
  `XcIntegrator::hessian_terms` and `grid_terms` (LDA, GGA and meta-GGA, closed and open
  shells): the XC potential's derivatives times the occupied orbitals, the XC energy's second
  derivative and the grid response, in one pass over the per-batch layout of the XC engines.
- `pcm::GpuPcmInts` and `pcm::solver::GpuPcmSolver`: an implicit solvent's surface terms, the
  device counterparts of linus-ints' `SurfacePlan` and linus's `PcmOperator`: the potential of a
  density at the cavity's points and the charges' potential matrix (one pass each, or fused),
  the gradient's integral derivatives (shell centres and points), from generated kernels
  (Gaussian or point charges); the dense charge solve with K factored by cuSOLVER (Cholesky for
  C-PCM/COSMO, LU for IEF-PCM/SS(V)PE).
- `response::df::GpuDfResponse` and `response::xc::GpuXcKernel`: the CPHF/CPKS products of
  Hessians and polarizabilities (linus's `ResponseJk` and `XcIntegrator::kernel_contract_occ`)
  on those engines' tensor and grid: the projected J/K of factored first-order densities for
  all perturbations at once (global and range-separated exchange; FP64, Ozaki- or
  cuBLAS-emulated FP64 or single-precision exchange GEMMs; the exchange on a stored
  (n o) x (n o) operator when the products pay for it and it fits: `KOperator`), and the XC
  kernel contraction (closed and open shells, LDA, GGA and meta-GGA; FP64 or FP32 per batch).

All are deterministic run to run on a device.

## Building

Everything that touches a device is behind the `gpu` feature, which is off by default. A
CPU-only build never needs CUDA, and it still compiles the kernel source generators, the test
harness and the deterministic-sum format.

With the feature on, CUDA is still not needed at build time. The device layer (cudarc) loads
the CUDA driver, NVRTC, cuBLAS and cuSOLVER from a CUDA 13 toolkit when a GPU is first opened.
A machine without them gets `GpuError::Unavailable` from `Gpu::new`, not a link error.

```bash
cargo test -p linus-gpu                       # generators and harness, no GPU needed
cargo test --profile test-fast -p linus-gpu --features gpu   # also every kernel against the CPU code
cargo test --profile test-fast -p linus-gpu --features gpu --test nvrtc   # every kernel module compiled by NVRTC, no GPU needed
LINUS_GPU_REQUIRED=1 cargo test --profile test-fast -p linus-gpu --features gpu   # fail instead of skipping without a GPU
```

## Layout

| Path | Content |
|---|---|
| `src/cuda/` | **The device layer**, the only code that calls the vendor runtime: `Gpu` (device, stream, memory, copies, run-time compilation, launch, event timing and marks), `DeviceBuf` and its element-typed addresses `DevPtr` (`buf.at(i)`: no call site spells an element size), `HostBuf` (page-locked host memory: an anonymous mapping registered with the driver; asynchronous copies), `StreamedStore` (host memory streamed through a ring of device staging buffers, in order on the compute stream or overlapped on a copy stream, every staging buffer's cross-stream uses ordered by fences inside the store; `stream.rs`), `Kernel`, `Launch`, `Arg`, `blas` (one cuBLAS handle in one FP64 arithmetic: GEMMs on typed operands `MatRef`/`MatMut` (one bounds check), generic over f64 and f32 (`GemmScalar`), single, strided-batched, raw-address and grouped, with today's entry point fixed per call shape; SYRK, TRSM; INT8 GEMMs with INT32 accumulation in `ozaki.rs`), `solver` (symmetric eigensolver, repeated eigendecompositions by plan: syevd, Xsyevd, syevj; Cholesky). A HIP backend would be a sibling module exporting the same items. A test fails if cudarc is used anywhere else. |
| `src/df/` | **DF-J/K engine** (`GpuDfJk`): the screened pair-major tensor (`DfLayout`), set up on the device: the integrals from `eri3c` (linus-ints' on the CPU where the kernels do not cover the basis), the fit a triangular solve with the metric's factor in FP64 or (`DfFit::Ozaki`) blocked with Ozaki-GEMM products and refined diagonal blocks; J by two passes over it, K per auxiliary block (native FP64: the shell panels, only the kept pairs multiplied, on H100/H200 by an FP64 tensor-core kernel reading the stored rows (`device/df/panel_mma.cu`, NVIDIA-only), elsewhere by cuBLAS on gathered panels; emulated: unpack, two GEMMs), device or host-streamed storage within a memory budget; range-separated exchange (wK) with B^omega from the device erf kernels. `KMath::Ozaki`: the tensor's scales computed once and, where they fit, its dense GEMM1 planes sliced once (else each block's digits gathered from the stored rows per build), K by Ozaki GEMMs. |
| `src/linalg/` | **The GEMM service** (`Gemm`): the engines' GEMMs, SYRKs and TRSMs, each call naming its arithmetic (linus-core's `Arith`: FP64, FP64 emulated with fixed bits, FP32); one cuBLAS handle per arithmetic prepared, configured once (no handle whose mode is hidden state). **The vector service** (`Blas1`, `device/blas1.cu`): scale (by a scalar or a diagonal) and axpby of up to three terms over the first n elements, in place or not, one definition for every engine; each operation's rounding is part of its definition (axpby: the first product rounded, each later term fused, so a caller fixes its rounding by the order of its terms). |
| `src/emu/` | **FP64 GEMMs emulated on INT8 tensor cores** (Ozaki scheme I, portable kernels): operands sliced into signed 8-bit digits with one power-of-two scale per vector (`Sliced`, `SlicedRef` views of a stored operand), each diagonal of the digit products summed exactly in INT32 (concatenated along k), one FP64 recombination in a fixed order; `gemm`, `syrk_lower`, `dgemm_at`. The INT8 GEMM itself is `Blas::gemm_i8` in `src/cuda/ozaki.rs`. |
| `src/xc/` | **XC engine** (`GpuXc`): per grid batch the functions the CPU integrator keeps (its value test, taken on the device once per geometry: `batched`), collocation straight into each batch's compressed values (one launch per (l, pure) class and chunk, `kernels::colloc::generate_batched`), densities and the potential by per-batch products in one batched launch per chunk (`kernels::vgemm`, cuBLAS's grouped GEMM, or `xmma` on sm_90's FP64 tensor cores), the functional on the device (`devfunc`: libxc's Maple-generated code of the functional's leaves from linus-xc's `device-sources`, its thresholds and mixing repeated per point, `--fmad=false`, checked against libxc at setup; libxc on the host otherwise), V_xc and E_xc in fixed point. `partition`: the grid's unscreened partition weights (Becke's, PySCF's grids) on the device, the host's bit for bit (linus-grid's `DevicePartition`). Block screening (one product per block, both density routes) remains as an option. FP32 variants (`XcMath`) for the precision study and linus's `precision.fp32: on`. `vv10`: VV10 nonlocal correlation (`GpuVv10`, `GpuVv10Grad`): the engine (and the XC gradient's) on the NLC grid as a GGA of the total density, the pair sums in place of libxc (active points compacted on the device, one thread per point over all points in a fixed order, FP64, double-float or FP32 pair arithmetic, `Vv10Math`), the explicit point derivatives joining the gradient's point-motion term; `GpuVv10Resp`: the per-perturbation pair sums of VV10's CPKS kernel and Hessian terms (linus's `xc::vv10_resp`), FP64 or double-float. |
| `src/grad/` | **Gradients**: `df` (`GpuDfGrad`: MO integrals by strided-batched GEMMs over dense blocks of whole first shells, the fit by triangular solves, the metric term's GEMM on the device and its two-center derivative integrals on the host, the six derivative planes stored and contracted here on FP64-rich cards (where their workspace fits), else Gamma contracted inside the eri3c derivative kernels; without exchange `df_j` instead: the rank-1 Gamma as Hermite densities of D and the fit, J-engine contractions over the eri3c records, nothing on the host, fixed-point atom sums), `xc` (`GpuXcGrad`: per-batch screening as the XC engine's, the density pass to first order with X = phi D kept for the contraction, collocation to second derivatives, the contraction per (batch, function) and (batch, point), the Becke weight derivatives per group of 8 points along a Morton curve: the atoms whose cell functions can matter at one of its points by a rigorous bound, each against every atom, O(N) per kept atom and point, no natom^2 tables (`xg_becke_tiled`; its tile steps shared with the partition's, `device/xc/tile.cuh`)). |
| `src/hess/` | **Hessian terms**: `df` (`GpuDfHess`): the MO pass over blocks of whole first shells (W = (mn\|P) C by strided-batched GEMMs, Z = V^-1 W, X), pass 1 over auxiliary atom blocks (derivative planes unpacked to the dense I^k[a][q][b], H = I C, gamma^x, J1, the K terms of F^x C), E^k and H~ = L^-1 H, pass 2 over sub-chunks (R~^x = L^-1 R^x for all perturbations, the Gram GEMM, sum_P W~_P R~^x_P, optionally in the Ozaki scheme), and the second derivatives (Gamma in the pair-row layout, `Eri3c::hessian` into a fixed-point (3N)^2 accumulator)); `xc` (`GpuXcHess`): the explicit XC terms of the CPU's `hessian_terms` and `grid_terms` in one pass over the XC engines' per-batch layout (third-order collocation, X for ten components, u, t and the E1 parts per point and local atom, the E terms by GEMMs and per-atom kernels, the G matrices per point owner, and one fused kernel for every potential slot of a batch: phi^T Y[t] with Y formed on the fly and each element added to its packed fixed-point V; the grid response with linus-grid's weight derivatives, any partition; V^x C and dV^y C by GEMMs at the end). |
| `src/jengine.rs` | **Density-fitted Coulomb terms in Hermite space** (`HermiteDf`): the J-engine contractions shared by the J-only DF gradient and the memory-lean DF-J, over the eri3c records; the generated `kernels::jengine_gen` (exact-degree variants for the auxiliary sides). |
| `src/direct/` | **Integral-direct J/K** (`jk: exact`; `DirectJkHost`, `GpuDirectJk`, the device loop's `DirectJkTerm`): J by the four-center Hermite J-engine (`coulomb.rs`: the ket pair primitives' Hermite densities against every bra pair primitive, on the PCM engine's pair packing and support kernels, Cauchy-Schwarz screening over Hermite functions), K by screened shell quartets (`exchange.rs`: a linus-ints `JkPlan`'s own pair layout and quartet rule, so the CPU's quartets, with the GPU's primitive cut; a scan by shell groups; the generated `kernels::directk_gen`; digestion into a two-word fixed-point accumulator, `device/detsum2.h`, K = A + A^T); s, p, d, f shells (`covers`), the Coulomb and attenuated operators; the SCF's incremental builds on difference densities; the gradient (the J-engine's derivative pass, `exchange_grad.rs`'s derivative quartets) for s, p, d, f shells (`covers_gradient`). |
| `src/kernels/directk_gen/` | The exchange kernels of the integral-direct J/K, one per shell class pair (bra class at or above the ket class), generated by `tools/intgen/intgen.py directk` (`cuda_directk.py`): the scan of a bra pair's kets by shell groups and their compaction, SHARK's E^T R E (straight-line, or the block form for (dd|dp), (dd|dd) and 20 f class pairs: the whole block on a batch of quartets, the R tensors in shared memory, in one of two geometries by the card's class: `rich` for FP64-rich cards, `lean` for the others, the same K bit for bit), the digestion into the exchange's fixed-point accumulator. |
| `src/kernels/directk_grad_gen/` | The exchange gradient's kernels, one per ordered shell class pair to (ff\|ff), generated by `tools/intgen/intgen.py directk_grad` (`cuda_directk_grad.py`): the scan of a bra pair's kets by shell groups with the CPU gradient's quartet test, McMurchie-Davidson one Hermite degree up on the bra contracted with the quartet's exchange density (straight-line, or the block form for the larger class pairs), the atoms' sums in fixed point; 1/r or, with `DK_ATTEN`, the attenuated operator. |
| `src/jdirect.rs`, `src/jdirect_hermite.rs` | **Density-fitted J without a stored tensor** (`GpuDfJDirect`; linus's `backend.df_j: "direct"`): per build the densities' rows, the fit (the metric's factor on the device) and J's rows, by the J-engine's contractions of Hermite densities (orbital l <= 3, auxiliary l <= 4; linus takes it on FP64-rich cards) or from the three-center integrals recomputed per batch of shell pairs. |
| `src/gridk/`, `src/kernels/gridk.rs` | **Compensated grid-based exchange** (`GpuGridK`, `rij_cgk`): per build Y = Xbar (D T) by one GEMM, the screening maxima per chunk and shell, Z = w V(Y) by the generated potential-integral kernels per class of shell pairs (`kernels::gridk`), G = Xbar^T Z; the host forms K. |
| `src/pcm/` | **PCM engine**: `PcmIntsHost` (pair records in each class's E patterns, per-degree primitive lists, the tables; no GPU) and `GpuPcmInts` (Hermite densities, the generated kernels over primitives x point chunks with fixed-order reductions, the matrix assembly, the gradient's atom sums in detsum); `solver` (`GpuPcmSolver`: S and D by element kernels, D A S by cuBLAS, K factored and solved by cuSOLVER). |
| `src/kernels/jengine_gen/` | The J-engine kernels, one per (bra accumulator degree, ket degree) and variant (`jeng`: orbital pairs on both sides, the integral-direct J; exact-degree bras and kets for the DF J terms' auxiliary sides), generated by `tools/intgen/intgen.py jengine` (`cuda_jengine.py`). |
| `src/kernels/pcm_gen/` | The PCM kernels, two per Hermite degree L = la + lb (potentials and charge accumulators, first derivatives), generated by `tools/intgen/intgen.py pcm` (`cuda_pcm.py`). |
| `src/response/` | **Response engines** for CPHF/CPKS. `df` (`GpuDfResponse`): Y = B C stored at setup, J by two GEMMs over it, K per auxiliary block of `GpuDfJk`'s tensor (one GEMM for all perturbations, then strided-batched contractions), wK exchange with a second tensor of the operator. `xc` (`GpuXcKernel`): the kernel's weighted second derivatives evaluated once at setup (linus-xc), then per block (FP64) or per batch (FP32) the perturbed densities and the contraction by GEMMs on `GpuXc`'s blocks or batches. |
| `src/scf/` | **Device-resident SCF loop** (`run_scf`): linus's CPU `scf::run_scf` on the device (orthogonalizer, Fock assembly, energy, orbital gradient, DIIS, level shift, diagonalization, densities; RHF/UHF/RKS/UKS), only scalars crossing PCIe per iteration. The Fock terms sit behind `FockTerms`: `DeviceTerms` (the DF-J/K, integral-direct J/K and XC engines; the loop's own incremental J/K builds) or `OnHost` (the CPU fallback). Its kernels: element-wise updates with the CPU's roundings and deterministic compensated reductions. |
| `src/kernels/` | One module per kernel family: a source generator (plain Rust that emits CUDA C++ specialized for one class of work, testable without a GPU) and the launcher. `colloc`: basis functions and derivatives on grid points, for a list of shells with output strides as arguments. `eri3c`: three-center Coulomb integrals of one shell class, McMurchie-Davidson as linus-ints. `vgemm`: variable-size batched FP64 GEMMs (a tile list over many small products of different shapes, one launch). |
| `src/eri3c.rs` | **Three-center integrals (mn\|P) and their first and second derivatives on the device**, for 1/r and erf(omega r)/r, for a basis, an auxiliary basis and a list of shell pairs with output rows (the row layout of a density-fitting tensor): host packing (`Eri3cHost`) and the builder (`Eri3c`, feature `gpu`) that fills any pair range, against every auxiliary shell or one block of them (`compute_block_op`, block-relative columns), contracts the first derivatives with a Gamma into a gradient (`gradient`) and the second ones into a Hessian (`hessian`). Every class with orbital l <= 4 and auxiliary l <= 6. |
| `src/kernels/eri3c_gen/` | The fused three-center kernels, one CUDA source per class and kind (integrals, first derivatives, second derivatives), generated by `tools/intgen/intgen.py cuda` with the schedule the tuner recorded (or the default), `operator.cuh`, the operator step of their Boys stage (1/r, or erf(omega r)/r with `ERI3C_ERF`), and `hessian.cuh`, the second derivatives' epilogue (the Hessian's centre blocks in fixed point); `src/kernels/eri3c_class.rs` derives the record shapes and tables from linus-ints and checks them against the generator's hash. |
| `src/df_deriv.rs`, `device/df/deriv.cu` | What the DF derivative engines share: one setup (`DerivSource`: builders, metric factor, row tables) and their common kernels (`DerivKernels`: a fitted block unpacked to its dense form, the gradient's way or the Hessian's, and Gamma). |
| `src/detsum.rs`, `device/detsum.h`, `device/detsum2.h` | Fixed-point accumulation on 64-bit integer atomics. `detsum.h`: bit-identical to the CPU accumulator (linus-num's `det::FixedAcc`) in any order. `detsum2.h`: the integral-direct exchange's two-word format (most additions one atomic; deterministic in any order, not the CPU's bits; resolution 2^-56 per addition, 2^28 - 1 additions to one element, which the exchange's setup checks), its host halves `split2`, `value2`, `words2` and `MAX_ADDITIONS2`. |
| `device/portable.h` | The few names that differ between CUDA and HIP. The host pastes it, with the device's warp size, in front of every kernel source. |
| `device/common.cuh` | Device functions several modules share (the packed lower-triangle index), pasted in front of the sources that use them (`kernels::registry::COMMON_H`). Kernels several engines launch are modules of their own instead (`blas1.cu`, `df/deriv.cu`), compiled once. |
| `device/<area>/*.cu`, `*.cuh` | **The hand-written kernel sources**, one file per module part (`df/jk.cu`, `xc/vv10.cu`, `emu/digits.cuh`, ...; `hess/xc_vslots.cu.in` is a template the XC Hessian instantiates four times), pulled in with `include_str!` by the engine that owns them. Each engine declares its modules once (`KernelModule`: name, assembled source, entry points) and `src/kernels/registry.rs` lists them all. Run-time generators (collocation, vgemm) and the offline-generated families (`eri3c_gen`, `pcm_gen`, `jengine_gen`, `directk_gen`, `directk_grad_gen`) keep their own sources. |
| `tests/nvrtc.rs` | Every module (the registry, every generated three-center and PCM class, the J-engine's kernels, the integral-direct exchange's and its gradient's class pairs for 1/r and the attenuated operator, the collocation kernels of every (l, pure) and order, vgemm, the device functionals) compiled by NVRTC for sm_90 and sm_120 without a GPU, each declared entry point checked in the image; CI runs it with NVRTC from the pip wheel. `LINUS_KERNEL_MANIFEST=<file>` writes every module source's SHA-256. |
| `src/harness.rs` | Benchmark molecules, basis sets, grids, error statistics for GPU-vs-CPU checks (feature `testkit`: the crate's tests and examples only, never the library linus links). |
| `src/cpu.rs` | Everything taken from linus-ints, linus-grid and linus-xc, in one place. |
| `examples/spike_bench.rs` | Roofline numbers of the card (FP64 FMA, DGEMM, bandwidth) and the kernels against the CPU. |
| `examples/gemm_emulation.rs` | Native vs emulated DGEMM on density-fitted-exchange GEMMs (data from `tools/dfk_data.py`). |
| `examples/grouped_gemm_bench.rs` | The XC engines' per-batch product shapes: one DGEMM per product, cuBLAS's grouped GEMM (FP64, FP32, and in an emulated mode), per-product emulation and `vgemm` tile shapes. |
| `examples/ozaki_bench.rs` | The Ozaki emulation: which INT8 GEMM shapes cuBLAS takes (`probe`), INT8 throughput (`int8`), and native, cuBLAS-emulated and Ozaki GEMMs on the DF-K shapes with their errors (`dfk`). |
| `examples/eigh_bench.rs` | cuSOLVER's eigensolvers (syevd, Xsyevd, syevj) at the SCF's matrix orders: time, residual, bitwise repeat. |
| `examples/hess_bench.rs` | `GpuDfHess` of one molecule (random orthonormal orbitals, no SCF): setup and per-call phase times; the target for Nsight Compute. |
| `examples/eri3c_bench.rs`, `examples/eri3c_tune.rs` | The generated three-center kernels against the card's FP64 peak, the CPU and the spike's (dd\|d); the auto-tuner that times each class's candidate schedules (`intgen.py cuda --candidates`) and records the fastest (`intgen.py cuda --record`). |
| `examples/jk_bench.rs` | The density-fitted J/K engines per call: the SCF's J and K (global or range-separated exchange), the two-electron gradient and the response J/K, for pseudo-random orthonormal orbitals. |
| `examples/xc_bench.rs`, `examples/grid_bench.rs` | The XC engines' setup and calls (V_xc, the gradient with the grid response) on one molecule's grid; the grid's build with the device's partition weights, phase by phase. |
| `examples/xchess_bench.rs`, `examples/vv10_bench.rs` | The Hessian's explicit XC terms per call; VV10's energy, potential and gradient in each pair arithmetic. |
| `examples/direct_bench.rs`, `examples/direct_grad_bench.rs` | The integral-direct J/K per build and its gradient per call: setup, J and K separately (device events), the exchange's time per class pair; one JSON line. direct_bench also hashes J's and K's bits (`j_bits`, `k_bits`), runs either block form (`--block-form`) and an attenuated operator (`--k-operator`), and with `--profile off` times the production kernels alone. |
| `examples/dmma_bench.rs` | NVIDIA-only (inline PTX): FP64 tensor cores (DMMA) against FP64 FMA on SHARK-style T/I-step and three-center contraction shapes; sm_80/sm_90, skips elsewhere. Decides whether a data-center kernel variant pays; the portable kernels stay the reference. |

## Kernel rules

- **FP64** unless a kernel says otherwise. Reduced or emulated precision only as a per-kernel
  policy, after an accuracy study.
- **Deterministic** run to run on a device. Each output has one writing thread, or it is summed
  with `detsum`. No floating-point atomics.
- **Portable source.** C-style C++ in the subset that CUDA and HIP both compile:
  - no inline PTX;
  - vendor-specific paths (tensor cores, emulated GEMMs) only as optional variants beside a
    portable kernel;
  - the warp size is never a literal (`LINUS_WARP_SIZE`).
- **Large GEMMs go through the vendor BLAS.**

## Kernel cache

Compiled kernels are cached in memory and on disk. The key is the SHA-256 of the full source,
the compiler options, the target architecture and the NVRTC version. A CUBIN is built for the
device's `sm_XY`, or PTX when NVRTC is older than the device.

The cache lives in the directory the device opens with (linus's `backend.kernel_cache`), by
default in `$LINUS_GPU_CACHE` if set (`off` disables the disk cache), else in
`$XDG_CACHE_HOME/linus/gpu-kernels` or `~/.cache/linus/gpu-kernels`. Files are written
atomically. A file that fails to load is recompiled.
