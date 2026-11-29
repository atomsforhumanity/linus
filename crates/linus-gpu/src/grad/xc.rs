//! The XC gradient on the device, with the grid response: `GpuXcGrad` (feature `gpu`).
//!
//! linus's CPU `XcIntegrator::gradient` (`xc` in the `linus` crate) at fixed density matrices,
//! on the same grid and functional: per spin s, with X = phi D_s, B = T D_s and
//! T_mu = w vrho phi_mu + sum_k vg_k d_k phi_mu (vg_k = w (2 vsigma grad rho)_k, the spin
//! form for open shells), the derivative for atom A is
//!
//!   -2 sum_{mu in A} sum_g c_i(mu, g),
//!   c_i = d_i phi_mu B_mu + sum_k d_ik phi_mu vg_k X_mu (+ 1/2 w vtau sum_k d_ik phi_mu
//!         (d_k phi D)_mu for meta-GGAs);
//!
//! with the grid response, each point's sum 2 sum_mu c_i(mu, g) goes to the atom that owns the
//! point (the point moves with it), and the weights' derivatives contribute
//! sum_g e_xc(g) dw_g/dR (e_xc = rho zk, the energy density).
//!
//! Work:
//! 1. **Blocks** of grid batches with the shells that reach them ([`crate::xc::blocks`], the
//!    CPU gradient's screening threshold 1e-15 at derivative order 2).
//! 2. **Densities** per block from the density matrices (collocation, X = phi_0 D_sub by GEMM,
//!    the XC engine's density kernel), the functional's first derivatives (on the device, or
//!    libxc on the host: `crate::xc::functional`).
//! 3. **Contraction** per block and spin: X, B and (meta-GGA) Y_k = d_k phi D_sub by GEMMs, then
//!    one warp per function sums c_i over the block's points (fixed-point per function), and,
//!    with the grid response, one thread per point sums it over the functions.
//! 4. **Grid response:** the Becke weight derivatives on the device (the cell functions and their
//!    pair terms of linus-grid's `weight_gradient_block`; the atoms negligible at a point left
//!    out with its criterion's guarantee): per group of 8 points (along a Morton curve) the
//!    atoms whose cell functions can matter at one of its points (a bound over the atoms
//!    nearest each point's nearest atom), each with its terms against every atom
//!    (`xg_becke_tiled`: O(natom) per kept atom and point); the point-motion term added there;
//!    atom sums in fixed point. Other partitions (SSF, LKO) take the energy density to the host
//!    for linus-grid's own weight derivatives.
//!
//! LDA, GGA and meta-GGA (tau), closed and open shells. Not covered: Laplacian-dependent
//! meta-GGAs. VV10's gradient (`crate::xc::vv10::GpuVv10Grad`) is this engine on the NLC grid
//! with the pair sums in place of step 2's functional, their explicit point derivatives added
//! to the point-motion term of step 4.

use crate::cpu::MolecularGrid;

/// Settings of a `GpuXcGrad` setup.
#[derive(Clone, Debug)]
pub struct GpuXcGradOptions {
    /// Functions whose values and first and second derivatives stay below this over a grid
    /// batch (per-batch screening) or a block (block screening) are skipped (the CPU
    /// gradient's threshold).
    pub func_thresh: f64,
    /// Points per block of collocation (whole grid batches); with block screening also the
    /// points of the block's products.
    pub block_points: usize,
    /// Per grid batch (the CPU's value test, the default) or per block.
    pub screen: crate::xc::XcScreen,
    /// Device bytes for the per-batch path's workspaces of a chunk of batches.
    pub workspace: usize,
    /// Device bytes the per-batch path may keep X = phi D of the density pass in, for the
    /// contraction pass (else X is recomputed there; the results are the same bits).
    pub x_store: usize,
    /// FP64, or (the precision study) FP32 products with FP64 sums of the batches
    /// ([`crate::xc::XcMath::Fp32`]); emulated FP64 with block screening only.
    pub math: crate::xc::XcMath,
    /// Leave out of the Becke weight derivatives the atoms whose cell functions are negligible
    /// at every point of a group: each of a left-out atom's pair terms is below
    /// 3.375e-18 |f vol| / N (f the energy density; linus-grid's CPU screen's bound of the terms
    /// it leaves out). Off: every atom at every point.
    pub becke_screen: bool,
    /// The screen's bound of a cell function: its factors against the atoms nearest the point's
    /// nearest atom, this many (more: a tighter bound, fewer atoms kept, a longer bound loop);
    /// 0: a quarter of the atoms, between 16 and 32 (the H200's best of 16 and 32 at 39, 113
    /// and 376 atoms).
    pub becke_bound_atoms: usize,
    /// Points per group of the weight derivatives (a power of two up to the warp's width): each
    /// group computes the atoms kept for one of its points (fewer points: lists closer to each
    /// point's own, more pair data staged per evaluation).
    pub becke_group: usize,
    /// What runs the FP64 per-batch products.
    pub products: crate::xc::ProductEngine,
    /// Where the functional's derivatives are evaluated (`crate::xc::devfunc`).
    pub functional: crate::xc::FunctionalPlace,
}

impl Default for GpuXcGradOptions {
    fn default() -> Self {
        GpuXcGradOptions {
            func_thresh: 1e-15,
            block_points: 2048,
            screen: crate::xc::XcScreen::Batch,
            workspace: 1 << 30,
            x_store: 8 << 30,
            math: crate::xc::XcMath::Fp64,
            becke_screen: true,
            becke_bound_atoms: 0,
            becke_group: 8,
            products: crate::xc::ProductEngine::Vgemm,
            functional: crate::xc::FunctionalPlace::Device,
        }
    }
}

/// The Becke partition of a grid as its weight derivatives need it: linus-grid's
/// [`crate::cpu::PairParams`] (`Partitioner::pair_params`, so the size adjustment's rules live
/// there), flattened for the device, which computes each pair's 1/R_ij and a_ij from them as
/// linus-grid does (`xg_pair`: the same bits). `light`: per atom 0 hydrogen, 1 up to neon, 2
/// beyond; with `pair_rule` only the pairs of 0 and 2 are adjusted.
#[derive(Clone, Debug)]
pub struct BeckeParams {
    pub natom: usize,
    pub xyz: Vec<f64>,
    pub rad: Vec<f64>,
    pub inv_rad: Vec<f64>,
    pub light: Vec<i32>,
    pub adjust: bool,
    pub pair_rule: bool,
}

impl BeckeParams {
    /// The parameters of `grid` if it is partitioned by Becke's scheme without screening and has
    /// two atoms or more (None otherwise: SSF and LKO, or a single atom).
    pub fn of(grid: &MolecularGrid) -> Option<BeckeParams> {
        let p = grid.partitioner().pair_params()?;
        Some(BeckeParams {
            natom: p.xyz.len(),
            xyz: p.xyz.iter().flat_map(|r| r.iter().copied()).collect(),
            light: if p.light.is_empty() {
                vec![0; p.xyz.len()]
            } else {
                p.light.iter().map(|&l| l as i32).collect()
            },
            pair_rule: !p.light.is_empty(),
            rad: p.rad,
            inv_rad: p.inv_rad,
            adjust: p.adjust,
        })
    }
}

#[cfg(feature = "gpu")]
pub use device::*;

#[cfg(feature = "gpu")]
mod device {
    use super::*;
    use crate::cpu::BasisSet;
    use crate::detsum::DetAcc;
    use crate::engine::Timeline;
    use crate::error::GpuError;
    use crate::kernels::registry::KernelModule;
    use crate::linalg::Gemm;
    use crate::pool::{Grant, PlanViolation};
    use crate::xc::density::{DensityOps, DensityPass, DensityWork, GridDensities, PassTiming};
    use crate::xc::layout::{self, Collocation, XcLayout, XcLayoutSpec};
    use crate::xc::{
        HostFunctional, PointFn, PointInputs, Prod, ProdKind, XcKind, XcMath, XcScreen,
    };
    use crate::{Arg, DeviceBuf, Gpu, Kernel, Launch};
    use std::borrow::Cow;
    use std::time::Instant;

    const KERNELS: &str = include_str!("../../device/grad/xc.cu");

    /// The XC gradient's module: the fixed-point accumulator, then its kernels.
    pub(crate) const MODULE: KernelModule = KernelModule::new(
        "xcgrad",
        || {
            Cow::Owned(
                [
                    crate::detsum::DEVICE_SRC,
                    crate::kernels::registry::COMMON_H,
                    crate::kernels::registry::TILE_H,
                    KERNELS,
                ]
                .join("\n"),
            )
        },
        &[
            "xg_weights",
            "xg_contract_funcs",
            "xg_contract_points",
            "xgb_weights",
            "xgb_contract_funcs",
            "xgb_contract_points",
            "xg_energy_density",
            "xg_becke_tiled",
        ],
    );

    /// Times of the last gradient (seconds; device phases from events, host phases wall
    /// clock).
    #[derive(Clone, Debug, Default)]
    pub struct GpuXcGradTimes {
        pub total: f64,
        pub colloc: f64,
        /// Densities on the grid (gathers, GEMMs, kernel).
        pub density: f64,
        /// Densities to the host, libxc, derivatives back (wall clock).
        pub functional: f64,
        /// The contraction GEMMs and weights.
        pub gemm: f64,
        /// The contraction kernels.
        pub contract: f64,
        /// The grid response (weight derivatives and point motion).
        pub grid_response: f64,
    }

    /// Setup statistics.
    #[derive(Clone, Debug)]
    pub struct GpuXcGradStats {
        pub npts: usize,
        pub nblocks: usize,
        pub max_block_funcs: usize,
        /// Function-point values per pass and their share of nbf x npts.
        pub values: usize,
        pub kept_fraction: f64,
        /// The weight derivatives run on the device (Becke) or on the host.
        pub becke_on_device: bool,
        pub setup_seconds: f64,
        /// Of `setup_seconds`: the per-block screening and its uploads (block screening's
        /// path), and the per-batch path's layout, workspaces and product plans.
        pub setup_blocks: f64,
        pub setup_layout: f64,
        /// Of `setup_layout`: the layout's parts, and the product plans.
        pub setup_layout_parts: crate::xc::XcLayoutTimes,
        pub setup_plans: f64,
    }

    struct Kernels {
        sigma: Kernel,
        energy_density: Kernel,
        becke_tiled: Kernel,
    }

    /// K of |ds/dmu| <= K s^(7/8) for a Becke factor s (size-adjusted): 10.46 for ds/dnu (its
    /// limit at nu -> 1, the supremum), times dnu/dmu <= 2, rounded up (docs/internal/h2/xc.md).
    const BECKE_DS_BOUND: f64 = 21.0;

    /// The tiled kernel's threads per block (256 / the warp's width warps, sharing out a tile's
    /// atoms).
    const BECKE_THREADS: usize = 256;

    /// The tiled kernel's resident blocks per multiprocessor (its `__launch_bounds__(256, 2)`):
    /// a call runs this many blocks per multiprocessor, its tiles in one wave, unless the
    /// workspace's grant does not fit their scratch.
    const BECKE_BLOCKS_PER_SM: usize = 2;

    /// The weight derivatives' statistics of the last call: the sizes of the groups' lists of
    /// kept atoms (each listed atom costs O(natom) per point of the group).
    #[derive(Clone, Copy, Debug, Default)]
    pub struct BeckeListStats {
        /// Groups of points.
        pub groups: u64,
        /// Mean and largest list per group.
        pub list_mean: f64,
        pub list_max: u64,
        /// Mean list per point (groups weighted by their points).
        pub list_per_point: f64,
        /// Mean atoms kept for each point itself (its own bounds; none at points with f = 0).
        pub kept_per_point: f64,
    }

    /// A block's dynamic shared memory without the opt-in (every CUDA and HIP device).
    const SHARED_DEFAULT: usize = 48 << 10;

    /// The Becke parameters on the device.
    struct DevBecke {
        natom: usize,
        /// The atoms' positions (also on the host, for the bound's lists), radii, inverses and
        /// classes for the pair rule.
        xyz: DeviceBuf<f64>,
        host_xyz: Vec<[f64; 3]>,
        rad: DeviceBuf<f64>,
        irad: DeviceBuf<f64>,
        light: DeviceBuf<i32>,
        adjust: bool,
        pair_rule: bool,
        /// The bound's atoms per list.
        kn: usize,
        /// The bound's lists and the points' order (a Morton curve), made on the first call
        /// with the grid response.
        tiles: Option<(DeviceBuf<i32>, DeviceBuf<u32>)>,
        /// The device's warp size, the points per group, its multiprocessors; the blocks a call
        /// runs (at most `full_blocks`: BECKE_BLOCKS_PER_SM per multiprocessor, at most the
        /// tiles; fewer when the workspace's grant does not fit their scratch).
        ws: usize,
        group: usize,
        sm: usize,
        full_blocks: usize,
        blocks: usize,
    }

    impl DevBecke {
        /// The tiled kernel's scratch per block: distances, five values per listed atom and
        /// point (at most every atom), the groups' sums per listed atom, the points' masks, the
        /// atoms' sums, the groups' lists.
        fn scratch_per_block(natom: usize, ws: usize, group: usize) -> usize {
            let g = ws / group;
            8 * (6 * natom * ws + 3 * g * natom + 4 * natom) + 4 * g * natom
        }

        /// Device bytes of a call with `blocks` blocks: their scratch and the statistics.
        fn scratch_bytes(&self, blocks: usize) -> usize {
            blocks * Self::scratch_per_block(self.natom, self.ws, self.group) + 8 * 5
        }

        /// The blocks a call may run, most first: BECKE_BLOCKS_PER_SM per multiprocessor (one
        /// wave), then whole multiprocessors fewer, then halves below one per multiprocessor.
        fn block_counts(&self) -> Vec<usize> {
            let mut v = vec![self.full_blocks];
            let mut k = self.full_blocks / self.sm.max(1);
            while k > 1 {
                k -= 1;
                v.push(k * self.sm);
            }
            let mut b = v.last().copied().unwrap_or(1).min(self.sm);
            while b > 1 {
                b /= 2;
                v.push(b.max(1));
            }
            v.dedup();
            v.retain(|&b| b <= self.full_blocks);
            v
        }
    }

    /// The XC gradient on the device (see the module docs).
    pub struct GpuXcGrad {
        nbf: usize,
        npts: usize,
        natom: usize,
        /// The functional on the host and the ingredients it is evaluated with.
        functional: HostFunctional,
        x: DeviceBuf<f64>,
        y: DeviceBuf<f64>,
        z: DeviceBuf<f64>,
        w: DeviceBuf<f64>,
        vol: DeviceBuf<f64>,
        owner: DeviceBuf<i32>,
        owner_host: Vec<u32>,
        func_atom: Vec<usize>,
        becke: Option<DevBecke>,
        /// The grid itself, for the host weight derivatives of other partitions.
        host_grid: Option<MolecularGrid>,
        becke_screen: bool,
        kernels: Kernels,
        /// The block path (block screening; feature `study`).
        #[cfg(feature = "study")]
        blk: Option<study::GradBlocks>,
        /// The per-batch path (per-batch screening).
        bat: Option<GradBatched>,
        /// The memory plan's grant of a call's workspaces on the per-batch path
        /// ([`GpuXcGrad::grant_workspace`]), drawn by their allocations (freed, they give the
        /// bytes back).
        workspace: Option<Grant>,
        stats: GpuXcGradStats,
        pub last: GpuXcGradTimes,
        /// The weight derivatives' statistics of the last call with the grid response (feature
        /// `testkit`: they cost atomics and a download; None otherwise).
        pub last_becke: Option<BeckeListStats>,
    }

    /// The products of one chunk: X = phi D for the density pass (values to first order) and
    /// for the contraction (second order), Y = grad phi D (tau) for both, and B = W D.
    struct GradPlans {
        x1: Prod,
        y1: Prod,
        x2: Prod,
        y2: Prod,
        b: Prod,
    }

    /// The per-batch path's layout, kernels, workspaces and product plans (the plans hold
    /// the workspaces' addresses; both live as long as the engine).
    struct GradBatched {
        lay: XcLayout,
        weights: Kernel,
        contract_funcs: Kernel,
        contract_points: Kernel,
        /// Collocation kernels of the density pass (first order; values only for LDA) and
        /// its components.
        colloc1: crate::xc::layout::OrderKernels,
        plans: Vec<GradPlans>,
        single: bool,
        phic: DeviceBuf<f64>,
        xw: DeviceBuf<f64>,
        ww: DeviceBuf<f64>,
        bw: DeviceBuf<f64>,
        yw: DeviceBuf<f64>,
        dv: DeviceBuf<f64>,
        phic32: DeviceBuf<f32>,
        xw32: DeviceBuf<f32>,
        ww32: DeviceBuf<f32>,
        bw32: DeviceBuf<f32>,
        yw32: DeviceBuf<f32>,
        dv32: DeviceBuf<f32>,
        /// The product plans' GEMMs (FP64 and FP32, native).
        gemm: Gemm,
        /// Keep the density pass's X for the contraction (bytes per spin).
        x_store: usize,
        /// Setup seconds of the product plans.
        plans_seconds: f64,
    }

    impl GradBatched {
        fn new(
            gpu: &Gpu,
            basis: &BasisSet,
            grid: &MolecularGrid,
            kind: XcKind,
            order: usize,
            opts: &GpuXcGradOptions,
        ) -> Result<GradBatched, GpuError> {
            let single = match opts.math {
                XcMath::Fp64 => false,
                XcMath::Fp32 => true,
                #[cfg(feature = "study")]
                m => {
                    return Err(GpuError::NotCovered(format!(
                        "XC gradient: {m:?} with per-batch screening (FP64 or FP32)"
                    )))
                }
            };
            let nc2 = crate::cpu::ncomp(order);
            let mgga = kind.mgga;
            // workspace doubles per compressed value: phic (nc2), X, W, B, Y (3), and the FP32
            // copies
            let per_value = 8 * (nc2 + 6) + if single { 4 * (nc2 + 6) } else { 0 };
            let budget = (opts.workspace / per_value).max(1) * nc2;
            let lay = XcLayout::new(
                gpu,
                basis,
                grid,
                &XcLayoutSpec {
                    screen_order: 2,
                    order,
                    thresh: opts.func_thresh,
                    block_points: opts.block_points,
                    budget,
                },
            )?;
            let tp = Instant::now();
            let ord1 = kind.order();
            let nc1 = crate::cpu::ncomp(ord1);
            let colloc1 = lay.kernels_of_order(gpu, basis, ord1)?;
            let sz = |n: usize, on: bool| if on { n.max(1) } else { 1 };
            let phic = gpu.alloc_zeros::<f64>((nc2 * lay.max_x).max(1))?;
            let xw = gpu.alloc_zeros::<f64>(sz(lay.max_x, !single))?;
            let ww = gpu.alloc_zeros::<f64>(sz(lay.max_x, !single))?;
            let bw = gpu.alloc_zeros::<f64>(sz(lay.max_x, !single))?;
            let yw = gpu.alloc_zeros::<f64>(sz(3 * lay.max_x, !single && mgga))?;
            let dv = gpu.alloc_zeros::<f64>(sz(lay.max_d, !single))?;
            let phic32 = gpu.alloc_zeros::<f32>(sz(nc2 * lay.max_x, single))?;
            let xw32 = gpu.alloc_zeros::<f32>(sz(lay.max_x, single))?;
            let ww32 = gpu.alloc_zeros::<f32>(sz(lay.max_x, single))?;
            let bw32 = gpu.alloc_zeros::<f32>(sz(lay.max_x, single))?;
            let yw32 = gpu.alloc_zeros::<f32>(sz(3 * lay.max_x, single && mgga))?;
            let dv32 = gpu.alloc_zeros::<f32>(sz(lay.max_d, single))?;
            let vg = &lay.vg;
            let kind_p = if single {
                ProdKind::Grouped32
            } else {
                ProdKind::fp64(opts.products)
            };
            let a = |b64: &DeviceBuf<f64>, b32: &DeviceBuf<f32>, off: usize| -> u64 {
                if single {
                    b32.at(off).addr()
                } else {
                    b64.at(off).addr()
                }
            };
            let mut plans = Vec::with_capacity(lay.chunks.len());
            for c in &lay.chunks {
                use crate::kernels::vgemm::VgemmProduct as P;
                let xp = |nc: usize| {
                    lay.products(c, |h, [po, xo, dd]| {
                        let (np, nf) = (h.np, h.global.len());
                        Some(P {
                            m: np,
                            n: nf,
                            k: nf,
                            a: a(&phic, &phic32, po),
                            lda: nc * np,
                            b: a(&dv, &dv32, dd),
                            ldb: nf,
                            c: a(&xw, &xw32, xo),
                            ldc: np,
                        })
                    })
                };
                let yp = |nc: usize| {
                    if !mgga {
                        return vec![];
                    }
                    lay.products(c, |h, [po, xo, dd]| {
                        let (np, nf) = (h.np, h.global.len());
                        Some(P {
                            m: 3 * np,
                            n: nf,
                            k: nf,
                            a: a(&phic, &phic32, po + np),
                            lda: nc * np,
                            b: a(&dv, &dv32, dd),
                            ldb: nf,
                            c: a(&yw, &yw32, 3 * xo),
                            ldc: 3 * np,
                        })
                    })
                };
                let bp = lay.products(c, |h, [_, xo, dd]| {
                    let (np, nf) = (h.np, h.global.len());
                    Some(P {
                        m: np,
                        n: nf,
                        k: nf,
                        a: a(&ww, &ww32, xo),
                        lda: np,
                        b: a(&dv, &dv32, dd),
                        ldb: nf,
                        c: a(&bw, &bw32, xo),
                        ldc: np,
                    })
                });
                plans.push(GradPlans {
                    x1: Prod::new(gpu, vg, kind_p, &xp(nc1))?,
                    y1: Prod::new(gpu, vg, kind_p, &yp(nc1))?,
                    x2: Prod::new(gpu, vg, kind_p, &xp(nc2))?,
                    y2: Prod::new(gpu, vg, kind_p, &yp(nc2))?,
                    b: Prod::new(gpu, vg, kind_p, &bp)?,
                });
            }
            let gsrc = MODULE.source();
            let k = |e: &str| gpu.kernel(MODULE.name, &gsrc, e);
            Ok(GradBatched {
                weights: k("xgb_weights")?,
                contract_funcs: k("xgb_contract_funcs")?,
                contract_points: k("xgb_contract_points")?,
                colloc1,
                plans,
                single,
                lay,
                phic,
                xw,
                ww,
                bw,
                yw,
                dv,
                phic32,
                xw32,
                ww32,
                bw32,
                yw32,
                dv32,
                gemm: Gemm::new(gpu)?,
                x_store: if single { 0 } else { opts.x_store },
                plans_seconds: tp.elapsed().as_secs_f64(),
            })
        }
    }

    impl GpuXcGrad {
        /// The functional `name` (a linus-xc name) on `grid` for `basis`.
        pub fn new(
            gpu: &Gpu,
            basis: &BasisSet,
            grid: &MolecularGrid,
            name: &str,
            opts: &GpuXcGradOptions,
        ) -> Result<GpuXcGrad, GpuError> {
            Self::with_kind(gpu, basis, grid, name, None, opts)
        }

        /// As [`GpuXcGrad::new`], with the semilocal ingredients `kind` in place of the
        /// functional's (crate-internal: VV10's gradient on the NLC grid, a GGA of the total
        /// density).
        pub(crate) fn with_kind(
            gpu: &Gpu,
            basis: &BasisSet,
            grid: &MolecularGrid,
            name: &str,
            kind: Option<XcKind>,
            opts: &GpuXcGradOptions,
        ) -> Result<GpuXcGrad, GpuError> {
            let t0 = Instant::now();
            let functional = HostFunctional::new(name, kind)?.with_place(opts.functional);
            if functional.needs_lapl() && kind.is_none() {
                return Err(GpuError::NotCovered(format!(
                    "{name}: Laplacian-dependent meta-GGAs are not implemented"
                )));
            }
            let kind = functional.kind();
            // second derivatives of the functions for GGA and meta-GGA, first for LDA; the
            // screening is the CPU gradient's (order 2) either way
            let order = if kind.gga || kind.mgga { 2 } else { 1 };
            let tb = Instant::now();
            #[cfg(feature = "study")]
            let blk = match opts.screen {
                XcScreen::Block => Some(study::GradBlocks::new(gpu, basis, grid, order, opts)?),
                XcScreen::Batch => None,
            };
            #[cfg(not(feature = "study"))]
            if opts.screen == XcScreen::Block {
                return Err(GpuError::NotCovered(
                    "XC gradient: block screening (XcScreen::Block) is a precision-study \
                     variant: build linus-gpu with the `study` feature"
                        .into(),
                ));
            }
            let setup_blocks = tb.elapsed().as_secs_f64();
            let xc = &crate::xc::MODULE;
            let xsrc = xc.source();
            let gsrc = MODULE.source();
            let k = |e: &str| gpu.kernel(MODULE.name, &gsrc, e);
            let kernels = Kernels {
                sigma: gpu.kernel(xc.name, &xsrc, "xc_sigma")?,
                energy_density: k("xg_energy_density")?,
                becke_tiled: k("xg_becke_tiled")?,
            };
            let natom = grid.atom_z.len();
            let becke = match BeckeParams::of(grid) {
                Some(p) => {
                    let kn = match opts.becke_bound_atoms {
                        0 => (p.natom / 4).clamp(16, 32),
                        k => k,
                    }
                    .clamp(1, p.natom);
                    let ws = gpu.warp_size() as usize;
                    let group = opts.becke_group;
                    if !(2..=ws).contains(&group) || !group.is_power_of_two() {
                        return Err(GpuError::Contract(format!(
                            "XC gradient: becke_group {group}: a power of two from 2 to the \
                             warp's width {ws}"
                        )));
                    }
                    let sm = (gpu.info().sm_count as usize).max(1);
                    let full_blocks =
                        (BECKE_BLOCKS_PER_SM * sm).min(grid.x.len().div_ceil(ws).max(1));
                    Some(DevBecke {
                        natom: p.natom,
                        xyz: gpu.upload(&p.xyz)?,
                        host_xyz: grid.atom_xyz.clone(),
                        rad: gpu.upload(&p.rad)?,
                        irad: gpu.upload(&p.inv_rad)?,
                        light: gpu.upload(&p.light)?,
                        adjust: p.adjust,
                        pair_rule: p.pair_rule,
                        kn,
                        tiles: None,
                        ws,
                        group,
                        sm,
                        full_blocks,
                        blocks: full_blocks,
                    })
                }
                None => None,
            };
            let host_grid = if becke.is_none() && natom > 1 {
                Some(grid.clone())
            } else {
                None
            };
            let mut func_atom = vec![0; basis.nbf];
            for s in &basis.shells {
                func_atom[s.ao_start..s.ao_start + s.nfunc()].fill(s.atom);
            }
            let owner: Vec<i32> = grid.atom.iter().map(|&a| a as i32).collect();
            let npts = grid.x.len();
            let tl = Instant::now();
            let bat = match opts.screen {
                XcScreen::Batch => Some(GradBatched::new(gpu, basis, grid, kind, order, opts)?),
                XcScreen::Block => None,
            };
            let setup_layout = tl.elapsed().as_secs_f64();
            // (blocks, largest block's functions, values per pass) of the path taken
            let (nblocks, max_block_funcs, values) = match &bat {
                Some(b) => (b.lay.blocks.len(), b.lay.max_block_nf, b.lay.values),
                #[cfg(feature = "study")]
                None => blk.as_ref().map_or((0, 0, 0), |b| b.sizes()),
                #[cfg(not(feature = "study"))]
                None => (0, 0, 0),
            };
            let stats = GpuXcGradStats {
                npts,
                nblocks,
                max_block_funcs,
                values,
                kept_fraction: values as f64 / (basis.nbf * npts).max(1) as f64,
                becke_on_device: becke.is_some(),
                setup_seconds: t0.elapsed().as_secs_f64(),
                setup_blocks,
                setup_layout,
                setup_layout_parts: bat
                    .as_ref()
                    .map_or(Default::default(), |b| b.lay.setup_times),
                setup_plans: bat.as_ref().map_or(0.0, |b| b.plans_seconds),
            };
            Ok(GpuXcGrad {
                nbf: basis.nbf,
                npts,
                natom,
                functional,
                x: gpu.upload(&grid.x)?,
                y: gpu.upload(&grid.y)?,
                z: gpu.upload(&grid.z)?,
                w: gpu.upload(&grid.w)?,
                vol: gpu.upload(&grid.w_atomic)?,
                owner: gpu.upload(if owner.is_empty() { &[0] } else { &owner })?,
                owner_host: grid.atom.clone(),
                func_atom,
                becke,
                host_grid,
                becke_screen: opts.becke_screen,
                kernels,
                #[cfg(feature = "study")]
                blk,
                bat,
                workspace: None,
                stats,
                last: GpuXcGradTimes::default(),
                last_becke: None,
            })
        }

        /// Device bytes of a call's workspaces on the per-batch path with `nsp` spin channels
        /// (and the grid response's terms with `grid_response`), besides the setup's and the
        /// densities' and functional's per-point values: X of the density pass kept for the
        /// contraction (`keep_x`), the point-motion and potential terms per point, the weight
        /// derivatives' scratch (the tiled kernel).
        pub fn workspace_bytes(&self, nsp: usize, grid_response: bool, keep_x: bool) -> usize {
            let Some(bat) = &self.bat else {
                return 0;
            };
            let npts = self.npts;
            let total_x: usize = bat.lay.chunks.iter().map(|c| c.x_len).sum();
            let store = if keep_x { nsp * total_x } else { 1 };
            let tp = if grid_response { 3 * npts } else { 1 };
            let vtp = if self.kind().mgga { npts } else { 1 };
            let eps = if grid_response { npts } else { 0 };
            let becke = match &self.becke {
                Some(bk) if grid_response => bk.scratch_bytes(bk.blocks),
                _ => 0,
            };
            8 * (store + tp + 3 * npts + vtp + eps) + becke
        }

        /// Sets aside a call's workspaces ([`GpuXcGrad::workspace_bytes`]) as the memory plan's
        /// grant, which the call's allocations draw from: with X kept for the contraction when
        /// it fits `x_store` and the device, else recomputed there (the same bits); with the
        /// grid response the weight derivatives' blocks one wave of the device's
        /// multiprocessors, fewer (whole multiprocessors, then halves) only when their scratch
        /// does not fit; an out-of-memory error when not even that fits.
        pub fn grant_workspace(
            &mut self,
            gpu: &Gpu,
            nsp: usize,
            grid_response: bool,
        ) -> Result<(), GpuError> {
            self.workspace = None;
            let Some(bat) = &self.bat else {
                return Ok(());
            };
            let total_x: usize = bat.lay.chunks.iter().map(|c| c.x_len).sum();
            let keep = !bat.single && 8 * total_x <= bat.x_store;
            let what = "the XC gradient's workspace";
            let counts = match &self.becke {
                Some(bk) if grid_response => bk.block_counts(),
                _ => vec![0],
            };
            let mut last = None;
            for (i, &blocks) in counts.iter().enumerate() {
                if let Some(bk) = &mut self.becke {
                    if grid_response {
                        bk.blocks = blocks;
                    }
                }
                if keep && i == 0 {
                    if let Ok(g) = gpu.grant(self.workspace_bytes(nsp, grid_response, true), what) {
                        self.workspace = Some(g);
                        return Ok(());
                    }
                }
                match gpu.grant(self.workspace_bytes(nsp, grid_response, false), what) {
                    Ok(g) => {
                        if let Some(bat) = &mut self.bat {
                            bat.x_store = 0;
                        }
                        self.workspace = Some(g);
                        return Ok(());
                    }
                    Err(e) => last = Some(e),
                }
            }
            Err(last.unwrap_or_else(|| GpuError::Contract("XC gradient: no workspace".into())))
        }

        /// The calls' draws beyond the workspace's grant (plan violations).
        pub fn workspace_violations(&self) -> Vec<PlanViolation> {
            self.workspace
                .as_ref()
                .map(Grant::violations)
                .unwrap_or_default()
        }

        pub fn stats(&self) -> &GpuXcGradStats {
            &self.stats
        }

        /// As [`crate::xc::GpuXc::prepare_functional`].
        pub fn prepare_functional(&self, gpu: &Gpu, nsp: usize) -> Result<(), String> {
            crate::xc::prepare(&self.functional, gpu, nsp)
        }

        pub fn kind(&self) -> XcKind {
            self.functional.kind()
        }

        /// The grid's densities `rho` and `grad` as a pointwise functional sees them.
        fn point_inputs<'a>(
            &'a self,
            restricted: bool,
            rho: &'a DeviceBuf<f64>,
            grad: &'a DeviceBuf<f64>,
        ) -> PointInputs<'a> {
            PointInputs {
                npts: self.npts,
                restricted,
                x: &self.x,
                y: &self.y,
                z: &self.z,
                w: &self.w,
                rho,
                grad,
            }
        }

        /// The per-batch path of [`GpuXcGrad::compute_device`] (arguments checked there).
        /// Pass 1: per chunk, each block collocated to first order and compressed, per spin
        /// X = phi D_b (and Y) of all the chunk's batches in one launch, the densities; X kept
        /// for pass 2 when it fits `x_store`. Pass 2: second-order collocation, per spin W,
        /// B = W D_b, X (kept or recomputed), Y, and the contractions per function and per
        /// point.
        fn compute_batched(
            &mut self,
            gpu: &Gpu,
            dens: &DeviceBuf<f64>,
            restricted: bool,
            grid_response: bool,
            func: Option<&mut PointFn<'_>>,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            let (nbf, npts) = (self.nbf, self.npts);
            let n2 = nbf * nbf;
            let nsp = if restricted { 1 } else { 2 };
            let t_all = Instant::now();
            let mut times = GpuXcGradTimes::default();
            let (gga, mgga) = (self.kind().gga, self.kind().mgga);
            let mut gd = GridDensities::new(gpu, npts, nsp, self.kind())?;
            let mut tl = Timeline::<GpuXcGradTimes>::new(gpu);
            let xyz = [&self.x, &self.y, &self.z];
            let bat = self.bat.as_mut().expect("per-batch path");
            let single = bat.single;
            let nc2 = bat.lay.ncomp;
            let nchunks = bat.lay.chunks.len();
            let a64 = |b: &DeviceBuf<f64>, on: bool| if on { Arg::buf(b) } else { Arg::Ptr(0) };
            let a32 = |b: &DeviceBuf<f32>, on: bool| if on { Arg::buf(b) } else { Arg::Ptr(0) };
            // X of every chunk and spin kept for pass 2 (chunk offsets: sums of x_len)
            let total_x: usize = bat.lay.chunks.iter().map(|c| c.x_len).sum();
            let keep = !single && 8 * total_x <= bat.x_store;
            let mut store = gpu.alloc_zeros_granted::<f64>(
                self.workspace.as_ref(),
                if keep { nsp * total_x } else { 1 }.max(1),
            )?;
            let mut xbase = Vec::with_capacity(nchunks);
            let mut acc_x = 0;
            for c in &bat.lay.chunks {
                xbase.push(acc_x);
                acc_x += c.x_len;
            }

            // pass 1: densities
            let pass = DensityPass {
                lay: &bat.lay,
                colloc: Collocation::With(&bat.colloc1),
                xyz,
                d: Some(dens),
                nbf,
                nsp,
                scale: 1.0,
                kind: self.functional.kind(),
                gemm: &bat.gemm,
            };
            let mut work = DensityWork {
                phic: &mut bat.phic,
                phic32: if single { Some(&mut bat.phic32) } else { None },
                ops: if single {
                    DensityOps::Fp32 {
                        dv: &mut bat.dv32,
                        xw: &bat.xw32,
                        yw: &bat.yw32,
                    }
                } else {
                    DensityOps::Fp64 {
                        dv: &mut bat.dv,
                        xw: &bat.xw,
                        yw: &bat.yw,
                    }
                },
            };
            let (plans, chunks, xw) = (&bat.plans, &bat.lay.chunks, &bat.xw);
            pass.run(
                gpu,
                &mut work,
                gd.out(),
                Some(PassTiming {
                    tl: &mut tl,
                    colloc: |t| &mut t.colloc,
                    density: |t| &mut t.density,
                }),
                |ci| [&plans[ci].x1, &plans[ci].y1],
                |ci, sp| {
                    if keep {
                        gpu.copy_range(
                            xw,
                            0,
                            &mut store,
                            sp * total_x + xbase[ci],
                            chunks[ci].x_len,
                        )?;
                    }
                    Ok(())
                },
            )?;
            if gga {
                gd.fill_sigma(gpu, &self.kernels.sigma, npts, nsp)?;
            }
            let GridDensities {
                rho,
                grad,
                sigma,
                tau,
            } = gd;
            gpu.synchronize()?;
            let tf = Instant::now();
            let inp = self.point_inputs(restricted, &rho, &grad);
            let (pt, _) = self.functional.pointwise(gpu, &inp, &sigma, &tau, func)?;
            times.functional = tf.elapsed().as_secs_f64();
            let (dzk, dvrho, dvsig, dvtau, force) =
                (pt.zk, pt.vrho, pt.vsigma, pt.vtau, pt.point_force);

            // pass 2: the contraction
            let mut facc = DetAcc::new(gpu, nbf * 3)?;
            // the point-motion term, starting from the functional's explicit point derivatives
            let mut tp = match force {
                Some(f) if grid_response => f,
                _ => gpu.alloc_zeros_granted::<f64>(
                    self.workspace.as_ref(),
                    if grid_response { 3 * npts } else { 1 },
                )?,
            };
            let mut vgp = gpu.alloc_zeros_granted::<f64>(self.workspace.as_ref(), 3 * npts)?;
            let mut vtp = gpu
                .alloc_zeros_granted::<f64>(self.workspace.as_ref(), if mgga { npts } else { 1 })?;
            let xyz = [&self.x, &self.y, &self.z];
            let w = &self.w;
            let bat = self.bat.as_mut().expect("per-batch path");
            let ws = gpu.warp_size() as usize;
            for (ci, &xb) in xbase.iter().enumerate() {
                let c = bat.lay.chunks[ci].clone();
                let nbj = c.j1 - c.j0;
                if nbj == 0 {
                    continue;
                }
                let s = tl.mark()?;
                bat.lay.prepare(
                    gpu,
                    &c,
                    Collocation::Own,
                    xyz,
                    Some(&mut bat.phic),
                    if single { Some(&mut bat.phic32) } else { None },
                )?;
                tl.close(|t| &mut t.colloc, s)?;
                let (maxd, maxx) = bat.lay.chunk_max(&c);
                let maxf = bat.lay.host[c.j0..c.j1]
                    .iter()
                    .map(|h| h.global.len())
                    .max()
                    .unwrap_or(0);
                for sp in 0..nsp {
                    let s = tl.mark()?;
                    // SAFETY: as in pass 1.
                    unsafe {
                        gpu.launch(
                            &bat.lay.k.gather_d,
                            layout::per_batch(maxd, nbj, 256),
                            &[
                                Arg::I64(nbf as i64),
                                Arg::buf(&bat.lay.bd),
                                Arg::I32(c.j0 as i32),
                                Arg::buf(&bat.lay.gf),
                                Arg::from(dens.at(sp * n2)),
                                a64(&bat.dv, !single),
                                a32(&bat.dv32, single),
                            ],
                        )
                    }?;
                    // SAFETY: matches xgb_weights; reads the batches' points of the grid
                    // arrays and compressed values, writes each batch's np nf weights at its
                    // offset and the points' vg (vt).
                    unsafe {
                        gpu.launch(
                            &bat.weights,
                            layout::per_batch(maxx, nbj, 256),
                            &[
                                Arg::I32(nc2 as i32),
                                Arg::I32(nsp as i32),
                                Arg::I32(sp as i32),
                                Arg::I32(gga as i32),
                                Arg::I32(mgga as i32),
                                Arg::buf(&bat.lay.bd),
                                Arg::I32(c.j0 as i32),
                                Arg::buf(w),
                                Arg::buf(&dvrho),
                                Arg::buf(&dvsig),
                                Arg::buf(&dvtau),
                                Arg::buf(&grad),
                                Arg::buf(&bat.phic),
                                a64(&bat.ww, !single),
                                a32(&bat.ww32, single),
                                Arg::buf_mut(&mut vgp),
                                Arg::buf_mut(&mut vtp),
                            ],
                        )
                    }?;
                    // SAFETY: the plans address the engine's workspaces of this chunk.
                    unsafe {
                        bat.plans[ci]
                            .b
                            .run(gpu, &bat.lay.vg, &bat.gemm, false, 0.0)?;
                        if !keep {
                            bat.plans[ci]
                                .x2
                                .run(gpu, &bat.lay.vg, &bat.gemm, false, 0.0)?;
                        }
                        bat.plans[ci]
                            .y2
                            .run(gpu, &bat.lay.vg, &bat.gemm, false, 0.0)?;
                    }
                    let xs = if keep {
                        Arg::from(store.at(sp * total_x + xb))
                    } else {
                        a64(&bat.xw, !single)
                    };
                    let s1 = tl.mark()?;
                    let wpb = 256 / ws;
                    let cfg = layout::per_batch(maxf * ws, nbj, 256);
                    let _ = wpb;
                    // SAFETY: matches xgb_contract_funcs; one warp per kept function of each
                    // batch reads its arrays (np points) and adds to the accumulator of its
                    // global function (< nbf).
                    unsafe {
                        gpu.launch(
                            &bat.contract_funcs,
                            cfg,
                            &[
                                Arg::I32(nc2 as i32),
                                Arg::I32(gga as i32),
                                Arg::I32(mgga as i32),
                                Arg::buf(&bat.lay.bd),
                                Arg::I32(c.j0 as i32),
                                Arg::buf(&bat.lay.gf),
                                Arg::buf(&bat.phic),
                                xs,
                                a64(&bat.bw, !single),
                                a64(&bat.yw, !single && mgga),
                                a32(&bat.xw32, single),
                                a32(&bat.bw32, single),
                                a32(&bat.yw32, single && mgga),
                                Arg::buf(&vgp),
                                Arg::buf(&vtp),
                                facc.arg(),
                                Arg::I64((nbf * 3) as i64),
                            ],
                        )
                    }?;
                    if grid_response {
                        // SAFETY: matches xgb_contract_points; one thread per point of each
                        // batch reads its arrays and adds to tp at the point.
                        unsafe {
                            gpu.launch(
                                &bat.contract_points,
                                layout::per_batch(c.max_np, nbj, 128),
                                &[
                                    Arg::I32(nc2 as i32),
                                    Arg::I32(gga as i32),
                                    Arg::I32(mgga as i32),
                                    Arg::buf(&bat.lay.bd),
                                    Arg::I32(c.j0 as i32),
                                    Arg::buf(&bat.phic),
                                    xs,
                                    a64(&bat.bw, !single),
                                    a64(&bat.yw, !single && mgga),
                                    a32(&bat.xw32, single),
                                    a32(&bat.bw32, single),
                                    a32(&bat.yw32, single && mgga),
                                    Arg::buf(&vgp),
                                    Arg::buf(&vtp),
                                    Arg::buf_mut(&mut tp),
                                ],
                            )
                        }?;
                    }
                    tl.span(|t| &mut t.gemm, s, s1);
                    tl.close(|t| &mut t.contract, s1)?;
                }
            }
            drop(store);
            tl.add_to(&mut times)?;
            let g = self.tail(gpu, nsp, grid_response, &rho, &dzk, &tp, &facc, &mut times)?;
            times.total = t_all.elapsed().as_secs_f64();
            self.last = times;
            Ok(g)
        }

        /// The weight derivatives' bound's lists and the points' order on the device, made
        /// once, on the first call that needs them (none with `grid.response` false).
        fn becke_tiles(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
            let Some(bk) = &mut self.becke else {
                return Ok(());
            };
            if bk.tiles.is_some() {
                return Ok(());
            }
            let (x, y, z) = (
                gpu.download(&self.x)?,
                gpu.download(&self.y)?,
                gpu.download(&self.z)?,
            );
            let nbr = crate::xc::partition::nearest_atoms(&bk.host_xyz, bk.kn);
            let perm = crate::xc::partition::morton_order(&bk.host_xyz, &x, &y, &z);
            bk.tiles = Some((
                gpu.upload(&nbr)?,
                gpu.upload(if perm.is_empty() { &[0] } else { &perm })?,
            ));
            Ok(())
        }

        /// The weight derivatives' sums per atom (fixed point, natom x 3) at the energy density
        /// `eps`, with the point motion `tp` when given (`xg_becke_tiled`, its scratch drawn
        /// from the workspace's grant), and (feature `testkit`) the call's statistics.
        fn becke_terms(
            &self,
            gpu: &Gpu,
            bk: &DevBecke,
            eps: &DeviceBuf<f64>,
            tp: Option<&DeviceBuf<f64>>,
        ) -> Result<(DetAcc, Option<BeckeListStats>), GpuError> {
            let Some((nbr, perm)) = &bk.tiles else {
                return Err(GpuError::Contract(
                    "XC gradient: the weight derivatives' lists not made".into(),
                ));
            };
            let (n, ws, blocks) = (bk.natom, bk.ws, bk.blocks.max(1));
            let nw = BECKE_THREADS / ws;
            let mut acc = DetAcc::new(gpu, n * 3)?;
            let ng = ws / bk.group;
            let g = self.workspace.as_ref();
            let mut dsc = gpu.alloc_zeros_granted::<f64>(g, blocks * n * ws)?;
            let mut usc = gpu.alloc_zeros_granted::<f64>(g, blocks * (5 * n * ws + 3 * ng * n))?;
            let mut msc = gpu.alloc_zeros_granted::<u64>(g, blocks * n)?;
            let mut isc = gpu.alloc_zeros_granted::<i32>(g, blocks * ng * n)?;
            let mut gsc = gpu.alloc_zeros_granted::<f64>(g, blocks * 3 * n)?;
            #[cfg(feature = "testkit")]
            let mut stats = Some(gpu.alloc_zeros_granted::<u64>(g, 5)?);
            #[cfg(not(feature = "testkit"))]
            let mut stats: Option<DeviceBuf<u64>> = None;
            // shared memory as the kernel lays it out: (4 nw + 4) W + 2 G (W + 1) nw doubles,
            // (2 nw + 2) W + G ints
            let shared =
                8 * ((4 * nw + 4) * ws + 2 * ng * (ws + 1) * nw) + 4 * ((2 * nw + 2) * ws + ng);
            if shared > SHARED_DEFAULT {
                self.kernels
                    .becke_tiled
                    .set_max_dynamic_shared(shared as u32)?;
            }
            // a dropped atom's pair parts below the old screen's bound of the parts it dropped,
            // 3.375e-18 |f vol| / natom (|C_b / min s_b| <= 1e-18 |f vol| / natom times
            // |ds/dmu| <= 3.375): K eps = that, halved for the bound's and l's rounding
            let eps_b = 3.375e-18 / (2.0 * BECKE_DS_BOUND * n as f64);
            // SAFETY: matches xg_becke_tiled: npts points in the order perm (a permutation of
            // 0..npts), the grid arrays and eps of npts points, tp of 3 npts when given (null
            // and unread otherwise); natom atoms' positions, radii, inverses and classes, nbr
            // natom x kn atoms < natom; groups of a power of two points from 2 to the warp's
            // width; per block (blocks of them) n W doubles of dsc, 5 n W + 3 G n of usc, n
            // masks of msc, G n ints of isc and 3 n doubles of gsc; BECKE_THREADS threads and
            // the shared bytes as the kernel lays them out for nw warps; natom 3 accumulators;
            // five statistics when given (null and unwritten otherwise).
            unsafe {
                gpu.launch(
                    &self.kernels.becke_tiled,
                    Launch {
                        grid: (blocks as u32, 1, 1),
                        block: ((nw * ws) as u32, 1, 1),
                        shared_bytes: shared as u32,
                    },
                    &[
                        Arg::I64(self.npts as i64),
                        Arg::I32(n as i32),
                        Arg::I32(bk.kn as i32),
                        Arg::F64(eps_b),
                        Arg::I32(self.becke_screen as i32),
                        Arg::I32(bk.group as i32),
                        Arg::buf(perm),
                        Arg::buf(&self.x),
                        Arg::buf(&self.y),
                        Arg::buf(&self.z),
                        Arg::buf(&self.owner),
                        Arg::buf(&self.vol),
                        Arg::buf(eps),
                        Arg::I32(tp.is_some() as i32),
                        tp.map_or(Arg::Ptr(0), Arg::buf),
                        Arg::buf(&bk.xyz),
                        Arg::buf(&bk.rad),
                        Arg::buf(&bk.irad),
                        Arg::buf(&bk.light),
                        Arg::I32(bk.adjust as i32),
                        Arg::I32(bk.pair_rule as i32),
                        Arg::buf(nbr),
                        Arg::buf_mut(&mut dsc),
                        Arg::buf_mut(&mut usc),
                        Arg::buf_mut(&mut msc),
                        Arg::buf_mut(&mut isc),
                        Arg::buf_mut(&mut gsc),
                        acc.arg(),
                        Arg::I64((n * 3) as i64),
                        stats.as_mut().map_or(Arg::Ptr(0), Arg::buf_mut),
                    ],
                )
            }?;
            let Some(stats) = stats else {
                return Ok((acc, None));
            };
            let st = gpu.download(&stats)?;
            let groups = st[2];
            Ok((
                acc,
                Some(BeckeListStats {
                    groups,
                    list_mean: st[0] as f64 / groups.max(1) as f64,
                    list_max: st[1],
                    list_per_point: st[3] as f64 / self.npts.max(1) as f64,
                    kept_per_point: st[4] as f64 / self.npts.max(1) as f64,
                }),
            ))
        }

        /// The grid response (the weight derivatives with the point motion `tp`, from the
        /// energy density rho zk) and the atoms' sums of the function terms in `facc`.
        #[allow(
            clippy::too_many_arguments,
            reason = "the call's grid arrays and accumulators"
        )]
        fn tail(
            &mut self,
            gpu: &Gpu,
            nsp: usize,
            grid_response: bool,
            rho: &DeviceBuf<f64>,
            dzk: &DeviceBuf<f64>,
            tp: &DeviceBuf<f64>,
            facc: &DetAcc,
            times: &mut GpuXcGradTimes,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            let (npts, natom) = (self.npts, self.natom);
            // grid response: weight derivatives and point motion
            let mut g = vec![[0.0; 3]; natom];
            if grid_response {
                self.becke_tiles(gpu)?;
                let s = gpu.mark()?;
                let mut eps = gpu.alloc_zeros_granted::<f64>(self.workspace.as_ref(), npts)?;
                // SAFETY: matches xg_energy_density; npts points.
                unsafe {
                    gpu.launch(
                        &self.kernels.energy_density,
                        Launch::linear(npts, 256),
                        &[
                            Arg::I64(npts as i64),
                            Arg::I32(nsp as i32),
                            Arg::buf(rho),
                            Arg::buf(dzk),
                            Arg::buf_mut(&mut eps),
                        ],
                    )
                }?;
                let mut becke_stats = None;
                match &self.becke {
                    Some(bk) => {
                        let (acc, st) = self.becke_terms(gpu, bk, &eps, Some(tp))?;
                        becke_stats = st;
                        let h = acc.to_f64(gpu)?;
                        for (a, ga) in g.iter_mut().enumerate().take(bk.natom) {
                            for k in 0..3 {
                                ga[k] += h[3 * a + k];
                            }
                        }
                    }
                    None => {
                        let htp = gpu.download(tp)?;
                        let mut gm = vec![[0.0; 3]; natom];
                        for (p, &own) in self.owner_host.iter().enumerate() {
                            for k in 0..3 {
                                gm[own as usize][k] += htp[3 * p + k];
                            }
                        }
                        super::super::add_atoms(&mut g, &gm);
                        if let Some(grid) = &self.host_grid {
                            let heps = gpu.download(&eps)?;
                            super::super::add_atoms(&mut g, &grid.weight_gradient_contract(&heps));
                        }
                    }
                }
                times.grid_response += s.seconds_until(&gpu.mark()?)?;
                self.last_becke = becke_stats;
            }
            let hf = facc.to_f64(gpu)?;
            for (mu, &a) in self.func_atom.iter().enumerate() {
                for k in 0..3 {
                    g[a][k] += hf[3 * mu + k];
                }
            }
            Ok(g)
        }

        /// The partition weights' derivatives contracted with values `f` per grid point,
        /// sum_k f_k dw_k/dR per atom (each point moving with its owner): linus-grid's
        /// `MolecularGrid::weight_gradient_contract` on the device for Becke's partition (the
        /// grid response's kernel), the host's for the others. For the tests (feature
        /// `testkit`): its buffers are not planned.
        #[cfg(feature = "testkit")]
        pub fn weight_gradient(&mut self, gpu: &Gpu, f: &[f64]) -> Result<Vec<[f64; 3]>, GpuError> {
            if f.len() != self.npts {
                return Err(GpuError::Contract(
                    "XC gradient: one value per grid point".into(),
                ));
            }
            let mut g = vec![[0.0; 3]; self.natom];
            self.becke_tiles(gpu)?;
            if let Some(bk) = &self.becke {
                let eps = gpu.upload(if f.is_empty() { &[0.0] } else { f })?;
                let (acc, st) = self.becke_terms(gpu, bk, &eps, None)?;
                let h = acc.to_f64(gpu)?;
                for (a, ga) in g.iter_mut().enumerate() {
                    for k in 0..3 {
                        ga[k] = h[3 * a + k];
                    }
                }
                self.last_becke = st;
            } else if let Some(grid) = &self.host_grid {
                g = grid.weight_gradient_contract(f);
            }
            Ok(g)
        }

        /// The gradient of density matrices given on the host (nbf x nbf each; one total
        /// density for a closed shell with `restricted`, else alpha and beta).
        pub fn compute(
            &mut self,
            gpu: &Gpu,
            dens: &[&[f64]],
            restricted: bool,
            grid_response: bool,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            let n2 = self.nbf * self.nbf;
            let mut flat = Vec::with_capacity(dens.len() * n2);
            for d in dens {
                if d.len() != n2 {
                    return Err(GpuError::Contract(
                        "XC gradient: a density has the wrong size".into(),
                    ));
                }
                flat.extend_from_slice(d);
            }
            let dd = gpu.upload(if flat.is_empty() { &[0.0] } else { &flat })?;
            self.compute_device(gpu, &dd, restricted, grid_response)
        }

        /// The gradient (natom x 3) of density matrices on the device: `dens` holds one total
        /// density (nbf x nbf, symmetric) for a closed shell with `restricted`, else alpha and
        /// beta one after another. With `grid_response` the grid moves with the atoms (the
        /// exact derivative of the quadrature energy).
        pub fn compute_device(
            &mut self,
            gpu: &Gpu,
            dens: &DeviceBuf<f64>,
            restricted: bool,
            grid_response: bool,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            self.compute_device_with(gpu, dens, restricted, grid_response, None)
        }

        /// As [`GpuXcGrad::compute_device`], with the pointwise functional `func` in place of
        /// libxc when given (crate-internal: VV10); its explicit point derivatives (with
        /// `grid_response`) join the point-motion term.
        pub(crate) fn compute_device_with(
            &mut self,
            gpu: &Gpu,
            dens: &DeviceBuf<f64>,
            restricted: bool,
            grid_response: bool,
            func: Option<&mut PointFn<'_>>,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            let (nbf, npts, natom) = (self.nbf, self.npts, self.natom);
            let n2 = nbf * nbf;
            let nsp = if restricted { 1 } else { 2 };
            if dens.len() < nsp * n2 {
                return Err(GpuError::Contract(
                    "XC gradient: density buffer too small".into(),
                ));
            }
            if self.kind().none || npts == 0 {
                return Ok(vec![[0.0; 3]; natom]);
            }
            if self.bat.is_some() {
                self.compute_batched(gpu, dens, restricted, grid_response, func)
            } else {
                self.compute_blocks(gpu, dens, restricted, grid_response, func)
            }
        }
    }

    // the precision studies' block path of the gradient
    #[cfg(feature = "study")]
    mod study;

    #[cfg(not(feature = "study"))]
    impl GpuXcGrad {
        /// The block path of the XC gradient is a precision-study variant (feature `study`).
        fn compute_blocks(
            &mut self,
            _gpu: &Gpu,
            _dens: &DeviceBuf<f64>,
            _restricted: bool,
            _grid_response: bool,
            _func: Option<&mut PointFn<'_>>,
        ) -> Result<Vec<[f64; 3]>, GpuError> {
            Err(GpuError::NotCovered(
                "XC gradient: the block path (XcScreen::Block) is a precision-study variant: \
                 build linus-gpu with the `study` feature"
                    .into(),
            ))
        }
    }
}
