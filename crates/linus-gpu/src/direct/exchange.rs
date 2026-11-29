//! The exchange matrix of the integral-direct J/K from screened shell quartets:
//! K_ac = sum_bd (ab|cd) D_bd for a symmetric D, the CPU's `linus_ints::JkPlan` semantics on the
//! device.
//!
//! - **Pairs:** the layout of a `JkPlan` of the same options (linus-ints' `BatchedPairs`: the
//!   retained shell pairs sorted by class, primitive count and Schwarz factor, the retained
//!   primitive pairs, their E coefficients over the class's structural nonzeros with the
//!   contraction and spherical transform folded in). The device takes the plan's own arrays, so
//!   the pairs and primitives are the CPU's by construction.
//! - **Quartets:** 8-fold symmetry, the ket pair j at or below the bra pair i in the layout. A
//!   quartet is kept when Q_i Q_j >= thresh and Q_i Q_j kfac max(|D_ac|, |D_ad|, |D_bc|, |D_bd|) >=
//!   thresh (shell-block maxima of |D|), the CPU's exchange rule: the device keeps the CPU's
//!   quartets. A primitive quartet is skipped when Qp_ip Qp_kq f < quartet_prim_factor thresh with
//!   the quartet's own density factor f: its Schwarz bound, so no skipped primitive quartet changes
//!   one integral times a density element (one term of an element of K) by more than that; an
//!   element of K sums up to nb nd such terms of a quartet (49 for f shells). The factor is the
//!   GPU's ([`super::K_PRIM_FACTOR`], 1e-3):
//!   the CPU's rule (1e-2 against the largest f and Qp_kq of a SIMD block of 8 ket pairs) is no
//!   bound the device can mirror cheaply, and 1e-3 keeps K closer to the unscreened primitives than
//!   1e-2 would for 1 % of the time.
//! - **Scan:** a bra pair visits its ket class's pairs in groups sharing a shell, in two passes
//!   (by the first shell c, kept when c is coupled to the bra; by the second shell d, kept when d
//!   is and c is not). A group lists its pairs by Schwarz factor, largest first, so the pairs its
//!   shell's density factor keeps are a prefix found by binary search: the candidates are the kept
//!   pairs (and those whose d is coupled), not every pair.
//! - **Kernels:** the generated `dk_{la}{lb}{lc}{ld}` of [`crate::kernels::directk_gen`]
//!   (tools/intgen/cuda_directk.py), one launch per class pair, one block per bra pair: the scan
//!   and compaction of its kets, then McMurchie-Davidson in SHARK's factorized form and the
//!   digestion into A_ac, A_ad, A_bc, A_bd.
//! - **Determinism:** A is a fixed-point accumulator of two 64-bit integer words per element
//!   (device/detsum2.h: exact integer sums, 2^-56 per addition; the high word only for
//!   contributions above 2^-21, so most additions are one atomic where detsum's are three), K =
//!   A + A^T at the end: bitwise the same run to run whatever the order of the additions. The setup
//!   checks that no element can receive more additions than the low word holds.
//!
//! - **Operator:** 1/r, or linus-ints' attenuated `coulomb / r + long_range erf(omega r) / r`
//!   (range-separated hybrids' exchange, `GpuExchange::set_operator`): the kernels compiled with
//!   `DK_ATTEN` (operator.cuh; the variant and its arguments by [`super::operator_prelude`] and
//!   `operator_args`, the gradient's rule too), whose Boys stage sums the two terms' (the R
//!   recursion is linear in them), and the density factors scaled by the operator's Schwarz factor
//!   (`Operator::schwarz_factor`, |coulomb| + |long_range|: erf(omega r) / r and erfc(omega r) / r
//!   are both positive definite, so the Coulomb Schwarz factors bound the attenuated integrals),
//!   as the CPU's `k_fac`.
//!
//! - **Forms:** the class pairs' kernels share the scan; their quartets are computed by
//!   straight-line code (one thread per quartet and chunk of ket functions) or, for the class
//!   pairs past the straight-line budget ((dd|dp), (dd|dd) and 20 with f shells), the block form
//!   (tools/intgen/cuda_directk.py's `emit_block`: the block on a batch of quartets, R tensors in
//!   shared memory, threads over Hermite indices and functions; [`DkForm::threads`] per block,
//!   dynamic shared memory [`DkForm::smem`], a bra pair's kets split over several blocks), in the
//!   geometry of the device's class ([`BlockForm`]).
//!
//! Coverage: [`super::covers`] (orbital l <= 3, spherical d and f).

use super::i32_index;
use crate::cpu::{BasisSet, JkOptions, JkPlan, Operator, PairSet};
use crate::detsum::MAX_ADDITIONS2;
use crate::error::GpuError;
use crate::kernels::directk_gen::{DkForm, DkKernel, KERNELS, OPERATOR, PINFO, PREC};

/// The pairs of one class in the layout (a contiguous range), with its angular momenta and its
/// shell groups: by first shell (`gc0..gc1`) and by second shell (`gd0..gd1`).
#[derive(Clone, Copy, Debug)]
pub struct ClassRange {
    pub la: usize,
    pub lb: usize,
    pub start: usize,
    pub end: usize,
    pub gc: (usize, usize),
    pub gd: (usize, usize),
}

/// The packed host data of the exchange (module docs): no GPU needed.
#[derive(Clone, Debug)]
pub struct ExchangeHost {
    pub nbf: usize,
    pub ns: usize,
    /// Per shell: first function, functions.
    pub ao: Vec<i32>,
    pub nf: Vec<i32>,
    /// Per pair: [sa, sb, first primitive, primitives].
    pub pinfo: Vec<i32>,
    /// Per pair: its Schwarz factor, the offset of its E values.
    pub pq: Vec<f64>,
    pub peo: Vec<i64>,
    /// Per primitive: [p, Px, Py, Pz, Qp].
    pub prim: Vec<f64>,
    /// The E values (per primitive the class's nonzeros in pattern order).
    pub pe: Vec<f64>,
    /// The shell groups (module docs): per group [shell, first, end] into `gperm`, the group's
    /// pairs by Schwarz factor (largest first, ties by layout index), and `gpq`, their factors.
    pub gperm: Vec<i32>,
    pub gpq: Vec<f64>,
    pub ginfo: Vec<i32>,
    /// The classes with pairs, in class order.
    pub classes: Vec<ClassRange>,
    /// Per class pair (bra class at or above the ket class: `classes[b]`, `classes[k]` for
    /// b in order and k <= b, the launches' order): the most additions its kernel can make to one
    /// element of the accumulator in a build (the bound below; their sum is the setup's headroom
    /// check against [`MAX_ADDITIONS2`]).
    pub adds_bound: Vec<u64>,
}

impl ExchangeHost {
    /// The data of a `JkPlan` over `pairs` (built here when None) with the options `opts`.
    pub fn new(
        basis: &BasisSet,
        pairs: Option<&PairSet>,
        opts: JkOptions,
    ) -> Result<ExchangeHost, GpuError> {
        super::covers(basis).map_err(GpuError::NotCovered)?;
        let built;
        let set = match pairs.filter(|p| p.is_default_set_of(basis)) {
            Some(p) => p,
            None => {
                built = PairSet::build(basis, crate::cpu::PairOptions::default());
                &built
            }
        };
        let plan = JkPlan::new(basis, set, opts)
            .map_err(|e| GpuError::Contract(format!("direct exchange: the pair layout: {e}")))?;
        let bp = plan.layout();
        let mut classes = Vec::new();
        for (ci, c) in bp.classes.iter().enumerate() {
            let range: Vec<usize> = bp
                .pairs
                .iter()
                .enumerate()
                .filter(|(_, p)| p.class as usize == ci)
                .map(|(k, _)| k)
                .collect();
            let (Some(&start), Some(&last)) = (range.first(), range.last()) else {
                continue;
            };
            if last + 1 - start != range.len() {
                return Err(GpuError::Contract(
                    "direct exchange: a class's pairs are not contiguous in the layout".into(),
                ));
            }
            if !c.generated {
                return Err(GpuError::NotCovered(format!(
                    "direct exchange: the ({}{}) pairs' E pattern is not the generated one",
                    c.la, c.lb
                )));
            }
            classes.push(ClassRange {
                la: c.la,
                lb: c.lb,
                start,
                end: last + 1,
                gc: (0, 0),
                gd: (0, 0),
            });
        }
        // the layout sorts the pairs by class order, which the kernels' bra >= ket relies on
        if classes.windows(2).any(|w| w[0].end > w[1].start) {
            return Err(GpuError::Contract(
                "direct exchange: the layout's classes are out of order".into(),
            ));
        }
        // the kernels' layout (PINFO ints per pair, PREC doubles per primitive): the records'
        // array types check their lengths
        let mut pinfo = Vec::with_capacity(PINFO * bp.pairs.len());
        let mut pq = Vec::with_capacity(bp.pairs.len());
        let mut peo = Vec::with_capacity(bp.pairs.len());
        for p in &bp.pairs {
            let rec: [i32; PINFO] = [
                i32_index(p.sa, "direct exchange: shell")?,
                i32_index(p.sb, "direct exchange: shell")?,
                i32_index(p.prim, "direct exchange: primitive")?,
                i32_index(p.nprim, "direct exchange: primitive count")?,
            ];
            pinfo.extend_from_slice(&rec);
            pq.push(p.q);
            peo.push(p.e as i64);
        }
        // the shell groups of each class: its pairs by first shell, then by second shell, each
        // group's pairs by Schwarz factor, largest first
        let (mut gperm, mut gpq, mut ginfo) = (Vec::new(), Vec::new(), Vec::new());
        for c in classes.iter_mut() {
            for second in [false, true] {
                let shell = |k: usize| {
                    let p = &bp.pairs[k];
                    if second {
                        p.sb
                    } else {
                        p.sa
                    }
                };
                let mut ks: Vec<usize> = (c.start..c.end).collect();
                ks.sort_by(|&x, &y| {
                    shell(x)
                        .cmp(&shell(y))
                        .then(bp.pairs[y].q.total_cmp(&bp.pairs[x].q))
                        .then(x.cmp(&y))
                });
                let g0 = ginfo.len() / 3;
                let mut x = 0;
                while x < ks.len() {
                    let s0 = shell(ks[x]);
                    let first = gperm.len();
                    while x < ks.len() && shell(ks[x]) == s0 {
                        gperm.push(i32_index(ks[x], "direct exchange: pair")?);
                        gpq.push(bp.pairs[ks[x]].q);
                        x += 1;
                    }
                    ginfo.extend_from_slice(&[
                        i32_index(s0, "direct exchange: shell")?,
                        i32_index(first, "direct exchange: pair")?,
                        i32_index(gperm.len(), "direct exchange: pair")?,
                    ]);
                }
                if second {
                    c.gd = (g0, ginfo.len() / 3);
                } else {
                    c.gc = (g0, ginfo.len() / 3);
                }
            }
        }
        // the accumulator's low word holds MAX_ADDITIONS2 additions to one element (detsum2.h).
        // Element (x, y) of A takes additions from the quartets of a bra pair on shell x and a ket
        // pair on shell y (bra class at or above the ket class), each its kernel's `adds` per
        // coincidence of shells: a pair of one shell twice puts both its rows on x (counted
        // twice). Bounded per class pair by the classes' largest counts of such pairs on one
        // shell (tests/direct.rs measures each kernel's additions against it).
        let mut per_shell = vec![0usize; basis.shells.len() * classes.len()];
        for (ci, c) in classes.iter().enumerate() {
            for p in &bp.pairs[c.start..c.end] {
                let (a, b) = (p.sa as usize, p.sb as usize);
                if a == b {
                    per_shell[a * classes.len() + ci] += 2;
                } else {
                    per_shell[a * classes.len() + ci] += 1;
                    per_shell[b * classes.len() + ci] += 1;
                }
            }
        }
        let most: Vec<u64> = (0..classes.len())
            .map(|ci| {
                (0..basis.shells.len())
                    .map(|x| per_shell[x * classes.len() + ci])
                    .max()
                    .unwrap_or(0) as u64
            })
            .collect();
        let mut adds_bound = Vec::new();
        for (bi, b) in classes.iter().enumerate() {
            for (ki, k) in classes[..=bi].iter().enumerate() {
                let x = kernel_index(b, k).ok_or_else(|| {
                    GpuError::NotCovered(format!(
                        "direct exchange: no kernel for ({}{}|{}{})",
                        b.la, b.lb, k.la, k.lb
                    ))
                })?;
                let adds = KERNELS[x].adds as u64;
                adds_bound.push(most[bi].saturating_mul(most[ki]).saturating_mul(adds));
            }
        }
        let additions = adds_bound.iter().fold(0u64, |a, &b| a.saturating_add(b));
        if additions > MAX_ADDITIONS2 {
            return Err(GpuError::NotCovered(format!(
                "direct exchange: up to {additions} additions to one element of its accumulator, \
                 beyond the {MAX_ADDITIONS2} it holds"
            )));
        }
        let mut prim = Vec::with_capacity(PREC * bp.p.len());
        for k in 0..bp.p.len() {
            let c = bp.pc[k];
            let rec: [f64; PREC] = [bp.p[k], c[0], c[1], c[2], bp.qp[k]];
            prim.extend_from_slice(&rec);
        }
        Ok(ExchangeHost {
            nbf: basis.nbf,
            ns: basis.shells.len(),
            ao: basis
                .shells
                .iter()
                .map(|s| i32_index(s.ao_start, "direct exchange: function"))
                .collect::<Result<_, _>>()?,
            nf: basis.shells.iter().map(|s| s.nfunc() as i32).collect(),
            pinfo,
            pq,
            peo,
            prim,
            pe: bp.e.clone(),
            gperm,
            gpq,
            ginfo,
            classes,
            adds_bound,
        })
    }

    /// The retained shell pairs.
    pub fn npairs(&self) -> usize {
        self.pq.len()
    }
}

/// What the exchange's profiling records (`DirectJkOptions::profile`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// The production kernels.
    #[default]
    Off,
    /// The kernels' statistics (kets scanned, quartets kept: DK_STATS) and a pair of device
    /// events around each launch (its class pair's seconds).
    Stats,
    /// [`Profile::Stats`], and the additions to each element of the accumulator (DK_COUNT, the
    /// measure of the setup's headroom bound: one more atomic per addition, so the build's times
    /// are not those of the other modes).
    Additions,
}

impl Profile {
    /// Whether anything is profiled.
    pub fn on(self) -> bool {
        self != Profile::Off
    }
}

/// A class pair's profile of a build (`GpuExchange::class_counts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassCounts {
    /// The kernel (`dk_{la}{lb}{lc}{ld}`).
    pub name: &'static str,
    /// Kets scanned and quartets kept.
    pub scanned: u64,
    pub kept: u64,
    /// The most additions to one element of the accumulator ([`ExchangeHost::adds_bound`] bounds
    /// it; [`Profile::Additions`] only, else 0).
    pub most_adds: u64,
}

/// The kernel of the class pair (bra classes `b`, ket classes `k`).
fn kernel_index(b: &ClassRange, k: &ClassRange) -> Option<usize> {
    KERNELS
        .iter()
        .position(|x| x.classes == (b.la, b.lb, k.la, k.lb))
}

/// The exchange's fixed-point accumulator (`dk_add`, `dk_value`, `dk_put`): two 64-bit integer
/// words per element, deterministic in any order of the additions ([`crate::detsum`]'s two-word
/// format).
pub(crate) const ACC_SRC: &str = crate::detsum::DEVICE_SRC2;

/// The block form's geometry, one per device class (tools/intgen/cuda_directk.py's RICH and LEAN):
/// the same integrals and sums either way, so the same K bit for bit; only the speed differs.
/// The caller chooses ([`DirectJkOptions::block_form`](super::DirectJkOptions::block_form):
/// linus's device policy, `DevicePolicy::k_block_rich`, by decision D27's class).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockForm {
    /// The FP64-rich cards (H200 measured; H100 and A100 by D27's class, unmeasured): 256
    /// threads per block with register tiles, tuned on the H200.
    Rich,
    /// The others: FP64 at 1/32-1/64 of FP32 (RTX PRO 6000 measured; L40S, A40, T4 by class),
    /// and B200, B300, Thor and GB10 (D27's class, unmeasured): 128 threads, no tiles, but for
    /// the class pairs the rich geometry also runs faster on the RTX.
    Lean,
}

impl BlockForm {
    /// The form of a device by decision D27's class (`DeviceInfo::fp64_rich`), as linus's device
    /// policy chooses it: for the crate's tests and benchmarks.
    #[cfg(all(feature = "gpu", any(test, feature = "testkit")))]
    pub fn of_device(info: &crate::DeviceInfo) -> Self {
        if info.fp64_rich() {
            BlockForm::Rich
        } else {
            BlockForm::Lean
        }
    }

    /// The kernel form of a class pair for this device class.
    pub fn of(self, k: &DkKernel) -> &DkForm {
        match self {
            BlockForm::Rich => &k.rich,
            BlockForm::Lean => &k.lean,
        }
    }
}

/// The source of a generated exchange kernel's form as the engine compiles it for `profile` and
/// the operator `op`: the profile's defines, the operator's variant ([`super::operator_prelude`]),
/// the operator header, the fixed-point accumulator, then the kernel.
pub fn kernel_source(k: &DkForm, profile: Profile, op: Operator) -> String {
    let profile = match profile {
        Profile::Off => "",
        Profile::Stats => "#define DK_STATS\n",
        Profile::Additions => "#define DK_STATS\n#define DK_COUNT\n",
    };
    format!(
        "{profile}{}{OPERATOR}\n{ACC_SRC}\n{}",
        super::operator_prelude(op),
        k.source
    )
}

#[cfg(feature = "gpu")]
pub use device::GpuExchange;

#[cfg(feature = "gpu")]
mod device {
    use super::super::{compile_with_smem, operator_args, split_blocks, square, square_mut};
    use super::*;
    use crate::blas::{MatMut, MatRef};
    use crate::detsum::words2;
    use crate::kernels::boys::boys_table;
    use crate::{Arg, DeviceBuf, Gpu, Kernel, Launch};

    /// One launch of a class pair: its kernel, the bra pairs [ib0, ib0 + nbra), the ket class's
    /// shell groups by first and second shell, whether both are of one class (kets up to the
    /// bra).
    struct ClassPair {
        name: &'static str,
        /// The kernel's form for the device's class.
        form: &'static DkForm,
        kernel: Kernel,
        /// The kernel of the attenuated operator, compiled when an operator needs it.
        attenuated: Option<Kernel>,
        ib0: usize,
        nbra: usize,
        /// Blocks per bra pair (the block form's kernels split a bra pair's kets over them).
        split: usize,
        gc: (usize, usize),
        gd: (usize, usize),
        same: bool,
    }

    /// The device exchange (module docs).
    pub struct GpuExchange {
        nbf: usize,
        ns: usize,
        ao: DeviceBuf<i32>,
        nf: DeviceBuf<i32>,
        pinfo: DeviceBuf<i32>,
        pq: DeviceBuf<f64>,
        peo: DeviceBuf<i64>,
        prim: DeviceBuf<f64>,
        pe: DeviceBuf<f64>,
        gperm: DeviceBuf<i32>,
        gpq: DeviceBuf<f64>,
        ginfo: DeviceBuf<i32>,
        btab: DeviceBuf<f64>,
        dmax: DeviceBuf<f64>,
        /// The fixed-point accumulator A of nbf^2 elements (detsum2.h's layout; profiling: then
        /// a count of additions per element).
        acc: DeviceBuf<u64>,
        launches: Vec<ClassPair>,
        /// Device seconds per class pair's launch, summed over the builds.
        class_seconds: Vec<f64>,
        /// Per class pair's launch: the kets scanned, the quartets kept and the most additions
        /// to one element of A, the last build's (profiling only; else unused words).
        stats: DeviceBuf<u64>,
        /// Profiling: the kernels with their statistics, a pair of device events per launch.
        profile: Profile,
        /// [`Profile::Additions`]: the most additions to one element in a launch
        /// (`dk_count_max`).
        count_max: Option<Kernel>,
        shell_max: Kernel,
        symmetrize: Kernel,
        prim_factor: f64,
        /// The exchange operator (`GpuExchange::set_operator`).
        op: Operator,
        bytes: usize,
    }

    /// Statistics words per launch when profiling: the kets scanned, the quartets kept (the
    /// kernels' DK_STATS counters) and the most additions to one element of the accumulator
    /// (`dk_count_max` over detsum2.h's DK_COUNT counts).
    const STATS: usize = 3;

    /// Blocks per SM the split of a bra pair's kets aims at ([`split_blocks`]). An SM runs one
    /// block of the rich form (256 threads of 255 registers) or two of the lean (128 threads) at a
    /// time; 16 blocks per SM balance the bra pairs' unequal kets (the rich form on the H200,
    /// u1an39/def2-TZVP: its class pairs 2 % faster than with 8, 24 no better; the lean form on
    /// the RTX PRO 6000 gained too; docs/internal/h2/direct-k-f.md section 6).
    const SPLIT_BLOCKS_PER_SM: usize = 16;

    /// A class pair's kernel `name` in `form` for `profile` and the operator `op` (its variant:
    /// [`kernel_source`]), allowed its dynamic shared memory.
    fn compile(
        gpu: &Gpu,
        name: &str,
        form: &DkForm,
        profile: Profile,
        op: Operator,
    ) -> Result<Kernel, GpuError> {
        compile_with_smem(gpu, name, &kernel_source(form, profile, op), form.smem)
    }

    impl GpuExchange {
        /// Uploads `host` and compiles the kernels of its class pairs in `form` for `profile`;
        /// primitive quartets are screened at `prim_factor` times a build's threshold.
        pub fn new(
            gpu: &Gpu,
            host: &ExchangeHost,
            prim_factor: f64,
            profile: Profile,
            form: BlockForm,
        ) -> Result<Self, GpuError> {
            let n2 = host.nbf * host.nbf;
            let src = super::super::MODULE.source();
            let support = |e: &str| gpu.kernel(super::super::MODULE.name, &src, e);
            let sms = gpu.info().sm_count.max(1) as usize;
            let mut launches = Vec::new();
            for (bi, b) in host.classes.iter().enumerate() {
                for k in &host.classes[..=bi] {
                    let x = kernel_index(b, k).ok_or_else(|| {
                        GpuError::NotCovered(format!(
                            "direct exchange: no kernel for ({}{}|{}{})",
                            b.la, b.lb, k.la, k.lb
                        ))
                    })?;
                    let dk = &KERNELS[x];
                    let kf = form.of(dk);
                    launches.push(ClassPair {
                        name: dk.name,
                        form: kf,
                        kernel: compile(gpu, dk.name, kf, profile, Operator::Coulomb)?,
                        attenuated: None,
                        ib0: b.start,
                        nbra: b.end - b.start,
                        split: split_blocks(kf.smem, b.end - b.start, sms, SPLIT_BLOCKS_PER_SM),
                        gc: k.gc,
                        gd: k.gd,
                        same: b.start == k.start,
                    });
                }
            }
            let mut e = GpuExchange {
                nbf: host.nbf,
                ns: host.ns,
                ao: gpu.upload(&host.ao)?,
                nf: gpu.upload(&host.nf)?,
                pinfo: gpu.upload(&host.pinfo)?,
                pq: gpu.upload(&host.pq)?,
                peo: gpu.upload(&host.peo)?,
                prim: gpu.upload(&host.prim)?,
                pe: gpu.upload(&host.pe)?,
                gperm: gpu.upload(&host.gperm)?,
                gpq: gpu.upload(&host.gpq)?,
                ginfo: gpu.upload(&host.ginfo)?,
                btab: gpu.upload(&boys_table())?,
                dmax: gpu.alloc_zeros(host.ns * host.ns)?,
                acc: gpu
                    .alloc_zeros(words2(n2) + if profile == Profile::Additions { n2 } else { 0 })?,
                class_seconds: vec![0.0; launches.len()],
                stats: gpu.alloc_zeros(STATS * launches.len().max(1))?,
                launches,
                count_max: if profile == Profile::Additions {
                    Some(support("dk_count_max")?)
                } else {
                    None
                },
                shell_max: support("dk_shell_max")?,
                symmetrize: support("dk_symmetrize")?,
                prim_factor,
                profile,
                op: Operator::Coulomb,
                bytes: 0,
            };
            e.bytes = e.ao.bytes()
                + e.nf.bytes()
                + e.pinfo.bytes()
                + e.pq.bytes()
                + e.peo.bytes()
                + e.prim.bytes()
                + e.pe.bytes()
                + e.gperm.bytes()
                + e.gpq.bytes()
                + e.ginfo.bytes()
                + e.btab.bytes()
                + e.dmax.bytes()
                + e.acc.bytes()
                + e.stats.bytes();
            Ok(e)
        }

        /// Device bytes the engine holds.
        pub fn device_bytes(&self) -> usize {
            self.bytes
        }

        /// The device bytes [`GpuExchange::new`] takes for `host` with `profile`, from the host
        /// data's sizes alone (no device): linus's plan sizes `jk: exact` with it before any
        /// setup. Equal to the engine's [`GpuExchange::device_bytes`] (tests/direct.rs).
        pub fn bytes_for(host: &ExchangeHost, profile: Profile) -> usize {
            let n2 = host.nbf * host.nbf;
            let c = host.classes.len();
            // a launch per class pair (bra class at or above the ket class)
            let launches = c * (c + 1) / 2;
            let acc = words2(n2) + if profile == Profile::Additions { n2 } else { 0 };
            let i32s = host.ao.len()
                + host.nf.len()
                + host.pinfo.len()
                + host.gperm.len()
                + host.ginfo.len();
            let words = host.pq.len()
                + host.peo.len()
                + host.prim.len()
                + host.pe.len()
                + host.gpq.len()
                + boys_table().len()
                + host.ns * host.ns
                + acc
                + STATS * launches.max(1);
            4 * i32s + 8 * words
        }

        /// The exchange operator of the builds from now on (module docs): 1/r (the default),
        /// or an attenuated or long-range one, whose kernels (one variant for all of them) are
        /// compiled here once.
        pub fn set_operator(&mut self, gpu: &Gpu, op: Operator) -> Result<(), GpuError> {
            if !op.is_coulomb() {
                for c in self.launches.iter_mut().filter(|c| c.attenuated.is_none()) {
                    c.attenuated = Some(compile(gpu, c.name, c.form, self.profile, op)?);
                }
            }
            self.op = op;
            Ok(())
        }

        /// The exchange operator.
        pub fn operator(&self) -> Operator {
            self.op
        }

        /// Each class pair's kernel with its registers and local bytes per thread.
        pub fn kernel_resources(&self) -> Vec<(&'static str, i32, i32)> {
            self.launches
                .iter()
                .map(|c| {
                    (
                        c.name,
                        c.kernel.registers().unwrap_or(-1),
                        c.kernel.local_bytes().unwrap_or(-1),
                    )
                })
                .collect()
        }

        /// The device seconds of each class pair's kernel (`dk_{la}{lb}{lc}{ld}`), summed over
        /// the builds (profiling; zero otherwise).
        pub fn class_seconds(&self) -> Vec<(&'static str, f64)> {
            self.launches
                .iter()
                .zip(&self.class_seconds)
                .map(|(c, &s)| (c.name, s))
                .collect()
        }

        /// Each class pair's kets scanned, quartets kept and most additions to one element of
        /// the accumulator (against its `ExchangeHost::adds_bound`; [`Profile::Additions`]) in the
        /// last build (profiling; zero otherwise; synchronizes).
        pub fn class_counts(&self, gpu: &Gpu) -> Result<Vec<ClassCounts>, GpuError> {
            let v = gpu.download(&self.stats)?;
            Ok(self
                .launches
                .iter()
                .enumerate()
                .map(|(x, c)| ClassCounts {
                    name: c.name,
                    scanned: v[STATS * x],
                    kept: v[STATS * x + 1],
                    most_adds: v[STATS * x + 2],
                })
                .collect())
        }

        /// K = sum_bd (ab|cd) D_bd of the symmetric `dens` (nbf x nbf) times `scale`, quartets
        /// screened at `thresh` (module docs): every element of `k` (nbf x nbf) written.
        pub fn exchange(
            &mut self,
            gpu: &Gpu,
            dens: MatRef<'_, f64>,
            thresh: f64,
            scale: f64,
            k: MatMut<'_, f64>,
        ) -> Result<(), GpuError> {
            let (nbf, ns) = (self.nbf, self.ns);
            square(&dens, nbf, "direct exchange")?;
            square_mut(&k, nbf, "direct exchange")?;
            // SAFETY: matches dk_shell_max; ns^2 outputs, the shells' functions within the
            // nbf^2 density (checked above).
            unsafe {
                gpu.launch(
                    &self.shell_max,
                    Launch::linear(ns * ns, 128),
                    &[
                        Arg::I64(ns as i64),
                        Arg::buf(&self.ao),
                        Arg::buf(&self.nf),
                        dens.ptr().into(),
                        Arg::I64(nbf as i64),
                        Arg::buf_mut(&mut self.dmax),
                    ],
                )
            }?;
            gpu.zero(&mut self.acc)?;
            let profile = self.profile.on();
            if profile {
                gpu.zero(&mut self.stats)?;
            }
            // profiling: device events around each launch (its class pair's seconds)
            let mut marks = Vec::new();
            let op = self.op;
            // the operator's kernel arguments (operator.cuh), after the kernels' own
            let extra = operator_args(op);
            for (x, c) in self.launches.iter().enumerate() {
                if c.nbra == 0 {
                    continue;
                }
                let cfg = Launch {
                    grid: (c.nbra as u32, c.split as u32, 1),
                    block: (c.form.threads, 1, 1),
                    shared_bytes: c.form.smem,
                };
                let kernel = if op.is_coulomb() {
                    &c.kernel
                } else {
                    c.attenuated.as_ref().ok_or_else(|| {
                        GpuError::Contract("direct exchange: the operator's kernels".into())
                    })?
                };
                let args = [
                    Arg::I64(c.ib0 as i64),
                    Arg::I32(c.same as i32),
                    Arg::buf(&self.gperm),
                    Arg::buf(&self.gpq),
                    Arg::buf(&self.ginfo),
                    Arg::I64(c.gc.0 as i64),
                    Arg::I64(c.gc.1 as i64),
                    Arg::I64(c.gd.0 as i64),
                    Arg::I64(c.gd.1 as i64),
                    Arg::buf(&self.pinfo),
                    Arg::buf(&self.pq),
                    Arg::buf(&self.peo),
                    Arg::buf(&self.prim),
                    Arg::buf(&self.pe),
                    Arg::buf(&self.ao),
                    Arg::buf(&self.dmax),
                    Arg::I64(ns as i64),
                    dens.ptr().into(),
                    Arg::I64(nbf as i64),
                    Arg::buf(&self.btab),
                    Arg::F64(thresh),
                    Arg::F64(self.prim_factor * thresh),
                    // the density factors' scale: the operator's Schwarz factor
                    Arg::F64(op.schwarz_factor()),
                    Arg::buf_mut(&mut self.acc),
                    Arg::from(self.stats.at(STATS * x)),
                ];
                let all: Vec<Arg> = args.iter().chain(&extra).copied().collect();
                let before = if profile { Some(gpu.mark()?) } else { None };
                // SAFETY: matches dk_{la}{lb}{lc}{ld} (with the operator's arguments when
                // attenuated, operator.cuh); `split` blocks per bra pair of the range (gridDim.y,
                // which only the block form's kernels read: the others take 1), kets within the
                // layout's pairs; the pair, primitive and E arrays of the layout, the shell groups;
                // dmax ns^2; the density nbf^2; the accumulator's words of nbf^2 elements (and
                // their counts with Profile::Additions: DK_COUNT); the launch's statistics words;
                // the kernel's dynamic shared memory (allowed at compile).
                unsafe { gpu.launch(kernel, cfg, &all) }?;
                if let Some(before) = before {
                    marks.push((x, before, gpu.mark()?));
                    if let Some(count_max) = &self.count_max {
                        let n2 = nbf * nbf;
                        // SAFETY: matches dk_count_max; n2 threads over the accumulator's
                        // counts (Profile::Additions: words2(n2) + n2 words), one statistics
                        // word.
                        unsafe {
                            gpu.launch(
                                count_max,
                                Launch::linear(n2, 256),
                                &[
                                    Arg::I64(n2 as i64),
                                    Arg::buf_mut(&mut self.acc),
                                    Arg::from(self.stats.at(STATS * x + 2)),
                                ],
                            )
                        }?;
                    }
                }
            }
            // SAFETY: matches dk_symmetrize; nbf^2 outputs from the accumulator of nbf^2
            // elements.
            unsafe {
                gpu.launch(
                    &self.symmetrize,
                    Launch::linear(nbf * nbf, 256),
                    &[
                        Arg::I64(nbf as i64),
                        Arg::buf(&self.acc),
                        Arg::F64(scale),
                        k.ptr().into(),
                    ],
                )
            }?;
            for (x, before, after) in marks {
                self.class_seconds[x] += before.seconds_until(&after)?;
            }
            Ok(())
        }
    }
}
