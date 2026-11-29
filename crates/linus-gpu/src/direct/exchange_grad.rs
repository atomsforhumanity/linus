//! The exchange part of the integral-direct J/K's gradient on the device: the nuclear derivative
//! of sum_t c_t sum_abcd (ab|cd) X_t,ac X_t,bd (closed shell: the total density with c = -a_x/4;
//! open shell: each spin density with -a_x/2), the CPU's four-center gradient (linus-ints'
//! `Eri4DerivPlan` with exchange terms) on the device.
//!
//! - **Pairs:** the CPU's derivative pairs (a `PairSet` of derivative order one: every primitive
//!   pair above its cut, E and the A-derivative expansion EA), oriented with the shell of higher
//!   l first as the kernels need (a pair stored the other way round is rebuilt so, as the PCM
//!   engine packs its pairs), sorted by class. Pairs that cannot enter a kept quartet (the CPU's
//!   bra screen, Qd_k Qmax + Q_k Qdmax < thresh) are left out.
//! - **Quartets:** every ordered pair of pairs (i, j): the bra's derivatives d/dA and d/dB of
//!   (ab|cd), twice, give the gradient (the ket's are those of its own visits as a bra; 4-fold
//!   symmetry). A quartet is kept by the CPU's test (`grad_4c_into`: the derivative Schwarz
//!   factors times the shell-block maxima of the densities), so the device computes the CPU's
//!   quartets, with every primitive pair (the CPU's gradient screens no primitives).
//! - **Kernels:** the generated `dkg_{la}{lb}{lc}{ld}` of [`crate::kernels::directk_grad_gen`]
//!   (tools/intgen/cuda_directk_grad.py), one launch per ordered class pair, one block per bra
//!   pair: the scan of the ket class's pairs in groups sharing their first shell (each group's
//!   pairs by max(Q, Qd), largest first: the candidates a bound keeps are a prefix), the CPU's
//!   test, then McMurchie-Davidson one Hermite degree up on the bra, contracted with the
//!   quartet's exchange density. The class pairs past the straight-line budget take the block
//!   form (the whole block on a batch of quartets, the R tensors in dynamic shared memory,
//!   [`DkgKernel::smem`]), whose launches split a bra pair's kets over several blocks.
//! - **Determinism:** each thread sums its quartets in a fixed order, each block its threads in a
//!   fixed tree, and the block adds its bra's atoms in fixed point ([`crate::detsum`]): bitwise
//!   the same run to run.
//! - **Operator:** 1/r, or linus-ints' attenuated `coulomb / r + long_range erf(omega r) / r` (a
//!   range-separated hybrid's exchange, [`ExchangeGradHost::op`]): the kernels compiled with
//!   `DK_ATTEN` (the energy's operator.cuh: only the Boys stage changes; the variant and its
//!   arguments by [`super::operator_prelude`] and `operator_args`, the energy's rule), the
//!   quartets screened at the operator's threshold (`Operator::screen_threshold`: the threshold
//!   over the operator's Schwarz factor, [`ExchangeGradHost::screen`]), as the CPU's
//!   `grad_4c_into`.
//!
//! Coverage: [`super::covers_gradient`] (orbital l <= 3, spherical d and f).

use super::i32_index;
use crate::cpu::{pair_data, BasisSet, DerivOrder, Operator, PairSet, ShellView};
use crate::error::GpuError;
use crate::kernels::directk_gen::OPERATOR;
use crate::kernels::directk_grad_gen::{DkgKernel, CLASSES, PINFO, PREC, RECORDS};
use crate::kernels::eri3c_class::e_pattern;
use rayon::prelude::*;

/// The pairs of one class in the layout (a contiguous range), with its angular momenta and its
/// shell groups (by first shell: `groups.0..groups.1` in `ginfo`).
#[derive(Clone, Copy, Debug)]
pub struct GradClass {
    pub la: usize,
    pub lb: usize,
    pub start: usize,
    pub end: usize,
    pub groups: (usize, usize),
}

/// The packed host data of the exchange gradient (module docs): no GPU needed.
#[derive(Clone, Debug)]
pub struct ExchangeGradHost {
    pub nbf: usize,
    pub ns: usize,
    pub natom: usize,
    /// Per shell: first function, functions, atom.
    pub ao: Vec<i32>,
    pub nf: Vec<i32>,
    pub atom: Vec<i32>,
    /// Per pair: [sa, sb, first primitive, primitives, s1, s2] (sa the shell of higher l, the
    /// kernels' orientation; s1, s2 the CPU's).
    pub pinfo: Vec<i32>,
    /// Per pair: its Schwarz factor, its derivative Schwarz factor (the CPU's), the offset of
    /// its records in `rec`.
    pub pq: Vec<f64>,
    pub pqd: Vec<f64>,
    pub peo: Vec<i64>,
    /// Per primitive: [p, Px, Py, Pz].
    pub prim: Vec<f64>,
    /// Per primitive: the E nonzeros, then those of EA_x, EA_y, EA_z (each in its pattern's
    /// order).
    pub rec: Vec<f64>,
    /// The shell groups: per group [shell, first, end] into `gperm`, the group's pairs by
    /// max(Q, Qd) (largest first, ties by layout index), and `gkey`, those keys.
    pub gperm: Vec<i32>,
    pub gkey: Vec<f64>,
    pub ginfo: Vec<i32>,
    /// The classes with pairs, in class order.
    pub classes: Vec<GradClass>,
    /// The largest Schwarz and derivative Schwarz factors of the CPU's pairs.
    pub qmax: f64,
    pub qdmax: f64,
    /// The exchange operator (its coefficients included; 1/r for HF and global hybrids, whose
    /// fraction is the gradient's coefficient), the threshold the pairs were packed for (the
    /// gradient's, before the operator's factor) and the quartets' threshold, the operator's
    /// (module docs): set by the packing only, so no gradient screens tighter than its pairs.
    op: Operator,
    thresh: f64,
    screen: f64,
}

/// A pattern of structural nonzeros (Hermite index, function pair).
type Pattern = Vec<(usize, usize)>;

/// A record's layout for the class (la, lb): its E and EA_k patterns.
fn record_patterns(la: usize, lb: usize) -> (Pattern, [Pattern; 3]) {
    (
        e_pattern(la, lb, None),
        [0, 1, 2].map(|k| e_pattern(la, lb, Some((0, k)))),
    )
}

/// FNV-1a (64-bit, a value per step) over a record's patterns in order (E, then EA_x, EA_y, EA_z:
/// each its length, then its entries): the generator's `record_fingerprint`.
fn record_fingerprint(pe: &Pattern, pa: &[Pattern; 3]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut fold = |v: usize| h = (h ^ v as u64).wrapping_mul(0x0100_0000_01b3);
    for pat in std::iter::once(pe).chain(pa) {
        fold(pat.len());
        for &(t, f) in pat {
            fold(t);
            fold(f);
        }
    }
    h
}

/// The host's records against the kernels' (the generator's `RECORDS`, from its own patterns):
/// Err where a class's E or EA_k nonzeros differ in number or in their entries.
fn check_records() -> Result<(), GpuError> {
    for (&(la, lb), &(ne, na, fp)) in CLASSES.iter().zip(RECORDS) {
        let (pe, pa) = record_patterns(la, lb);
        let host = (
            pe.len(),
            pa.each_ref().map(Vec::len),
            record_fingerprint(&pe, &pa),
        );
        if host != (ne, na, fp) {
            return Err(GpuError::Contract(format!(
                "direct exchange gradient: the ({la}{lb}) record is {host:?} (nonzeros, \
                 fingerprint) on the host, {:?} in the kernels",
                (ne, na, fp)
            )));
        }
    }
    Ok(())
}

impl ExchangeGradHost {
    /// The data of the derivative pairs `pairs` of `basis` (the CPU gradient's: index-ordered,
    /// derivative order >= 1) for quartets of the operator `op` screened at `thresh` (at the
    /// operator's threshold, module docs), the gradient's threshold: the pairs no kept quartet
    /// can take are left out. CPU work runs on the current rayon pool.
    pub fn new(
        basis: &BasisSet,
        pairs: &PairSet,
        thresh: f64,
        op: Operator,
    ) -> Result<ExchangeGradHost, GpuError> {
        // the gradient's coverage (one rule for the plan and the setups)
        super::covers_gradient(basis).map_err(GpuError::NotCovered)?;
        if pairs.is_aux()
            || pairs.nshell() != basis.shells.len()
            || pairs.deriv_order() == DerivOrder::Zero
        {
            return Err(GpuError::Contract(
                "direct exchange gradient: the basis's orbital pairs of derivative order >= 1"
                    .into(),
            ));
        }
        let screen = op.screen_threshold(thresh);
        let q = pairs.schwarz();
        let qmax = pairs.schwarz_max();
        let (qd, _) = pairs.deriv_bounds();
        let qdmax = qd.iter().copied().fold(0.0, f64::max);
        check_records()?;
        let class_of = |la: usize, lb: usize| CLASSES.iter().position(|&c| c == (la, lb));
        let views: Vec<ShellView> = basis.shells.iter().map(ShellView::from_shell).collect();
        let sh = &basis.shells;
        // the pairs in kernel orientation with their records; those no kept quartet can take
        // (the CPU's bra screen, which bounds every quartet's qq) left out
        struct Built {
            class: usize,
            info: [usize; 4],
            key: f64,
            k: usize,
            prims: Vec<[f64; 4]>,
            rec: Vec<f64>,
        }
        let built: Vec<Built> = (0..pairs.len())
            .into_par_iter()
            .filter(|&k| pairs.pair(k).nprim > 0 && qd[k] * qmax + q[k] * qdmax >= screen)
            .map(|k| -> Result<Built, GpuError> {
                let pr = pairs.pair(k);
                let (s1, s2) = (pr.sa, pr.sb);
                let swap = sh[s1].l < sh[s2].l;
                let (sa, sb) = if swap { (s2, s1) } else { (s1, s2) };
                let rebuilt;
                let (sp, pd) = if swap {
                    rebuilt = pair_data::build(&views[sa], &views[sb], sa, sb, 1, pairs.prim_cut());
                    let pd = rebuilt.1.as_ref().ok_or_else(|| {
                        GpuError::Contract("direct exchange gradient: no pair derivatives".into())
                    })?;
                    (&rebuilt.0, pd)
                } else {
                    (pr, pairs.deriv(k))
                };
                let (la, lb) = (sp.la, sp.lb);
                let class = class_of(la, lb).ok_or_else(|| {
                    GpuError::Contract(format!("direct exchange gradient: no class ({la}{lb})"))
                })?;
                let (pe, pa) = record_patterns(la, lb);
                let nab = sp.nab();
                let mut prims = Vec::with_capacity(sp.nprim);
                let mut rec = Vec::with_capacity(
                    sp.nprim * (pe.len() + pa.iter().map(Vec::len).sum::<usize>()),
                );
                for ip in 0..sp.nprim {
                    prims.push([sp.p[ip], sp.pc[ip][0], sp.pc[ip][1], sp.pc[ip][2]]);
                    let e = sp.e_prim(ip);
                    rec.extend(pe.iter().map(|&(r, ab)| e[r * nab + ab]));
                    let ea = pd.ea_prim(ip);
                    for (kk, pat) in pa.iter().enumerate() {
                        rec.extend(pat.iter().map(|&(r, ab)| ea[(r * 3 + kk) * nab + ab]));
                    }
                }
                Ok(Built {
                    class,
                    info: [sa, sb, s1, s2],
                    key: q[k].max(qd[k]),
                    k,
                    prims,
                    rec,
                })
            })
            .collect::<Result<_, _>>()?;
        let mut built = built;
        built.sort_by(|x, y| {
            x.class
                .cmp(&y.class)
                .then(y.key.total_cmp(&x.key))
                .then(x.k.cmp(&y.k))
        });
        let np = built.len();
        let mut pinfo = Vec::with_capacity(PINFO * np);
        let (mut pq, mut pqd, mut peo) = (
            Vec::with_capacity(np),
            Vec::with_capacity(np),
            Vec::with_capacity(np),
        );
        let (mut prim, mut rec) = (Vec::new(), Vec::new());
        for b in &built {
            let first = prim.len() / PREC;
            pinfo.extend_from_slice(&[
                i32_index(b.info[0], "direct exchange gradient: shell")?,
                i32_index(b.info[1], "direct exchange gradient: shell")?,
                i32_index(first, "direct exchange gradient: primitive")?,
                i32_index(b.prims.len(), "direct exchange gradient: primitive count")?,
                i32_index(b.info[2], "direct exchange gradient: shell")?,
                i32_index(b.info[3], "direct exchange gradient: shell")?,
            ]);
            pq.push(q[b.k]);
            pqd.push(qd[b.k]);
            peo.push(rec.len() as i64);
            for p in &b.prims {
                prim.extend_from_slice(p);
            }
            rec.extend_from_slice(&b.rec);
        }
        // the classes' ranges and their groups by first shell (kernel orientation), each group's
        // pairs by key, largest first, ties by layout index
        let (mut gperm, mut gkey, mut ginfo) = (Vec::new(), Vec::new(), Vec::new());
        let mut classes = Vec::new();
        let mut x = 0;
        while x < np {
            let c = built[x].class;
            let start = x;
            while x < np && built[x].class == c {
                x += 1;
            }
            let mut ks: Vec<usize> = (start..x).collect();
            ks.sort_by(|&u, &v| {
                built[u].info[0]
                    .cmp(&built[v].info[0])
                    .then(built[v].key.total_cmp(&built[u].key))
                    .then(u.cmp(&v))
            });
            let g0 = ginfo.len() / 3;
            let mut y = 0;
            while y < ks.len() {
                let s = built[ks[y]].info[0];
                let first = gperm.len();
                while y < ks.len() && built[ks[y]].info[0] == s {
                    gperm.push(i32_index(ks[y], "direct exchange gradient: pair")?);
                    gkey.push(built[ks[y]].key);
                    y += 1;
                }
                ginfo.extend_from_slice(&[
                    i32_index(s, "direct exchange gradient: shell")?,
                    i32_index(first, "direct exchange gradient: pair")?,
                    i32_index(gperm.len(), "direct exchange gradient: pair")?,
                ]);
            }
            let (la, lb) = CLASSES[c];
            classes.push(GradClass {
                la,
                lb,
                start,
                end: x,
                groups: (g0, ginfo.len() / 3),
            });
        }
        Ok(ExchangeGradHost {
            nbf: basis.nbf,
            ns: sh.len(),
            natom: basis.natom(),
            ao: sh
                .iter()
                .map(|s| i32_index(s.ao_start, "direct exchange gradient: function"))
                .collect::<Result<_, _>>()?,
            nf: sh.iter().map(|s| s.nfunc() as i32).collect(),
            atom: sh
                .iter()
                .map(|s| i32_index(s.atom, "direct exchange gradient: atom"))
                .collect::<Result<_, _>>()?,
            pinfo,
            pq,
            pqd,
            peo,
            prim,
            rec,
            gperm,
            gkey,
            ginfo,
            classes,
            qmax,
            qdmax,
            op,
            thresh,
            screen,
        })
    }

    /// The pairs of the layout.
    pub fn npairs(&self) -> usize {
        self.pq.len()
    }

    /// The exchange operator the pairs were packed for.
    pub fn op(&self) -> Operator {
        self.op
    }

    /// The quartet threshold the pairs were packed for (the gradient's).
    pub fn thresh(&self) -> f64 {
        self.thresh
    }

    /// The quartets' threshold: [`Self::thresh`] over the operator's Schwarz factor, the CPU's
    /// (`grad_4c_into`).
    pub fn screen(&self) -> f64 {
        self.screen
    }
}

/// The source of a generated gradient kernel as the engine compiles it for the operator `op`:
/// its variant's prelude ([`super::operator_prelude`]), the energy kernels' operator header, the
/// fixed-point accumulator, then the kernel.
pub fn kernel_source(k: &DkgKernel, op: Operator) -> String {
    format!(
        "{}{OPERATOR}\n{}\n{}",
        super::operator_prelude(op),
        crate::detsum::DEVICE_SRC,
        k.source
    )
}

#[cfg(feature = "gpu")]
pub use device::GpuExchangeGrad;

#[cfg(feature = "gpu")]
mod device {
    use super::super::{compile_with_smem, operator_args, split_blocks, Profile};
    use super::*;
    use crate::detsum::DetAcc;
    use crate::kernels::boys::boys_table;
    use crate::kernels::directk_grad_gen::{KERNELS, THREADS};
    use crate::{Arg, DeviceBuf, Gpu, Kernel, Launch};

    /// One launch of an ordered class pair: its kernel, the bra pairs [ib0, ib0 + nbra), the
    /// blocks per bra pair, the ket class's groups.
    struct ClassPair {
        dk: &'static DkgKernel,
        kernel: Kernel,
        ib0: usize,
        nbra: usize,
        split: usize,
        groups: (usize, usize),
    }

    /// The kernel of the ordered class pair (bra `b`, ket `k`).
    fn kernel_of(b: &GradClass, k: &GradClass) -> Option<&'static DkgKernel> {
        KERNELS
            .iter()
            .find(|x| x.classes == (b.la, b.lb, k.la, k.lb))
    }

    /// The density terms one build takes at most (an open shell's two spin densities).
    const MAX_TERMS: usize = 2;

    /// Blocks per SM the split of a bra pair's kets aims at ([`split_blocks`]): the energy's
    /// exchange's target before its tuning for the H200 (16 there), not measured again for the
    /// gradient.
    const SPLIT_BLOCKS_PER_SM: usize = 8;

    /// The device exchange gradient (module docs).
    pub struct GpuExchangeGrad {
        nbf: usize,
        ns: usize,
        natom: usize,
        ao: DeviceBuf<i32>,
        nf: DeviceBuf<i32>,
        atom: DeviceBuf<i32>,
        pinfo: DeviceBuf<i32>,
        pq: DeviceBuf<f64>,
        pqd: DeviceBuf<f64>,
        peo: DeviceBuf<i64>,
        prim: DeviceBuf<f64>,
        rec: DeviceBuf<f64>,
        gperm: DeviceBuf<i32>,
        gkey: DeviceBuf<f64>,
        ginfo: DeviceBuf<i32>,
        btab: DeviceBuf<f64>,
        /// Per density term, the shell-block maxima of |X_t| (ns x ns).
        dmax: DeviceBuf<f64>,
        /// The screening coefficients |c_t|/4, then the gradient's 4 c_t.
        coef: DeviceBuf<f64>,
        launches: Vec<ClassPair>,
        /// Device seconds per launch, summed over the calls (profiling; else zeros).
        class_seconds: Vec<f64>,
        /// Profiling: a pair of device events per launch.
        profile: Profile,
        shell_max: Kernel,
        qmax: f64,
        qdmax: f64,
        op: Operator,
        /// The CPU's threshold of the operator's quartets: the packing's threshold over the
        /// operator's Schwarz factor (`grad_4c_into`).
        screen: f64,
        bytes: usize,
    }

    impl GpuExchangeGrad {
        /// Uploads `host` and compiles the kernels of its ordered class pairs (of its operator):
        /// within the caller's [`Gpu::compile_batch`] they compile side by side
        /// ([`super::super::grad::GpuDirectGrad::new`]: with the J-engine's), else one at a time;
        /// with a `profile` on, each launch is timed (device events, [`Self::class_seconds`]; the
        /// gradient's kernels keep no statistics, so `Stats` and `Additions` time alike).
        pub fn new(gpu: &Gpu, host: &ExchangeGradHost, profile: Profile) -> Result<Self, GpuError> {
            let sms = gpu.info().sm_count.max(1) as usize;
            let mut launches = Vec::new();
            for b in &host.classes {
                for k in &host.classes {
                    let dk = kernel_of(b, k).ok_or_else(|| {
                        GpuError::NotCovered(format!(
                            "direct exchange gradient: no kernel for ({}{}|{}{})",
                            b.la, b.lb, k.la, k.lb
                        ))
                    })?;
                    let src = kernel_source(dk, host.op());
                    launches.push(ClassPair {
                        dk,
                        kernel: compile_with_smem(gpu, dk.name, &src, dk.smem)?,
                        ib0: b.start,
                        nbra: b.end - b.start,
                        split: split_blocks(dk.smem, b.end - b.start, sms, SPLIT_BLOCKS_PER_SM),
                        groups: k.groups,
                    });
                }
            }
            let shell_max = gpu.kernel(
                super::super::MODULE.name,
                &super::super::MODULE.source(),
                "dk_shell_max",
            )?;
            let e = GpuExchangeGrad {
                nbf: host.nbf,
                ns: host.ns,
                natom: host.natom,
                ao: gpu.upload(&host.ao)?,
                nf: gpu.upload(&host.nf)?,
                atom: gpu.upload(&host.atom)?,
                pinfo: gpu.upload(&host.pinfo)?,
                pq: gpu.upload(&host.pq)?,
                pqd: gpu.upload(&host.pqd)?,
                peo: gpu.upload(&host.peo)?,
                prim: gpu.upload(&host.prim)?,
                rec: gpu.upload(&host.rec)?,
                gperm: gpu.upload(&host.gperm)?,
                gkey: gpu.upload(&host.gkey)?,
                ginfo: gpu.upload(&host.ginfo)?,
                btab: gpu.upload(&boys_table())?,
                dmax: gpu.alloc_zeros(MAX_TERMS * host.ns * host.ns)?,
                coef: gpu.alloc_zeros(2 * MAX_TERMS)?,
                class_seconds: vec![0.0; launches.len()],
                profile,
                launches,
                shell_max,
                qmax: host.qmax,
                qdmax: host.qdmax,
                op: host.op(),
                screen: host.screen(),
                bytes: 0,
            };
            let bytes = e.ao.bytes()
                + e.nf.bytes()
                + e.atom.bytes()
                + e.pinfo.bytes()
                + e.pq.bytes()
                + e.pqd.bytes()
                + e.peo.bytes()
                + e.prim.bytes()
                + e.rec.bytes()
                + e.gperm.bytes()
                + e.gkey.bytes()
                + e.ginfo.bytes()
                + e.btab.bytes()
                + e.dmax.bytes()
                + e.coef.bytes();
            Ok(GpuExchangeGrad { bytes, ..e })
        }

        /// Device bytes the engine holds.
        pub fn device_bytes(&self) -> usize {
            self.bytes
        }

        /// Each ordered class pair's kernel and its device seconds summed over the calls
        /// (profiling; zero otherwise).
        pub fn class_seconds(&self) -> Vec<(&'static str, f64)> {
            self.launches
                .iter()
                .zip(&self.class_seconds)
                .map(|(c, &t)| (c.dk.name, t))
                .collect()
        }

        /// The atoms of the gradient's accumulator (3 natom elements).
        pub fn natom(&self) -> usize {
            self.natom
        }

        /// Adds the gradient of sum_t c_t sum_abcd (ab|cd) X_t,ac X_t,bd per atom to `gacc`
        /// (3 natom elements: atom-major x, y, z), the integrals of the setup's operator, the
        /// symmetric densities X_t (nbf x nbf) back to back in `dens` and their coefficients c_t
        /// in `coefs` (one or two terms), quartets screened by the CPU's rule at the setup's
        /// threshold (the packing's: [`ExchangeGradHost::thresh`]; module docs: at the operator's
        /// threshold).
        pub fn gradient(
            &mut self,
            gpu: &Gpu,
            dens: &DeviceBuf<f64>,
            coefs: &[f64],
            gacc: &mut DetAcc,
        ) -> Result<(), GpuError> {
            let (nbf, ns) = (self.nbf, self.ns);
            let (n2, nterm) = (nbf * nbf, coefs.len());
            if nterm == 0 || nterm > MAX_TERMS || dens.len() < nterm * n2 {
                return Err(GpuError::Contract(format!(
                    "direct exchange gradient: {nterm} density terms in a buffer of {} elements \
                     ({nbf} functions)",
                    dens.len()
                )));
            }
            if gacc.len() != 3 * self.natom {
                return Err(GpuError::Contract(format!(
                    "direct exchange gradient: an accumulator of {} elements for {} atoms",
                    gacc.len(),
                    self.natom
                )));
            }
            for t in 0..nterm {
                // SAFETY: matches dk_shell_max; ns^2 outputs at term t's block of dmax (MAX_TERMS
                // blocks), the shells' functions within term t's nbf^2 density (checked above).
                unsafe {
                    gpu.launch(
                        &self.shell_max,
                        Launch::linear(ns * ns, 128),
                        &[
                            Arg::I64(ns as i64),
                            Arg::buf(&self.ao),
                            Arg::buf(&self.nf),
                            Arg::from(dens.at(t * n2)),
                            Arg::I64(nbf as i64),
                            Arg::from(self.dmax.at(t * ns * ns)),
                        ],
                    )
                }?;
            }
            // the CPU's screening coefficient |c|/4 (its estimate's 0.25 |c|) and the gradient's
            // 4 c (the bra's derivatives twice, the pairs' two orientations: module docs)
            let mut cv = vec![0.0; 2 * MAX_TERMS];
            for (t, &c) in coefs.iter().enumerate() {
                cv[t] = 0.25 * c.abs();
                cv[MAX_TERMS + t] = 4.0 * c;
            }
            gpu.upload_into(&mut self.coef, 0, &cv)?;
            let natom3 = 3 * self.natom;
            // the operator's kernel arguments (operator.cuh), after the kernels' own
            let extra = operator_args(self.op);
            let profile = self.profile.on();
            let mut marks = Vec::new();
            if profile {
                marks.push(gpu.mark()?);
            }
            for c in &self.launches {
                if c.nbra == 0 || c.groups.0 == c.groups.1 {
                    if profile {
                        marks.push(gpu.mark()?);
                    }
                    continue;
                }
                let cfg = Launch {
                    grid: (c.nbra as u32, c.split as u32, 1),
                    block: (THREADS, 1, 1),
                    shared_bytes: c.dk.smem,
                };
                let args = [
                    Arg::I64(c.ib0 as i64),
                    Arg::buf(&self.gperm),
                    Arg::buf(&self.gkey),
                    Arg::buf(&self.ginfo),
                    Arg::I64(c.groups.0 as i64),
                    Arg::I64(c.groups.1 as i64),
                    Arg::buf(&self.pinfo),
                    Arg::buf(&self.pq),
                    Arg::buf(&self.pqd),
                    Arg::buf(&self.peo),
                    Arg::buf(&self.prim),
                    Arg::buf(&self.rec),
                    Arg::buf(&self.ao),
                    Arg::buf(&self.atom),
                    Arg::I32(nterm as i32),
                    Arg::buf(&self.dmax),
                    Arg::I64(ns as i64),
                    Arg::buf(dens),
                    Arg::I64(nbf as i64),
                    Arg::buf(&self.coef),
                    Arg::from(self.coef.at(MAX_TERMS)),
                    // the CPU's threshold for the operator's integrals (grad_4c_into)
                    Arg::F64(self.screen),
                    Arg::F64(self.qmax),
                    Arg::F64(self.qdmax),
                    Arg::buf(&self.btab),
                    gacc.arg(),
                    Arg::I64(natom3 as i64),
                ];
                let all: Vec<Arg> = args.iter().chain(&extra).copied().collect();
                // SAFETY: matches dkg_{la}{lb}{lc}{ld} (with the operator's arguments when
                // attenuated, operator.cuh: the kernels were compiled for the setup's operator);
                // `split` blocks per bra pair of the range (gridDim.y; the block form's dynamic
                // shared memory as generated and allowed at compile), kets from the class's
                // groups within the layout's pairs; the pair, primitive and record arrays of the
                // layout; dmax nterm ns^2; the densities nterm nbf^2 (checked above); the
                // coefficients' two halves of MAX_TERMS; the accumulator's 3 natom elements
                // (checked above), atoms of the shells below natom.
                unsafe { gpu.launch(&c.kernel, cfg, &all) }?;
                if profile {
                    marks.push(gpu.mark()?);
                }
            }
            for (s, w) in self.class_seconds.iter_mut().zip(marks.windows(2)) {
                *s += w[0].seconds_until(&w[1])?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host's record patterns (linus-gpu's e_pattern) have the nonzeros the generated kernels
    /// stride over (the generator's mdmath patterns), class by class in the kernels' order.
    #[test]
    fn the_host_records_match_the_kernels() {
        check_records().unwrap();
        assert_eq!(CLASSES.len(), RECORDS.len());
    }
}
