//! The integral-direct Coulomb matrix on the device: a Hermite J-engine (McMurchie-Davidson in
//! the Hermite space of the orbital pairs), J_ab = sum_cd (ab|cd) D_cd without four-center
//! integral blocks and without a density-fitting tensor.
//!
//! Per build, for a symmetric density D:
//! 1. per pair primitive (exponent q, centre Q) its Hermite density h_u = f sum_cd E^cd_u D_cd
//!    (f = 2 for a pair of two different shells: the pair stands for both orders);
//! 2. per bra pair primitive (p, P) its accumulators
//!    A_t = sum_kets sum_u (-1)^|u| h_u (Lambda_t^p | Lambda_u^q) (the generated `jeng_{B}_{K}`
//!    kernels of [`crate::kernels::jengine_gen`], tools/intgen/cuda_jengine.py: one thread per
//!    bra primitive, the kets of one Hermite degree in shared-memory tiles, chunks of kets
//!    summed in a fixed order);
//! 3. J_ab = sum_{prims of ab} sum_t E^ab_t A_t.
//!
//! Steps 1 and 3 and the pair data (every shell pair with a primitive pair above linus-ints'
//! `PRIM_PAIR_CUT`, the E nonzeros of tools/intgen's patterns) are those of the PCM engine
//! ([`crate::pcm`]): the J-engine is its point-charge pass with the points replaced by the ket
//! pair primitives and their Hermite densities.
//!
//! Screening: a (bra, ket) term is skipped when bound_bra bound_ket < `thresh`, with
//! bound_bra = max_ab sum_t |E^ab_t| ||Lambda_t^p|| and bound_ket = sum_u |h_u| ||Lambda_u^q||
//! (||.|| the Coulomb norm): by Cauchy-Schwarz no skipped term changes an element of J by more
//! than `thresh`. `thresh` = 0 computes every term. The kets' bounds follow the density, so the
//! difference densities of incremental builds skip more. Per build the kets of each degree are
//! sorted by their bounds (largest first, ties by index, on the host: deterministic), and the
//! kernels stop at the first failing ket instead of testing every one. The launches and their
//! chunk reductions are the Hermite DF-J's (`crate::jengine::run_pass`).
//!
//! The gradient of E_J = 1/2 sum D_ab (ab|cd) D_cd is sum D_ab D_cd (d(ab)/dX|cd) (the ket's
//! derivative equals the bra's by symmetry): the bra accumulators one Hermite degree higher (the
//! kernels of degree la + lb + 1 on the bra primitives of degree la + lb, the same passes),
//! contracted with the pair's derivative expansions d/dA and d/dB (the PCM engine's atom kernel,
//! fixed-point sums of [`crate::detsum`]). The bra bound of these terms is that of the derivative
//! expansions, so no skipped term changes a component of the gradient by more than `thresh`
//! times the largest |D_ab| of its pair.
//!
//! Every output element has one writing thread and every sum a fixed order (or exact fixed
//! point), so J and the gradient are bitwise reproducible run to run.
//!
//! Coverage: [`super::covers`] (orbital l <= 3, spherical d and f); the gradient
//! [`super::covers_gradient`] (the same: the bra's kernels one degree up go to degree 7).

use crate::cpu::{nherm, BasisSet, PairSet};
use crate::eri3c::hermite_norms;
use crate::error::GpuError;
use crate::kernels::eri3c_class::e_pattern;
use crate::kernels::jengine_gen::MAX_K;
use crate::pcm::PcmIntsHost;

/// The packed host data of the J-engine (see the module docs): no GPU needed.
#[derive(Clone, Debug)]
pub struct JEngineHost {
    /// The pair primitives by Hermite degree, the classes' E records and tables (the PCM
    /// engine's packing without points).
    pub pairs: PcmIntsHost,
    /// Per Hermite degree, per primitive: max_ab sum_t |E^ab_t| ||Lambda_t||.
    pub bbnd: Vec<Vec<f64>>,
    /// Per Hermite degree, per primitive: ||Lambda_t||, t of degree <= L.
    pub norms: Vec<Vec<f64>>,
    /// With derivatives, per Hermite degree, per primitive: the bound of the derivative
    /// expansions, max over the six and ab of sum_t |dE^ab_t| ||Lambda_t|| (empty without).
    pub dbnd: Vec<Vec<f64>>,
}

impl JEngineHost {
    /// Packs every shell pair of `basis` with a primitive pair above the cut (the pairs of
    /// `pairs` when it is the basis's default set, else built here), with the derivative
    /// expansions of the gradient when `derivatives`. CPU work runs on the current rayon pool.
    pub fn new(
        basis: &BasisSet,
        pairs: Option<&PairSet>,
        derivatives: bool,
    ) -> Result<JEngineHost, GpuError> {
        if derivatives {
            super::covers_gradient(basis)
        } else {
            super::covers(basis)
        }
        .map_err(GpuError::NotCovered)?;
        let pairs = PcmIntsHost::with_pairs(basis, pairs, &[], 0.0, derivatives)?;
        // ||Lambda_t|| of each primitive's Hermite functions (eri3c's norms)
        let norms: Vec<Vec<f64>> = (0..=MAX_K)
            .map(|l| {
                (0..pairs.nprim(l))
                    .flat_map(|i| hermite_norms(pairs.prims[l][4 * i], l))
                    .collect()
            })
            .collect();
        let mut bbnd: Vec<Vec<f64>> = (0..=MAX_K).map(|l| vec![0.0; pairs.nprim(l)]).collect();
        for c in &pairs.classes {
            let l = c.degree();
            let nh = nherm(l);
            let pat = e_pattern(c.l1, c.l2, None);
            let nnz = pat.len();
            let mut s = vec![0.0; c.nab()];
            for i in 0..c.nprim() {
                let gi = c.deg_off + i;
                let rec = &c.e[i * nnz..(i + 1) * nnz];
                s.iter_mut().for_each(|x| *x = 0.0);
                for (j, &(r, mn)) in pat.iter().enumerate() {
                    s[mn] += rec[j].abs() * norms[l][gi * nh + r];
                }
                bbnd[l][gi] = s.iter().fold(0.0, |a: f64, &b| a.max(b));
            }
        }
        let mut dbnd: Vec<Vec<f64>> = Vec::new();
        if derivatives {
            dbnd = (0..=MAX_K).map(|l| vec![0.0; pairs.nprim(l)]).collect();
            for c in &pairs.classes {
                let l = c.degree();
                let nnz = c.nnz_d();
                let mut s = vec![0.0; 6 * c.nab()];
                for i in 0..c.nprim() {
                    let gi = c.deg_off + i;
                    let nrm = hermite_norms(pairs.prims[l][4 * gi], l + 1);
                    let rec = &c.d[i * nnz..(i + 1) * nnz];
                    s.iter_mut().for_each(|x| *x = 0.0);
                    for set in 0..6 {
                        for j in c.gs[set] as usize..c.gs[set + 1] as usize {
                            s[set * c.nab() + c.gm[j] as usize] +=
                                rec[j].abs() * nrm[c.gr[j] as usize];
                        }
                    }
                    dbnd[l][gi] = s.iter().fold(0.0, |a: f64, &b| a.max(b));
                }
            }
        }
        Ok(JEngineHost {
            pairs,
            bbnd,
            norms,
            dbnd,
        })
    }

    /// Pair primitives of Hermite degree `l`.
    pub fn nprim(&self, l: usize) -> usize {
        self.pairs.nprim(l)
    }
}

#[cfg(feature = "gpu")]
pub use device::GpuJEngine;

#[cfg(feature = "gpu")]
mod device {
    use super::super::{square, square_mut};
    use super::*;
    use crate::blas::{MatMut, MatRef};
    use crate::detsum::DetAcc;
    use crate::jengine::{chunking, compile_kernels, run_pass, Pass, BLOCKS_PER_SM};
    use crate::kernels::boys::boys_table;
    use crate::kernels::eri3c_class::nfunc;
    use crate::kernels::jengine_gen::{JENG, THREADS};
    use crate::{Arg, DeviceBuf, Gpu, Kernel, Launch};
    use rayon::prelude::*;

    struct DevClass {
        l1: usize,
        l2: usize,
        off: usize,
        npair: usize,
        nprim: usize,
        nnz: usize,
        pairs: DeviceBuf<i32>,
        p0: DeviceBuf<i32>,
        prim_pair: DeviceBuf<i32>,
        e: DeviceBuf<f64>,
        hp: DeviceBuf<i32>,
        he: DeviceBuf<i32>,
        hm: DeviceBuf<i32>,
        ep: DeviceBuf<i32>,
        ee: DeviceBuf<i32>,
        er: DeviceBuf<i32>,
        /// With derivatives: the expansions' records and their set starts, Hermite indices
        /// and function pairs.
        deriv: Option<DevDeriv>,
    }

    struct DevDeriv {
        d: DeviceBuf<f64>,
        nnz: usize,
        gs: DeviceBuf<i32>,
        gr: DeviceBuf<i32>,
        gm: DeviceBuf<i32>,
    }

    /// Per Hermite degree.
    struct Degree {
        n: usize,
        prims: DeviceBuf<f64>,
        bbnd: DeviceBuf<f64>,
        norms: DeviceBuf<f64>,
        kidx: DeviceBuf<i32>,
        h: DeviceBuf<f64>,
        kbnd: DeviceBuf<f64>,
        /// The accumulators summed over chunks and ket degrees.
        sum: DeviceBuf<f64>,
        /// With derivatives: the bound of the derivative expansions and the gradient's
        /// accumulators (degree + 1) summed over chunks and ket degrees.
        deriv: Option<(DeviceBuf<f64>, DeviceBuf<f64>)>,
    }

    /// The device J-engine (see the module docs).
    pub struct GpuJEngine {
        nbf: usize,
        btab: DeviceBuf<f64>,
        deg: Vec<Option<Degree>>,
        /// The chunk partials of a pass (the largest over the degree pairs).
        part: DeviceBuf<f64>,
        /// The blocks a launch aims at.
        target: usize,
        /// `jeng_{b}_{k}` per (bra degree b, ket degree k) with primitives on both sides.
        kernels: Vec<Vec<Option<Kernel>>>,
        /// With derivatives: `jeng_{b + 1}_{k}` per (bra degree b, ket degree k).
        dkernels: Vec<Vec<Option<Kernel>>>,
        classes: Vec<DevClass>,
        natom: usize,
        herm: Kernel,
        reduce: Kernel,
        matrix: Kernel,
        kbound: Kernel,
        /// With derivatives: the PCM engine's atom kernel.
        grad_atoms: Option<Kernel>,
        /// Device bytes held.
        bytes: usize,
    }

    impl GpuJEngine {
        /// Uploads `host` and compiles the kernels of its degree pairs (and of the gradient's
        /// bra degrees when `host` has derivatives).
        pub fn new(gpu: &Gpu, host: &JEngineHost) -> Result<GpuJEngine, GpuError> {
            let mut bytes = 0;
            let btab = gpu.upload(&boys_table())?;
            bytes += btab.bytes();
            let psrc = crate::pcm::MODULE.source();
            let pk = |e: &str| gpu.kernel(crate::pcm::MODULE.name, &psrc, e);
            let (herm, reduce, matrix) = (
                pk("pcm_herm_density")?,
                pk("pcm_reduce")?,
                pk("pcm_matrix")?,
            );
            let kbound = gpu.kernel(
                super::super::MODULE.name,
                &super::super::MODULE.source(),
                "jeng_ket_bound",
            )?;
            let derivatives = host.pairs.derivatives;
            let grad_atoms = if derivatives {
                Some(pk("pcm_grad_atoms")?)
            } else {
                None
            };
            let t = THREADS as usize;
            let target = BLOCKS_PER_SM * gpu.info().sm_count.max(1) as usize;
            let ns: Vec<usize> = (0..=MAX_K).map(|l| host.nprim(l)).collect();
            // the partials of the largest pass
            let mut part_len = 0;
            let mut deg = Vec::new();
            let mut kernels = Vec::new();
            let mut dkernels = Vec::new();
            // the kernels of the live ket degrees, one module each (jengine::compile_kernels); the
            // gradient's passes take the row one degree up
            let row = |b: usize, live: &[usize]| -> Result<Vec<Option<Kernel>>, GpuError> {
                let mut ks: Vec<Option<Kernel>> = (0..=MAX_K).map(|_| None).collect();
                if !live.is_empty() {
                    for (&k, kern) in live.iter().zip(compile_kernels(gpu, &JENG, b, live)?) {
                        ks[k] = Some(kern);
                    }
                }
                Ok(ks)
            };
            for l in 0..=MAX_K {
                let n = ns[l];
                let live: Vec<usize> = (0..=MAX_K).filter(|&k| n > 0 && ns[k] > 0).collect();
                kernels.push(row(l, &live)?);
                dkernels.push(if derivatives {
                    row(l + 1, &live)?
                } else {
                    row(l, &[])?
                });
                if n == 0 {
                    deg.push(None);
                    continue;
                }
                let nh = nherm(l);
                // the largest pass's partials: J's, and the gradient's one degree up
                let nhp = if derivatives { nherm(l + 1) } else { nh };
                for &k in &live {
                    let nch = chunking(n.div_ceil(t), ns[k], JENG.tile(k), target).1;
                    part_len = part_len.max(nch * n * nhp);
                }
                let kidx: Vec<i32> = (0..n as i32).collect();
                let d = Degree {
                    n,
                    prims: gpu.upload(&host.pairs.prims[l])?,
                    bbnd: gpu.upload(&host.bbnd[l])?,
                    norms: gpu.upload(&host.norms[l])?,
                    kidx: gpu.upload(&kidx)?,
                    h: gpu.alloc_zeros(n * nh)?,
                    kbnd: gpu.alloc_zeros(n)?,
                    sum: gpu.alloc_zeros(n * nh)?,
                    deriv: if derivatives {
                        Some((
                            gpu.upload(&host.dbnd[l])?,
                            gpu.alloc_zeros(n * nherm(l + 1))?,
                        ))
                    } else {
                        None
                    },
                };
                bytes += d.prims.bytes()
                    + d.bbnd.bytes()
                    + d.norms.bytes()
                    + d.kidx.bytes()
                    + d.h.bytes()
                    + d.kbnd.bytes()
                    + d.sum.bytes()
                    + d.deriv.as_ref().map_or(0, |(b, s)| b.bytes() + s.bytes());
                deg.push(Some(d));
            }
            let part = gpu.alloc_zeros(part_len.max(1))?;
            bytes += part.bytes();
            let mut classes = Vec::new();
            for c in &host.pairs.classes {
                if c.npair() == 0 {
                    continue;
                }
                let dc = DevClass {
                    l1: c.l1,
                    l2: c.l2,
                    off: c.deg_off,
                    npair: c.npair(),
                    nprim: c.nprim(),
                    nnz: c.nnz(),
                    pairs: gpu.upload(&c.pairs)?,
                    p0: gpu.upload(&c.p0)?,
                    prim_pair: gpu.upload(&c.prim_pair)?,
                    e: gpu.upload(&c.e)?,
                    hp: gpu.upload(&c.hp)?,
                    he: gpu.upload(&c.he)?,
                    hm: gpu.upload(&c.hm)?,
                    ep: gpu.upload(&c.ep)?,
                    ee: gpu.upload(&c.ee)?,
                    er: gpu.upload(&c.er)?,
                    deriv: if derivatives {
                        Some(DevDeriv {
                            d: gpu.upload(&c.d)?,
                            nnz: c.nnz_d(),
                            gs: gpu.upload(&c.gs)?,
                            gr: gpu.upload(&c.gr)?,
                            gm: gpu.upload(&c.gm)?,
                        })
                    } else {
                        None
                    },
                };
                if let Some(dd) = &dc.deriv {
                    bytes += dd.d.bytes() + dd.gs.bytes() + dd.gr.bytes() + dd.gm.bytes();
                }
                bytes += dc.pairs.bytes()
                    + dc.p0.bytes()
                    + dc.prim_pair.bytes()
                    + dc.e.bytes()
                    + dc.hp.bytes()
                    + dc.he.bytes()
                    + dc.hm.bytes()
                    + dc.ep.bytes()
                    + dc.ee.bytes()
                    + dc.er.bytes();
                classes.push(dc);
            }
            Ok(GpuJEngine {
                nbf: host.pairs.nbf,
                btab,
                deg,
                part,
                target,
                kernels,
                dkernels,
                classes,
                natom: host.pairs.natom,
                herm,
                reduce,
                matrix,
                kbound,
                grad_atoms,
                bytes,
            })
        }

        /// Device bytes the engine holds.
        pub fn device_bytes(&self) -> usize {
            self.bytes
        }

        /// The device bytes [`GpuJEngine::new`] takes for `host` on a device of `sm_count`
        /// multiprocessors (its chunk partials aim at blocks per multiprocessor), from the host
        /// data's sizes alone (no device): linus's plan sizes `jk: exact` with it before any
        /// setup. Equal to the engine's [`GpuJEngine::device_bytes`] (tests/direct.rs).
        pub fn bytes_for(host: &JEngineHost, sm_count: usize) -> usize {
            let (f, i) = (8, 4);
            let t = THREADS as usize;
            let target = BLOCKS_PER_SM * sm_count.max(1);
            let ns: Vec<usize> = (0..=MAX_K).map(|l| host.nprim(l)).collect();
            let derivatives = host.pairs.derivatives;
            let mut bytes = f * boys_table().len();
            let mut part_len = 0;
            for (l, &n) in ns.iter().enumerate() {
                if n == 0 {
                    continue;
                }
                let nh = nherm(l);
                let nhp = if derivatives { nherm(l + 1) } else { nh };
                for (k, &nk) in ns.iter().enumerate().filter(|(_, &nk)| nk > 0) {
                    let nch = chunking(n.div_ceil(t), nk, JENG.tile(k), target).1;
                    part_len = part_len.max(nch * n * nhp);
                }
                // prims, bbnd, norms, kidx, h, kbnd, sum
                bytes += f * (host.pairs.prims[l].len() + host.bbnd[l].len() + host.norms[l].len())
                    + i * n
                    + f * (2 * n * nh + n);
                if derivatives {
                    bytes += f * (host.dbnd[l].len() + n * nherm(l + 1));
                }
            }
            bytes += f * part_len.max(1);
            for c in host.pairs.classes.iter().filter(|c| c.npair() > 0) {
                bytes += i
                    * (c.pairs.len()
                        + c.p0.len()
                        + c.prim_pair.len()
                        + c.hp.len()
                        + c.he.len()
                        + c.hm.len()
                        + c.ep.len()
                        + c.ee.len()
                        + c.er.len())
                    + f * c.e.len();
                if derivatives {
                    bytes += f * c.d.len() + i * (c.gs.len() + c.gr.len() + c.gm.len());
                }
            }
            bytes
        }

        /// The degree `l`'s device data (a class's degree always has primitives).
        fn degree(deg: &mut [Option<Degree>], l: usize) -> Result<&mut Degree, GpuError> {
            deg[l]
                .as_mut()
                .ok_or_else(|| GpuError::Contract(format!("J-engine: no primitives of degree {l}")))
        }

        /// The kets of `dens`: every primitive's Hermite density and its bound.
        fn kets(&mut self, gpu: &Gpu, dens: MatRef<'_, f64>) -> Result<(), GpuError> {
            let nbf = self.nbf;
            for c in &self.classes {
                let l = c.l1 + c.l2;
                let nh = nherm(l);
                let d = Self::degree(&mut self.deg, l)?;
                // SAFETY: matches pcm_herm_density; nprim nh outputs at rows off.. of the
                // degree's h (the class's primitives lie within it); the records hold nnz
                // values per primitive; the density nbf^2 (checked by the caller).
                unsafe {
                    gpu.launch(
                        &self.herm,
                        Launch::linear(c.nprim * nh, 128),
                        &[
                            Arg::I64(c.nprim as i64),
                            Arg::I32(nh as i32),
                            Arg::I32(c.nnz as i32),
                            Arg::I32(nfunc(c.l2) as i32),
                            Arg::buf(&c.e),
                            Arg::buf(&c.prim_pair),
                            Arg::buf(&c.pairs),
                            Arg::buf(&c.hp),
                            Arg::buf(&c.he),
                            Arg::buf(&c.hm),
                            dens.ptr().into(),
                            Arg::I64(nbf as i64),
                            Arg::F64(1.0),
                            Arg::buf_mut(&mut d.h),
                            Arg::I64(c.off as i64),
                        ],
                    )
                }?;
            }
            for (l, d) in self.deg.iter_mut().enumerate() {
                let Some(d) = d else { continue };
                // SAFETY: matches jeng_ket_bound; n nherm(l) densities and norms, n bounds.
                unsafe {
                    gpu.launch(
                        &self.kbound,
                        Launch::linear(d.n, 128),
                        &[
                            Arg::I64(d.n as i64),
                            Arg::I32(nherm(l) as i32),
                            Arg::buf(&d.h),
                            Arg::buf(&d.norms),
                            Arg::buf_mut(&mut d.kbnd),
                        ],
                    )
                }?;
                // the kets in the order of their bounds, largest first (ties by index: the same
                // order for the same density), so that a kernel stops at its first failing ket
                let kb = gpu.download(&d.kbnd)?;
                let mut order: Vec<i32> = (0..d.n as i32).collect();
                // a total order (bound, then index): the parallel sort's result is unique
                order.par_sort_unstable_by(|&a, &b| {
                    kb[b as usize].total_cmp(&kb[a as usize]).then(a.cmp(&b))
                });
                gpu.upload_into(&mut d.kidx, 0, &order)?;
            }
            Ok(())
        }

        /// The bra accumulators of every degree b against the kets (of [`Self::kets`]), ket
        /// degrees in order, chunks summed in order: of degree b into `sum` (`deriv` false), of
        /// degree b + 1 into the gradient's sums (`deriv`).
        fn accumulate(&mut self, gpu: &Gpu, thresh: f64, deriv: bool) -> Result<(), GpuError> {
            let no_deriv = || GpuError::Contract("J-engine: packed without derivatives".into());
            for b in 0..=MAX_K {
                let Some(db) = &self.deg[b] else { continue };
                let (bra_bound, sum, nhb, bk, row) = if deriv {
                    let (bnd, sum) = db.deriv.as_ref().ok_or_else(no_deriv)?;
                    (bnd, sum, nherm(b + 1), b + 1, &self.dkernels)
                } else {
                    (&db.bbnd, &db.sum, nherm(b), b, &self.kernels)
                };
                let mut first = true;
                for (k, kern) in row[b].iter().enumerate() {
                    let Some(dk) = &self.deg[k] else { continue };
                    let kernel = kern.as_ref().ok_or_else(|| {
                        GpuError::Contract(format!("J-engine: no kernel jeng_{bk}_{k}"))
                    })?;
                    let pass = Pass {
                        kernel,
                        tile: JENG.tile(k),
                        target: self.target,
                        nb: db.n,
                        bra: &db.prims,
                        bra_bound,
                        nk: dk.n,
                        kidx: &dk.kidx,
                        ket: &dk.prims,
                        ket_h: &dk.h,
                        ket_bound: &dk.kbnd,
                        btab: &self.btab,
                        thresh,
                        nhb,
                    };
                    run_pass(gpu, &pass, (&self.reduce, &self.part), sum, first, 1.0)?;
                    first = false;
                }
            }
            Ok(())
        }

        /// J = sum_cd (ab|cd) D_cd for the symmetric `dens` (nbf x nbf), terms below `thresh`
        /// skipped (module docs), times `scale`: every element of `j` (nbf x nbf) written.
        pub fn coulomb(
            &mut self,
            gpu: &Gpu,
            dens: MatRef<'_, f64>,
            thresh: f64,
            scale: f64,
            mut j: MatMut<'_, f64>,
        ) -> Result<(), GpuError> {
            let n2 = self.nbf * self.nbf;
            square(&dens, self.nbf, "J-engine")?;
            square_mut(&j, self.nbf, "J-engine")?;
            self.kets(gpu, dens)?;
            self.accumulate(gpu, thresh, false)?;
            // J from the accumulators (the pairs' blocks; nothing else is nonzero)
            let nbf = self.nbf;
            {
                let (buf, off) = j.parts();
                gpu.zero_range(buf, off, n2)?;
            }
            for c in &self.classes {
                let l = c.l1 + c.l2;
                let d = Self::degree(&mut self.deg, l)?;
                let nab = nfunc(c.l1) * nfunc(c.l2);
                // SAFETY: matches pcm_matrix; npair nab threads, each reading its pair's
                // primitives' records and accumulators and writing two elements of the nbf^2
                // matrix (checked above).
                unsafe {
                    gpu.launch(
                        &self.matrix,
                        Launch::linear(c.npair * nab, 128),
                        &[
                            Arg::I64(c.npair as i64),
                            Arg::I32(nab as i32),
                            Arg::I32(nfunc(c.l2) as i32),
                            Arg::I32(nherm(l) as i32),
                            Arg::I32(c.nnz as i32),
                            Arg::buf(&c.p0),
                            Arg::buf(&c.pairs),
                            Arg::buf(&c.ep),
                            Arg::buf(&c.ee),
                            Arg::buf(&c.er),
                            Arg::buf(&c.e),
                            Arg::buf(&d.sum),
                            Arg::I64(c.off as i64),
                            Arg::I64(nbf as i64),
                            Arg::F64(scale),
                            j.ptr().into(),
                        ],
                    )
                }?;
            }
            Ok(())
        }

        /// The atoms of the gradient's accumulator ([`Self::gradient`]: 3 natom elements).
        pub fn natom(&self) -> usize {
            self.natom
        }

        /// Adds `scale` times the gradient of E_J = 1/2 sum D_ab (ab|cd) D_cd per atom for the
        /// symmetric `dens` (nbf x nbf), terms below `thresh` skipped (module docs), to `gacc`
        /// (3 natom elements: atom-major x, y, z). Needs a host packed with derivatives.
        pub fn gradient(
            &mut self,
            gpu: &Gpu,
            dens: MatRef<'_, f64>,
            thresh: f64,
            scale: f64,
            gacc: &mut DetAcc,
        ) -> Result<(), GpuError> {
            let natom3 = 3 * self.natom;
            square(&dens, self.nbf, "J-engine gradient")?;
            if gacc.len() != natom3 {
                return Err(GpuError::Contract(format!(
                    "J-engine gradient: an accumulator of {} elements for {} atoms",
                    gacc.len(),
                    self.natom
                )));
            }
            let no_deriv = || GpuError::Contract("J-engine: packed without derivatives".into());
            if self.grad_atoms.is_none() {
                return Err(no_deriv());
            }
            self.kets(gpu, dens)?;
            self.accumulate(gpu, thresh, true)?;
            let grad_atoms = self.grad_atoms.as_ref().ok_or_else(no_deriv)?;
            let nbf = self.nbf;
            for c in &self.classes {
                let l = c.l1 + c.l2;
                let dd = c.deriv.as_ref().ok_or_else(no_deriv)?;
                let (_, a1) = self.deg[l]
                    .as_ref()
                    .and_then(|d| d.deriv.as_ref())
                    .ok_or_else(no_deriv)?;
                // SAFETY: matches pcm_grad_atoms; nprim threads reading their records (nnz
                // values), the density (nbf^2, checked above) and nherm(l + 1) accumulators at
                // rows off..; atom indices below natom (the accumulator's 3 natom, checked).
                unsafe {
                    gpu.launch(
                        grad_atoms,
                        Launch::linear(c.nprim, 128),
                        &[
                            Arg::I64(c.nprim as i64),
                            Arg::I32(dd.nnz as i32),
                            Arg::I32(nherm(l + 1) as i32),
                            Arg::I32(nfunc(c.l2) as i32),
                            Arg::buf(&dd.d),
                            Arg::buf(&c.prim_pair),
                            Arg::buf(&c.pairs),
                            Arg::buf(&dd.gs),
                            Arg::buf(&dd.gr),
                            Arg::buf(&dd.gm),
                            dens.ptr().into(),
                            Arg::I64(nbf as i64),
                            Arg::F64(scale),
                            Arg::buf(a1),
                            Arg::I64(c.off as i64),
                            gacc.arg(),
                            Arg::I64(natom3 as i64),
                        ],
                    )
                }?;
            }
            Ok(())
        }
    }
}
