//! The SCF's `jk: exact` on the device: linus-gpu's integral-direct J/K ([`linus_gpu::direct`]:
//! J by the Hermite J-engine, K by screened shell quartets with the CPU `FastJk`'s pairs,
//! screening rule and thresholds, no density-fitting tensor; K of a range-separated hybrid's
//! attenuated operator as the CPU's). [`GpuExactJk`] is its builder on
//! the host loop (the host loop's incremental builds: `compute_delta` at the CPU's tighter
//! threshold); the device loop takes its SCF term ([`linus_gpu::direct::DirectJkTerm`], the same
//! incremental builds on the device) through [`crate::backend::gpu::device_jk`].

use crate::backend::gpu::device_jk::{mismatch, DeviceJk, DeviceScfJk};
use crate::backend::gpu::df::{
    device_memory, device_policy, fit_device_loop, scf_build_error, scf_builds,
};
use crate::backend::gpu::{setup, GpuBackend};
use crate::backend::scf::{ScfJk, ScfJkBuilt, ScfRun};
use crate::backend::Setup;
use crate::driver::backend::Family;
use crate::driver::record::Decision;
use crate::driver::CalcContext;
use faer::{Mat, Par};
use linus_base::error::LinusError;
use linus_base::linalg::mat_to_colmajor;
use linus_base::terms::{JkBuilder, JkOutput, JkRequest};
use linus_core::timing::{JkSplit, Timers};
use linus_gpu::direct::{
    BlockForm, DirectJkHost, DirectJkOptions, DirectJkTerm, GpuDirectJk, MatMut, MatRef,
};
use linus_gpu::scf::DeviceJ;
use linus_gpu::Gpu;
use linus_ints::operator::Operator;
use linus_ints::PairSet;
use linus_jk::exact::DELTA_THRESH_FACTOR;
use std::sync::{Arc, Weak};

/// The device `jk: exact`'s builder on the host loop (module docs).
pub(crate) struct GpuExactJk {
    gpu: Arc<Gpu>,
    /// The SCF term with the engine (None while the device loop holds it).
    term: Option<DirectJkTerm>,
    /// The host loop's device buffers: a density and its J (allocated at the first build), and
    /// its K (at the first build that asks for K).
    bufs: Option<[linus_gpu::DeviceBuf<f64>; 2]>,
    kbuf: Option<linus_gpu::DeviceBuf<f64>>,
}

/// The SCF term in `term`, unless the device loop holds it.
fn held(term: &mut Option<DirectJkTerm>) -> Result<&mut DirectJkTerm, LinusError> {
    term.as_mut().ok_or_else(|| {
        LinusError::Internal("the SCF's exact J/K while the device loop holds it".into())
    })
}

/// `jk: exact`'s host-side packing for a geometry's shell pairs at a quartet threshold, made by
/// the plan's device fit ([`engine_bytes`]) and taken by the SCF's setup ([`scf_jk`]) of the same
/// pairs and threshold, so the geometry is packed once. The pairs are known by their allocation
/// (a weak reference keeps it from being reused by another set while the packing waits).
pub(crate) struct PackedExact {
    pairs: Weak<PairSet>,
    thresh: f64,
    host: DirectJkHost,
    /// The packing's seconds (the setup's `setup_jk_direct_pack` all the same).
    seconds: f64,
}

/// The device bytes of the SCF's `jk: exact` engine for `pairs` at the plan's threshold
/// (`GpuDirectJk::bytes_for`: from the host-side packing, no device memory taken), the packing
/// kept for the setup; None where the kernels do not cover the basis.
pub(crate) fn engine_bytes(
    b: &GpuBackend,
    cx: &CalcContext,
    pairs: &Arc<PairSet>,
) -> Result<Option<usize>, LinusError> {
    let opts = DirectJkOptions::new(cx.plan.int_thresh());
    let t0 = std::time::Instant::now();
    let host = match setup(Family::Jk, DirectJkHost::new(&cx.basis, Some(pairs), opts))? {
        Setup::Ready(h) => h,
        Setup::Declined(_) => return Ok(None),
    };
    let bytes = GpuDirectJk::bytes_for(&host, b.gpu.info().sm_count as usize);
    *b.exact_packed() = Some(PackedExact {
        pairs: Arc::downgrade(pairs),
        thresh: opts.thresh,
        host,
        seconds: t0.elapsed().as_secs_f64(),
    });
    Ok(Some(bytes))
}

/// The packing [`engine_bytes`] made for `pairs` at `thresh`, if it did, with its seconds
/// (taken: the slot is emptied either way).
fn take_packed(calc: &CalcContext, pairs: &PairSet, thresh: f64) -> Option<(DirectJkHost, f64)> {
    let p = GpuBackend::of(calc)?.exact_packed().take()?;
    (std::ptr::eq(p.pairs.as_ptr(), pairs) && p.thresh == thresh).then_some((p.host, p.seconds))
}

/// The device setup of the SCF's `jk: exact` (`backend::Backend::scf_jk`): the engine on the
/// pairs of the geometry at the SCF's quartet threshold (`jk.screening`; difference densities at
/// the CPU's `DELTA_THRESH_FACTOR` times it, for either loop's incremental builds; packed here
/// unless the plan's device fit packed them, [`PackedExact`]), and the method's exchange
/// operator (a range-separated hybrid's kernels compiled here), its block form the device
/// policy's (`k_block_rich`, recorded with why). Declined (the CPU's `FastJk`, recorded) where
/// the kernels do not cover the basis or out of device memory.
pub(crate) fn scf_jk(
    calc: &CalcContext,
    gpu: &Arc<Gpu>,
    pairs: &PairSet,
    timers: &mut Timers,
) -> Result<Setup<ScfJkBuilt>, LinusError> {
    // the f shells' block form in the card class's geometry (the same K bit for bit)
    let (block_form, kernels, why) = if device_policy(calc)?.k_block_rich {
        let why = "256-thread blocks with register tiles on an FP64-rich card";
        (BlockForm::Rich, "block_rich", why)
    } else {
        let why = "128-thread blocks on an FP64-poor card (the FP64-rich form is slower there)";
        (BlockForm::Lean, "block_lean", why)
    };
    let opts = DirectJkOptions {
        block_form,
        ..DirectJkOptions::new(calc.plan.int_thresh())
    };
    let host = match take_packed(calc, pairs, opts.thresh) {
        Some((mut h, seconds)) => {
            timers.add("setup_jk_direct_pack", seconds);
            h.opts.block_form = block_form;
            Ok(h)
        }
        None => timers.time("setup_jk_direct_pack", || {
            DirectJkHost::new(&calc.basis, Some(pairs), opts)
        }),
    };
    let host = match setup(Family::Jk, host)? {
        Setup::Ready(h) => h,
        Setup::Declined(why) => return Ok(Setup::Declined(why)),
    };
    let eng = timers.time("setup_jk_direct_device", || GpuDirectJk::new(gpu, &host));
    let mut eng = match setup(Family::Jk, eng)? {
        Setup::Ready(e) => e,
        Setup::Declined(why) => return Ok(Setup::Declined(why)),
    };
    // a range-separated hybrid's exchange operator: its kernels compiled with the setup's
    if let Some(op) = linus_base::terms::exchange_parts(calc.method.exchange).1 {
        let set = timers.time("setup_jk_direct_device", || eng.set_k_operator(gpu, op));
        if let Setup::Declined(why) = setup(Family::Jk, set)? {
            return Ok(Setup::Declined(why));
        }
    }
    timers.resource(
        "jk_setup_direct_device_gib",
        eng.device_bytes() as f64 / 1073741824.0,
    );
    let term = match setup(Family::Jk, DirectJkTerm::new(gpu, eng, DELTA_THRESH_FACTOR))? {
        Setup::Ready(t) => t,
        Setup::Declined(why) => return Ok(Setup::Declined(why)),
    };
    if calc.method.exchange.is_some() {
        let reason = why.to_string();
        calc.record
            .decide(Decision::ExactKKernels { kernels, reason });
    }
    // (the method's exchange operator is the engine's since the setup's compile above)
    let b = GpuExactJk {
        gpu: gpu.clone(),
        term: Some(term),
        bufs: None,
        kbuf: None,
    };
    Ok(Setup::Ready((Box::new(b), None)))
}

impl GpuExactJk {
    fn term(&mut self) -> Result<&mut DirectJkTerm, LinusError> {
        held(&mut self.term)
    }

    /// J and K of `req`'s densities at the quartet threshold `thresh` (the host loop's build).
    /// Timed as J and K by the engine's J-engine and exchange passes (device time); the
    /// transfers are the build's shared time.
    fn build(&mut self, req: &JkRequest, thresh: f64) -> Result<JkOutput, LinusError> {
        let t0 = std::time::Instant::now();
        let before = held(&mut self.term)?.engine().times().clone();
        let mut out = self.build_jk(req, thresh)?;
        let after = held(&mut self.term)?.engine().times();
        out.seconds = JkSplit {
            j: after.j - before.j,
            k: after.k - before.k,
        }
        .of_request(req.want_j, req.want_k, t0.elapsed().as_secs_f64());
        Ok(out)
    }

    fn build_jk(&mut self, req: &JkRequest, thresh: f64) -> Result<JkOutput, LinusError> {
        let mut out = JkOutput::default();
        if req.dens.is_empty() || !(req.want_j || req.want_k) {
            return Ok(out);
        }
        let gpu = self.gpu.clone();
        let n = req.dens[0].nrows();
        let n2 = n * n;
        let err = |e| scf_build_error(Family::Jk, e);
        let z = || gpu.alloc_zeros::<f64>(n2).map_err(err);
        if self.bufs.as_ref().is_none_or(|b| b[0].len() != n2) {
            (self.bufs, self.kbuf) = (None, None);
            self.bufs = Some([z()?, z()?]);
        }
        if req.want_k && self.kbuf.is_none() {
            self.kbuf = Some(z()?);
        }
        let [d, j] = self
            .bufs
            .as_mut()
            .ok_or_else(|| LinusError::Internal("the exact J/K's buffers".into()))?;
        let mut k = self.kbuf.as_mut().filter(|_| req.want_k);
        let eng = held(&mut self.term)?.engine_mut();
        for dm in req.dens {
            gpu.upload_into(d, 0, &mat_to_colmajor(dm.as_ref()))
                .map_err(err)?;
            eng.build(
                &gpu,
                MatRef::new(d, 0, n),
                thresh,
                req.want_j.then_some(MatMut::new(&mut *j, 0, n)),
                k.as_mut().map(|k| MatMut::new(&mut **k, 0, n)),
            )
            .map_err(err)?;
            let host = |m: &linus_gpu::DeviceBuf<f64>| -> Result<Mat<f64>, LinusError> {
                let v = gpu.download(m).map_err(err)?;
                Ok(Mat::from_fn(n, n, |a, b| v[a + b * n]))
            };
            if req.want_j {
                out.j.push(host(j)?);
            }
            if let Some(k) = &k {
                out.k.push(host(k)?);
            }
        }
        Ok(out)
    }
}

impl JkBuilder for GpuExactJk {
    fn name(&self) -> String {
        let thresh = self
            .term
            .as_ref()
            .map_or(0.0, |t| t.engine().options().thresh);
        format!("device exact (J-engine, screened quartets; thresh={thresh:e})")
    }

    fn incremental_capable(&self) -> bool {
        true
    }

    /// A difference density's J/K at the CPU's tighter threshold (`FastJk`'s
    /// `DELTA_THRESH_FACTOR`).
    fn compute_delta(&mut self, req: &JkRequest, _par: Par) -> Result<JkOutput, LinusError> {
        let t = self.term()?;
        let thresh = t.engine().options().thresh * t.delta_factor();
        self.build(req, thresh)
    }

    fn compute(&mut self, req: &JkRequest, _par: Par) -> Result<JkOutput, LinusError> {
        let thresh = self.term()?.engine().options().thresh;
        self.build(req, thresh)
    }

    /// Any of linus-ints' operators: 1/r, or the attenuated or long-range operator of a
    /// range-separated hybrid (the setup has compiled the method's kernels; another operator's
    /// compile here, false if it fails).
    fn set_exchange_operator(&mut self, op: Operator) -> bool {
        let gpu = self.gpu.clone();
        self.term
            .as_mut()
            .is_some_and(|t| t.engine_mut().set_k_operator(&gpu, op).is_ok())
    }
}

impl ScfJk for GpuExactJk {
    fn builder(&mut self) -> &mut dyn JkBuilder {
        self
    }

    fn into_builder(self: Box<Self>) -> Box<dyn JkBuilder> {
        self
    }

    /// None: the engine's J and K device seconds are the SCF's `jk_j` and `jk_k`
    /// ([`JkOutput::seconds`], the device loop's split).
    fn timers(&self) -> Option<Timers> {
        None
    }

    /// The device loop's state and incremental builds against the device memory free once
    /// every SCF engine is set up (as the DF engine's fit): the host loop when they do not fit
    /// (`loop_declined`), declined (the CPU's J/K) when the host loop's builds do not fit either.
    /// The other engines' reserve (`others_reserve`) is their share of the device, which their
    /// setups have drawn on by now: what they hold counts against it, and only the rest is kept
    /// free for what they allocate per call. So the fit asks what the plan asked before any setup
    /// (`CalcContext::plan_jk`: the engine, the host loop's build and the reserve within
    /// the limit) while the other engines keep to their share.
    fn fit(
        &mut self,
        cx: &CalcContext,
        run: &ScfRun<'_>,
        loop_declined: &mut Option<String>,
    ) -> Result<Setup<()>, LinusError> {
        let budget = self.gpu.budget();
        let own = self.term.as_ref().map_or(0, |t| t.engine().device_bytes());
        let others = budget.in_use.saturating_sub(own);
        let reserve = device_memory(cx)?.others_reserve.saturating_sub(others);
        let free = budget.free().saturating_sub(reserve);
        let n2 = cx.basis.nbf * cx.basis.nbf;
        // a build's device memory beside the engine: on the device loop an open shell's total
        // density (the loop's matrices are its state; a trial of two channels has its own J and
        // K), on the host loop the builder's density, J and (with exact exchange) K
        let k = usize::from(linus_base::terms::exchange_parts(cx.method.exchange).0 != 0.0);
        let need = |nd: usize, _: &[usize], device_loop: bool| {
            8 * n2
                * if device_loop {
                    usize::from(nd > 1) + 2 * nd
                } else {
                    2 + k
                }
        };
        // the loop keeps the last accepted build's J and K (`jk.incremental`)
        let builds = scf_builds(cx, run);
        fit_device_loop(
            cx,
            &self.gpu,
            (run, &builds),
            loop_declined,
            free,
            true,
            &need,
        )
    }
}

impl DeviceScfJk for GpuExactJk {
    fn take_device(&mut self, _par: Par) -> Result<Option<DeviceJk>, LinusError> {
        Ok(self.term.take().map(|t| DeviceJk {
            gpu: self.gpu.clone(),
            j: DeviceJ::Exact(Box::new(t)),
            aux: None,
            gridk: None,
        }))
    }

    fn put_device(&mut self, jk: DeviceJk) -> Result<(), LinusError> {
        match jk {
            DeviceJk {
                j: DeviceJ::Exact(t),
                gridk: None,
                ..
            } => {
                self.term = Some(*t);
                Ok(())
            }
            _ => Err(mismatch("engines other than the integral-direct J/K")),
        }
    }

    fn coulomb_fit(&self) -> bool {
        false
    }
}
