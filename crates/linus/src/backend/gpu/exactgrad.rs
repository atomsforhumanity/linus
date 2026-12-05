//! The two-electron gradient of `jk: exact` on the device (family `gradient_jk`): linus-gpu's
//! integral-direct J/K gradient ([`linus_gpu::direct::GpuDirectGrad`]: J by the J-engine's
//! derivative pass, the exchange by the derivative quartets with the CPU gradient's screening),
//! the device counterpart of the CPU's `linus_jk::exact::gradient::gradient_2e` at its threshold
//! ([`CalcContext::exact_gradient_thresh`]) on the gradient's derivative pairs: HF, pure, global
//! and range-separated hybrids (the exchange of the attenuated operator), with or without an
//! implicit solvent (the PCM's gradient is its own family's term beside it).
//!
//! Its host work (packing the derivative pairs) runs before the overlap ([`GradientTerm::prepare`],
//! on the whole pool), its device work (the upload, the kernels' compilation and the passes)
//! beside the host's one-electron pass. A setup that does not fit the device declines (the CPU's
//! gradient after the overlap, recorded). Timed as `grad_2e_setup` (`_pack`, `_device`) and
//! `grad_2e` (with the device's `grad_2e_direct_j`, `grad_2e_direct_k`).

use crate::backend::gpu::df::jk_part;
use crate::backend::gpu::{device_error, setup};
use crate::backend::Setup;
use crate::derivatives::terms::{GradientInputs, GradientTerm, Lane};
use crate::driver::backend::Family;
use crate::driver::CalcContext;
use linus_base::error::LinusError;
use linus_base::linalg::mat_to_rowmajor;
use linus_base::terms::exchange_parts;
use linus_core::timing::{JkSplit, Timers};
use linus_gpu::direct::{DirectGradHost, DirectGradOptions, GpuDirectGrad, GradExchange};
use linus_gpu::Gpu;
use linus_ints::operator::Operator;
use std::sync::Arc;
use std::time::Instant;

/// The device `jk: exact` gradient (module docs).
pub(crate) struct GpuExactGradient<'a> {
    calc: &'a CalcContext,
    gpu: Arc<Gpu>,
    xop: Option<Operator>,
    /// The packed derivative pairs ([`GradientTerm::prepare`]'s).
    host: Option<DirectGradHost>,
}

impl<'a> GpuExactGradient<'a> {
    pub(crate) fn new(calc: &'a CalcContext, gpu: Arc<Gpu>, xop: Option<Operator>) -> Self {
        GpuExactGradient {
            calc,
            gpu,
            xop,
            host: None,
        }
    }
}

impl GradientTerm for GpuExactGradient<'_> {
    fn lane(&self) -> Lane {
        Lane::Device
    }

    /// Packs the gradient's derivative pairs for the J-engine and the exchange (host work).
    fn prepare(
        &mut self,
        inputs: &GradientInputs<'_>,
        timers: &mut Timers,
    ) -> Result<Setup<()>, LinusError> {
        let calc = self.calc;
        // the exchange operator as the CPU's gradient_2e takes it: 1/r scaled by a_x for HF and
        // global hybrids, a range-separated hybrid's attenuated operator (a_x = 1)
        let (a_x, op) = exchange_parts(self.xop);
        let exchange = (a_x != 0.0).then(|| GradExchange {
            a_x,
            op: op.unwrap_or(Operator::Coulomb),
        });
        let pairs = calc.gradient_pairs(inputs.ground);
        let opts = DirectGradOptions::new(calc.exact_gradient_thresh());
        let t0 = Instant::now();
        let host = DirectGradHost::new(&calc.basis, &pairs, opts, exchange);
        let t = t0.elapsed().as_secs_f64();
        // the setup serves the J and the K pass: shared (J's without exact exchange)
        let with_k = a_x != 0.0;
        let part = jk_part(with_k);
        timers.add(&format!("grad_2e_{part}_setup_pack"), t);
        timers.add(&format!("grad_2e_{part}_setup"), t);
        timers.add_jk("grad_2e", t, JkSplit::default().of_request(true, with_k, t));
        Ok(match setup(Family::GradientJk, host)? {
            Setup::Ready(h) => {
                self.host = Some(h);
                Setup::Ready(())
            }
            Setup::Declined(why) => Setup::Declined(why),
        })
    }

    fn gradient(
        &mut self,
        inputs: &GradientInputs<'_>,
        timers: &mut Timers,
    ) -> Result<Setup<Vec<[f64; 3]>>, LinusError> {
        let host = self.host.take().ok_or_else(|| {
            LinusError::Internal("the device's jk exact gradient without its setup".into())
        })?;
        let gpu = &self.gpu;
        let r = &inputs.ground.scf;
        let t0 = Instant::now();
        let eng = GpuDirectGrad::new(gpu, &host);
        drop(host);
        // the densities (closed shell the total, open shell alpha, beta and the total), the
        // call's workspace beside the engine's setup: granted by the memory plan
        let dens = eng.and_then(|eng| {
            let mut v = Vec::new();
            if !r.restricted {
                v.extend(mat_to_rowmajor(inputs.da.as_ref()));
                v.extend(mat_to_rowmajor(inputs.db.as_ref()));
            }
            v.extend_from_slice(inputs.dtf);
            let grant = gpu.grant(8 * v.len(), "the exact gradient's densities")?;
            let d = gpu.upload_granted(Some(&grant), &v)?;
            Ok((eng, d))
        });
        let t_setup = t0.elapsed().as_secs_f64();
        let with_k = exchange_parts(self.xop).0 != 0.0;
        let part = jk_part(with_k);
        timers.add(&format!("grad_2e_{part}_setup_device"), t_setup);
        timers.add(&format!("grad_2e_{part}_setup"), t_setup);
        timers.add_jk(
            "grad_2e",
            t_setup,
            JkSplit::default().of_request(true, with_k, t_setup),
        );
        let (mut eng, dens) = match setup(Family::GradientJk, dens)? {
            Setup::Ready(x) => x,
            Setup::Declined(why) => return Ok(Setup::Declined(why)),
        };
        timers.resource(
            "grad_2e_setup_device_gib",
            eng.device_bytes() as f64 / 1073741824.0,
        );
        // the J-engine's derivative pass and the exchange's (device times): J and K
        let t0 = Instant::now();
        let g = eng
            .gradient(gpu, &dens, r.restricted)
            .map_err(|e| device_error(Family::GradientJk, e))?;
        let t = eng.times();
        timers.add_jk(
            "grad_2e",
            t0.elapsed().as_secs_f64(),
            JkSplit { j: t.j, k: t.k },
        );
        Ok(Setup::Ready(g))
    }
}
