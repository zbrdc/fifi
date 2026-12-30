//! The device sampler of a resident decode step. One launch reads the logits row on the device
//! and writes the chosen token id, its log probability, and a status word. The logits row never
//! leaves the device.
//!
//! [CudaContext::sample] queues the kernel on a [DeviceStream] and returns after queuing it.
//!
//! Every refusal is a BadRequest and happens before any native call. The backend is usable. The
//! sampler width n is in 1..=4194304 and need not be a multiple of anything. The temperature is
//! finite, top_k is 0 or up to n, top_p is in (0, 1], and min_p is in [0, 1). The logits and the
//! scratch row hold n floats at 4-byte alignment and do not overlap. The three outputs hold four
//! bytes each and overlap neither the logits nor the scratch row.
use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::sample::{
    SampleRaw, SampleShortlistRaw, sample_launch, sample_shortlist_launch,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SampleParams {
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
    pub(crate) min_p: f32,
    pub(crate) seed: u64,
    pub(crate) position: u64,
}

/// The settings of a draw from a ranked shortlist. The `seed` and `position` choose the uniform,
/// as for the full-row draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ShortlistDraw {
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
    pub(crate) seed: u64,
    pub(crate) position: u64,
}

/// A draw from the record of a shortlist launch: `entries` holds `count` ranked
/// (logit, id) pairs and `flag` the record's non-finite word. The chosen id, its log
/// probability and the status bits (OR-ed into `status`, never cleared) are written on the device.
pub(crate) struct SampleShortlistCall<'b> {
    pub(crate) token: DeviceRange<'b>,
    pub(crate) logprob: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) entries: DeviceRange<'b>,
    pub(crate) flag: DeviceRange<'b>,
    pub(crate) count: usize,
    pub(crate) draw: ShortlistDraw,
}

pub(crate) struct SampleCall<'b> {
    pub(crate) token: DeviceRange<'b>,
    pub(crate) logprob: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) probs: DeviceRange<'b>,
    pub(crate) logits: DeviceRange<'b>,
    pub(crate) n: usize,
    pub(crate) params: SampleParams,
}

impl CudaContext {
    pub(crate) fn sample(
        &self,
        stream: &DeviceStream,
        call: SampleCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_sample(&call)?;
        self.launch_on(stream, |stream_raw| sample_launch(stream_raw, &raw))
    }

    /// One draw from a ranked shortlist already on the device. See [`SampleShortlistCall`].
    pub(crate) fn sample_shortlist(
        &self,
        stream: &DeviceStream,
        call: SampleShortlistCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let d = call.draw;
        if !(1..=64).contains(&call.count) {
            return Err(EngError::BadRequest(format!(
                "a shortlist draw takes 1 to 64 entries, got {}",
                call.count
            )));
        }
        if !d.temperature.is_finite() || d.top_k > call.count || !(d.top_p > 0.0 && d.top_p <= 1.0)
        {
            return Err(EngError::BadRequest(
                "the shortlist draw needs a finite temperature, top_k within the entries and top_p in (0, 1]"
                    .to_owned(),
            ));
        }
        require_fit("shortlist entries", &call.entries, call.count * 8, 4)?;
        require_fit("shortlist flag", &call.flag, 4, 4)?;
        require_fit("token", &call.token, 4, 4)?;
        require_fit("logprob", &call.logprob, 4, 4)?;
        require_fit("status", &call.status, 4, 4)?;
        let claims = [
            Claim::of("entries", &call.entries, call.count * 8),
            Claim::of("flag", &call.flag, 4),
            Claim::of("token", &call.token, 4),
            Claim::of("logprob", &call.logprob, 4),
            Claim::of("status", &call.status, 4),
        ];
        for (i, a) in claims.iter().enumerate() {
            for b in &claims[i + 1..] {
                require_apart(a, b)?;
            }
        }
        let raw = SampleShortlistRaw {
            token: self.raw_range(&call.token)?,
            logprob: self.raw_range(&call.logprob)?,
            status: self.raw_range(&call.status)?,
            entries: self.raw_range(&call.entries)?,
            flag: self.raw_range(&call.flag)?,
            count: call.count,
            temperature: d.temperature,
            top_k: d.top_k,
            top_p: d.top_p,
            seed: d.seed,
            position: d.position,
        };
        self.launch_on(stream, |stream_raw| {
            sample_shortlist_launch(stream_raw, &raw)
        })
    }

    fn plan_sample<'b>(&self, call: &SampleCall<'b>) -> Result<SampleRaw<'b>, EngError> {
        let (token, logprob, status, probs, logits) = (
            self.raw_range(&call.token)?,
            self.raw_range(&call.logprob)?,
            self.raw_range(&call.status)?,
            self.raw_range(&call.probs)?,
            self.raw_range(&call.logits)?,
        );
        if !(1..=4_194_304).contains(&call.n) {
            return Err(EngError::BadRequest(format!(
                "the sampler needs n in 1 to 4194304, got {}",
                call.n
            )));
        }
        let p = call.params;
        if !p.temperature.is_finite() {
            return Err(EngError::BadRequest(
                "the sampler needs a finite temperature".to_owned(),
            ));
        }
        if p.top_k > call.n {
            return Err(EngError::BadRequest(format!(
                "the sampler takes top_k 0 to {}, got {}",
                call.n, p.top_k
            )));
        }
        if !(p.top_p > 0.0 && p.top_p <= 1.0) {
            return Err(EngError::BadRequest(format!(
                "the sampler needs top_p in (0, 1], got {}",
                p.top_p
            )));
        }
        if !(0.0..1.0).contains(&p.min_p) {
            return Err(EngError::BadRequest(format!(
                "the sampler needs min_p in [0, 1), got {}",
                p.min_p
            )));
        }
        let bytes = call
            .n
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("the sampler size overflows".to_owned()))?;
        require_fit("logits", &call.logits, bytes, 4)?;
        require_fit("probs", &call.probs, bytes, 4)?;
        require_fit("token", &call.token, 4, 4)?;
        require_fit("logprob", &call.logprob, 4, 4)?;
        require_fit("status", &call.status, 4, 4)?;
        let logits_claim = Claim::of("logits", &call.logits, bytes);
        let probs_claim = Claim::of("probs", &call.probs, bytes);
        require_apart(&probs_claim, &logits_claim)?;
        let token_claim = Claim::of("token", &call.token, 4);
        let logprob_claim = Claim::of("logprob", &call.logprob, 4);
        let status_claim = Claim::of("status", &call.status, 4);
        for out in [&token_claim, &logprob_claim, &status_claim] {
            require_apart(out, &logits_claim)?;
            require_apart(out, &probs_claim)?;
        }
        // The three scalar outputs must also be apart from EACH OTHER: the native entry
        // rejects those aliases, and letting that rejection through would latch the
        // process-wide terminal flag instead of returning a BadRequest here.
        require_apart(&token_claim, &logprob_claim)?;
        require_apart(&token_claim, &status_claim)?;
        require_apart(&logprob_claim, &status_claim)?;
        Ok(SampleRaw {
            token,
            logprob,
            status,
            probs,
            logits,
            n: call.n,
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            seed: p.seed,
            position: p.position,
        })
    }
}

#[cfg(test)]
mod tests;
