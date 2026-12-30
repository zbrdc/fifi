//! The phases of the Flash-Next decode token for the shared phase clock (the profile switch,
//! `INFERENCE_FLASH_NEXT_PROFILE=1`). A mark opens a phase, and the phase runs to the next mark of
//! the token. Thus the device time of a phase is what the stream executed for that phase. The host
//! time is what the host did in that phase: queue it, or wait in it.
//!
//! The read-backs are sync phases: the stream at the n-gram layer, the picks of every router, the
//! logits row, and the health words. In each sync phase, the host blocks until the device reaches
//! it. The staging of expert records is a wait phase. In that wait phase, the host reads the
//! records and may wait for a copy. The clock, not this table, counts how many host calls blocked.
//!
//! Two starts run a GGUF decode token. The staged start uses a bank of a few expert slots per
//! layer, refilled from the files on a miss. The all-resident start uses the native MoE block. Both
//! open `Moe` before the block. The marks inside the block are the ones each start's path has.
//! Thus a phase of the other path is never opened.

use crate::family::step::phase_clock::declare_phases;

declare_phases! {
    pub(in crate::family::qwen::flash_next) enum Phases {
        Rows => "the feeds: the embedding row, the n-gram plan and its rows (host)", Wait;
        Start => "the start writes: parameters, the stream, the n-gram embedding (host)", Wait;
        Begin => "the token's flags cleared, before its first layer", Work;
        HyperAttnRead => "hyper-connection read before the mixer", Work;
        MixerGdn => "gated delta net: the input projections and the gates", Work;
        GdnCore => "gated delta net: the convolution and the scan", Work;
        GdnOut => "gated delta net: the output projection", Work;
        MixerQsa => "QSA attention: the q, k, v and indexer projections", Work;
        QsaCore => "QSA attention: prep, index, score, select and the read", Work;
        QsaOut => "QSA attention: the output projection", Work;
        HyperAttnApply => "hyper-connection apply after the mixer", Work;
        HyperMlpRead => "hyper-connection read before the MoE block", Work;
        Moe => "a MoE block without inner marks", Work;
        MoeRouter => "expert routing: the row quantized and the router", Work;
        MoeShared => "the layer's shared expert (the staged start)", Work;
        MoePicks => "the router's picks read back to the host", Sync;
        MoeStage => "cold expert staging: the misses refilled into their slots", Wait;
        MoeExperts => "expert compute over the slots and the combine", Work;
        HyperMlpApply => "hyper-connection apply after the MoE block", Work;
        PleSync => "the stream read back at the n-gram layer", Sync;
        PleHost => "the n-gram step on the host", Wait;
        PleWrite => "the stream written back at the n-gram layer", Wait;
        Head => "the final mixer and the LM head", Work;
        Logits => "the logits row read back", Sync;
        Health => "the health words read", Sync;
        End => "the end of the token", Work;
    }
}

/// Returns the phase clock of a decode token of `layers` layers with the profile switch on. The
/// clock has one pool entry per mark that the token can open. It has two groups of steps: group
/// 0 holds fed tokens (the prompt, fed one at a time), and group 1 holds sampled tokens. With the
/// switch off, returns a handle without a clock, so an unprofiled step marks nothing.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) fn clock(
    ctx: &crate::kernels::cuda::CudaContext,
    layers: usize,
) -> Result<crate::family::step::phase_clock::Marks, crate::EngError> {
    use crate::family::step::phase_clock::{Marks, PhaseClock};

    if !super::driver::chunk::prof::on() {
        return Ok(Marks::default());
    }
    PhaseClock::new(ctx, Phases::ALL, 13 * layers + 16, 2).map(Marks::new)
}
