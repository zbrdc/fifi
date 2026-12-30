//! The prefix-resume switch is `INFERENCE_FLASH_NEXT_PREFIX_RESUME`. Unset (the default since the
//! 2026-11-13 qualification), `1`, `true`, or `on` arms the save/restore of the boundary state.
//! `0`, `false`, or `off` leaves the executor exactly as before: no save, no restore, and the reset
//! zeroes the whole state arena. The driver build checks the spelling with the other Flash-Next
//! switches, so a value that would misread never arms.
//!
//! With the switch on, a job's reset zeroes only the fixed state. That fixed state is the GDN
//! recurrent state, its conv rings, the PLE ring, the words, AND the QSA raw-key ring. The QSA K/V
//! planes and the indexer keys stay in place. The reason is that no kernel reads a position
//! at or past the valid length, so a fresh sequence never observes them. The raw-key ring is
//! copied, not left in place. Its slot `p % ratio` accumulates the open block's raw keys.
//! Thus the saving job's own continuation overwrites the slots a mid-block boundary still needs.
//! A restore copies the fixed state back and rewinds the valid length onto the kept rows.
//!
//! The rows a boundary leaves in place are only valid while nothing else has written positions
//! below it. The driver's arena generation advances at the attempt of every fresh sequence's first
//! row (position 0). The reason is that a failed first chunk may still have queued the writes. The
//! entry carries the generation as the prefix store's path. Thus a restore after any intervening
//! fresh prefill never matches the entry and falls back to a full prefill. For example, request A
//! saves, then request C prefills from 0 and overwrites the rows. Request D with A's prefix
//! refuses the entry (generation mismatch) and full-prefills: right output, no stale-row read,
//! no error. A restore at boundary b additionally drops every stored entry with a LONGER key
//! before any row is written (`drop_above`). The restoring job's own continuation overwrites the
//! rows those entries describe. Because a restore does not start a fresh sequence, the generation
//! alone never retires them.

use std::sync::OnceLock;

use super::driver::chunk::prof;

#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};

// The full-zero reset override exists only where its callers do: without the CUDA feature the
// fresh-state parity tests are not compiled, and an override nothing calls fails the host lint.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
use super::gguf_start::{GgufExecutor, GgufSession};
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
use crate::{EngError, family::executor::ExecutorOps};

/// Forces the switch on for a test. The env value is read once and cannot be flipped in a process.
/// Only the save/restore overrides read this.
#[cfg(test)]
static TEST_ON: AtomicBool = AtomicBool::new(false);

/// Forces the existing full-zero reset for one session reset of an independent fresh-state parity
/// reference. `reset_full_zero` is its only entry point.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
static TEST_OFF: AtomicBool = AtomicBool::new(false);

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
fn test_off() -> bool {
    TEST_OFF.load(Ordering::Relaxed)
}

#[cfg(test)]
fn test_on() -> bool {
    TEST_ON.load(Ordering::Relaxed)
}

#[cfg(not(test))]
fn test_on() -> bool {
    false
}

pub(in super::super) fn on() -> bool {
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    if test_off() {
        return false;
    }
    if test_on() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Default on since the 2026-11-13 qualification: the served A/B at 32K
        // restored 31,936/31,974 tokens of a follow-up turn (TTFT 819.8 s ->
        // 1.06 s), with byte-identical greedy text for MATCHED switches. The
        // full off is this switch AND the server config's prefix_reuse key:
        // marking the boundary alone (key true, switch 0) still splits the
        // prefill. Disclosure: with the key omitted the default now arms both
        // Flash-Next CUDA and Qwen3.6 CUDA, so a stock launch's late greedy
        // text differs from the old default; measured on Flash-Next only
        // (divergence from about token 175 of 200), Qwen3.6 CUDA unmeasured.
        // `0`/`false`/`off` opts out; unset arms.
        resume_default(std::env::var("INFERENCE_FLASH_NEXT_PREFIX_RESUME"))
    })
}

/// The default-on polarity of the resume switch: an unset variable arms it (the qualified default),
/// and `0`/`false`/`off` opts out. Every other value (a bad spelling or a non-UTF-8 variable) fails
/// closed to disabled. `check_switch_spelling` still refuses such a value at driver build. This
/// fallback keeps a booted process from arming on a typo.
pub(in super::super) fn resume_default(
    value: std::result::Result<String, std::env::VarError>,
) -> bool {
    match value {
        Err(std::env::VarError::NotPresent) => true,
        Err(std::env::VarError::NotUnicode(_)) => false,
        Ok(raw) => prof::parse_switch(Some(raw.as_str())).unwrap_or(false),
    }
}

#[cfg(test)]
pub(in super::super) fn set_for_tests(on: bool) {
    TEST_ON.store(on, Ordering::Relaxed);
}

#[cfg(test)]
pub(in super::super) fn arm_for_tests() {
    set_for_tests(true);
}

/// One session reset through the existing full-zero path, for an independent fresh-state parity
/// reference. QSA writes pooled index keys only for completed ratio blocks, while the canonical
/// snapshot also includes the open block. The default-on reset also preserves position planes.
/// Thus a reference reset on a reused arena can compare a previous row's bytes in that open block.
/// The override covers this one reset and clears on every exit, a panic included. No production
/// path reads it.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(in super::super) fn reset_full_zero(
    exec: &mut GgufExecutor,
    session: &mut GgufSession,
) -> std::result::Result<(), EngError> {
    struct ClearOnExit;
    impl Drop for ClearOnExit {
        fn drop(&mut self) {
            TEST_OFF.store(false, Ordering::Relaxed);
        }
    }
    TEST_OFF.store(true, Ordering::Relaxed);
    let _clear = ClearOnExit;
    let reset = exec.reset(session);
    TEST_OFF.store(false, Ordering::Relaxed);
    debug_assert!(on(), "the full-zero override ends with the reset");
    reset
}

/// The host bytes the resume store may hold across its entries. A save charges the budget on the
/// survivors after the store makes room, plus the would-be entry
/// (`survivors + one more snapshot <= budget`). The snapshots are pageable host RAM, about
/// 110.8 MiB of fixed state each on this pack plus the PLE history term. Thus the line, not the
/// entry count, is the machine's ceiling. A rolling two-entry store always fits (one survivor plus
/// the new entry). Any future store shape that would cross that ceiling degrades to fewer entries
/// instead of growing host RAM. A denied save is skipped. Correctness never depends on it.
pub(in super::super) const HOST_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

#[cfg(test)]
mod default_tests {
    use super::resume_default;
    use std::env::VarError;

    #[test]
    fn unset_arms_and_the_spellings_read_exactly() {
        // The qualified default: no variable, resume on.
        assert!(resume_default(Err(VarError::NotPresent)));
        for arm_on in ["1", "true", "on"] {
            assert!(resume_default(Ok(arm_on.to_owned())));
        }
        for opt_out in ["0", "false", "off"] {
            assert!(!resume_default(Ok(opt_out.to_owned())));
        }
    }

    #[test]
    fn refused_values_fail_closed() {
        // Both are refused at driver build by check_switch_spelling; if one ever reached
        // on(), it must disable, never silently arm the resume path.
        assert!(!resume_default(Err(VarError::NotUnicode(
            std::ffi::OsString::new()
        ))));
        assert!(!resume_default(Ok("yes".to_owned())));
        assert!(!resume_default(Ok("1 ".to_owned())));
    }
}
