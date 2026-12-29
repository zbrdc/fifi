//! Flint startup. Native values are constructed only on the engine thread.

use std::path::Path;

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
use crate::tokenizer::TokenizerBundle;
use crate::{EngError, sched::worker::ReadyNote};

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
static ADMITTED_LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(super) fn set_admitted_context_limit(limit: u32) {
    let _ = ADMITTED_LIMIT.set(limit);
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn context_limit() -> u32 {
    *ADMITTED_LIMIT.get_or_init(|| {
        context_limit_with(os_setting(
            std::env::var_os("FIFI_FLINT_MLX_CONTEXT_LIMIT").as_deref(),
        ))
    })
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(super) fn context_limit_with(setting: Option<&str>) -> u32 {
    crate::family::mlx_budget::resolve_context_limit(
        setting,
        32768,
        8192,
        super::mlx_state::WINDOW,
        super::mlx_state::CONTEXT_CEILING,
    )
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn request_sized_kv_enabled(setting: Option<&std::ffi::OsStr>) -> bool {
    setting.is_some_and(|value| value == "1")
        && super::mlx_state::compact_kv_flagged()
        && crate::family::mlx_budget::enabled()
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn request_prefill_enabled(setting: Option<&std::ffi::OsStr>) -> bool {
    setting.is_some_and(|value| value == "1")
        && crate::family::mlx_budget::enabled()
        && !super::mlx_forward::prefill_chain_flagged()
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillPairPolicy {
    Off,
    Shared,
    Auto,
    Waves64,
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
impl PrefillPairPolicy {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shared => "shared",
            Self::Auto => "auto",
            Self::Waves64 => "waves64",
        }
    }
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn prefill_pair_policy(setting: Option<&std::ffi::OsStr>) -> PrefillPairPolicy {
    let policy = match setting.and_then(std::ffi::OsStr::to_str) {
        Some("1") => PrefillPairPolicy::Shared,
        Some("auto") => PrefillPairPolicy::Auto,
        Some("waves64") => PrefillPairPolicy::Waves64,
        _ => return PrefillPairPolicy::Off,
    };
    if request_prefill_enabled(std::env::var_os("FIFI_FLINT_MLX_REQUEST_PREFILL").as_deref()) {
        policy
    } else {
        PrefillPairPolicy::Off
    }
}

/// What the Flint request switches depend on, as the executor reads it, for the effective view.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct SwitchConditions {
    pub(crate) device_sizing: bool,
    pub(crate) chained_prefill: bool,
    pub(crate) compact_kv: bool,
    pub(crate) pipeline: bool,
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn switch_conditions() -> SwitchConditions {
    SwitchConditions {
        device_sizing: crate::family::mlx_budget::enabled(),
        chained_prefill: super::mlx_forward::prefill_chain_flagged(),
        compact_kv: super::mlx_state::compact_kv_flagged(),
        pipeline: super::mlx_model::expert_pipeline_flagged(
            crate::family::prefill::mlx::StagingReads::of_placement(
                true,
                crate::family::mlx_budget::enabled(),
            ),
        ),
    }
}

/// MLX freed-buffer cache limit selection (the OnceLock reader lives in `mlx_model`, which is
/// Mac-gated). See the rollback documentation there.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
))]
pub(crate) fn cache_limit_with(setting: Option<&str>) -> u64 {
    match setting.map(str::trim) {
        None => 64 * 1024 * 1024,
        Some("67108864") => 64 * 1024 * 1024,
        Some("0") => 0,
        // Fail safe to the previous no-cache limit: a mistyped value must
        // not silently retain memory the operator did not ask for.
        Some(_) => 0,
    }
}

/// One env-setting reader for the piece-size knob: SET-but-non-UTF-8 maps to
/// "" (an unrecognized value), so the fail-safe below applies uniformly.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn os_setting(value: Option<&std::ffi::OsStr>) -> Option<&str> {
    value.map(|v| v.to_str().unwrap_or(""))
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn prefill_chunk_rows(setting: Option<&str>) -> usize {
    // Chunk 1024 is the default: against 512 it measured +9.31% pp4096 and
    // KL <= 1.3e-4 (log-sum-exp) with equal top-1, at +0.14 GiB peak.
    // Rollback = FIFI_FLINT_MLX_BATCH_PREFILL=512. An explicitly SET but
    // unrecognized value (non-UTF-8, empty, mistyped) fails safe to the old 512
    // default.
    match setting.map(str::trim) {
        None => 1024,
        Some("0") => 1,
        Some("512") => 512,
        Some("1024") => 1024,
        Some(_) => 512,
    }
}

use crate::family::executor::StartedEngine;

/// Unsupported builds refuse before sampling defaults, tokenizer, or weight reads.
pub(crate) fn check_backend() -> Result<(), EngError> {
    if cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        Ok(())
    } else {
        Err(EngError::BadRequest(
            "engine config: Flint requires --features native-mlx on Apple Silicon".into(),
        ))
    }
}

pub fn start_engine(
    model_dir: &Path,
    tokenizer_dir: &Path,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    check_backend()?;
    launch(model_dir, tokenizer_dir, ready_note)
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn launch(
    model_dir: &Path,
    tokenizer_dir: &Path,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    use super::mlx_executor::FlintExecutor;
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::mlx_budget::{env_mlx_max_seqs, parse_context_limit_strict};

    let _ = parse_context_limit_strict(
        "FIFI_FLINT_MLX_CONTEXT_LIMIT",
        std::env::var_os("FIFI_FLINT_MLX_CONTEXT_LIMIT").as_deref(),
        super::mlx_state::WINDOW,
        super::mlx_state::CONTEXT_CEILING,
    )?;
    let max_seqs = env_mlx_max_seqs("FIFI_FLINT_MLX_MAX_SEQS")?;
    let bundle = load_tokenizer(tokenizer_dir)?;
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = bundle.vocab_size() as usize;
    let root = model_dir.to_owned();
    let template_sha = pinned_template_sha();
    let (engine, context_limit) =
        spawn_planned_engine(1, ready_note, "flint mlx", move |_, announce| {
            let built = FlintExecutor::open(&root, eos, vocab, template_sha, max_seqs)?;
            announce(built.0.context_limit);
            Ok(built)
        })?;
    Ok(StartedEngine {
        engine,
        bundle,
        context_limit,
    })
}

#[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
fn launch(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    _ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    Err(EngError::BadRequest(
        "engine config: Flint requires --features native-mlx on Apple Silicon".into(),
    ))
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
/// The pinned chat-template digest: also the park-identity `template`
/// field, so engines and parks agree on one template identity.
const CHAT_TEMPLATE_JINJA_DIGEST: &[u8; 64] =
    b"7940f4ffa3275c36caa4a582f845aaad79da11018b3961e8fbcad6ae29733466";

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
pub(super) fn pinned_template_sha() -> [u8; 32] {
    digest(CHAT_TEMPLATE_JINJA_DIGEST)
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
/// The tested tokenizer release for this family, SHA-256 pinned file by
/// file: RecursiveSI/flint-int4 revision 3b93f905, publisher manifest
/// flint-int4.json. Shared by the loader and the diagnostic surfaces so
/// both warn about the same files.
pub(crate) fn tokenizer_pin() -> crate::tokenizer::TokenizerPin {
    crate::tokenizer::TokenizerPin {
        tokenizer_json: digest(b"a263cce0b7e2b03f7ee07ce809783ef4b47f160c3f268a4ea1524f638da45b68"),
        tokenizer_config_json: digest(
            b"159ac88217e90ffd0a4a294726048bb302829e82e1958dc85bb203aa79138fbf",
        ),
        chat_template_jinja: pinned_template_sha(),
        generation_config_json: digest(
            b"a499c71895e008abd572558a5ad5904feaed92cf2a3b6e2cb0e9cabf03b96ed3",
        ),
        vocab_size: 150_144,
    }
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(super) fn load_tokenizer(dir: &Path) -> Result<TokenizerBundle, EngError> {
    TokenizerBundle::load_for(dir, &tokenizer_pin(), crate::family::FLINT_PROTOCOL)
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
const fn digest(hex: &[u8; 64]) -> [u8; 32] {
    const fn nibble(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("invalid pinned digest"),
        }
    }
    let mut bytes = [0; 32];
    let mut i = 0;
    while i < 32 {
        bytes[i] = nibble(hex[2 * i]) * 16 + nibble(hex[2 * i + 1]);
        i += 1;
    }
    bytes
}

#[cfg(test)]
mod tests {
    #[test]
    fn context_limit_env_fail_safe_is_8192() {
        assert_eq!(super::context_limit_with(None), 32768);
        assert_eq!(super::context_limit_with(Some("32768")), 32768);
        assert_eq!(super::context_limit_with(Some(" 8192 ")), 8192);
        assert_eq!(super::context_limit_with(Some("49152")), 49152);
        assert_eq!(super::context_limit_with(Some("524288")), 8192);
        assert_eq!(super::context_limit_with(Some("invalid")), 8192);
        assert_eq!(super::context_limit_with(Some("")), 8192);
    }

    #[test]
    fn context_limit_default_is_32k() {
        assert_eq!(super::context_limit_with(None), 32768);
        assert_eq!(super::context_limit_with(Some("8192")), 8192);
        assert_eq!(super::context_limit_with(Some("32768")), 32768);
        assert_eq!(super::context_limit_with(Some("invalid")), 8192);
    }

    #[test]
    fn cache_limit_rollback_and_fail_safe() {
        assert_eq!(super::cache_limit_with(None), 64 * 1024 * 1024);
        assert_eq!(super::cache_limit_with(Some("67108864")), 64 * 1024 * 1024);
        assert_eq!(super::cache_limit_with(Some("0")), 0);
        assert_eq!(super::cache_limit_with(Some(" 0 ")), 0);
        assert_eq!(super::cache_limit_with(Some("64MiB")), 0);
        assert_eq!(super::cache_limit_with(Some("invalid")), 0);
        assert_eq!(super::cache_limit_with(Some("")), 0);
    }

    #[test]
    fn prefill_chunk_default_1024_with_fail_safe_rollback() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        assert_eq!(super::prefill_chunk_rows(None), 1024);
        assert_eq!(super::prefill_chunk_rows(Some("1024")), 1024);
        assert_eq!(super::prefill_chunk_rows(Some(" 1024 ")), 1024);
        assert_eq!(super::prefill_chunk_rows(Some("512")), 512);
        assert_eq!(super::prefill_chunk_rows(Some("0")), 1);
        assert_eq!(super::prefill_chunk_rows(Some("0\n")), 1);
        assert_eq!(super::prefill_chunk_rows(Some("")), 512);
        assert_eq!(super::prefill_chunk_rows(Some("2048")), 512);
        assert_eq!(super::prefill_chunk_rows(Some("invalid")), 512);
        let invalid = OsStr::from_bytes(b"\xff512");
        assert_eq!(super::os_setting(Some(invalid)), Some(""));
        assert_eq!(
            super::prefill_chunk_rows(super::os_setting(Some(invalid))),
            512
        );
    }

    #[test]
    #[ignore = "requires FLINT_MODEL_DIR with the pinned publisher tokenizer"]
    fn factory_uses_the_complete_pinned_tokenizer_and_flint_grammar() {
        let dir = crate::tokenizer::flint_tests::fixture_dir();
        let bundle = super::load_tokenizer(&dir).unwrap();
        assert_eq!(bundle.vocab_size(), 150_144);
        assert_eq!(bundle.eos_token_ids(), [150001, 150003, 150005, 150018]);
        assert_eq!(
            bundle.protocol().calls,
            crate::tokenizer::CallGrammar::XmlArgPairs
        );
    }
}
