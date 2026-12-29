//! Qwen3.6 Metal selection policy and context ceiling tests.

use crate::family::qwen::qwen36::metal_serve::{
    METAL_Q36_DEFAULT_CONTEXT_LIMIT, metal_effective_settings, resolve_metal_q36_max_context_limit,
    resolve_q36_metal_selection,
};
use crate::family::step::metal_profile::MetalSelection;
use crate::family::step::metal_serve::{METAL_AUTO_CHUNK_PREFERRED, resolve_metal_prefill_chunk};
use crate::family::yarn_policy::RopeScaleOverride;

#[test]
fn metal_prefill_chunk_auto_at_the_default_context_limit() {
    assert_eq!(
        resolve_metal_prefill_chunk(None, None, METAL_Q36_DEFAULT_CONTEXT_LIMIT).expect("auto 32k"),
        (METAL_AUTO_CHUNK_PREFERRED, "auto")
    );
}

#[test]
fn metal_q36_context_ceiling_scales_with_opt_in_yarn() {
    assert_eq!(resolve_metal_q36_max_context_limit(None), 262_144);
    assert_eq!(
        resolve_metal_q36_max_context_limit(Some(RopeScaleOverride::with_factor(2.0))),
        524_288
    );
    assert_eq!(
        resolve_metal_q36_max_context_limit(Some(RopeScaleOverride::with_factor(4.0))),
        1_048_576
    );
}

#[test]
fn q36_metal_default_promotes_only_qualified_m4_max_through_256k_and_honors_mlx_rollback() {
    let m4_max = Some(("Apple M4 Max", 31usize << 30));
    let m4_mini = Some(("Apple M4", 12usize << 30));
    let m3_max = Some(("Apple M3 Max", 36usize << 30));
    let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));

    // Unset on qualified M4 Max + GGUF + <= 262,144 promotes to native Metal by default.
    assert_eq!(
        resolve_q36_metal_selection(None, false, "qwen3_6_35b_a3b", true, 32_768, false, m4_max,)
            .expect("default 32K"),
        MetalSelection::QualifiedProfileDefault("M4 Max")
    );
    assert_eq!(
        resolve_q36_metal_selection(
            Some(""),
            false,
            "qwen3_6_35b_a3b",
            true,
            262_144,
            false,
            m4_max,
        )
        .expect("default 256K"),
        MetalSelection::QualifiedProfileDefault("M4 Max")
    );

    // Explicit rollback `FIFI_Q36_METAL=0` always stays on MLX even on qualified M4 Max.
    assert_eq!(
        resolve_q36_metal_selection(
            Some("0"),
            false,
            "qwen3_6_35b_a3b",
            true,
            32_768,
            false,
            m4_max,
        )
        .expect("rollback"),
        MetalSelection::ExplicitRollback
    );

    // Explicit opt-in `FIFI_Q36_METAL=1` forces Metal (even for 512K / non-M4-Max),
    // while still rejecting dense Qwen3.8.
    assert_eq!(
        resolve_q36_metal_selection(
            Some("1"),
            false,
            "qwen3_6_35b_a3b",
            true,
            524_288,
            true,
            m4_mini,
        )
        .expect("explicit opt-in"),
        MetalSelection::ExplicitOptIn
    );
    assert_eq!(
        resolve_q36_metal_selection(
            Some(" 1 "),
            false,
            "qwen3_6_35b_a3b",
            true,
            524_288,
            true,
            m4_mini,
        )
        .expect("trimmed opt-in"),
        MetalSelection::ExplicitOptIn
    );
    assert_eq!(
        resolve_q36_metal_selection(None, true, "qwen3_8_27b_dense", true, 524_288, true, m4_max,)
            .expect("dense precedence over context"),
        MetalSelection::Unavailable("dense family")
    );
    assert!(
        resolve_q36_metal_selection(
            Some("1"),
            true,
            "qwen3_8_27b_dense",
            true,
            32_768,
            false,
            m4_max,
        )
        .is_err()
    );
    assert!(
        resolve_q36_metal_selection(
            Some("yes"),
            false,
            "qwen3_6_35b_a3b",
            true,
            32_768,
            false,
            m4_max,
        )
        .is_err()
    );

    // 512K / YaRN override remains explicit opt-in (falls back when unset).
    assert!(matches!(
        resolve_q36_metal_selection(None, false, "qwen3_6_35b_a3b", true, 524_288, false, m4_max,)
            .expect("512k unset"),
        MetalSelection::Unavailable(_)
    ));
    assert!(matches!(
        resolve_q36_metal_selection(None, false, "qwen3_6_35b_a3b", true, 262_144, true, m4_max,)
            .expect("yarn unset"),
        MetalSelection::Unavailable(_)
    ));

    // Non-GGUF MLX checkpoints, dense Qwen3.8, and other Apple Silicon SKUs retain MLX default.
    for (label, dense, has_gguf, dev) in [
        ("mlx-only dir", false, false, m4_max),
        ("dense qwen3.8", true, true, m4_max),
        ("M4 mini", false, true, m4_mini),
        ("M3 Max", false, true, m3_max),
        ("M4 Max low working set", false, true, m4_max_low_mem),
        ("no Metal device", false, true, None),
    ] {
        assert!(
            matches!(
                resolve_q36_metal_selection(
                    None,
                    dense,
                    "qwen3_6_35b_a3b",
                    has_gguf,
                    32_768,
                    false,
                    dev,
                )
                .expect(label),
                MetalSelection::Unavailable(_)
            ),
            "expected MLX fallback for {label}"
        );
    }
}

#[test]
fn metal_effective_settings_allows_routed_max_seqs_above_one_without_mlx_compile() {
    use crate::family::qwen::qwen36::{factory::descriptor, settings::Q36Options};
    use std::path::Path;

    let spec = descriptor("qwen3_6_35b_a3b").expect("qwen3_6_35b_a3b spec");
    let opts = Q36Options {
        max_seqs: Some(4),
        ..Default::default()
    };
    let settings = metal_effective_settings(
        Path::new("/nonexistent/model.gguf"),
        Path::new(""),
        Some(&opts),
        4096,
        false,
        spec,
    )
    .expect("routed Metal max_seqs=4 without MLX compile");
    assert_eq!(settings.max_seqs, 4);
    assert!(settings.max_seqs_set);
    assert_eq!(settings.context_limit, 4096);

    let unset = metal_effective_settings(
        Path::new("/nonexistent/model.gguf"),
        Path::new(""),
        None,
        4096,
        false,
        spec,
    )
    .expect("unset max_seqs");
    assert_eq!(unset.max_seqs, 1);
    assert!(!unset.max_seqs_set);
}

#[test]
fn metal_effective_settings_rejects_zero_and_dense_multi_seq() {
    use crate::family::qwen::qwen36::{factory::descriptor, settings::Q36Options};
    use std::path::Path;

    let routed = descriptor("qwen3_6_35b_a3b").expect("qwen3_6_35b_a3b spec");
    let dense = descriptor("qwen3_8_27b_dense").expect("qwen3_8_27b_dense spec");

    let err_zero = metal_effective_settings(
        Path::new("/nonexistent/model.gguf"),
        Path::new(""),
        Some(&Q36Options {
            max_seqs: Some(0),
            ..Default::default()
        }),
        4096,
        false,
        routed,
    )
    .expect_err("max_seqs=0 must fail closed");
    assert!(
        matches!(&err_zero, crate::EngError::BadRequest(msg) if msg.contains("at least 1")),
        "unexpected error: {err_zero:?}"
    );

    let err_dense = metal_effective_settings(
        Path::new("/nonexistent/model.gguf"),
        Path::new(""),
        Some(&Q36Options {
            max_seqs: Some(2),
            ..Default::default()
        }),
        4096,
        false,
        dense,
    )
    .expect_err("dense max_seqs=2 must fail closed");
    assert!(
        matches!(&err_dense, crate::EngError::BadRequest(msg) if msg.contains("dense")),
        "unexpected error: {err_dense:?}"
    );
}
