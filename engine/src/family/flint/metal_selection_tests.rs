//! Flint Metal selection policy: qualified default, explicit rollback and opt-in.

use crate::family::flint::metal_serve::{check_flint_selection, resolve_flint_metal_selection};
use crate::family::step::metal_profile::MetalSelection;

#[test]
fn flint_metal_selection_policy_and_rollback() {
    let m4_max = Some(("Apple M4 Max", 31usize << 30));
    let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));
    let m4_mini = Some(("Apple M4", 16usize << 30));
    let m3_max = Some(("Apple M3 Max", 36usize << 30));

    // Flint GGUF Metal selection: qualified automatic default-on on M4 Max >= 28 GiB through
    // 128K, explicit =0 rollback, explicit =1 opt-in above 128K or on other Apple Silicon
    // SKUs, and non-Metal refused.
    assert!(
        check_flint_selection(
            resolve_flint_metal_selection(false, Some("1"), 32_768, m4_max).expect("non-metal")
        )
        .is_err()
    );
    for (label, flag, ctx) in [
        ("unset 32K M4 Max", None, 32_768),
        ("empty 64K M4 Max", Some(""), 65_536),
        ("unset 128K M4 Max", None, 131_072),
    ] {
        let sel = resolve_flint_metal_selection(true, flag, ctx, m4_max).expect(label);
        assert_eq!(
            sel,
            MetalSelection::QualifiedProfileDefault("M4 Max"),
            "{label}"
        );
        assert!(check_flint_selection(sel).is_ok(), "{label}");
    }
    assert_eq!(
        resolve_flint_metal_selection(true, Some("1"), 262_144, m4_mini).expect("opt-in"),
        MetalSelection::ExplicitOptIn
    );
    for (label, ctx, dev) in [
        ("256K on M4 Max", 262_144, m4_max),
        ("M4 mini 32K", 32_768, m4_mini),
        ("M3 Max 32K", 32_768, m3_max),
        ("M4 Max low working set", 32_768, m4_max_low_mem),
        ("no Metal device", 32_768, None),
    ] {
        let sel = resolve_flint_metal_selection(true, None, ctx, dev).expect(label);
        assert!(
            matches!(sel, MetalSelection::Unavailable(_)),
            "expected Unavailable for {label}, got {sel:?}"
        );
        assert!(check_flint_selection(sel).is_err(), "{label}");
    }
    let flint_rollback =
        resolve_flint_metal_selection(true, Some("0"), 32_768, m4_max).expect("rollback");
    assert_eq!(flint_rollback, MetalSelection::ExplicitRollback);
    assert!(
        check_flint_selection(flint_rollback)
            .expect_err("rollback")
            .describe()
            .contains("FIFI_FLINT_METAL=0")
    );
    assert!(resolve_flint_metal_selection(true, Some("yes"), 32_768, m4_max).is_err());
}
