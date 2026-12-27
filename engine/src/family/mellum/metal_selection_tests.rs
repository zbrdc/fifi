//! Mellum Metal selection policy: qualified default, explicit rollback and opt-in.

use crate::family::mellum::{check_mellum_selection, resolve_mellum_metal_selection};
use crate::family::step::metal_profile::MetalSelection;

#[test]
fn mellum_metal_selection_policy_and_rollback() {
    let m4_max = Some(("Apple M4 Max", 31usize << 30));
    let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));
    let m4_mini = Some(("Apple M4", 16usize << 30));
    let m3_max = Some(("Apple M3 Max", 36usize << 30));

    // Non-Metal builds always refuse regardless of env flag.
    assert!(
        check_mellum_selection(
            resolve_mellum_metal_selection(false, None, 32_768, m4_max).expect("non-metal none")
        )
        .is_err()
    );
    assert!(
        check_mellum_selection(
            resolve_mellum_metal_selection(false, Some("1"), 32_768, m4_max)
                .expect("non-metal opt-in")
        )
        .is_err()
    );

    // Qualified M4 Max <= 32,768 promotes to default-on when unset or empty.
    assert_eq!(
        resolve_mellum_metal_selection(true, None, 32_768, m4_max).expect("m4 max 32k"),
        MetalSelection::QualifiedProfileDefault("M4 Max")
    );
    assert_eq!(
        resolve_mellum_metal_selection(true, Some(""), 4_096, m4_max).expect("m4 max 4k"),
        MetalSelection::QualifiedProfileDefault("M4 Max")
    );
    assert!(check_mellum_selection(MetalSelection::QualifiedProfileDefault("M4 Max")).is_ok());

    // Explicit FIFI_MELLUM_METAL=0 rollback disables Metal even on qualified M4 Max.
    let rollback =
        resolve_mellum_metal_selection(true, Some("0"), 32_768, m4_max).expect("rollback");
    assert_eq!(rollback, MetalSelection::ExplicitRollback);
    let rollback_err = check_mellum_selection(rollback).expect_err("rollback refuses");
    assert!(rollback_err.describe().contains("FIFI_MELLUM_METAL=0"));

    // Explicit FIFI_MELLUM_METAL=1 opts in on >32K contexts and other Apple Silicon SKUs.
    assert_eq!(
        resolve_mellum_metal_selection(true, Some("1"), 65_536, m4_mini).expect("opt-in"),
        MetalSelection::ExplicitOptIn
    );
    assert!(check_mellum_selection(MetalSelection::ExplicitOptIn).is_ok());

    // Invalid flag value is rejected.
    assert!(resolve_mellum_metal_selection(true, Some("yes"), 32_768, m4_max).is_err());

    // Contexts above 32,768 and non-qualified SKUs stay opt-in when unset.
    for (label, ctx, dev) in [
        ("64K on M4 Max", 65_536, m4_max),
        ("128K on M4 Max", 131_072, m4_max),
        ("M4 mini 32K", 32_768, m4_mini),
        ("M3 Max 32K", 32_768, m3_max),
        ("M4 Max low working set", 32_768, m4_max_low_mem),
        ("no Metal device", 32_768, None),
    ] {
        let sel = resolve_mellum_metal_selection(true, None, ctx, dev).expect(label);
        assert!(
            matches!(sel, MetalSelection::Unavailable(_)),
            "expected Unavailable for {label}, got {sel:?}"
        );
        assert!(
            check_mellum_selection(sel).is_err(),
            "expected refusal for {label}"
        );
    }
}
