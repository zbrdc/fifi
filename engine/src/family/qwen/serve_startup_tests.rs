//! The served card-step startup of a lineage checkpoint: the compact KV form an explicit
//! request plans and opens on a qualified checkpoint and device.

/// N1 regression: on a qualified checkpoint and device, the served card-step startup plans
/// and opens the compact KV form an explicit `FIFI_STEP_KV_FORMAT=q8` asks for.
///
/// Run with the receipted Qwen3.6 Q4_K_M checkpoint and the explicit form:
/// `LINEAGE_STEP_GGUF=<...> FIFI_STEP_KV_FORMAT=q8 <test binary> --exact
/// family::qwen::serve_startup_tests::the_served_startup_gets_the_explicit_compact_form`.
/// Before the correction `load_card_step` asked the shared policy with no device record, so
/// this load refused for want of device facts. The same request without a device record still
/// refuses.
#[test]
fn the_served_startup_gets_the_explicit_compact_form() {
    use crate::family::qwen::recipe::model_of;
    use crate::family::step::card_device::acquire_card_guard;
    use crate::family::step::loop_step::serve::load_card_step;
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::prefill_geometry::PrefillGeometry;
    use crate::weights::{GgufLimits, GgufWeights};
    use std::path::Path;
    use std::sync::Arc;

    if !crate::kernels::cuda::device_present("the served startup compact form") {
        return;
    }
    if std::env::var("FIFI_STEP_KV_FORMAT").as_deref() != Ok("q8") {
        eprintln!(
            "skipped: run with FIFI_STEP_KV_FORMAT=q8 and LINEAGE_STEP_GGUF set to the receipted checkpoint"
        );
        return;
    }
    let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF to the receipted Qwen3.6 checkpoint");
        return;
    };
    let limits = || GgufLimits {
        max_header_bytes: 32 << 20,
        max_tensor_bytes: 8 << 30,
    };

    // Without a device record the same explicit request still refuses.
    let (identity, refused) = {
        let file = Arc::new(
            GgufWeights::open_any_type(Path::new(&path), limits(), None)
                .expect("open the checkpoint"),
        );
        let (model, _routing) = model_of(&file).expect("model_of");
        (model.identity.clone(), LoopStep::q8_kv(None, &model))
    };
    assert_eq!(
        (identity.architecture.as_str(), identity.weight_file_type),
        ("qwen35moe", 15),
        "the checkpoint must be the receipted Qwen3.6 Q4_K_M target"
    );
    assert!(
        refused.is_err(),
        "an explicit compact request cannot be answered without an authoritative device record: {refused:?}"
    );

    // The served startup holds the device record: it plans the cell and opens the compact
    // form under the explicit override.
    let mut guard = acquire_card_guard().expect("the card guard");
    let (_ctx, _gguf, model, step, _dense) = load_card_step(
        Path::new(&path),
        limits(),
        512,
        Some(512),
        false,
        1,
        true,
        &mut guard,
        PrefillGeometry::default(),
        model_of,
    )
    .expect("the served startup loads the explicit compact form");
    assert_eq!(
        step.kv_format_label(),
        "int8-g32",
        "FIFI_STEP_KV_FORMAT=q8 gets the compact form on the qualified checkpoint and device"
    );
    let accounting = step.kv_accounting();
    assert!(
        accounting.representation.starts_with("int8-g32:"),
        "the step accounts for the form it actually opened: {:?}",
        accounting.representation
    );
    eprintln!(
        "served startup: architecture={} file_type={} experts={:?} -> kv={} backed_bytes={}",
        model.identity.architecture,
        model.identity.weight_file_type,
        model.experts,
        step.kv_format_label(),
        accounting.backed_bytes
    );
}
