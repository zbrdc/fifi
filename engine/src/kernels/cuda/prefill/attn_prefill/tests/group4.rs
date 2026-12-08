//! Test 7 of the parent module at the SenseNova Loop geometry: 16 query heads over 4 kv heads,
//! head dimension 256. The parent runs it at 16:2. This is the same f64 reference, the same five
//! cases and the same derived bound at 16:4, where one kv head serves 4 query heads instead of 8.

use super::*;

const KV_HEADS: usize = 4;

/// The Loop shape of one chunk: `m` tokens at `p0`, a `rows`-row linear cache.
fn shape(m: usize, rows: usize, p0: i64) -> AttnPrefillShape {
    AttnPrefillShape {
        m,
        n_head: 16,
        n_kv_head: KV_HEADS,
        head_dim: D,
        cache_rows: rows,
        ld: 16 * 2 * D,
        p0,
    }
}

#[test]
fn attn_prefill_group4_matches_the_f64_host_reference() {
    if !testkit::device_present("attn_prefill_group4_matches_the_f64_host_reference") {
        return;
    }
    // The launch refuses group 4 by rule where the arm is the SIMT kernel (or Turing without
    // extended pilot), so skip only when the capability query reports group 4 unsupported; on
    // Ampere+ or qualified extended Turing, assert full f64 oracle parity.
    let ctx = CudaContext::new().expect("context");
    if !ctx
        .attn_prefill_f16_group4_supported()
        .expect("the group 4 device query")
    {
        if ctx.is_ampere().expect("the compute capability query") {
            panic!("sm_80 PTX or newer must serve group 4 through the dsplit arm");
        }
        println!("SKIPPED attn_prefill_group4_matches_the_f64_host_reference: SIMT arm");
        return;
    }
    // The reference run creates its own context: release this one first, the lease limit is two.
    drop(ctx);
    check_matches_the_f64_host_reference(shape, KV_HEADS);
}

/// Where the arm is the SIMT kernel (PTX below sm_80), the same call is refused as a rule before
/// any launch: the kernel would refuse it, and a native rejection latches the backend. The test
/// runs only on such a device (the Xavier's sm_72); everywhere else there is nothing to refuse.
#[test]
fn attn_prefill_group4_without_the_dsplit_arm_is_refused_as_a_rule() {
    const NAME: &str = "attn_prefill_group4_without_the_dsplit_arm_is_refused_as_a_rule";
    if !testkit::device_present(NAME) {
        return;
    }
    if CudaContext::new()
        .expect("context")
        .attn_prefill_f16_group4_supported()
        .expect("the group 4 device query")
    {
        println!("SKIPPED {NAME}: this device's arm is the dsplit kernel");
        return;
    }
    let shape = shape(2, 64, 0);
    let split = CpfAttnSplit {
        max_splits: 4,
        min_keys: 32,
    };
    let data = data_for(KV_HEADS, shape.m, shape.cache_rows, 0x1e5a_0004, 0.2, 0.4);
    let fx = Fx::with_context_and_data(
        CudaContext::new().expect("context"),
        shape,
        split,
        false,
        false,
        &data,
    )
    .expect("fixture");
    let refused = fx.run();
    let usable = fx.ctx.ensure_usable();
    drop(fx);
    assert!(
        matches!(
            &refused,
            Err(EngError::BadRequest(m)) if m.contains("attn_prefill: group:") && m.contains("dsplit")
        ),
        "{refused:?}"
    );
    usable.expect("the refusal is a rule and leaves the backend usable");
}
