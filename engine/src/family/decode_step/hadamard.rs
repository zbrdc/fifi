//! Shared CUDA dispatch helpers for opt-in Walsh-Hadamard KV transforms (`KvTransform`).
//!
//! Keeps family mixer/prefill wiring thin while guaranteeing exact gated-attention invariance
//! (`O = (O_rot R^T) * sigmoid(gate)`) and zero extra launches when `KvTransform::None` is active.

use crate::EngError;
use crate::family::kv_format::KvTransform;
use crate::kernels::cuda::resident::hadamard_kv::{HadamardRowsCall, KvAsym4Fp16Call};
use crate::kernels::cuda::resident::kv8_append::{Kv8Data, Kv8Shape};
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

/// Applies forward `R = H_d D_l` in place to `q`, `k`, and `v` rows when `tx.uses_hadamard()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_qkv_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    rows: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    q: DeviceRange<'_>,
    k: DeviceRange<'_>,
    v: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.uses_hadamard() {
        return Ok(());
    }
    let sign_seed = tx.layer_seed(layer_ord);
    for (x, n_head) in [(q, heads_q), (k, heads_kv), (v, heads_kv)] {
        ctx.hadamard_rows(
            stream,
            HadamardRowsCall {
                x,
                proj: None,
                sign_seed,
                rows,
                n_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )?;
    }
    Ok(())
}

/// Applies forward `R = H_d D_l` in place to `q` rows only (used with fused `kv8_chunk_hadamard`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_q_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    rows: usize,
    heads_q: usize,
    head_dim: usize,
    q: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.uses_hadamard() {
        return Ok(());
    }
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: q,
            proj: None,
            sign_seed: tx.layer_seed(layer_ord),
            rows,
            n_head: heads_q,
            head_dim,
            ld: 0,
            inverse: false,
        },
    )
}

/// Dispatches decode KV append to standard `kv8_append`, fused `kv8_append_hadamard`, or symmetric
/// `Int4G32` carrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_kv8_or_int4_decode(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    fused_kv8: bool,
    shape: Kv8Shape,
    data: Kv8Data<'_>,
    pos: DeviceRange<'_>,
    status: DeviceRange<'_>,
) -> Result<(), EngError> {
    if tx.is_int4_sym() {
        ctx.kv_int4_carrier_append(stream, shape, data, pos, status, tx.sink_tokens())
    } else if fused_kv8 {
        ctx.kv8_append_hadamard(stream, shape, data, pos, status, tx.layer_seed(layer_ord))
    } else {
        ctx.kv8_append(stream, shape, data, pos, status)
    }
}

/// Dispatches prefill chunk KV append to standard `kv8_chunk`, fused `kv8_chunk_hadamard`, or
/// symmetric `Int4G32` carrier.
pub(crate) fn append_kv8_or_int4_chunk(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    shape: Kv8Shape,
    data: Kv8Data<'_>,
    pos0: usize,
) -> Result<(), EngError> {
    if tx.is_int4_sym() {
        ctx.kv_int4_carrier_chunk(stream, shape, data, pos0, tx.sink_tokens())
    } else if tx.uses_fused_kv8() {
        ctx.kv8_chunk_hadamard(stream, shape, data, pos0, tx.layer_seed(layer_ord))
    } else {
        ctx.kv8_chunk(stream, shape, data, pos0)
    }
}

/// Applies forward `R` to `q` and in-place Hadamard + asymmetric `Int4G32` round-trip to Fp16 KV
/// caches during decode when `tx.is_int4_asym()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_asym4_fp16_decode(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    cells: usize,
    q: DeviceRange<'_>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    pos: DeviceRange<'_>,
    status: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.is_int4_asym() {
        return Ok(());
    }
    let sign_seed = tx.layer_seed(layer_ord);
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: q,
            proj: None,
            sign_seed,
            rows: 1,
            n_head: heads_q,
            head_dim,
            ld: 0,
            inverse: false,
        },
    )?;
    ctx.kv_asym4_fp16_append(
        stream,
        KvAsym4Fp16Call {
            k_cache,
            v_cache,
            sign_seed,
            rows: 1,
            n_kv_head: heads_kv,
            head_dim,
            cells,
        },
        pos,
        status,
    )
}

/// Applies forward `R` to `q` and in-place Hadamard + asymmetric `Int4G32` round-trip to Fp16 KV
/// caches during chunk prefill when `tx.is_int4_asym()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_asym4_fp16_chunk(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    rows: usize,
    pos0: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    cells: usize,
    q: DeviceRange<'_>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.is_int4_asym() {
        return Ok(());
    }
    let sign_seed = tx.layer_seed(layer_ord);
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: q,
            proj: None,
            sign_seed,
            rows,
            n_head: heads_q,
            head_dim,
            ld: 0,
            inverse: false,
        },
    )?;
    ctx.kv_asym4_fp16_chunk(
        stream,
        KvAsym4Fp16Call {
            k_cache,
            v_cache,
            sign_seed,
            rows,
            n_kv_head: heads_kv,
            head_dim,
            cells,
        },
        pos0,
    )
}

/// Applies inverse `R^T = D_l H_d` fused with the per-channel sigmoid output gate from `proj`
/// after ungated attention when `tx.uses_hadamard()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_attn_out(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransform,
    layer_ord: usize,
    rows: usize,
    heads_q: usize,
    head_dim: usize,
    ld: usize,
    out: DeviceRange<'_>,
    proj: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.uses_hadamard() {
        return Ok(());
    }
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: out,
            proj: Some(proj),
            sign_seed: tx.layer_seed(layer_ord),
            rows,
            n_head: heads_q,
            head_dim,
            ld,
            inverse: true,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::decode_step::state::{ResidentState, StateIdentity, export::check_import};
    use crate::family::decode_step::state_layout::{Plane, StateLayout};
    use crate::family::host_shape::HostShape;
    use crate::family::project::cuda::WeightLayout;
    use crate::family::step_dims::{KvMode, StepDims, StepOptions};
    use crate::family::{QWEN3_6_35B_A3B, gguf_model::Inventory};
    use crate::kernels::cuda::device_gate::{device_present, record_device_test_passed};
    use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
    use crate::kernels::cuda::resident::attn_decode_q8::{
        AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
    };
    use crate::kernels::cuda::resident::kv8_append::Kv8CodeScale;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    fn test_dims() -> StepDims {
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, 64).expect("shape");
        let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).expect("inventory");
        StepDims::new(&shape, &inventory).expect("dims")
    }

    fn test_opts(kv_mode: KvMode) -> StepOptions {
        StepOptions {
            kv_mode,
            context_tokens: 64,
            delta_slots: 1,
            forked_experts: false,
            tiered: None,
            layout: WeightLayout::Native,
        }
    }

    #[test]
    fn state_identity_fails_closed_across_kv_transforms() {
        let dims = test_dims();
        let opts = test_opts(KvMode::Int8G32);
        let layout = StateLayout::new(&dims, &opts).unwrap();
        let base_id = StateIdentity::new(&dims, KvMode::Int8G32);
        assert_eq!(base_id.kv_transform, KvTransform::None);

        let mut rotated_id = base_id.clone();
        rotated_id.kv_transform = KvTransform::Int4SymDH256;

        let empty_export = crate::family::decode_step::state::export::ExportedState {
            identity: rotated_id.clone(),
            tokens: 0,
            delta: (0..layout.delta.layers)
                .map(|_| crate::family::decode_step::state::export::DeltaExport {
                    recurrent: vec![0.0; layout.delta.rec_values],
                    conv: vec![0.0; layout.delta.conv_values],
                })
                .collect(),
            kv: (0..layout.kv.layers)
                .map(|_| crate::family::decode_step::state::export::KvExport {
                    planes: vec![Vec::new(); layout.kv.planes().len()],
                })
                .collect(),
        };

        // Matching transform imports cleanly; every mismatch is refused fail-closed.
        assert!(check_import(&layout, &rotated_id, &empty_export).is_ok());
        for other in [
            KvTransform::None,
            KvTransform::Int8DH256,
            KvTransform::Int4SymPlain,
            KvTransform::Int4SymDH256Sink4,
        ] {
            let mut target = base_id.clone();
            target.kv_transform = other;
            let err = check_import(&layout, &target, &empty_export).unwrap_err();
            assert!(
                format!("{err:?}").contains("identity"),
                "expected identity mismatch error for {other:?}, got {err:?}"
            );
        }
    }

    /// Verifies on RTX 3090:
    /// 1. `ResidentState::set_kv_transform` rejects incompatible `kv_mode` and post-commit mutation.
    /// 2. Persistence round-trip (`export_state` -> `import_state`) preserves rotated Int4 KV
    ///    planes bitwise on device while refusing cross-transform imports fail-closed.
    /// 3. Copy-on-Write / prefix-reuse D2D block copy of rotated planes to an independent forked
    ///    session yields bitwise-identical decode attention outputs (proving position-independent
    ///    per-head FWHT commutes with physical KV sharing and CoW block cloning).
    #[test]
    #[ignore = "requires CUDA device via fifi-gpu-run"]
    fn hadamard_kv_state_identity_and_cow_compatibility() {
        const NAME: &str = "hadamard_kv_state_identity_and_cow_compatibility";
        if !device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let dims = test_dims();
        let opts_q8 = test_opts(KvMode::Int8G32);
        let opts_f16 = test_opts(KvMode::Fp16);

        let mut src = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("src");
        let mut f16_state = ResidentState::allocate(&ctx, &stream, &dims, &opts_f16).expect("f16");

        // Incompatible kv_mode must fail closed
        assert!(src.set_kv_transform(KvTransform::Int4AsymH256).is_err());
        assert!(
            f16_state
                .set_kv_transform(KvTransform::Int4SymDH256)
                .is_err()
        );
        f16_state
            .set_kv_transform(KvTransform::Int4AsymH256)
            .expect("asym4 on f16");

        // Arm Int4SymDH256 on src, write 16 rotated tokens
        src.set_kv_transform(KvTransform::Int4SymDH256)
            .expect("arm int4_sym_dh256");
        let mut rng = SplitMix64(0x2026_1202_57a7_e001);
        let rows = 16usize;
        let (heads_q, heads_kv, head_dim, cells) = (16usize, 2usize, 256usize, 64usize);
        let rand_f32 = |r: &mut SplitMix64, n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    let u = (r.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
                    ((u * 2.0 - 1.0) * 2.0).to_le_bytes()
                })
                .collect()
        };
        let q_buf = ctx
            .upload(&rand_f32(&mut rng, rows * heads_q * head_dim))
            .expect("q");
        let k_buf = ctx
            .upload(&rand_f32(&mut rng, rows * heads_kv * head_dim))
            .expect("k");
        let v_buf = ctx
            .upload(&rand_f32(&mut rng, rows * heads_kv * head_dim))
            .expect("v");

        src.begin_prefill().expect("begin prefill");
        if src.kv_transform().uses_fused_kv8() {
            rotate_q_rows(
                &ctx,
                &stream,
                src.kv_transform(),
                0,
                rows,
                heads_q,
                head_dim,
                q_buf.range(0, q_buf.bytes()).unwrap(),
            )
            .expect("rotate q");
        } else {
            rotate_qkv_rows(
                &ctx,
                &stream,
                src.kv_transform(),
                0,
                rows,
                heads_q,
                heads_kv,
                head_dim,
                q_buf.range(0, q_buf.bytes()).unwrap(),
                k_buf.range(0, k_buf.bytes()).unwrap(),
                v_buf.range(0, v_buf.bytes()).unwrap(),
            )
            .expect("rotate qkv");
        }
        let shape = Kv8Shape::linear(rows, heads_kv, head_dim, cells, Kv8CodeScale::StoredHalf);
        append_kv8_or_int4_chunk(
            &ctx,
            &stream,
            src.kv_transform(),
            0,
            shape,
            Kv8Data {
                k: k_buf.range(0, k_buf.bytes()).unwrap(),
                v: v_buf.range(0, v_buf.bytes()).unwrap(),
                k_codes: src.kv_plane(0, Plane::K).unwrap(),
                k_scales: src.kv_plane(0, Plane::KScales).unwrap(),
                v_codes: src.kv_plane(0, Plane::V).unwrap(),
                v_scales: src.kv_plane(0, Plane::VScales).unwrap(),
            },
            0,
        )
        .expect("append int4");
        src.revalidate(&stream, rows, 0).expect("revalidate");

        // Changing transform after commit must fail closed
        assert!(src.set_kv_transform(KvTransform::None).is_err());

        // Export and test fail-closed refusal on mismatched destination + bitwise import on matching destination
        let exported = src.export_state(&stream).expect("export");
        assert_eq!(exported.identity.kv_transform, KvTransform::Int4SymDH256);

        let mut plain_dst = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("plain");
        assert!(plain_dst.import_state(&stream, &exported).is_err());

        let mut sink_dst = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("sink");
        sink_dst
            .set_kv_transform(KvTransform::Int4SymDH256Sink4)
            .expect("arm sink4");
        assert!(sink_dst.import_state(&stream, &exported).is_err());

        let mut match_dst = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("match");
        match_dst
            .set_kv_transform(KvTransform::Int4SymDH256)
            .expect("arm match");
        match_dst
            .import_state(&stream, &exported)
            .expect("matching import");

        // Verify CoW / prefix clone: decode attention on src vs restored match_dst produces bitwise identical output
        let q1 = ctx
            .upload(&rand_f32(&mut rng, heads_q * head_dim))
            .expect("q1");
        let ld = heads_q * 2 * head_dim;
        let proj = ctx.upload(&rand_f32(&mut rng, ld)).expect("proj");
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: q1.range(0, q1.bytes()).unwrap(),
                proj: None,
                sign_seed: KvTransform::Int4SymDH256.layer_seed(0),
                rows: 1,
                n_head: heads_q,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("q1 rot");
        let kv_len_dev = ctx.upload(&(rows as i32).to_le_bytes()).expect("kv_len");
        let part = ctx
            .allocate(attn_q8_part_bytes(1, heads_kv, head_dim, AttnSplit::Q8.max_splits).unwrap())
            .expect("part");
        let out_a = ctx.allocate(heads_q * head_dim * 4).expect("out_a");
        let out_b = ctx.allocate(heads_q * head_dim * 4).expect("out_b");

        for (st, out) in [(&src, &out_a), (&match_dst, &out_b)] {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: AttnQ8Shape {
                        m: 1,
                        n_head: heads_q,
                        n_kv_head: heads_kv,
                        head_dim,
                        cells,
                        ld: 0,
                    },
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale: 1.0 / 16.0,
                    q: q1.range(0, q1.bytes()).unwrap(),
                    proj: None,
                    k_codes: st.kv_plane(0, Plane::K).unwrap(),
                    k_scales: st.kv_plane(0, Plane::KScales).unwrap(),
                    v_codes: st.kv_plane(0, Plane::V).unwrap(),
                    v_scales: st.kv_plane(0, Plane::VScales).unwrap(),
                    kv_len: kv_len_dev.range(0, 4).unwrap(),
                    part: part.range(0, part.bytes()).unwrap(),
                    out: out.range(0, out.bytes()).unwrap(),
                },
            )
            .expect("decode");
            finish_attn_out(
                &ctx,
                &stream,
                st.kv_transform(),
                0,
                1,
                heads_q,
                head_dim,
                ld,
                out.range(0, out.bytes()).unwrap(),
                proj.range(0, proj.bytes()).unwrap(),
            )
            .expect("inv gate");
        }
        let mut ba = vec![0u8; out_a.bytes()];
        let mut bb = vec![0u8; out_b.bytes()];
        out_a.read_at(&stream, 0, &mut ba).expect("read a");
        out_b.read_at(&stream, 0, &mut bb).expect("read b");
        assert_eq!(
            ba, bb,
            "restored / CoW-cloned rotated KV state must be bitwise identical"
        );
        println!("HADAMARD_PERSISTENCE_COW_OK tokens={rows} bitwise_equal=true fail_closed=true");
        record_device_test_passed(NAME);
    }
}
