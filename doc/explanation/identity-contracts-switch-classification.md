# Switch classification behind the per-engine numerical identity

Appendix to [identity-contracts.md](identity-contracts.md), section 3.1. One row per switch, read first-hand at `227204d22b`; paths are `engine/src/` unless a row says otherwise.

A verdict is **numerical** when the switch can change the order, grouping or precision of the floating-point operations behind an output element, **physical** when the source proves the per-output arithmetic is the same and only tiling, launch geometry, staging or placement changes, and **unproven** when the source does not settle it.

| switch | every site | what it selects | verdict | evidence |
|---|---|---|---|---|
| FIFI_CUDA_GEMM_FP_TC | kernels/cuda/resident/dense_gemv.rs:469 (read), :447 (use) | TF32 tensor-core GEMM for F32/BF16/F16 with m≥16 vs SIMT FP32 | NUMERICAL | kernels/cuda/native/prefill/gemm_fp_tc.cuh:11-19 (mma.m16n8k8.tf32, cvt.rna.tf32) |
| FIFI_CUDA_GEMM_Q_SUB256 | kernels/cuda/prefill/gemm_q.rs:289 (read), :167 (use) | admits k%64/128 grids, routing those shapes to INT8 `gemm_q` instead of `gemm_dq` | NUMERICAL | gemm_q.rs:165-171 + :542-556 (`dense_gemm_q_serves` else `gemm_dq`) |
| FIFI_CUDA_MLA_UNABSORBED_FAST | kernels/cuda/resident/block_ops.rs:28 (read), :469, :525 | `mla_kv_expand_fast`/`mla_attn_unabsorbed_fast` vs legacy expand/tile kernels | NUMERICAL | native/resident/mla_unabsorbed.cuh:578-588 (`expf`, `sq*scale`) vs :850-866 (`ex2.approx.ftz`, `fmaf(sq,scale_log2,-m)`) |
| FIFI_GDN_CONV_PREFILL | kernels/cuda/resident/gdn_conv.rs:147 (read), :213 (route) | `conv_silu_rows_k` (16/32/64 rows/thread) vs vendored `conv_silu_k` | UNPROVEN | native/resident/gdn_conv.cu:128-131 explicit `__fmul_rn`+3 `__fmaf_rn` claimed equal to the compiler's contraction of vendor/ops.cu:94 |
| FIFI_GDN_SCAN_COLS | kernels/cuda/prefill/gdn_scan_seq.rs:502 (read), :700 (route) | `gdn_scan_seq_cols_k` with 8/16/32 value columns per block | PHYSICAL | native/prefill/gdn_scan_seq.cu:600-648 identical per-column FMA chain and `group_sum` to :440-470; only `kCols`/grid/staging differ |
| FIFI_GDN_SCAN_CHUNK | kernels/cuda/prefill/gdn_scan_seq.rs:534 (read), :628 (route) | chunk-parallel WY scan `gdn_scan_chunk_k` vs sequential scan | NUMERICAL | gdn_scan_seq.rs:592-594 "values differ … by rounding only"; gdn_scan_seq.cu:677-733 (fp16 hi/lo, mma tiles) |
| FIFI_WIDE_PREFILL | kernels/cuda/prefill/attn_prefill/wide.rs:24, :158, :188 | d512 MMA prefill attention vs the family row path (`attn_decode_gemma`) | NUMERICAL | native/prefill/attn_prefill_d512.cuh:220-322 (`mma_16816`) vs native/resident/attn_decode_gemma.cu:130-131 (`expf`, warp shuffle dots) |
| FIFI_FLINT_CUDA_Q8_TILED | env read not found; named only at kernels/cuda/prefill/attn_prefill.rs:1454 and kernels/cuda/native/prefill/attn_prefill.cu:1136, :1926 | tiled q8 part kernel vs legacy q8 part kernel (route entry has no caller) | NUMERICAL if armed (not read today) | attn_prefill.cu:1322-1335 tile max/rescale vs :645-668 per-key `fmaf(normalizer,alpha,weight)` |
| FIFI_METAL_PREFILL_MMA | kernels/metal/resident/gguf_matvec.rs:69 (read), :575, :811 | `gguf_gemm_mma*` simdgroup-matrix kernels vs `gguf_gemm16` row kernels | NUMERICAL | kernels/metal/native/gguf_matvec.metal:1402-1413 (`simdgroup_multiply_accumulate`) vs :1239-1251 (per-lane fma + XOR tree) |
| FIFI_METAL_MATVEC_MODE | kernels/metal/resident/gguf_matvec.rs:89 (read), :567, :605 | decode matvec variant scalar / vec1 / vec2 / vec4 | NUMERICAL (scalar↔vec*); PHYSICAL among vec1/2/4 | gguf_matvec.metal:102-114 (`fma(d*q,x,acc)` per block) vs :234-262 (4-code chain `s`, then `fma(d,s,acc)`), same tree at :1277-1284 |
| FIFI_METAL_GDN_TILED | kernels/metal/resident/gdn_delta.rs:26 (read), :131 | `gdn_delta_tiled` + `gdn_norm_gate` vs `gdn_delta` | NUMERICAL | kernels/metal/native/gdn_delta.metal:184-185 (`simd_sum` of 4-term fma) and :213-217 (8×16 stripe tree) vs :100-108 (serial 128-term fma, `reduce_sum_128`) |
| FIFI_BOLT_ATTN_SPLIT | family/gemma/gemma4/resident/bolt.rs:195, :244, :758, :1002 | split part+combine decode attention vs single-pass kernel | NUMERICAL | bolt.rs:191-194 "The split changes the summation order" |
| FIFI_BOLT_ATTN_SPLITS | family/gemma/gemma4/resident/bolt.rs:227, :217, :759, :1003 | split count (1..128) of that split attention | NUMERICAL | bolt.rs:759 `.then(\|\| device_attn_splits(&ctx))`; partials combined in split-index order (attn_decode_gemma.cu:288) |
| INKLING ALLOW_SLOW_FALLBACK | family/inkling2/cuda_projection/gguf.rs:1347 | refuse the load vs serve on the host path | NUMERICAL | gguf.rs:1347-1356 host path replaces GPU relative attention |
| INKLING ALLOC_CACHE | family/inkling2/cuda_projection/gguf.rs:2391 | CUDA admission cache at context creation | PHYSICAL | `CudaContext::with_admission_cache(&admission, flag)` |
| INKLING BATCH_ATTENTION_PROJECTIONS | family/inkling2/cpu_forward/prefill.rs:1097 | batched prefill attention projections | UNPROVEN | prefill.rs:1097-1110 gates `batched_attention_allowed` |
| INKLING BATCH_CONTROLLERS | family/inkling2/cpu_forward/controller_batch.rs:524 | batched controller evaluation | UNPROVEN | controller_batch.rs:138, :183 gate chained controller calls |
| INKLING BATCH_EXPERTS | family/inkling2/cuda_projection/gguf.rs:2369 | batched expert routing/packing on device | UNPROVEN | gguf.rs:2369-2374 feeds `device_route` |
| INKLING BATCH_RELATIVE_ATTENTION | family/inkling2/cuda_projection/gguf/attention/prefill.rs:20 | device batched relative attention | UNPROVEN | attention/prefill.rs:20-33 |
| INKLING BATCH_ROUTER | family/inkling2/cuda_projection/gguf.rs:3101 | batched router | UNPROVEN | gguf.rs:3101 |
| INKLING BATCH_STREAMED_EXPERTS | family/inkling2/cuda_projection/gguf.rs:3989 | batched streamed experts | UNPROVEN | gguf.rs:3989-3998 |
| INKLING CACHE_EXPERTS | family/inkling2/gguf_weights.rs:726 | expert residency cache / tiering | PHYSICAL | gguf_weights.rs:726-735 |
| INKLING CHAIN_ATTENTION_INPUT | family/inkling2/cpu_forward/controller_batch.rs:138 | chained attention-input controllers | UNPROVEN | controller_batch.rs:138-160 |
| INKLING CHAIN_ATTENTION_OUTPUT | family/inkling2/cuda_projection/gguf/attention.rs:214 | chained attention-output projection | UNPROVEN | attention.rs:214 |
| INKLING CHAIN_LOCAL_DECODE | family/inkling2/cuda_projection/gguf/attention.rs:215 | chained local decode | UNPROVEN | attention.rs:215 |
| INKLING CHAIN_MLP_EXPERTS | family/inkling2/cpu_forward.rs:1997 | chained MLP expert controllers | UNPROVEN | cpu_forward.rs:1997-2007 |
| INKLING CUDA_DEVICE_ONLY_KV | family/inkling2/serve.rs:738 | device-only KV context plan | PHYSICAL | serve.rs:738-742 |
| INKLING DECODE_EXACT_Q2_DOWN | family/inkling2/cuda_projection/gguf.rs:3107 | exact Q2 down kernel for decode experts | UNPROVEN | gguf.rs:3107-3111 |
| INKLING DECODE_Q8_EXPERTS | family/inkling2/cuda_projection/gguf.rs:3728; gguf/router.rs:260; gguf/resident_mlp.rs:269 | q8_1-quantized expert input window | NUMERICAL | kernels/cuda/resident/dense_gemv/moe.rs:82-104 (`gguf_moe_q8` quantizes the input) |
| INKLING DECODE_SPLIT | family/inkling2/cuda_projection.rs:120; dense.rs:688; gguf/attention.rs:392, :463; gguf/attention/local.rs:107 | fused/split decode kernels (packed decode split, attention group, control pair) | NUMERICAL | native/resident/dense_gemv.cu:736 → inkling_decode_q8_word.cuh:12-26 (8-code dot, then `fma(d,dot,acc)`) vs dense_gemv.cu:348-360 (one fma per product) |
| INKLING DENSE_STREAM | family/inkling2/cuda_projection.rs:329 | streamed dense weights at load | PHYSICAL | cuda_projection.rs:329-331 |
| INKLING DEVICE_EXPERT_PREFILL | family/inkling2/cuda_projection/gguf.rs:2396 | device expert prefill | UNPROVEN | gguf.rs:2396 |
| INKLING DEVICE_EXPERT_PREFILL_EXACT_TILE | family/inkling2/cuda_projection/gguf.rs:3124 | exact expert tile kernel | PHYSICAL | native/resident/dense_gemv.cu:405-415 same lane columns, block-order fma and `warp_sum` as :348-360 |
| INKLING DEVICE_EXPERT_PREFILL_GROUPED_DQ | family/inkling2/cuda_projection/gguf.rs:3118 | grouped dequant GEMM for experts | UNPROVEN | gguf.rs:3118-3121 |
| INKLING DEVICE_EXPERT_PREFILL_WMMA | family/inkling2/cuda_projection/gguf.rs:3116 | WMMA expert prefill | NUMERICAL | gguf.rs:3116 → wmma kernel (dense_gemv.cu:613) instead of dequant GEMM |
| INKLING DEVICE_ROUTING | family/inkling2/cuda_projection/gguf.rs:2373, :3122 | device router | UNPROVEN | gguf.rs:2373 |
| INKLING DIRECT_RESIDENT | family/inkling2/gguf_weights.rs:734 | direct resident expert upload | PHYSICAL | gguf_weights.rs:734-741 |
| INKLING GATE_DOT | family/inkling2/cuda_projection/gguf/router.rs:320 | `GgufGate::IntegerDot` vs `Packed` gate | NUMERICAL | router.rs:320-327 (integer dot kernel replaces packed float dot) |
| INKLING GROUP_ATTENTION | family/inkling2/cuda_projection/gguf.rs:2356 | grouped attention packing | UNPROVEN | gguf.rs:2356-2366 |
| INKLING GROUP_PROJECTIONS | family/inkling2/gguf_weights.rs:687 | controller weights kept as F32 vs `dense_dtype(kind, packed)` | NUMERICAL | gguf_weights.rs:687-700 changes the uploaded weight dtype |
| INKLING GROUPED_CHAIN_ATTENTION | family/inkling2/cpu_forward/controller_batch.rs:183; cpu_forward/prefill/walk.rs:1817 | grouped chained attention | UNPROVEN | walk.rs:1817 |
| INKLING GROUPED_VERIFY | family/inkling2/serve.rs:93 | grouped verify | UNPROVEN | serve.rs:93 |
| INKLING IQ2_GATE | family/inkling2/cuda_projection/gguf/router.rs:322 | `GgufGate::GroupedIq2` kernel | NUMERICAL | native/resident/dense_gemv.cu:463-466 "only the dot-product reduction order changes" |
| INKLING LOAD_POLICY | family/inkling2/cuda_projection/gguf/residency.rs:127 | load/residency policy | PHYSICAL | residency.rs:127-140 |
| INKLING MULTIROW_CONTROLLERS | family/inkling2/cpu_forward/controller_batch.rs:520 | multirow controller kernel | UNPROVEN | controller_batch.rs:520 |
| INKLING PACKED_GGUF | family/inkling2/gguf_weights.rs:687 (`dense_dtype(kind, packed)`) | packed quantized weights vs dequantized upload | NUMERICAL | gguf_weights.rs:687-706 |
| INKLING PARTIAL_RESIDENT_ATTENTION | family/inkling2/cpu_forward/prefill.rs:518; cuda_projection/gguf.rs:2498 | partial resident attention | UNPROVEN | prefill.rs:518 |
| INKLING PREFILL_ATTENTION_SIDE | family/inkling2/cuda_projection/gguf/attention/prefill.rs:33 | device-side attention | UNPROVEN | attention/prefill.rs:33 |
| INKLING PREFILL_TENSOR_CORE_PROJECTIONS | family/inkling2/cuda_projection/q8_row_reuse.rs:49; cpu_forward/prefill/walk.rs:1251, :1442 | MMQ int8 tensor-core GEMM for projections with q8_1 activations | NUMERICAL | q8_row_reuse.rs:44-66 (quantized activation planes) |
| INKLING PREFILL_TENSOR_CORE_EXPERTS | family/inkling2/cuda_projection/gguf/device_prefill.rs:247, :511, :969 | tensor-core expert prefill | NUMERICAL | device_prefill.rs:511, :969 select the int8/tensor-core expert path |
| INKLING PREFILL_DEVICE_ONLY_EXPERTS | family/inkling2/cpu_forward/prefill/walk.rs:1814; cuda_projection/gguf/device_prefill.rs:798 | device-only experts | UNPROVEN | walk.rs:1813-1817 |
| INKLING PREFILL_CONTROLLER_WORKSPACE | family/inkling2/cuda_projection/gguf/controller_workspace.rs:25 | controller workspace allocation | PHYSICAL | controller_workspace.rs:14-25 |
| INKLING PREFILL_OUTPUT_CONV | family/inkling2/cpu_forward/prefill/walk.rs:1815; cpu_attention.rs:1760 | device output conv | UNPROVEN | cpu_attention.rs:1760 |
| INKLING PREFILL_Q6_ROW_REUSE | family/inkling2/cuda_projection/q8_row_reuse.rs:115 | Q6_K row-pair / exact tile kernel | PHYSICAL | dense_gemv.cu:405-415 vs :348-360 (same per-lane fma order, `warp_sum`) |
| INKLING PREFILL_Q8_OUTPUT_EXACT4 | family/inkling2/cuda_projection/q8_row_reuse.rs:152 | four-row Q8 output kernel | PHYSICAL | dense_gemv.cu:1077-1114 (one fma per block in order, `warp_sum`) |
| INKLING PREFILL_Q8_ROW_REUSE | family/inkling2/cuda_projection/q8_row_reuse.rs:21 | two-row Q8 row-reuse kernel | PHYSICAL | dense_gemv.cu:1043-1070 (same lane column, block-order fma, `warp_sum`) |
| INKLING PREFILL_Q8_ROW_REUSE_REPORT | family/inkling2/cuda_projection/q8_row_reuse.rs:22 | diagnostic printing | PHYSICAL | q8_row_reuse.rs:128-140 |
| INKLING PREFILL_Q8_VISIT | family/inkling2/cuda_projection.rs:121; cuda_projection/gguf/controller_workspace.rs:17; cuda_projection/q8_row_reuse.rs:21 | `weight_visit` kernels (packed visit tiles, controller-down visit, IQ2 wmma visit, row reuse) | UNPROVEN | exact for inkling_q8_visit.cuh:16-24 and inkling_exact_visit_tile.cuh:17-45; not proven for inkling_f32_visit.cuh:14-19, inkling_iq2_visit_tile.cuh:22-50, inkling_expert_group.cuh |
| INKLING PREFILL_QUERY_TILES | family/inkling2/cuda_projection/gguf/attention/prefill.rs:25 | query-tiled attention | UNPROVEN | attention/prefill.rs:25-33 |
| INKLING PREFILL_REBUILD_GATES | family/inkling2/cpu_forward/controller_batch.rs:246 | rebuild gate scales in the chained path | UNPROVEN | controller_batch.rs:246-252 |
| INKLING PREFILL_RESIDENT_EXPERT_CONV | family/inkling2/cpu_forward/prefill/walk.rs:1816; cpu_attention.rs:1559 | resident expert conv | UNPROVEN | cpu_attention.rs:1559 |
| INKLING PREFILL_KV_PREP | family/inkling2/cpu_forward/prefill/walk.rs:1851; cpu_attention.rs:582 | device KV prep | UNPROVEN | walk.rs:1849-1852 |
| INKLING PREFILL_DEVICE_EMBED | family/inkling2/cpu_forward/prefill/walk.rs:1813 | device embedding | UNPROVEN | walk.rs:1813 |
| INKLING PREFILL_UNIFIED_WALK | family/inkling2/cpu_forward/prefill/walk.rs:1784; cpu_forward/prefill.rs:382 | unified prefill walk vs host `prompt_visit` | UNPROVEN | walk.rs:1784, :2162 |
| INKLING PREFILL_DEVICE_CONV | family/inkling2/cpu_forward/prefill/walk.rs:1847, :1849 | device conv | UNPROVEN | walk.rs:1847-1850 |
| INKLING PREFILL_RESIDENT_QUERY | family/inkling2/cuda_projection/gguf/attention/prefill.rs:39 | resident query extension | UNPROVEN | attention/prefill.rs:38-40 |
| INKLING PREFILL_REUSE_EXPERT_STAGE | family/inkling2/cuda_projection/gguf.rs:3383 | scratch buffer reused for the expert stage | PHYSICAL | gguf.rs:3383-3392 (buffer choice only) |
| INKLING PREFILL_ROUTER_INPUT_REUSE | family/inkling2/cuda_projection/gguf.rs:3114 | reuse router input buffer | PHYSICAL | gguf.rs:3114 (`reuse_router_input` flag) |
| INKLING PREFILL_WEIGHT_MLP | family/inkling2/cuda_projection/gguf.rs:3602 | wide MLP controller batch capacity | UNPROVEN | gguf.rs:3600-3612 |
| INKLING PREFILL_WEIGHT_PANELS | family/inkling2/cuda_projection/gguf/device_prefill.rs:2046 | panel scratch for the expert group (`try_expert_panel`) | UNPROVEN | device_prefill.rs:2046-2055 → dense_gemv.rs:404-412 (`inkling_panel_mma` vs `gguf_wmma_kernel`) |
| INKLING PREFILL_WEIGHT_WIDE | family/inkling2/cuda_projection/gguf/controller_workspace.rs:17 | prompt tile rows 512 vs 8 | PHYSICAL | controller_workspace.rs:14-20 (tile size only) |
| INKLING PREFILL_WORKSPACE_POOL | family/inkling2/cpu_forward/prefill.rs:367 | pooled prefill workspace | PHYSICAL | prefill.rs:366-377 |
| INKLING PROFILE | family/inkling2/cuda_projection.rs:386; cpu_forward.rs:1650; cuda_projection/gguf.rs:219, :2202, :2801; gguf/cache.rs:374 | timing instrumentation | PHYSICAL | gguf.rs:219 |
| INKLING Q8_ACTIVATIONS | family/inkling2/cuda_projection/gguf.rs:2419 | q8 activation quantization of Q8_0 dense calls | NUMERICAL | cuda_projection/dense.rs:228-229, :480-481 |
| INKLING REQUIRE_RESIDENT_PROJECTIONS | family/inkling2/cuda_projection/gguf.rs:3087 | refuse when projections are not resident | PHYSICAL | gguf.rs:3087-3088 |
| INKLING RESIDENT_ATTENTION | family/inkling2/serve.rs:739; gguf_weights.rs:681 | resident relative-attention weights | PHYSICAL | gguf_weights.rs:681-685 (placement of the same weights) |
| INKLING RESIDENT_ATTENTION_RESERVE | family/inkling2/cuda_projection/gguf.rs:2513, :2564, :2682, :2713 | admission reserve charge | PHYSICAL | gguf.rs:2513 |
| INKLING RESIDENT_CONTROLLERS | family/inkling2/cuda_projection/gguf/controller_residency.rs:14 | controller residency admission | PHYSICAL | controller_residency.rs:14-30 |
| INKLING RESIDENT_PREFILL | family/inkling2/cuda_projection/gguf.rs:2395 | resident prefill path | UNPROVEN | gguf.rs:2395 |
| INKLING RESIDENT_PREFILL_MLP | family/inkling2/cpu_forward/prefill/resident_mlp.rs:25 | resident MLP prefill | UNPROVEN | resident_mlp.rs:25 |
| INKLING RESIDENT_TOKEN | family/inkling2/cpu_forward/resident_visit/token/shadow.rs:232; resident_visit/pair.rs:25; gguf_weights/streaming.rs:101; cuda_projection/gguf.rs:2848 | resident token path vs host | UNPROVEN | shadow.rs:232 |
| INKLING RESIDENT_TOKEN_GRAPH | family/inkling2/cpu_forward/resident_visit/token.rs:678 | CUDA graph record/replay of the same calls | PHYSICAL | token.rs:678-690 |
| INKLING RESIDENT_VISIT | family/inkling2/cpu_forward/resident_visit.rs:296 | resident local-attention visit | UNPROVEN | resident_visit.rs:296-306 |
| INKLING STAGE_PREFILL_CONTROLLERS | family/inkling2/cuda_projection/gguf.rs:2816 | cold controller staging | PHYSICAL | gguf.rs:2816-2824 |
| INKLING STREAM_EXPERTS | family/inkling2/gguf_weights.rs:741 | streamed expert weights | PHYSICAL | gguf_weights.rs:741 |
| INKLING VOCAB_SOFTCAP | family/inkling2/cpu_forward.rs:2720 (used :1911) | `cap*tanh(x/cap)` softcap on logits | NUMERICAL | cpu_forward.rs:1911, :2723-2725 |
| INKLING WAIT_FOR_PROJECTIONS | family/inkling2/cuda_projection/gguf.rs:1159, :3088 | wait for resident projections | PHYSICAL | gguf.rs:1159 |
