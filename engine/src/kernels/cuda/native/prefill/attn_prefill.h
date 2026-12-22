/* Launch entry of attn_prefill, the flash-style chunked-prefill attention, one header per
 * kernel file; abi_resident.h stays closed.
 *
 * What it computes, per token t of m and query head h (kv head kh = h / G, G selected
 * by n_head / n_kv_head) over the keys j <= P with P = p0 + t (causal by ABSOLUTE position):
 *   out[t][h][:] = sigmoid(gate[t][h][:]) * sum_j softmax_j(scale * qhat . K[j][kh]) * V[j][kh]
 * with qhat = q rounded to fp16 (q is f32), K and V read from the KV cache, the probabilities
 * rounded to fp16 for the P*V product and everything else accumulated in f32 (the reference form of
 * the prefill-attention tolerance: "on fp16 Q, K and V"). Two launches on the caller's stream, the
 * attn_decode structure scaled by a query-tile dimension:
 *   attn_prefill_part_dsplit_k  grid (q_tiles, n_kv_head, max_splits), 512 threads, q_tile 8:
 *                          a block owns one query tile (8 tokens x 8 heads = 64 rows) of one
 *                          kv head and one key range, the heaviest causal tiles first; its 16
 *                          warps hold 4 row groups x 4 head_dim quarters, and the quarter
 *                          scores are summed in one fixed order; online softmax over key tiles
 *                          of 32; one partial per row goes to part.
 *   attn_prefill_combine_k grid (n_head, m), 256 threads: merges the partials of the active
 *                          splits in split-index order (exact block max, fixed-order sums),
 *                          divides and applies the sigmoid output gate when proj is given.
 * The device split rule is attn_decode's split_plan verbatim, evaluated per q_tile over its key
 * range: the union of its rows' windows (all p0 + tile_end keys with no window); every block and
 * the combine recompute the same deterministic plan from the launch arguments. kv_len is a HOST
 * value in prefill (no device word), so capture is trivial and eager is the mode.
 *
 * Layout (device pointers):
 *   q        f32 [m][n_head][head_dim] (attn_prep_chunk's q), 16-byte aligned.
 *   proj     NULL (no gate) or f32 [m][ld], ld >= n_head * 2 * head_dim: head h's gate is at
 *            column h * 2 * head_dim + head_dim + d, 4-byte aligned.
 *   sinks    NULL or published f32 [n_head], 4-byte aligned: raw unscaled query-head logits,
 *            denominator mass once after merging all parts, with no value vector.
 *   k_cache, v_cache  fp16 [cache_rows][n_kv_head][head_dim], 16-byte aligned (kv_mode 0).
 *   The four kv8_* pointers and kv8_capacity are the Int8G32 planes of state_layout.rs; they
 *            are NULL and 0 while kv_mode is 0 (a later change adds the KV8 loader).
 *   part     f32 scratch of inference_cuda_attn_prefill_part_floats(m, n_kv_head, head_dim,
 *            max_splits, G) floats, 16-byte aligned, no initialization needed; only the active
 *            splits of each cell are written.
 *   out      f32 [m][n_head * head_dim], 16-byte aligned; NaN on a refused launch.
 *   status   NULL, or one device i32: the prefill status word of prefill/status.h.
 *
 * Window and ring (the attn_decode rules, included for the Mellum chunk path): window = 0 attends
 * to all keys; window = W > 0 attends to the last min(P + 1, W) positions. ring = 0 is a linear
 * cache (row = position); ring = R > 0 (needs window > 0 and window + m - 1 <= R <= cache_rows)
 * puts position p in row p % R. Ring positions are absolute: p0 + m <= 2^30 - 1, independent of
 * physical cache_rows. The immutable union of all m query windows must be staged before the call;
 * do not overwrite it with the final W-row tail until consumption.
 *
 * Poison rule (the device checks p0/m again): if p0 < 0 or (long long)p0 + m exceeds cache_rows
 * (linear) or 2^30 - 1 (ring/segmented), the part kernel writes no partial, the combine kernel
 * writes NaN to out, and each ORs mask 8 (INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION) into
 * *status when status != NULL. A valid launch touches neither.
 *
 * The D256 MMA part uses 96 KB of dynamic shared memory; D128 uses 64 KB (two cp.async K/V stages
 * and a 32 KB score exchange). By default the entry retains the original PTX-selected kernel and
 * original shared-memory layout and launch request. With FIFI_CUDA_ATTN_PREFILL_ADAPT=1, it queries
 * the current CUDA device's per-block opt-in limit
 * and each kernel's static shared allocation, then prefers MMA when the loaded PTX supports it and
 * the request fits. Otherwise it selects an fp32 SIMT part kernel
 * (grid (max_splits, n_kv_head, q_tiles), 128 threads), requesting 64/32 KB for D256/D128.
 * It reports an error if neither arm fits; CUDA query and opt-in errors propagate. Successful
 * selections are cached per device and model geometry. SIMT computes within the prefill-attention
 * tolerance, not bit for bit. FIFI_CUDA_ATTN_PREFILL_TURING=1 opts in a Turing pilot instead:
 * on sm_75 with the measured Qwen geometry (D256, group 8) it selects the single-stage dsplit
 * kernel (one cp.async K/V stage plus a 32 KB score exchange, fitting the sm_75 64 KB opt-in
 * limit); other devices and models keep their existing selection, and the switch reads once per
 * process. The legacy pre-sm80 SIMT layout has been compile-only (no board run);
 * RTX 2080 Ti runs of the single-buffer arm are recorded in
 * scripts/benchmarks/qwen36-adaptive-attention-device-observations.json.
 *
 * Legacy F16 NaN isolation is per 64-row query tile, not per row: a NaN V cell inside a tile's key range
 * reaches every row of that tile (a row that does not see the key still multiplies p = 0 by
 * it), and a NaN q row reaches only its own row. A cell outside every tile's key range is
 * never read (the loader zero-fills past the range).
 *
 * Legacy F16: head_dim 128/256 and GQA 1/8. Tagged Q8 affine: D64/128/256 and any positive integral
 * GQA within the 64MiB partial budget; D512 (sm_80+, attn_prefill_d512.cuh) takes exactly GQA 4,
 * both planes Q8 with 32-value groups, no bias and 16-byte aligned payload rows and heads, and
 * uses 80 KB of dynamic shared memory (one 512-thread block per SM). inference_cuda_attn_prefill_
 * d512_supported tells whether the current device can run it. F32 Q and accumulators, independent
 * F16/BF16/F32 scalar planes, optional bias, no temporary F16 cache. Q8 reads only keys visible
 * to each row;
 * signed/G32/F16-scale/no-bias is Q8_0-equivalent separated planes, not the raw interleaved GGUF
 * block layout. In both paths, every geometry value stays a run-time argument and a value the entry
 * refuses returns INFERENCE_CUDA_INVALID_ARGUMENT before any launch, never an assertion inside a
 * kernel. The launch is asynchronous on stream (NULL: the default stream; the Rust wrapper always
 * passes one) and never synchronizes.
 */
#ifndef INFERENCE_CUDA_PREFILL_ATTN_PREFILL_H
#define INFERENCE_CUDA_PREFILL_ATTN_PREFILL_H

#include <stddef.h>

#include "prefill/status.h"

#ifdef __cplusplus
extern "C" {
#endif

/* kv_mode 0: the fp16 planes k_cache/v_cache. kv_mode 1 (the Int8G32 loader) arrives with
 * the KV8 cache path and is refused while the four kv8 pointers must be NULL. */
#define INFERENCE_CUDA_PREFILL_KV_FP16 0
#define INFERENCE_CUDA_PREFILL_KV_KV8 1

/* Shared tagged-plane transport; only Q8 affine is implemented. Scalar dtype codes:
 * F16=0, BF16=1, F32=2. A NULL pointer alone means absent: strides are zero and
 * dtype is ignored (zero also encodes F16). 64-bit ABI: stride fields 24..88,
 * i.e. [24, 88); all strides are in bytes. */
#define INFERENCE_CUDA_PREFILL_KV_VIEW 2
#define INFERENCE_CUDA_ATTN_STORAGE_F16 0
#define INFERENCE_CUDA_ATTN_STORAGE_BF16 1
#define INFERENCE_CUDA_ATTN_STORAGE_F32 2
#define INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE 3
#define INFERENCE_CUDA_ATTN_STORAGE_Q4_AFFINE 4

typedef struct inference_cuda_attn_kv_view {
    const void *payload;
    const void *scales;
    const void *bias;
    size_t payload_time_stride_bytes;
    size_t payload_head_stride_bytes;
    size_t scale_time_stride_bytes;
    size_t scale_head_stride_bytes;
    size_t scale_group_stride_bytes;
    size_t bias_time_stride_bytes;
    size_t bias_head_stride_bytes;
    size_t bias_group_stride_bytes;
    int storage;
    int group_size;
    int scale_dtype;
    int bias_dtype;
    int q8_signed;
    int q4_low_even;
} inference_cuda_attn_kv_view;

typedef struct inference_cuda_attn_kv_pair {
    inference_cuda_attn_kv_view k;
    inference_cuda_attn_kv_view v;
} inference_cuda_attn_kv_pair;

typedef struct inference_cuda_attn_prefill_args {
    const void *q;
    const void *proj; /* NULL = no gate */
    const void *k_cache;
    const void *v_cache;
    const void *kv8_k_codes;  /* NULL while kv_mode is 0 */
    const void *kv8_k_scales;
    const void *kv8_v_codes;
    const void *kv8_v_scales;
    void *part;
    void *out;
    int *status; /* optional; mask 8 on a refused launch */
    int ld;
    int p0;      /* the position of token 0, a launch argument */
    int m;       /* tokens, 1..65535 */
    int n_head;      /* legacy GQA1/8; Q8: positive integral multiple of n_kv_head */
    int n_kv_head;
    int head_dim;     /* legacy 128/256; Q8 64/128/256, and 512 for GQA 4 */
    int cache_rows;   /* 1..2^30 - 1 physical rows; Full linear: p0 + m <= cache_rows;
                      * ring/segmented: p0 + m <= 2^30 - 1 */
    int max_splits;   /* 1..128 */
    int min_keys;     /* a multiple of 32, 32..2^20 */
    int window;       /* 0: all keys; > 0: the last window positions */
    int ring;         /* 0: linear; > 0: row = position % ring */
    int kv_mode;      /* INFERENCE_CUDA_PREFILL_KV_FP16 or INFERENCE_CUDA_PREFILL_KV_VIEW */
    int kv8_capacity; /* 0 while kv_mode is 0 */
    float scale;      /* finite, in (0, 1e30) */
    const void *sinks; /* NULL or raw f32 [n_head], no GQA folding */
    const inference_cuda_attn_kv_pair *kv_views; /* NULL for F16; Q8 host metadata copied at enqueue */
} inference_cuda_attn_prefill_args;

/* Floats of `part`: ceil(m / 8) * 8 * n_kv_head * max_splits * group * (2 + head_dim).
 * Zero means an unsupported geometry. */
size_t inference_cuda_attn_prefill_part_floats(int m, int n_kv_head, int head_dim,
                                               int max_splits, int group);
/* Writes 1 to *out_supported when the calling thread's current device can run the head_dim 512
 * kernel (PTX of at least sm_80 and a per-block shared-memory opt-in of at least 80 KB), else 0.
 * It launches nothing; the Rust wrapper refuses a head_dim 512 call on a 0 before any device
 * write. */
int inference_cuda_attn_prefill_d512_supported(int *out_supported);
/* Writes 1 to *out_supported when the calling thread's current device can run the direct Q8
 * head_dim 256 GQA 8 tensor-core kernel (PTX of at least sm_80 and a per-block shared-memory
 * opt-in of at least 96 KB), else 0. Launches nothing; unsupported devices keep the scalar Q8
 * fallback inside attn_prefill_launch. */
int inference_cuda_attn_prefill_q8_d256_supported(int *out_supported);
/* Writes 1 to *out_supported when the calling thread's current device runs the F16 head_dim 256
 * kernels at a group of 4 (16 query heads over 4 kv heads). attn_prefill_launch refuses a group
 * of 4 where the arm is the SIMT kernel (PTX below sm_80), which was validated for group 8 only.
 * Launches nothing. */
int inference_cuda_attn_prefill_f16_group4_supported(int *out_supported);
/* Writes 1 to *out_supported when the calling thread's current device can run the paged Q8
 * head_dim 128 FA2 kernel for GQA `group` (2, 4, 8, or 16) and scale path `fast_signed_f16` (0 or
 * 1), else 0. Launches nothing; requires sm_80+ PTX, opt-in smem (48 KB for G=2/4/8, 80 KB for
 * G=16), and zero local stack bytes. */
int inference_cuda_attn_prefill_d128_paged_supported(int group, int fast_signed_f16,
                                                     int *out_supported);
int inference_cuda_attn_prefill_launch(const inference_cuda_attn_prefill_args *args,
                                       void *stream, int *out_stage);

/* Block-table descriptor for paged Q8 prefill (`inference_cuda_attn_prefill_paged_launch`),
 * supporting `head_dim` in `{128 (G=2/4/8/16), 256, 512}`.
 * Logical key position `pos` maps to physical slab row
 * `(block_table[pos / block_tokens] * block_tokens) + (pos % block_tokens)` inside the
 * Q8 affine KV planes (`cache_rows` physical slab rows = `total_blocks * block_tokens`).
 * Block 0 (`NULL_BLOCK`) or any entry whose physical block exceeds `cache_rows` is invalid:
 * the kernel skips the invalid global load, ORs `INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION`
 * into `*args->status` when non-null, and poisons the affected outputs to `NaN`. */
typedef struct inference_cuda_attn_block_table {
    const unsigned int *block_table; /* device u32[max_blocks], 4-byte aligned */
    int max_blocks;                  /* >= 1 */
    int block_tokens;                /* must be 128 */
} inference_cuda_attn_block_table;

int inference_cuda_attn_prefill_paged_launch(const inference_cuda_attn_prefill_args *args,
                                             const inference_cuda_attn_block_table *paged,
                                             void *stream, int *out_stage);

/* Writes non-causal shared-prefix partials over [0, shared_prefix_tokens) for all m sequences
 * using the paged Q8 D256 GQA=8 FlashAttention-2 Tensor Core kernel (mode 4, skip combine). */
int inference_cuda_attn_prefill_cascade_prefix_paged_launch(
    const inference_cuda_attn_prefill_args *args, const inference_cuda_attn_block_table *paged,
    int shared_prefix_tokens, void *stream, int *out_stage);

/* Pure device/env capability query for paged Q8 D256 GQA=8 FA2 (mode-4 cascade prefix). */
int inference_cuda_attn_prefill_q8_d256_fa2_paged_supported(int *out_supported);

/* Bounded staging: cache_rows is the physical stage extent, p0 stays absolute, window
 * and ring must be zero, max_splits is N total segment slots (partials <=64MiB).
 * PART reads stage rows 0..key_rows and writes only part_index, including neutral rows
 * with no visible keys. Absolute key_origin+key_rows <=p0+m; part_index lies in0..N-1.
 * COMBINE reads all N initialized slots in index order and applies the gate once.
 * Caller queues all parts and then combine on the same stream before reusing the partials.
 * Neither entry allocates, transfers or synchronizes. The legacy entry now
 * selects the shared SIMT kernel (one K and one V stage, no trap on sm_80+). */
int inference_cuda_attn_prefill_part_launch(const inference_cuda_attn_prefill_args *args,
                                            int key_origin, int key_rows, int part_index,
                                            void *stream, int *out_stage);
int inference_cuda_attn_prefill_combine_launch(const inference_cuda_attn_prefill_args *args,
                                               void *stream, int *out_stage);
/* Fold `src_slot` partial (m, l, acc) into `dst_slot` in `part` and reset `src_slot` to neutral
 * (-inf, 0, 0). Requires stream != NULL, valid(args, true), dst_slot != src_slot in 0..N-1. */
int inference_cuda_attn_prefill_merge_launch(const inference_cuda_attn_prefill_args *args,
                                             int dst_slot, int src_slot, void *stream,
                                             int *out_stage);

#ifdef INFERENCE_CUDA_FAULT_QUALIFICATION
/* Qualified fault path (the device re-check of the launch arguments): validates every rule of the
 * entry EXCEPT the p0/m bound, then forces p0 = -1 for both linear and ring calls. The KERNELS' own
 * device guards (no partial, NaN out, mask 8) are the code under test. The validating entry above
 * can never reach them with bad bounds. */
int inference_cuda_attn_prefill_fault_bad_bounds_launch(
    const inference_cuda_attn_prefill_args *args, void *stream, int *out_stage);
#endif

#ifdef INFERENCE_CUDA_Q8_REFERENCE
/* Fixture builds only: the q8 part kernel with the pre-hoist per-element math, so one ELF can
 * compare old vs new byte for byte. Requires q8 views like the Q8 path. */
int inference_cuda_attn_prefill_q8_reference_launch(
    const inference_cuda_attn_prefill_args *args, void *stream, int *out_stage);
#endif

/* Production route for the tiled q8 part kernel: use_tiled != 0 attempts the tiled
 * kernel (predicate-rejected shapes fall back to the default kernel, count into the
 * route's fallback counter and log the first fallback per process); use_tiled == 0 is
 * the plain default enqueue with a route report. */
int inference_cuda_attn_prefill_q8_tiled_route(
    const inference_cuda_attn_prefill_args *args, void *stream, int *out_stage,
    int use_tiled, int *out_route);

/* Probe/diagnostic metadata for head_dim 128, GQA 16 kernels on the current device:
 * mode 0 = sub8 dsplit F16, 1 = FA2 8-warp F16, 2 = FA2 16-warp F16,
 *      3 = FA2 8-warp Q8 (fast signed f16), 4 = FA2 16-warp Q8 (fast signed f16). */
int inference_cuda_attn_prefill_d128_g16_probe(
    int mode, int *out_regs, size_t *out_local_bytes, size_t *out_smem_bytes,
    int *out_blocks_per_sm, int *out_supported);

/* Explicit-mode launch for head_dim 128, GQA 16 parity and kernel A/B comparison:
 * mode 0 = sub8 dsplit (F16) / scalar (Q8), 1 = FA2 8-warp, 2 = FA2 16-warp. */
int inference_cuda_attn_prefill_d128_g16_launch_mode(
    const inference_cuda_attn_prefill_args *args, int mode, void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#define INFERENCE_CUDA_ATTN_ABI_ASSERT static_assert
#define INFERENCE_CUDA_ATTN_ABI_ALIGNOF alignof
#else
#define INFERENCE_CUDA_ATTN_ABI_ASSERT _Static_assert
#define INFERENCE_CUDA_ATTN_ABI_ALIGNOF _Alignof
#endif

INFERENCE_CUDA_ATTN_ABI_ASSERT(sizeof(inference_cuda_attn_kv_view) == 112 &&
    INFERENCE_CUDA_ATTN_ABI_ALIGNOF(inference_cuda_attn_kv_view) == 8 &&
    offsetof(inference_cuda_attn_kv_view, payload) == 0 &&
    offsetof(inference_cuda_attn_kv_view, scales) == 8 &&
    offsetof(inference_cuda_attn_kv_view, bias) == 16 &&
    offsetof(inference_cuda_attn_kv_view, payload_time_stride_bytes) == 24 &&
    offsetof(inference_cuda_attn_kv_view, payload_head_stride_bytes) == 32 &&
    offsetof(inference_cuda_attn_kv_view, scale_time_stride_bytes) == 40 &&
    offsetof(inference_cuda_attn_kv_view, scale_head_stride_bytes) == 48 &&
    offsetof(inference_cuda_attn_kv_view, scale_group_stride_bytes) == 56 &&
    offsetof(inference_cuda_attn_kv_view, bias_time_stride_bytes) == 64 &&
    offsetof(inference_cuda_attn_kv_view, bias_head_stride_bytes) == 72 &&
    offsetof(inference_cuda_attn_kv_view, bias_group_stride_bytes) == 80 &&
    offsetof(inference_cuda_attn_kv_view, storage) == 88 &&
    offsetof(inference_cuda_attn_kv_view, group_size) == 92 &&
    offsetof(inference_cuda_attn_kv_view, scale_dtype) == 96 &&
    offsetof(inference_cuda_attn_kv_view, bias_dtype) == 100 &&
    offsetof(inference_cuda_attn_kv_view, q8_signed) == 104 &&
    offsetof(inference_cuda_attn_kv_view, q4_low_even) == 108,
    "inference_cuda_attn_kv_view layout");

INFERENCE_CUDA_ATTN_ABI_ASSERT(sizeof(inference_cuda_attn_kv_pair) == 224 &&
    INFERENCE_CUDA_ATTN_ABI_ALIGNOF(inference_cuda_attn_kv_pair) == 8 &&
    offsetof(inference_cuda_attn_kv_pair, k) == 0 &&
    offsetof(inference_cuda_attn_kv_pair, v) == 112,
    "inference_cuda_attn_kv_pair layout");

INFERENCE_CUDA_ATTN_ABI_ASSERT(sizeof(inference_cuda_attn_prefill_args) == 160 &&
    INFERENCE_CUDA_ATTN_ABI_ALIGNOF(inference_cuda_attn_prefill_args) == 8 &&
    offsetof(inference_cuda_attn_prefill_args, q) == 0 &&
    offsetof(inference_cuda_attn_prefill_args, proj) == 8 &&
    offsetof(inference_cuda_attn_prefill_args, k_cache) == 16 &&
    offsetof(inference_cuda_attn_prefill_args, v_cache) == 24 &&
    offsetof(inference_cuda_attn_prefill_args, kv8_k_codes) == 32 &&
    offsetof(inference_cuda_attn_prefill_args, kv8_k_scales) == 40 &&
    offsetof(inference_cuda_attn_prefill_args, kv8_v_codes) == 48 &&
    offsetof(inference_cuda_attn_prefill_args, kv8_v_scales) == 56 &&
    offsetof(inference_cuda_attn_prefill_args, part) == 64 &&
    offsetof(inference_cuda_attn_prefill_args, out) == 72 &&
    offsetof(inference_cuda_attn_prefill_args, status) == 80 &&
    offsetof(inference_cuda_attn_prefill_args, ld) == 88 &&
    offsetof(inference_cuda_attn_prefill_args, p0) == 92 &&
    offsetof(inference_cuda_attn_prefill_args, m) == 96 &&
    offsetof(inference_cuda_attn_prefill_args, n_head) == 100 &&
    offsetof(inference_cuda_attn_prefill_args, n_kv_head) == 104 &&
    offsetof(inference_cuda_attn_prefill_args, head_dim) == 108 &&
    offsetof(inference_cuda_attn_prefill_args, cache_rows) == 112 &&
    offsetof(inference_cuda_attn_prefill_args, max_splits) == 116 &&
    offsetof(inference_cuda_attn_prefill_args, min_keys) == 120 &&
    offsetof(inference_cuda_attn_prefill_args, window) == 124 &&
    offsetof(inference_cuda_attn_prefill_args, ring) == 128 &&
    offsetof(inference_cuda_attn_prefill_args, kv_mode) == 132 &&
    offsetof(inference_cuda_attn_prefill_args, kv8_capacity) == 136 &&
    offsetof(inference_cuda_attn_prefill_args, scale) == 140 &&
    offsetof(inference_cuda_attn_prefill_args, sinks) == 144 &&
    offsetof(inference_cuda_attn_prefill_args, kv_views) == 152,
    "inference_cuda_attn_prefill_args layout");

INFERENCE_CUDA_ATTN_ABI_ASSERT(sizeof(inference_cuda_attn_block_table) == 16 &&
    INFERENCE_CUDA_ATTN_ABI_ALIGNOF(inference_cuda_attn_block_table) == 8 &&
    offsetof(inference_cuda_attn_block_table, block_table) == 0 &&
    offsetof(inference_cuda_attn_block_table, max_blocks) == 8 &&
    offsetof(inference_cuda_attn_block_table, block_tokens) == 12,
    "inference_cuda_attn_block_table layout");

#undef INFERENCE_CUDA_ATTN_ABI_ALIGNOF
#undef INFERENCE_CUDA_ATTN_ABI_ASSERT

#endif
