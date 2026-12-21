/* Launch entry of the vendored attn_prep with the device position word:
 * per-head RMSNorm of q and k with learned weights, NEOX rope over the first n_rot dimensions at
 * the position *pos + t of token t, the q output, and the KV append at the same rows.
 * One header per kernel file; abi_resident.h stays closed.
 *
 * Layout (all f32 unless stated; device pointers):
 *   proj     [m][ld], ld >= n_head * 2 * 256 + 2 * n_kv_head * 256. Per q head h at column h * 512:
 *            [q 256 | gate 256]; then n_kv_head k heads of 256, then n_kv_head v heads of 256.
 *            The gate half is NOT read here; attn_decode reads it from the same row.
 *   q_norm, k_norm  head_dim floats each, 4-aligned; both NULL for a layer whose query and key
 *            heads are not normalized (then q and k go to the rope as they are). One NULL alone is
 *            refused with INFERENCE_CUDA_INVALID_ARGUMENT.
 *   q        [m][n_head][256] out: RMSNorm * weight, then rope. 16-byte aligned; the input of
 *            attn_decode.
 *   k_cache, v_cache  fp16 [rows][n_kv_head][256], 16-byte aligned. Row *pos + t of both caches
 *            receives token t (k after norm and rope, v unchanged), rounded to fp16 to nearest even.
 *   pos      one device i32: the position of token 0 (StepParams.pos, offset 4). kv_slot equals pos
 *            and is not read: the row is derived from this word.
 * Poison rule: the kernel tests the word against the cache before any memory access. If
 * *pos < 0 or *pos + m > rows (64-bit sum), no KV row is written, every q element is NaN, and
 * mask 4 (INFERENCE_CUDA_STATUS_INVALID_STEP_STATE of step_params.h) is OR-ed into *status by one
 * thread (integer atomic). No partial append happens while no other stream writes the pos word.
 * A valid launch writes neither NaN nor status.
 *
 * Configurations: head_dim 128 or 256, has_gate 0 or 1, slot_mode 0 (position) or 1 (ring),
 * and n_rot 0 (NoPE) or a power of two in 2..=head_dim. The gated/position/rotary case routes
 * through the vendored kernel bit-for-bit; other valid configurations route through the native
 * flexible kernel. Invalid shapes are refused with INFERENCE_CUDA_INVALID_ARGUMENT before launch.
 * The launch is asynchronous on stream (NULL: the default stream; the Rust wrapper always passes one).
 */
#ifndef INFERENCE_CUDA_RESIDENT_ATTN_PREP_H
#define INFERENCE_CUDA_RESIDENT_ATTN_PREP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INFERENCE_CUDA_SLOT_POSITION 0
#define INFERENCE_CUDA_SLOT_RING 1

typedef struct inference_cuda_attn_prep_args {
    const void *proj;
    const void *q_norm;
    const void *k_norm;
    void *k_cache;
    void *v_cache;
    void *q;
    const void *pos;
    void *status;   /* StepParams.status (offset 16), 4-aligned: receives mask 4 on a refused launch */
    int ld;
    int m;          /* tokens, 1..65535 (grid y) */
    int n_head;     /* 1..256 */
    int n_kv_head;  /* 1..64 */
    int head_dim;   /* 128 or 256; every 256 below is this width */
    int n_rot;      /* 0 (NoPE) or a power of two, 2..head_dim */
    int rows;       /* cache rows, m..2^30 - 1 */
    int has_gate;   /* 0 or 1 */
    int slot_mode;  /* INFERENCE_CUDA_SLOT_POSITION or INFERENCE_CUDA_SLOT_RING */
    int slot_ring;  /* 0 when POSITION; 1..=rows when RING */
    float eps;      /* finite, > 0 */
    float rope_base;/* finite, > 1; ignored when inv_freq is set */
    const void *inv_freq; /* NULL = derive from rope_base; else n_rot/2 f32 YaRN entries, 4-aligned */
} inference_cuda_attn_prep_args;

#ifdef __cplusplus
static_assert(sizeof(inference_cuda_attn_prep_args) == 120 && offsetof(inference_cuda_attn_prep_args, pos) == 48 && offsetof(inference_cuda_attn_prep_args, status) == 56 && offsetof(inference_cuda_attn_prep_args, ld) == 64 && offsetof(inference_cuda_attn_prep_args, slot_ring) == 100 && offsetof(inference_cuda_attn_prep_args, eps) == 104 && offsetof(inference_cuda_attn_prep_args, rope_base) == 108 && offsetof(inference_cuda_attn_prep_args, inv_freq) == 112,
              "inference_cuda_attn_prep_args layout");
#else
_Static_assert(sizeof(inference_cuda_attn_prep_args) == 120 && offsetof(inference_cuda_attn_prep_args, pos) == 48 && offsetof(inference_cuda_attn_prep_args, status) == 56 && offsetof(inference_cuda_attn_prep_args, ld) == 64 && offsetof(inference_cuda_attn_prep_args, slot_ring) == 100 && offsetof(inference_cuda_attn_prep_args, eps) == 104 && offsetof(inference_cuda_attn_prep_args, rope_base) == 108 && offsetof(inference_cuda_attn_prep_args, inv_freq) == 112,
               "inference_cuda_attn_prep_args layout");
#endif

/* One launch (grid n_head + 2 * n_kv_head by m, head_dim threads). */
int inference_cuda_attn_prep_launch(const inference_cuda_attn_prep_args *args, void *stream,
                                    int *out_stage);

/* The f32 rows entry of the same vendored kernel (the Int8G32 KV handoff). Every rule of
 * inference_cuda_attn_prep_args holds, with k_rows/v_rows in place of the caches and cells (the
 * Int8G32 plane cells per head) in place of rows: k_rows and v_rows are f32
 * [m][n_kv_head][head_dim], 16-byte aligned, and token t goes to [t] of both, indexed by the
 * token, not the position; the poison rule is the same with cells in place of rows; and m is
 * 1..16, the decode bound of kv8_append (chunked prefill uses the chunk entry of attn_prep_chunk).
 * Supports head_dim 128 or 256, has_gate 0 or 1, and n_rot 0 or power-of-two 2..=head_dim. */
typedef struct inference_cuda_attn_prep_rows_args {
    const void *proj;
    const void *q_norm;
    const void *k_norm;
    void *k_rows;
    void *v_rows;
    void *q;
    const void *pos;
    void *status;
    int ld;
    int m;          /* tokens, 1..16 */
    int n_head;     /* 1..256 */
    int n_kv_head;  /* 1..64 */
    int head_dim;   /* 128 or 256 */
    int n_rot;      /* 0 (NoPE) or a power of two, 2..head_dim */
    int cells;      /* Int8G32 plane cells per head, m..2^30 - 1 */
    int has_gate;   /* 0 or 1 */
    int slot_mode;  /* INFERENCE_CUDA_SLOT_POSITION */
    int slot_ring;  /* 0 */
    float eps;      /* finite, > 0 */
    float rope_base;/* finite, > 1; ignored when inv_freq is set */
    const void *inv_freq; /* NULL = derive from rope_base; else n_rot/2 f32 YaRN entries, 4-aligned */
} inference_cuda_attn_prep_rows_args;

#ifdef __cplusplus
static_assert(sizeof(inference_cuda_attn_prep_rows_args) == 120 && offsetof(inference_cuda_attn_prep_rows_args, k_rows) == 24 && offsetof(inference_cuda_attn_prep_rows_args, cells) == 88 && offsetof(inference_cuda_attn_prep_rows_args, inv_freq) == 112,
              "inference_cuda_attn_prep_rows_args layout");
#endif

/* One launch of the f32 rows instance (grid n_head + 2 * n_kv_head by m, head_dim threads). */
int inference_cuda_attn_prep_rows_launch(const inference_cuda_attn_prep_rows_args *args,
                                         void *stream, int *out_stage);

/* Device-indexed f32 cache twin of inference_cuda_attn_prep_rows_launch: k_rows and v_rows are
 * full f32 [cells][n_kv_head][head_dim] caches written at row (*pos + t), reusing the existing
 * attn_prep_flex_k<float, D, kNorm, false> kernel so callers can capture CUDA graphs without
 * host-slicing K/V destinations by position. */
int inference_cuda_attn_prep_f32_cache_launch(const inference_cuda_attn_prep_rows_args *args,
                                              void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_ATTN_PREP_H */
