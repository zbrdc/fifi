/* Level-2 Quest-style per-block min/max summary sketch entries. Launch-only, compiled WITHOUT
 * `-use_fast_math` so directed IEEE fp16 rounding (`__float2half_rd` / `__float2half_ru`), NaN
 * checks, `expf`, and `atomicCAS` preserve exact semantics.
 *
 * Frozen layout:
 *   `bounds`       fp16 [n_kv_head][blocks][2][rank]  (index 0 = min/lo, index 1 = max/hi)
 *   `block_scores` f32  [n_kv_head][blocks]
 *   `basis`        f32  [n_kv_head][rank][head_dim]
 *   `rank` is even (`2..=min(head_dim, 1024)`), ensuring 4-byte alignment of every packed 2xf16
 *   pair for bit-deterministic 32-bit `atomicCAS` updates.
 *
 * Three logical operations (with fused dual-output variants for `append` and `append_chunk`):
 *   1. `reset`: initializes blocks `[blk_begin, blk_end)` of `bounds` to `lo=+inf, hi=-inf`.
 *   2. `append` / `append_chunk` (and `*_fused`): projects `k` onto `basis` with the exact warp
 *      shuffle tree of `sparse_sketch.cu`, applies directed rounding, and folds into `[lo, hi]`
 *      with 32-bit monotonic `atomicCAS` (propagating canonical `0x7e00` NaN). Both
 *      `append_chunk` (`block_only`) and `append_chunk_fused` run the shared cooperative
 *      shared-memory block reduction with sub-block `grid.z` splitting, keeping `atomicCAS`
 *      traffic bounded while saturating SMs on small chunks. The `*_fused` entries also write
 *      `sketch` (`fp16 [n_kv_head][cells][rank]`, bit-identical to `sparse_sketch`) in the same
 *      projection pass.
 *   3. `score`: clears `block_scores` on `stream`, then launches one block of 256 threads per
 *      `(n_kv_head, n_samples)` to compute exact Quest upper-bound softmax mass over
 *      `0..past_blocks`, folding across query samples via `atomicMax` on non-negative finite
 *      IEEE `f32` bit patterns. Any non-finite query, bound, logit, normalizer, or score ORs
 *      mask 4 (`INFERENCE_CUDA_STATUS_INVALID_STEP_STATE`) into `*status`.
 */
#ifndef INFERENCE_CUDA_RESIDENT_SPARSE_BLOCK_SKETCH_H
#define INFERENCE_CUDA_RESIDENT_SPARSE_BLOCK_SKETCH_H

#include <assert.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_sparse_block_sketch_reset_args {
    void *bounds;    /* fp16 [n_kv_head][blocks][2][rank] */
    int n_kv_head;   /* 1..64 */
    int blocks;      /* 1..2^24 */
    int rank;        /* even, 2..1024 */
    int blk_begin;   /* 0..blocks-1 */
    int blk_end;     /* blk_begin+1..blocks */
} inference_cuda_sparse_block_sketch_reset_args;

typedef struct inference_cuda_sparse_block_sketch_append_args {
    const void *k;      /* f32 [m][n_kv_head][head_dim] */
    const void *basis;  /* f32 [n_kv_head][rank][head_dim] */
    void *bounds;       /* fp16 [n_kv_head][blocks][2][rank] */
    const void *pos;    /* one device i32: position of token 0 */
    void *status;       /* one device i32: receives mask 4 on refused position */
    int m;              /* tokens, 1..16 */
    int n_kv_head;      /* 1..64 */
    int head_dim;       /* multiple of 32, 32..1024 */
    int rank;           /* even, 2..head_dim */
    int cells;          /* KV capacity, m..2^30-1 */
    int block_tokens;   /* >= 1 */
    int blocks;         /* ceil(cells / block_tokens) */
} inference_cuda_sparse_block_sketch_append_args;

typedef struct inference_cuda_sparse_block_sketch_append_chunk_args {
    const void *k;      /* f32 [t][n_kv_head][head_dim] */
    const void *basis;  /* f32 [n_kv_head][rank][head_dim] */
    void *bounds;       /* fp16 [n_kv_head][blocks][2][rank] */
    int pos0;           /* 0..cells - t */
    int t;              /* rows, 1..65535 */
    int n_kv_head;      /* 1..64 */
    int head_dim;       /* multiple of 32, 32..1024 */
    int rank;           /* even, 2..head_dim */
    int cells;          /* KV capacity, t..2^30-1 */
    int block_tokens;   /* >= 1 */
    int blocks;         /* ceil(cells / block_tokens) */
} inference_cuda_sparse_block_sketch_append_chunk_args;

typedef struct inference_cuda_sparse_block_sketch_append_fused_args {
    const void *k;      /* f32 [m][n_kv_head][head_dim] */
    const void *basis;  /* f32 [n_kv_head][rank][head_dim] */
    void *sketch;       /* fp16 [n_kv_head][cells][rank] */
    void *bounds;       /* fp16 [n_kv_head][blocks][2][rank] */
    const void *pos;    /* one device i32: position of token 0 */
    void *status;       /* one device i32: receives mask 4 on refused position */
    int m;              /* tokens, 1..16 */
    int n_kv_head;      /* 1..64 */
    int head_dim;       /* multiple of 32, 32..1024 */
    int rank;           /* even, 2..head_dim */
    int cells;          /* KV capacity, m..2^30-1 */
    int block_tokens;   /* >= 1 */
    int blocks;         /* ceil(cells / block_tokens) */
} inference_cuda_sparse_block_sketch_append_fused_args;

typedef struct inference_cuda_sparse_block_sketch_append_chunk_fused_args {
    const void *k;      /* f32 [t][n_kv_head][head_dim] */
    const void *basis;  /* f32 [n_kv_head][rank][head_dim] */
    void *sketch;       /* fp16 [n_kv_head][cells][rank] */
    void *bounds;       /* fp16 [n_kv_head][blocks][2][rank] */
    int pos0;           /* 0..cells - t */
    int t;              /* rows, 1..65535 */
    int n_kv_head;      /* 1..64 */
    int head_dim;       /* multiple of 32, 32..1024 */
    int rank;           /* even, 2..head_dim */
    int cells;          /* KV capacity, t..2^30-1 */
    int block_tokens;   /* >= 1 */
    int blocks;         /* ceil(cells / block_tokens) */
} inference_cuda_sparse_block_sketch_append_chunk_fused_args;

typedef struct inference_cuda_sparse_block_sketch_score_args {
    const void *q;        /* f32 [n_samples][q_stride_floats], first n_q_head*head_dim read */
    const void *basis;    /* f32 [n_kv_head][rank][head_dim] */
    const void *bounds;   /* fp16 [n_kv_head][blocks][2][rank] */
    void *block_scores;   /* f32 [n_kv_head][blocks] */
    void *status;         /* one device i32: receives mask 4 on non-finite value */
    int n_samples;        /* 1..65535 */
    int q_stride_floats;  /* >= n_q_head * head_dim when n_samples > 1 (ignored if n_samples == 1) */
    int n_q_head;         /* n_kv_head * group, group 1..16 */
    int n_kv_head;        /* 1..64 */
    int head_dim;         /* multiple of 32, 32..1024 */
    int rank;             /* even, 2..head_dim, group * rank <= 4096 */
    int blocks;           /* >= 1 */
    int past_blocks;      /* 1..blocks */
    float scale;          /* finite, > 0 */
    int q_total_rows;     /* 0 = uniform s*stride; >0 = n_samples>1, (s*(q_total_rows-1))/(n_samples-1) */
} inference_cuda_sparse_block_sketch_score_args;

typedef struct inference_cuda_sparse_block_sketch_score_split_args {
    const void *q;        /* f32 [n_samples][q_stride_floats], first n_q_head*head_dim read */
    const void *basis;    /* f32 [n_kv_head][rank][head_dim] */
    const void *bounds;   /* fp16 [n_kv_head][blocks][2][rank] */
    void *block_scores;   /* f32 [n_kv_head][blocks] */
    void *status;         /* one device i32: receives mask 4 on non-finite value */
    void *partials;       /* f32 [n_kv_head][n_samples][n_splits][group][2] (m, l) then [n_kv_head][n_samples][group][rank] qz */
    int n_samples;        /* 1..65535 */
    int q_stride_floats;  /* >= n_q_head * head_dim when n_samples > 1 (ignored if n_samples == 1) */
    int n_q_head;         /* n_kv_head * group, group 1..16 */
    int n_kv_head;        /* 1..64 */
    int head_dim;         /* multiple of 32, 32..1024 */
    int rank;             /* even, 2..head_dim, group * rank <= 4096 */
    int blocks;           /* >= 1 */
    int past_blocks;      /* 1..blocks */
    float scale;          /* finite, > 0 */
    int q_total_rows;     /* 0 = uniform s*stride; >0 = n_samples>1, (s*(q_total_rows-1))/(n_samples-1) */
    int n_splits;         /* 1..64 */
} inference_cuda_sparse_block_sketch_score_split_args;

#ifdef __cplusplus
static_assert(alignof(inference_cuda_sparse_block_sketch_reset_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_reset_args) == 32 && offsetof(inference_cuda_sparse_block_sketch_reset_args, blk_begin) == 20 && offsetof(inference_cuda_sparse_block_sketch_reset_args, blk_end) == 24,
              "inference_cuda_sparse_block_sketch_reset_args layout");
static_assert(alignof(inference_cuda_sparse_block_sketch_append_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_args) == 72 && offsetof(inference_cuda_sparse_block_sketch_append_args, m) == 40 && offsetof(inference_cuda_sparse_block_sketch_append_args, block_tokens) == 60 && offsetof(inference_cuda_sparse_block_sketch_append_args, blocks) == 64,
              "inference_cuda_sparse_block_sketch_append_args layout");
static_assert(alignof(inference_cuda_sparse_block_sketch_append_chunk_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_chunk_args) == 56 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_args, pos0) == 24 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_args, block_tokens) == 48 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_args, blocks) == 52,
              "inference_cuda_sparse_block_sketch_append_chunk_args layout");
static_assert(alignof(inference_cuda_sparse_block_sketch_append_fused_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_fused_args) == 80 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, sketch) == 16 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, bounds) == 24 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, m) == 48 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, blocks) == 72,
              "inference_cuda_sparse_block_sketch_append_fused_args layout");
static_assert(alignof(inference_cuda_sparse_block_sketch_append_chunk_fused_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_chunk_fused_args) == 64 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, sketch) == 16 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, bounds) == 24 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, pos0) == 32 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, blocks) == 60,
              "inference_cuda_sparse_block_sketch_append_chunk_fused_args layout");
static_assert(alignof(inference_cuda_sparse_block_sketch_score_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_score_args) == 80 && offsetof(inference_cuda_sparse_block_sketch_score_args, n_samples) == 40 && offsetof(inference_cuda_sparse_block_sketch_score_args, past_blocks) == 68 && offsetof(inference_cuda_sparse_block_sketch_score_args, scale) == 72 && offsetof(inference_cuda_sparse_block_sketch_score_args, q_total_rows) == 76,
              "inference_cuda_sparse_block_sketch_score_args layout");
static_assert(alignof(inference_cuda_sparse_block_sketch_score_split_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_score_split_args) == 96 && offsetof(inference_cuda_sparse_block_sketch_score_split_args, partials) == 40 && offsetof(inference_cuda_sparse_block_sketch_score_split_args, n_samples) == 48 && offsetof(inference_cuda_sparse_block_sketch_score_split_args, n_splits) == 88,
              "inference_cuda_sparse_block_sketch_score_split_args layout");
#else
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_reset_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_reset_args) == 32 && offsetof(inference_cuda_sparse_block_sketch_reset_args, blk_begin) == 20 && offsetof(inference_cuda_sparse_block_sketch_reset_args, blk_end) == 24,
               "inference_cuda_sparse_block_sketch_reset_args layout");
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_append_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_args) == 72 && offsetof(inference_cuda_sparse_block_sketch_append_args, m) == 40 && offsetof(inference_cuda_sparse_block_sketch_append_args, block_tokens) == 60 && offsetof(inference_cuda_sparse_block_sketch_append_args, blocks) == 64,
               "inference_cuda_sparse_block_sketch_append_args layout");
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_append_chunk_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_chunk_args) == 56 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_args, pos0) == 24 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_args, block_tokens) == 48 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_args, blocks) == 52,
               "inference_cuda_sparse_block_sketch_append_chunk_args layout");
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_append_fused_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_fused_args) == 80 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, sketch) == 16 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, bounds) == 24 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, m) == 48 && offsetof(inference_cuda_sparse_block_sketch_append_fused_args, blocks) == 72,
               "inference_cuda_sparse_block_sketch_append_fused_args layout");
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_append_chunk_fused_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_append_chunk_fused_args) == 64 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, sketch) == 16 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, bounds) == 24 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, pos0) == 32 && offsetof(inference_cuda_sparse_block_sketch_append_chunk_fused_args, blocks) == 60,
               "inference_cuda_sparse_block_sketch_append_chunk_fused_args layout");
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_score_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_score_args) == 80 && offsetof(inference_cuda_sparse_block_sketch_score_args, n_samples) == 40 && offsetof(inference_cuda_sparse_block_sketch_score_args, past_blocks) == 68 && offsetof(inference_cuda_sparse_block_sketch_score_args, scale) == 72 && offsetof(inference_cuda_sparse_block_sketch_score_args, q_total_rows) == 76,
               "inference_cuda_sparse_block_sketch_score_args layout");
_Static_assert(_Alignof(inference_cuda_sparse_block_sketch_score_split_args) == 8 && sizeof(inference_cuda_sparse_block_sketch_score_split_args) == 96 && offsetof(inference_cuda_sparse_block_sketch_score_split_args, partials) == 40 && offsetof(inference_cuda_sparse_block_sketch_score_split_args, n_samples) == 48 && offsetof(inference_cuda_sparse_block_sketch_score_split_args, n_splits) == 88,
               "inference_cuda_sparse_block_sketch_score_split_args layout");
#endif

int inference_cuda_sparse_block_sketch_reset_launch(
    const inference_cuda_sparse_block_sketch_reset_args *args, void *stream, int *out_stage);
int inference_cuda_sparse_block_sketch_append_launch(
    const inference_cuda_sparse_block_sketch_append_args *args, void *stream, int *out_stage);
int inference_cuda_sparse_block_sketch_append_chunk_launch(
    const inference_cuda_sparse_block_sketch_append_chunk_args *args, void *stream, int *out_stage);
int inference_cuda_sparse_block_sketch_append_fused_launch(
    const inference_cuda_sparse_block_sketch_append_fused_args *args, void *stream, int *out_stage);
int inference_cuda_sparse_block_sketch_append_chunk_fused_launch(
    const inference_cuda_sparse_block_sketch_append_chunk_fused_args *args, void *stream,
    int *out_stage);
int inference_cuda_sparse_block_sketch_score_launch(
    const inference_cuda_sparse_block_sketch_score_args *args, void *stream, int *out_stage);
int inference_cuda_sparse_block_sketch_score_split_launch(
    const inference_cuda_sparse_block_sketch_score_split_args *args, void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_SPARSE_BLOCK_SKETCH_H */
