/* Native CUDA code-domain attention reader for fitted KVQ DerivedPages (K2V1 and general
 * non-increasing bit allocations 0..=8 per component).
 *
 * Uses the V-transform linearity identity:
 *   sum_r p_r * x_r[i] = (sum_r p_r) * mu_v[i]
 *     + sum_c ((u_acc[c] + off_v[c] * pg_sum) * aux_v[c]) * inv8_v[c * head_dim + i]
 * so the D x D inverse V transform runs once per split instead of once per row (248.2424x fewer
 * V-transform MACs at D=256, R=8192).
 *
 * Compiled in regular CUDA_SOURCES (NO `-use_fast_math`) for exact IEEE expf and non-finite checks.
 *
 * Output layout per split s in 0..n_splits:
 *   `out_m[s]` f32, `out_l[s]` f32, `out_v[s * head_dim .. (s+1) * head_dim]` f32 (weighted sum,
 *   i.e., `sum_{r in split} exp(logit_r - out_m[s]) * x_r[i]`).
 *   Any non-finite input/intermediate ORs mask 4 (`INFERENCE_CUDA_STATUS_INVALID_STEP_STATE`)
 *   into `*status`.
 */
#ifndef INFERENCE_CUDA_RESIDENT_DERIVED_K2V1_ATTN_H
#define INFERENCE_CUDA_RESIDENT_DERIVED_K2V1_ATTN_H

#include <assert.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_derived_k2v1_attn_args {
    const void *q;         /* f32 [head_dim] */
    const void *k_packed;  /* u32 [rows][k_row_words] */
    const void *k_inv8;    /* i8  [head_dim][head_dim] */
    const void *k_aux;     /* f32 [3 * head_dim] */
    const void *v_packed;  /* u32 [rows][v_row_words] (gain fp16 in last u32) */
    const void *v_inv8;    /* i8  [head_dim][head_dim] */
    const void *v_aux;     /* f32 [3 * head_dim] */
    void *out_m;           /* f32 [n_splits] */
    void *out_l;           /* f32 [n_splits] */
    void *out_v;           /* f32 [n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite or bad bit layout */
    int head_dim;          /* multiple of 32 in 32..256 */
    int rows;              /* >= 1 */
    int k_row_words;       /* >= ceil(sum(k_bits)/32), >= 1 (one pad word if all zero-bit) */
    int v_row_words;       /* >= ceil(sum(v_bits)/32) + 1, >= 2 (one pad word if all zero-bit) */
    int n_splits;          /* 1..256, <= rows */
    float scale;           /* finite, > 0 */
} inference_cuda_derived_k2v1_attn_args;

typedef struct inference_cuda_derived_k2v1_attn_gqa_args {
    const void *q;         /* f32 [gqa_group][head_dim] */
    const void *k_packed;  /* u32 [rows][k_row_words] */
    const void *k_inv8;    /* i8  [head_dim][head_dim] */
    const void *k_aux;     /* f32 [3 * head_dim] */
    const void *v_packed;  /* u32 [rows][v_row_words] (gain fp16 in last u32) */
    const void *v_inv8;    /* i8  [head_dim][head_dim] */
    const void *v_aux;     /* f32 [3 * head_dim] */
    void *out_m;           /* f32 [gqa_group][n_splits] */
    void *out_l;           /* f32 [gqa_group][n_splits] */
    void *out_v;           /* f32 [gqa_group][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite or bad bit layout */
    int head_dim;          /* multiple of 32 in 32..256 */
    int rows;              /* >= 1 */
    int k_row_words;       /* >= ceil(sum(k_bits)/32), >= 1 */
    int v_row_words;       /* >= ceil(sum(v_bits)/32) + 1, >= 2 */
    int n_splits;          /* 1..256, <= rows */
    int gqa_group;         /* 1..16 */
    int tile_g;            /* 4 or 8 */
    float scale;           /* finite, > 0 */
} inference_cuda_derived_k2v1_attn_gqa_args;

#ifdef __cplusplus
static_assert(alignof(inference_cuda_derived_k2v1_attn_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_args) == 112 && offsetof(inference_cuda_derived_k2v1_attn_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_args, scale) == 108,
              "inference_cuda_derived_k2v1_attn_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_attn_gqa_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_gqa_args) == 120 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, gqa_group) == 108 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, tile_g) == 112 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, scale) == 116,
              "inference_cuda_derived_k2v1_attn_gqa_args layout");
#else
_Static_assert(_Alignof(inference_cuda_derived_k2v1_attn_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_args) == 112 && offsetof(inference_cuda_derived_k2v1_attn_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_args, scale) == 108,
               "inference_cuda_derived_k2v1_attn_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_attn_gqa_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_gqa_args) == 120 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, gqa_group) == 108 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, tile_g) == 112 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, scale) == 116,
               "inference_cuda_derived_k2v1_attn_gqa_args layout");
#endif

int inference_cuda_derived_k2v1_attn_launch(
    const inference_cuda_derived_k2v1_attn_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_attn_gqa_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *args, void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_DERIVED_K2V1_ATTN_H */
