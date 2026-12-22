/* Native CUDA code-domain attention reader for fitted KVQ DerivedPages (K2V1 and general
 * non-increasing bit allocations 0..=8 per component), plus multi-page/multi-split online merge.
 *
 * Uses the V-transform linearity identity:
 *   sum_r p_r * x_r[i] = (sum_r p_r) * mu_v[i]
 *     + sum_c ((u_acc[c] + off_v[c] * pg_sum) * aux_v[c]) * inv8_v[c * head_dim + i]
 * so the D x D inverse V transform runs once per split instead of once per row (248.2424x fewer
 * V-transform MACs at D=256, R=8192).
 *
 * Compiled in regular CUDA_SOURCES (NO `-use_fast_math`) for exact IEEE expf and non-finite checks.
 *
 * Any non-finite input/intermediate ORs mask 4 (`INFERENCE_CUDA_STATUS_INVALID_STEP_STATE`)
 * into `*status`.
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
    const void *k_packed;  /* u32 [n_pages][rows][k_row_words] */
    const void *k_inv8;    /* i8  [1 or n_pages][head_dim][head_dim] */
    const void *k_aux;     /* f32 [1 or n_pages][3 * head_dim] */
    const void *v_packed;  /* u32 [n_pages][rows][v_row_words] (gain fp16 in last u32) */
    const void *v_inv8;    /* i8  [1 or n_pages][head_dim][head_dim] */
    const void *v_aux;     /* f32 [1 or n_pages][3 * head_dim] */
    void *out_m;           /* f32 [n_pages][gqa_group][n_splits] */
    void *out_l;           /* f32 [n_pages][gqa_group][n_splits] */
    void *out_v;           /* f32 [n_pages][gqa_group][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite or bad bit layout */
    int head_dim;          /* multiple of 32 in 32..256 */
    int rows;              /* >= 1 */
    int k_row_words;       /* >= ceil(sum(k_bits)/32), >= 1 */
    int v_row_words;       /* >= ceil(sum(v_bits)/32) + 1, >= 2 */
    int n_splits;          /* 1..256, <= rows */
    int gqa_group;         /* 1..16 */
    int tile_g;            /* 2, 4, or 8 */
    int n_pages;           /* 1..65535 */
    int table_shared;      /* 1 = shared transform tables, 0 = per-page tables */
    float scale;           /* finite, > 0 */
} inference_cuda_derived_k2v1_attn_gqa_args;

typedef struct inference_cuda_derived_k2v1_attn_gqa_heads_args {
    const void *q;         /* f32 [n_kv_head][gqa_group][head_dim] */
    const void *k_packed;  /* u32 [n_pages][n_kv_head][rows][k_row_words] */
    const void *k_inv8;    /* i8  [n_pages][n_kv_head][head_dim][head_dim] (or [1] if n_kv_head==1 && table_shared==1) */
    const void *k_aux;     /* f32 [n_pages][n_kv_head][3 * head_dim] (or [1] if n_kv_head==1 && table_shared==1) */
    const void *v_packed;  /* u32 [n_pages][n_kv_head][rows][v_row_words] (gain fp16 in last u32) */
    const void *v_inv8;    /* i8  [n_pages][n_kv_head][head_dim][head_dim] */
    const void *v_aux;     /* f32 [n_pages][n_kv_head][3 * head_dim] */
    void *out_m;           /* f32 [n_pages][n_kv_head][gqa_group][n_splits] */
    void *out_l;           /* f32 [n_pages][n_kv_head][gqa_group][n_splits] */
    void *out_v;           /* f32 [n_pages][n_kv_head][gqa_group][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite or bad bit layout */
    int head_dim;          /* multiple of 32 in 32..256 */
    int rows;              /* >= 1 */
    int k_row_words;       /* >= ceil(sum(k_bits)/32), >= 1 (<= 32 for exact K2V1) */
    int v_row_words;       /* >= ceil(sum(v_bits)/32) + 1, >= 2 (<= 32 for exact K2V1) */
    int n_splits;          /* 1..256, <= rows */
    int gqa_group;         /* 1..16 */
    int tile_g;            /* 2, 4, or 8 */
    int n_pages;           /* 1..65535 (n_pages * n_kv_head <= 65535) */
    int table_shared;      /* 0 when n_kv_head > 1; 0 or 1 when n_kv_head == 1 */
    float scale;           /* finite, > 0 */
    int n_kv_head;         /* 1..65535 */
    int pad;               /* must be 0 */
} inference_cuda_derived_k2v1_attn_gqa_heads_args;

typedef struct inference_cuda_derived_k2v1_merge_args {
    const void *in_m;      /* f32 [n_pages][gqa_group][n_splits] */
    const void *in_l;      /* f32 [n_pages][gqa_group][n_splits] */
    const void *in_v;      /* f32 [n_pages][gqa_group][n_splits][head_dim] */
    void *out;             /* f32 [gqa_group][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite or inconsistent inputs */
    int head_dim;          /* multiple of 32 in 32..256 */
    int gqa_group;         /* 1..16 */
    int n_pages;           /* >= 1 */
    int n_splits;          /* >= 1 */
    float sink_logit;      /* finite or -INFINITY (NaN / +INFINITY rejected) */
} inference_cuda_derived_k2v1_merge_args;

typedef struct inference_cuda_derived_exact_tail_args {
    const void *q;         /* f32 [n_kv_head * gqa_group][head_dim] */
    const void *k_cache;   /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *v_cache;   /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *kv_len;    /* device i32 visible key count */
    void *out_m;           /* f32 [n_kv_head][gqa_group][n_splits] */
    void *out_l;           /* f32 [n_kv_head][gqa_group][n_splits] */
    void *out_v;           /* f32 [n_kv_head][gqa_group][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on invalid/non-finite */
    int head_dim;          /* multiple of 32 in 32..256 */
    int gqa_group;         /* 1..16 */
    int n_kv_head;         /* 1..65535 */
    int cache_rows;        /* >= 1 */
    int sink_exact;        /* >= 0 */
    int sealed_rows;       /* >= 0 (n_pages * chunk_rows; 0 selects exact-only [0..kv_len)) */
    int n_splits;          /* 1..64 */
    float scale;           /* finite, > 0 */
} inference_cuda_derived_exact_tail_args;

typedef struct inference_cuda_derived_exact_tail_ring_args {
    const void *q;         /* f32 [m_rows][n_kv_head * gqa_group][head_dim] */
    const void *k_cache;   /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *v_cache;   /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *sink_k;    /* NULL if ring_mode==0 or sink_exact==0, else fp16 [sink_exact][n_kv_head][head_dim] */
    const void *sink_v;    /* NULL if ring_mode==0 or sink_exact==0, else fp16 [sink_exact][n_kv_head][head_dim] */
    const void *kv_len;    /* device i32 when p0 == -1 (decode), NULL when p0 >= 0 (prefill) */
    void *out_m;           /* f32 [m_rows][n_kv_head][gqa_group][n_splits] */
    void *out_l;           /* f32 [m_rows][n_kv_head][gqa_group][n_splits] */
    void *out_v;           /* f32 [m_rows][n_kv_head][gqa_group][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on invalid/non-finite */
    int head_dim;          /* multiple of 32 in 32..256 */
    int gqa_group;         /* 1..16 */
    int n_kv_head;         /* 1..65535 */
    int cache_rows;        /* >= 1 */
    int sink_exact;        /* >= 0 */
    int sealed_rows;       /* >= 0 (n_pages * chunk_rows; 0 selects exact-only) */
    int n_splits;          /* 1..64 */
    int ring_mode;         /* 0 = linear, 1 = ring (tail wrapped mod cache_rows, sinks separate) */
    int p0;                /* -1 = decode (*kv_len), >= 0 = prefill (len = p0 + row + 1) */
    int m_rows;            /* 1 when p0 == -1, 1..65535 when p0 >= 0 */
    float scale;           /* finite, > 0 */
    int pad;               /* must be 0 */
} inference_cuda_derived_exact_tail_ring_args;

typedef struct inference_cuda_derived_k2v1_prefill_gqa_args {
    const void *q;         /* f32 [m_rows][n_kv_head][gqa_group][head_dim] */
    const void *k_packed;  /* u32 [n_pages][n_kv_head][rows][k_row_words] */
    const void *k_inv8;    /* i8  [n_pages][n_kv_head][head_dim][head_dim] */
    const void *k_aux;     /* f32 [n_pages][n_kv_head][3 * head_dim] */
    const void *v_packed;  /* u32 [n_pages][n_kv_head][rows][v_row_words] */
    const void *v_inv8;    /* i8  [n_pages][n_kv_head][head_dim][head_dim] */
    const void *v_aux;     /* f32 [n_pages][n_kv_head][3 * head_dim] */
    void *out_m;           /* f32 [m_rows][n_kv_head][gqa_group][n_splits] (accumulated across n_pages) */
    void *out_l;           /* f32 [m_rows][n_kv_head][gqa_group][n_splits] */
    void *out_v;           /* f32 [m_rows][n_kv_head][gqa_group][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite or bad bit layout */
    int head_dim;          /* multiple of 32 in 32..256 */
    int rows;              /* >= 1 */
    int k_row_words;       /* >= 1 (<= 32 for exact K2V1) */
    int v_row_words;       /* >= 2 (<= 32 for exact K2V1) */
    int n_splits;          /* 1..256, <= rows */
    int gqa_group;         /* 1..16 */
    int tile_g;            /* 2, 4, or 8 */
    int n_pages;           /* 1..65535 */
    int n_kv_head;         /* 1..65535 */
    int m_rows;            /* 1..65535 (m_rows * g_tiles <= 65535) */
    float scale;           /* finite, > 0 */
} inference_cuda_derived_k2v1_prefill_gqa_args;

typedef struct inference_cuda_derived_k2v1_merge_combine_rows_args {
    const void *drv_m;     /* NULL if n_pages == 0, else f32 [m_rows][n_pages][n_kv_head][gqa_group][n_splits] */
    const void *drv_l;     /* NULL if n_pages == 0, else f32 [m_rows][n_pages][n_kv_head][gqa_group][n_splits] */
    const void *drv_v;     /* NULL if n_pages == 0, else f32 [m_rows][n_pages][n_kv_head][gqa_group][n_splits][head_dim] */
    const void *ex_m;      /* f32 [m_rows][n_kv_head][gqa_group][exact_splits] */
    const void *ex_l;      /* f32 [m_rows][n_kv_head][gqa_group][exact_splits] */
    const void *ex_v;      /* f32 [m_rows][n_kv_head][gqa_group][exact_splits][head_dim] */
    const void *sinks;     /* NULL or f32 [n_kv_head][gqa_group] (shared across m_rows) */
    const void *proj;      /* NULL or f32 [m_rows][ld] */
    void *out;             /* f32 [m_rows][n_kv_head][gqa_group][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on invalid/non-finite */
    int head_dim;          /* multiple of 32 in 32..256 */
    int gqa_group;         /* 1..16 */
    int n_pages;           /* >= 0 */
    int n_splits;          /* 0 if n_pages == 0, else 1..256 */
    int exact_splits;      /* 1..64 */
    int head_base;         /* >= 0 */
    int ld;                /* >= (head_base + n_kv_head * gqa_group) * 2 * head_dim when proj != NULL */
    int n_kv_head;         /* 1..65535 */
    int m_rows;            /* 1..65535 (m_rows * n_kv_head <= 65535) */
    int pad;               /* must be 0 */
} inference_cuda_derived_k2v1_merge_combine_rows_args;

typedef struct inference_cuda_derived_k2v1_merge_combine_args {
    const void *drv_m;     /* NULL if n_pages == 0, else f32 [n_pages][gqa_group][n_splits] */
    const void *drv_l;     /* NULL if n_pages == 0, else f32 [n_pages][gqa_group][n_splits] */
    const void *drv_v;     /* NULL if n_pages == 0, else f32 [n_pages][gqa_group][n_splits][head_dim] */
    const void *ex_m;      /* f32 [gqa_group][exact_splits] (one KV head slice) */
    const void *ex_l;      /* f32 [gqa_group][exact_splits] */
    const void *ex_v;      /* f32 [gqa_group][exact_splits][head_dim] */
    const void *sinks;     /* NULL or f32 [gqa_group] (one KV head slice) */
    const void *proj;      /* NULL or f32 [ld] (full row; gate at (head_base + g)*2*D + D + d) */
    void *out;             /* f32 [gqa_group][head_dim] (one KV head slice) */
    void *status;          /* one device i32: ORs mask 4 on invalid/non-finite */
    int head_dim;          /* multiple of 32 in 32..256 */
    int gqa_group;         /* 1..16 */
    int n_pages;           /* >= 0 */
    int n_splits;          /* 0 if n_pages == 0, else 1..256 */
    int exact_splits;      /* 1..64 */
    int head_base;         /* >= 0 (kv_head * gqa_group when proj != NULL) */
    int ld;                /* >= (head_base + gqa_group) * 2 * head_dim when proj != NULL */
    int pad;               /* must be 0 */
} inference_cuda_derived_k2v1_merge_combine_args;

typedef struct inference_cuda_derived_k2v1_merge_combine_heads_args {
    const void *drv_m;     /* NULL if n_pages == 0, else f32 [n_pages][n_kv_head][gqa_group][n_splits] */
    const void *drv_l;     /* NULL if n_pages == 0, else f32 [n_pages][n_kv_head][gqa_group][n_splits] */
    const void *drv_v;     /* NULL if n_pages == 0, else f32 [n_pages][n_kv_head][gqa_group][n_splits][head_dim] */
    const void *ex_m;      /* f32 [n_kv_head][gqa_group][exact_splits] */
    const void *ex_l;      /* f32 [n_kv_head][gqa_group][exact_splits] */
    const void *ex_v;      /* f32 [n_kv_head][gqa_group][exact_splits][head_dim] */
    const void *sinks;     /* NULL or f32 [n_kv_head][gqa_group] */
    const void *proj;      /* NULL or f32 [ld] (full row; gate at (head_base + kvh*G + g)*2*D + D + d) */
    void *out;             /* f32 [n_kv_head][gqa_group][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on invalid/non-finite */
    int head_dim;          /* multiple of 32 in 32..256 */
    int gqa_group;         /* 1..16 */
    int n_pages;           /* >= 0 */
    int n_splits;          /* 0 if n_pages == 0, else 1..256 */
    int exact_splits;      /* 1..64 */
    int head_base;         /* >= 0 (0 for full layer) */
    int ld;                /* >= (head_base + n_kv_head * gqa_group) * 2 * head_dim when proj != NULL */
    int n_kv_head;         /* 1..65535 */
    int pad0;              /* must be 0 */
    int pad1;              /* must be 0 */
} inference_cuda_derived_k2v1_merge_combine_heads_args;

typedef struct inference_cuda_derived_q_gram_args {
    const void *q;         /* f32 [n_rows][n_kv_head * gqa_group * head_dim] */
    void *q_gram;          /* f64 [n_kv_head][head_dim * (head_dim + 1) / 2] (upper tri) */
    void *status;          /* one device i32: ORs mask 4 on non-finite input or invalid args */
    int n_rows;            /* >= 1 */
    int sample_cap;        /* 0 = all rows, 1..256 = evenly spaced sample */
    int n_kv_head;         /* 1..65535 */
    int gqa_group;         /* 1..16 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int zero_first;        /* 1 = overwrite q_gram instead of accumulate */
} inference_cuda_derived_q_gram_args;

typedef struct inference_cuda_derived_kv_mu_args {
    const void *kv_cache;  /* fp16 [cache_rows][n_kv_head][head_dim] */
    void *mu_out;          /* f64 [n_kv_head][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite input */
    int first_row;         /* >= 0 */
    int n_rows;            /* >= 1, <= cache_rows (first_row + n_rows <= cache_rows if ring_mode==0) */
    int cache_rows;        /* >= 1 */
    int n_kv_head;         /* 1..65535 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int ring_mode;         /* 0 = linear, 1 = wrapped mod cache_rows */
} inference_cuda_derived_kv_mu_args;

typedef struct inference_cuda_derived_kv_cov_args {
    const void *kv_cache;  /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *mu;        /* f64 [n_kv_head][head_dim] */
    void *cov_out;         /* f64 [n_kv_head][head_dim * (head_dim + 1) / 2] */
    void *status;          /* one device i32: ORs mask 4 on non-finite input */
    int first_row;         /* >= 0 */
    int n_rows;            /* >= 1, <= cache_rows (first_row + n_rows <= cache_rows if ring_mode==0) */
    int cache_rows;        /* >= 1 */
    int n_kv_head;         /* 1..65535 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int ring_mode;         /* 0 = linear, 1 = wrapped mod cache_rows */
} inference_cuda_derived_kv_cov_args;

typedef struct inference_cuda_derived_v_shape_args {
    const void *v_cache;   /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *mu;        /* f32 [n_kv_head][head_dim] */
    const void *fwd;       /* f32 [n_kv_head][head_dim][head_dim] */
    const void *gain_den;  /* f32 [n_kv_head] (> 0 finite) */
    void *shape_sq_out;    /* f64 [n_kv_head][n_splits][head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite/invalid input */
    int first_row;         /* >= 0 */
    int n_rows;            /* >= 1, <= cache_rows (first_row + n_rows <= cache_rows if ring_mode==0) */
    int cache_rows;        /* >= 1 */
    int n_kv_head;         /* 1..65535 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int n_splits;          /* 1..64, <= n_rows */
    int ring_mode;         /* 0 = linear, 1 = wrapped mod cache_rows */
    int pad;               /* must be 0 */
} inference_cuda_derived_v_shape_args;

typedef struct inference_cuda_derived_kv_pack_args {
    const void *kv_cache;  /* fp16 [cache_rows][n_kv_head][head_dim] */
    const void *mu;        /* f32 [n_kv_head][head_dim] */
    const void *fwd;       /* f32 [n_kv_head][head_dim][head_dim] */
    const void *step;      /* f32 [n_kv_head][head_dim] */
    const void *bits;      /* u8 [n_kv_head][head_dim] */
    const void *perm;      /* u16 [n_kv_head][head_dim] */
    const void *gain_den;  /* NULL if is_v == 0, else f32 [n_kv_head] */
    void *out_packed;      /* u32 [n_kv_head][n_rows][row_words] */
    void *status;          /* one device i32: ORs mask 4 on non-finite/invalid input */
    int first_row;         /* >= 0 */
    int n_rows;            /* 1..65535, <= cache_rows (first_row + n_rows <= cache_rows if ring_mode==0) */
    int cache_rows;        /* >= 1 */
    int n_kv_head;         /* 1..65535 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int row_words;         /* >= 1 (K) or >= 2 (V) */
    int is_v;              /* 0 or 1 */
    int ring_mode;         /* 0 = linear, 1 = wrapped mod cache_rows */
} inference_cuda_derived_kv_pack_args;

typedef struct inference_cuda_derived_kv_fit_cov_args {
    const void *q_gram;    /* NULL if has_q_gram == 0, else f64 [n_kv_head][D*(D+1)/2] */
    const void *mu_f64;    /* f64 [n_kv_head][head_dim] */
    const void *cov_f64;   /* f64 [n_kv_head][D*(D+1)/2] */
    void *ws_f64;          /* f64 [n_kv_head][3 * head_dim * head_dim] (L, Linv, tmp) */
    void *ws_f32;          /* f32 [n_kv_head][2 * head_dim * head_dim] (S, U_T) */
    void *mu_out;          /* f32 [n_kv_head][head_dim] */
    void *fwd_out;         /* f32 [n_kv_head][head_dim][head_dim] */
    void *inv_out;         /* f32 [n_kv_head][head_dim][head_dim] */
    void *sigma_out;       /* f32 [n_kv_head][head_dim] */
    void *gain_den_out;    /* NULL if is_v == 0, else f32 [n_kv_head] */
    void *status;          /* one device i32: ORs mask 4 on non-finite/indefinite input */
    int n_tok;             /* >= 1 */
    int n_kv_head;         /* 1..65535 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int has_q_gram;        /* 0 or 1 */
    int is_v;              /* 0 or 1 */
    float qcov_reg_eps;    /* finite, > 0 */
} inference_cuda_derived_kv_fit_cov_args;

typedef struct inference_cuda_derived_kv_finish_table_args {
    const void *mu;        /* f32 [n_kv_head][head_dim] */
    const void *inv;       /* f32 [n_kv_head][head_dim][head_dim] */
    void *sigma;           /* f32 [n_kv_head][head_dim] (overwritten when is_v == 1) */
    const void *v_shape_sq;/* NULL if is_v == 0, else f64 [n_kv_head][v_splits][head_dim] */
    void *step_out;        /* f32 [n_kv_head][head_dim] */
    void *bits_out;        /* u8 [n_kv_head][head_dim] */
    void *perm_out;        /* u16 [n_kv_head][head_dim] */
    void *inv8_out;        /* i8 [n_kv_head][head_dim][head_dim] */
    void *aux_out;         /* f32 [n_kv_head][3 * head_dim] */
    void *status;          /* one device i32: ORs mask 4 on non-finite/invalid input */
    int n_tok;             /* >= 1 */
    int n_kv_head;         /* 1..65535 */
    int head_dim;          /* multiple of 32 in 32..256 */
    int v_splits;          /* 0 if is_v == 0, else 1..64 */
    int is_v;              /* 0 or 1 */
    float avg_bits;        /* finite in 0.0..=8.0 */
    int uniform_bits;      /* 0 or 1 */
    int pad;               /* 0 */
} inference_cuda_derived_kv_finish_table_args;

#ifdef __cplusplus
static_assert(alignof(inference_cuda_derived_k2v1_attn_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_args) == 112 && offsetof(inference_cuda_derived_k2v1_attn_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_args, scale) == 108,
              "inference_cuda_derived_k2v1_attn_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_attn_gqa_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_gqa_args) == 128 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, gqa_group) == 108 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, tile_g) == 112 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, n_pages) == 116 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, table_shared) == 120 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, scale) == 124,
              "inference_cuda_derived_k2v1_attn_gqa_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_merge_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_args) == 64 && offsetof(inference_cuda_derived_k2v1_merge_args, status) == 32 && offsetof(inference_cuda_derived_k2v1_merge_args, head_dim) == 40 && offsetof(inference_cuda_derived_k2v1_merge_args, sink_logit) == 56,
              "inference_cuda_derived_k2v1_merge_args layout");
static_assert(alignof(inference_cuda_derived_exact_tail_args) == 8 && sizeof(inference_cuda_derived_exact_tail_args) == 96 && offsetof(inference_cuda_derived_exact_tail_args, status) == 56 && offsetof(inference_cuda_derived_exact_tail_args, head_dim) == 64 && offsetof(inference_cuda_derived_exact_tail_args, n_splits) == 88 && offsetof(inference_cuda_derived_exact_tail_args, scale) == 92,
              "inference_cuda_derived_exact_tail_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_merge_combine_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_combine_args) == 112 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, status) == 72 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, head_dim) == 80 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, exact_splits) == 96 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, pad) == 108,
              "inference_cuda_derived_k2v1_merge_combine_args layout");
static_assert(alignof(inference_cuda_derived_q_gram_args) == 8 && sizeof(inference_cuda_derived_q_gram_args) == 48 && offsetof(inference_cuda_derived_q_gram_args, q_gram) == 8 && offsetof(inference_cuda_derived_q_gram_args, status) == 16 && offsetof(inference_cuda_derived_q_gram_args, n_rows) == 24 && offsetof(inference_cuda_derived_q_gram_args, zero_first) == 44,
              "inference_cuda_derived_q_gram_args layout");
static_assert(alignof(inference_cuda_derived_kv_mu_args) == 8 && sizeof(inference_cuda_derived_kv_mu_args) == 48 && offsetof(inference_cuda_derived_kv_mu_args, status) == 16 && offsetof(inference_cuda_derived_kv_mu_args, first_row) == 24 && offsetof(inference_cuda_derived_kv_mu_args, ring_mode) == 44,
              "inference_cuda_derived_kv_mu_args layout");
static_assert(alignof(inference_cuda_derived_kv_cov_args) == 8 && sizeof(inference_cuda_derived_kv_cov_args) == 56 && offsetof(inference_cuda_derived_kv_cov_args, status) == 24 && offsetof(inference_cuda_derived_kv_cov_args, first_row) == 32 && offsetof(inference_cuda_derived_kv_cov_args, ring_mode) == 52,
              "inference_cuda_derived_kv_cov_args layout");
static_assert(alignof(inference_cuda_derived_v_shape_args) == 8 && sizeof(inference_cuda_derived_v_shape_args) == 80 && offsetof(inference_cuda_derived_v_shape_args, status) == 40 && offsetof(inference_cuda_derived_v_shape_args, first_row) == 48 && offsetof(inference_cuda_derived_v_shape_args, n_splits) == 68 && offsetof(inference_cuda_derived_v_shape_args, ring_mode) == 72 && offsetof(inference_cuda_derived_v_shape_args, pad) == 76,
              "inference_cuda_derived_v_shape_args layout");
static_assert(alignof(inference_cuda_derived_kv_pack_args) == 8 && sizeof(inference_cuda_derived_kv_pack_args) == 104 && offsetof(inference_cuda_derived_kv_pack_args, status) == 64 && offsetof(inference_cuda_derived_kv_pack_args, first_row) == 72 && offsetof(inference_cuda_derived_kv_pack_args, ring_mode) == 100,
              "inference_cuda_derived_kv_pack_args layout");
static_assert(alignof(inference_cuda_derived_exact_tail_ring_args) == 8 && sizeof(inference_cuda_derived_exact_tail_ring_args) == 128 && offsetof(inference_cuda_derived_exact_tail_ring_args, status) == 72 && offsetof(inference_cuda_derived_exact_tail_ring_args, ring_mode) == 108 && offsetof(inference_cuda_derived_exact_tail_ring_args, p0) == 112 && offsetof(inference_cuda_derived_exact_tail_ring_args, m_rows) == 116 && offsetof(inference_cuda_derived_exact_tail_ring_args, scale) == 120 && offsetof(inference_cuda_derived_exact_tail_ring_args, pad) == 124,
              "inference_cuda_derived_exact_tail_ring_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_prefill_gqa_args) == 8 && sizeof(inference_cuda_derived_k2v1_prefill_gqa_args) == 136 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, n_kv_head) == 120 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, m_rows) == 124 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, scale) == 128,
              "inference_cuda_derived_k2v1_prefill_gqa_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_merge_combine_rows_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_combine_rows_args) == 120 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, ld) == 104 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, n_kv_head) == 108 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, m_rows) == 112 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, pad) == 116,
              "inference_cuda_derived_k2v1_merge_combine_rows_args layout");
static_assert(alignof(inference_cuda_derived_kv_fit_cov_args) == 8 && sizeof(inference_cuda_derived_kv_fit_cov_args) == 112 && offsetof(inference_cuda_derived_kv_fit_cov_args, status) == 80 && offsetof(inference_cuda_derived_kv_fit_cov_args, n_tok) == 88 && offsetof(inference_cuda_derived_kv_fit_cov_args, qcov_reg_eps) == 108,
              "inference_cuda_derived_kv_fit_cov_args layout");
static_assert(alignof(inference_cuda_derived_kv_finish_table_args) == 8 && sizeof(inference_cuda_derived_kv_finish_table_args) == 112 && offsetof(inference_cuda_derived_kv_finish_table_args, status) == 72 && offsetof(inference_cuda_derived_kv_finish_table_args, n_tok) == 80 && offsetof(inference_cuda_derived_kv_finish_table_args, avg_bits) == 100 && offsetof(inference_cuda_derived_kv_finish_table_args, uniform_bits) == 104 && offsetof(inference_cuda_derived_kv_finish_table_args, pad) == 108,
              "inference_cuda_derived_kv_finish_table_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_attn_gqa_heads_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_gqa_heads_args) == 136 && offsetof(inference_cuda_derived_k2v1_attn_gqa_heads_args, scale) == 124 && offsetof(inference_cuda_derived_k2v1_attn_gqa_heads_args, n_kv_head) == 128 && offsetof(inference_cuda_derived_k2v1_attn_gqa_heads_args, pad) == 132,
              "inference_cuda_derived_k2v1_attn_gqa_heads_args layout");
static_assert(alignof(inference_cuda_derived_k2v1_merge_combine_heads_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_combine_heads_args) == 120 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, ld) == 104 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, n_kv_head) == 108 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, pad0) == 112 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, pad1) == 116,
              "inference_cuda_derived_k2v1_merge_combine_heads_args layout");
#else
_Static_assert(_Alignof(inference_cuda_derived_k2v1_attn_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_args) == 112 && offsetof(inference_cuda_derived_k2v1_attn_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_args, scale) == 108,
               "inference_cuda_derived_k2v1_attn_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_attn_gqa_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_gqa_args) == 128 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, head_dim) == 88 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, gqa_group) == 108 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, tile_g) == 112 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, n_pages) == 116 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, table_shared) == 120 && offsetof(inference_cuda_derived_k2v1_attn_gqa_args, scale) == 124,
               "inference_cuda_derived_k2v1_attn_gqa_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_merge_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_args) == 64 && offsetof(inference_cuda_derived_k2v1_merge_args, status) == 32 && offsetof(inference_cuda_derived_k2v1_merge_args, head_dim) == 40 && offsetof(inference_cuda_derived_k2v1_merge_args, sink_logit) == 56,
               "inference_cuda_derived_k2v1_merge_args layout");
_Static_assert(_Alignof(inference_cuda_derived_exact_tail_args) == 8 && sizeof(inference_cuda_derived_exact_tail_args) == 96 && offsetof(inference_cuda_derived_exact_tail_args, status) == 56 && offsetof(inference_cuda_derived_exact_tail_args, head_dim) == 64 && offsetof(inference_cuda_derived_exact_tail_args, n_splits) == 88 && offsetof(inference_cuda_derived_exact_tail_args, scale) == 92,
               "inference_cuda_derived_exact_tail_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_merge_combine_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_combine_args) == 112 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, status) == 72 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, head_dim) == 80 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, exact_splits) == 96 && offsetof(inference_cuda_derived_k2v1_merge_combine_args, pad) == 108,
               "inference_cuda_derived_k2v1_merge_combine_args layout");
_Static_assert(_Alignof(inference_cuda_derived_q_gram_args) == 8 && sizeof(inference_cuda_derived_q_gram_args) == 48 && offsetof(inference_cuda_derived_q_gram_args, q_gram) == 8 && offsetof(inference_cuda_derived_q_gram_args, status) == 16 && offsetof(inference_cuda_derived_q_gram_args, n_rows) == 24 && offsetof(inference_cuda_derived_q_gram_args, zero_first) == 44,
               "inference_cuda_derived_q_gram_args layout");
_Static_assert(_Alignof(inference_cuda_derived_kv_mu_args) == 8 && sizeof(inference_cuda_derived_kv_mu_args) == 48 && offsetof(inference_cuda_derived_kv_mu_args, status) == 16 && offsetof(inference_cuda_derived_kv_mu_args, first_row) == 24 && offsetof(inference_cuda_derived_kv_mu_args, ring_mode) == 44,
               "inference_cuda_derived_kv_mu_args layout");
_Static_assert(_Alignof(inference_cuda_derived_kv_cov_args) == 8 && sizeof(inference_cuda_derived_kv_cov_args) == 56 && offsetof(inference_cuda_derived_kv_cov_args, status) == 24 && offsetof(inference_cuda_derived_kv_cov_args, first_row) == 32 && offsetof(inference_cuda_derived_kv_cov_args, ring_mode) == 52,
               "inference_cuda_derived_kv_cov_args layout");
_Static_assert(_Alignof(inference_cuda_derived_v_shape_args) == 8 && sizeof(inference_cuda_derived_v_shape_args) == 80 && offsetof(inference_cuda_derived_v_shape_args, status) == 40 && offsetof(inference_cuda_derived_v_shape_args, first_row) == 48 && offsetof(inference_cuda_derived_v_shape_args, n_splits) == 68 && offsetof(inference_cuda_derived_v_shape_args, ring_mode) == 72 && offsetof(inference_cuda_derived_v_shape_args, pad) == 76,
               "inference_cuda_derived_v_shape_args layout");
_Static_assert(_Alignof(inference_cuda_derived_kv_pack_args) == 8 && sizeof(inference_cuda_derived_kv_pack_args) == 104 && offsetof(inference_cuda_derived_kv_pack_args, status) == 64 && offsetof(inference_cuda_derived_kv_pack_args, first_row) == 72 && offsetof(inference_cuda_derived_kv_pack_args, ring_mode) == 100,
               "inference_cuda_derived_kv_pack_args layout");
_Static_assert(_Alignof(inference_cuda_derived_exact_tail_ring_args) == 8 && sizeof(inference_cuda_derived_exact_tail_ring_args) == 128 && offsetof(inference_cuda_derived_exact_tail_ring_args, status) == 72 && offsetof(inference_cuda_derived_exact_tail_ring_args, ring_mode) == 108 && offsetof(inference_cuda_derived_exact_tail_ring_args, p0) == 112 && offsetof(inference_cuda_derived_exact_tail_ring_args, m_rows) == 116 && offsetof(inference_cuda_derived_exact_tail_ring_args, scale) == 120 && offsetof(inference_cuda_derived_exact_tail_ring_args, pad) == 124,
               "inference_cuda_derived_exact_tail_ring_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_prefill_gqa_args) == 8 && sizeof(inference_cuda_derived_k2v1_prefill_gqa_args) == 136 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, status) == 80 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, n_kv_head) == 120 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, m_rows) == 124 && offsetof(inference_cuda_derived_k2v1_prefill_gqa_args, scale) == 128,
               "inference_cuda_derived_k2v1_prefill_gqa_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_merge_combine_rows_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_combine_rows_args) == 120 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, ld) == 104 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, n_kv_head) == 108 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, m_rows) == 112 && offsetof(inference_cuda_derived_k2v1_merge_combine_rows_args, pad) == 116,
               "inference_cuda_derived_k2v1_merge_combine_rows_args layout");
_Static_assert(_Alignof(inference_cuda_derived_kv_fit_cov_args) == 8 && sizeof(inference_cuda_derived_kv_fit_cov_args) == 112 && offsetof(inference_cuda_derived_kv_fit_cov_args, status) == 80 && offsetof(inference_cuda_derived_kv_fit_cov_args, n_tok) == 88 && offsetof(inference_cuda_derived_kv_fit_cov_args, qcov_reg_eps) == 108,
               "inference_cuda_derived_kv_fit_cov_args layout");
_Static_assert(_Alignof(inference_cuda_derived_kv_finish_table_args) == 8 && sizeof(inference_cuda_derived_kv_finish_table_args) == 112 && offsetof(inference_cuda_derived_kv_finish_table_args, status) == 72 && offsetof(inference_cuda_derived_kv_finish_table_args, n_tok) == 80 && offsetof(inference_cuda_derived_kv_finish_table_args, avg_bits) == 100 && offsetof(inference_cuda_derived_kv_finish_table_args, uniform_bits) == 104 && offsetof(inference_cuda_derived_kv_finish_table_args, pad) == 108,
               "inference_cuda_derived_kv_finish_table_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_attn_gqa_heads_args) == 8 && sizeof(inference_cuda_derived_k2v1_attn_gqa_heads_args) == 136 && offsetof(inference_cuda_derived_k2v1_attn_gqa_heads_args, scale) == 124 && offsetof(inference_cuda_derived_k2v1_attn_gqa_heads_args, n_kv_head) == 128 && offsetof(inference_cuda_derived_k2v1_attn_gqa_heads_args, pad) == 132,
               "inference_cuda_derived_k2v1_attn_gqa_heads_args layout");
_Static_assert(_Alignof(inference_cuda_derived_k2v1_merge_combine_heads_args) == 8 && sizeof(inference_cuda_derived_k2v1_merge_combine_heads_args) == 120 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, ld) == 104 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, n_kv_head) == 108 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, pad0) == 112 && offsetof(inference_cuda_derived_k2v1_merge_combine_heads_args, pad1) == 116,
               "inference_cuda_derived_k2v1_merge_combine_heads_args layout");
#endif

int inference_cuda_derived_k2v1_attn_launch(
    const inference_cuda_derived_k2v1_attn_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_attn_gqa_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_attn_gqa_exact_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_attn_gqa_heads_launch(
    const inference_cuda_derived_k2v1_attn_gqa_heads_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_attn_gqa_heads_exact_launch(
    const inference_cuda_derived_k2v1_attn_gqa_heads_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_prefill_gqa_launch(
    const inference_cuda_derived_k2v1_prefill_gqa_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_prefill_gqa_exact_launch(
    const inference_cuda_derived_k2v1_prefill_gqa_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_merge_launch(
    const inference_cuda_derived_k2v1_merge_args *args, void *stream, int *out_stage);
int inference_cuda_derived_exact_tail_launch(
    const inference_cuda_derived_exact_tail_args *args, void *stream, int *out_stage);
int inference_cuda_derived_exact_tail_ring_launch(
    const inference_cuda_derived_exact_tail_ring_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_merge_combine_launch(
    const inference_cuda_derived_k2v1_merge_combine_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_merge_combine_heads_launch(
    const inference_cuda_derived_k2v1_merge_combine_heads_args *args, void *stream, int *out_stage);
int inference_cuda_derived_k2v1_merge_combine_rows_launch(
    const inference_cuda_derived_k2v1_merge_combine_rows_args *args, void *stream, int *out_stage);
int inference_cuda_derived_q_gram_launch(
    const inference_cuda_derived_q_gram_args *args, void *stream, int *out_stage);
int inference_cuda_derived_kv_mu_launch(
    const inference_cuda_derived_kv_mu_args *args, void *stream, int *out_stage);
int inference_cuda_derived_kv_cov_launch(
    const inference_cuda_derived_kv_cov_args *args, void *stream, int *out_stage);
int inference_cuda_derived_v_shape_launch(
    const inference_cuda_derived_v_shape_args *args, void *stream, int *out_stage);
int inference_cuda_derived_kv_pack_launch(
    const inference_cuda_derived_kv_pack_args *args, void *stream, int *out_stage);
int inference_cuda_derived_kv_fit_cov_launch(
    const inference_cuda_derived_kv_fit_cov_args *args, void *stream, int *out_stage);
int inference_cuda_derived_kv_finish_table_launch(
    const inference_cuda_derived_kv_finish_table_args *args, void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_DERIVED_K2V1_ATTN_H */
