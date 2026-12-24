/* Launch entry of attn_full_rows, the full-mask attention over f32 rows of the chunked-prefill
 * path, one header per kernel file; abi_resident.h stays closed.
 *
 * For every token row t of m, query head h of n_head and lane d of head_dim:
 *   out[t][out_off + h * head_dim + d] = g * sum_j p_j * v[j][v_off + kh * head_dim + d]
 *   g = sigmoid(gate[t][gate_off + h * gate_step + d]) when gate is not NULL, else 1
 *   kh = h / (n_head / n_kv_head)
 *   s_j = scale * sum_d q[t][q_off + h * head_dim + d] * k[j][k_off + kh * head_dim + d]
 *   p_j = exp(s_j - max_l s_l) / sum_j exp(s_j - max_l s_l)      over ALL keys j < m.
 * No key is masked: a row attends to every row of the chunk, itself included. The softmax runs
 * online (a running maximum, denominator and accumulator per head), so the rounding differs
 * from a two-pass softmax by a few ulp. IEEE expf and division (no -use_fast_math). The
 * inputs and the output are f32; nothing is rounded to a smaller type. The reduction order is
 * fixed, so a launch is deterministic for fixed inputs.
 *
 * q     f32 [m][ld_q], read only: head h at columns q_off + h * head_dim .. + head_dim.
 * gate  NULL, or f32 [m][ld_gate], read only: head h at gate_off + h * gate_step.
 * k     f32 [m][ld_k], read only: kv head kh at k_off + kh * head_dim.
 * v     f32 [m][ld_v], read only: kv head kh at v_off + kh * head_dim.
 * out   f32 [m][ld_out]: columns out_off .. out_off + n_head * head_dim written, no other byte.
 * Rules (else INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call): q, k, v, out not NULL and
 * 16-byte aligned, gate NULL or 16-byte aligned; m 1..32768; n_head 1..64; n_kv_head 1..16
 * dividing n_head, with n_head / n_kv_head in {1, 2, 4, 8, 16}; head_dim 128 or 256; scale
 * finite; q_off, gate_off, gate_step, k_off, v_off, out_off, ld_q, ld_gate, ld_k, ld_v, ld_out
 * multiples of 4; ld_q >= q_off + n_head * head_dim; ld_gate >= gate_off + (n_head - 1) *
 * gate_step + head_dim; ld_k >= k_off + n_kv_head * head_dim; ld_v >= v_off + n_kv_head *
 * head_dim; ld_out >= out_off + n_head * head_dim. A NULL gate has no extent; its gate_off,
 * gate_step and ld_gate stay bound by these rules. The out extent ((m - 1) * ld_out + out_off
 * + n_head * head_dim floats) shares no byte with a q, k or v extent ((m - 1) * ld + off +
 * heads * head_dim floats) or the gate extent ((m - 1) * ld_gate + gate_off + (n_head - 1) *
 * gate_step + head_dim floats).
 * The launch is asynchronous on stream (NULL: the default stream; the Rust wrapper always
 * passes one).
 */
#ifndef INFERENCE_CUDA_PREFILL_ATTN_FULL_ROWS_H
#define INFERENCE_CUDA_PREFILL_ATTN_FULL_ROWS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_attn_full_rows_args {
    const void *q;    /* f32 [m][ld_q], read only */
    const void *gate; /* f32 [m][ld_gate], read only, or NULL */
    const void *k;    /* f32 [m][ld_k], read only */
    const void *v;    /* f32 [m][ld_v], read only */
    void *out;        /* f32 [m][ld_out] out */
    int m;            /* 1..32768 */
    int n_head;       /* 1..64 */
    int n_kv_head;    /* 1..16, divides n_head */
    int head_dim;     /* 128 or 256 */
    int q_off;        /* multiple of 4 */
    int gate_off;     /* multiple of 4 */
    int gate_step;    /* multiple of 4: the distance between the gates of two heads */
    int k_off;        /* multiple of 4 */
    int v_off;        /* multiple of 4 */
    int out_off;      /* multiple of 4 */
    int ld_q;         /* multiple of 4, >= q_off + n_head * head_dim */
    int ld_gate;      /* multiple of 4, >= gate_off + (n_head - 1) * gate_step + head_dim */
    int ld_k;         /* multiple of 4, >= k_off + n_kv_head * head_dim */
    int ld_v;         /* multiple of 4, >= v_off + n_kv_head * head_dim */
    int ld_out;       /* multiple of 4, >= out_off + n_head * head_dim */
    float scale;      /* finite */
} inference_cuda_attn_full_rows_args;

int inference_cuda_attn_full_rows_launch(const inference_cuda_attn_full_rows_args *args,
                                         void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

/* The struct is 104 bytes: 22 fields, no padding. */
#ifdef __cplusplus
static_assert(sizeof(inference_cuda_attn_full_rows_args) == 104 &&
              offsetof(inference_cuda_attn_full_rows_args, q) == 0 &&
              offsetof(inference_cuda_attn_full_rows_args, gate) == 8 &&
              offsetof(inference_cuda_attn_full_rows_args, k) == 16 &&
              offsetof(inference_cuda_attn_full_rows_args, v) == 24 &&
              offsetof(inference_cuda_attn_full_rows_args, out) == 32 &&
              offsetof(inference_cuda_attn_full_rows_args, m) == 40 &&
              offsetof(inference_cuda_attn_full_rows_args, n_head) == 44 &&
              offsetof(inference_cuda_attn_full_rows_args, n_kv_head) == 48 &&
              offsetof(inference_cuda_attn_full_rows_args, head_dim) == 52 &&
              offsetof(inference_cuda_attn_full_rows_args, q_off) == 56 &&
              offsetof(inference_cuda_attn_full_rows_args, gate_off) == 60 &&
              offsetof(inference_cuda_attn_full_rows_args, gate_step) == 64 &&
              offsetof(inference_cuda_attn_full_rows_args, k_off) == 68 &&
              offsetof(inference_cuda_attn_full_rows_args, v_off) == 72 &&
              offsetof(inference_cuda_attn_full_rows_args, out_off) == 76 &&
              offsetof(inference_cuda_attn_full_rows_args, ld_q) == 80 &&
              offsetof(inference_cuda_attn_full_rows_args, ld_gate) == 84 &&
              offsetof(inference_cuda_attn_full_rows_args, ld_k) == 88 &&
              offsetof(inference_cuda_attn_full_rows_args, ld_v) == 92 &&
              offsetof(inference_cuda_attn_full_rows_args, ld_out) == 96 &&
              offsetof(inference_cuda_attn_full_rows_args, scale) == 100,
              "inference_cuda_attn_full_rows_args layout");
#else
_Static_assert(sizeof(inference_cuda_attn_full_rows_args) == 104 &&
                   offsetof(inference_cuda_attn_full_rows_args, q) == 0 &&
                   offsetof(inference_cuda_attn_full_rows_args, gate) == 8 &&
                   offsetof(inference_cuda_attn_full_rows_args, k) == 16 &&
                   offsetof(inference_cuda_attn_full_rows_args, v) == 24 &&
                   offsetof(inference_cuda_attn_full_rows_args, out) == 32 &&
                   offsetof(inference_cuda_attn_full_rows_args, m) == 40 &&
                   offsetof(inference_cuda_attn_full_rows_args, n_head) == 44 &&
                   offsetof(inference_cuda_attn_full_rows_args, n_kv_head) == 48 &&
                   offsetof(inference_cuda_attn_full_rows_args, head_dim) == 52 &&
                   offsetof(inference_cuda_attn_full_rows_args, q_off) == 56 &&
                   offsetof(inference_cuda_attn_full_rows_args, gate_off) == 60 &&
                   offsetof(inference_cuda_attn_full_rows_args, gate_step) == 64 &&
                   offsetof(inference_cuda_attn_full_rows_args, k_off) == 68 &&
                   offsetof(inference_cuda_attn_full_rows_args, v_off) == 72 &&
                   offsetof(inference_cuda_attn_full_rows_args, out_off) == 76 &&
                   offsetof(inference_cuda_attn_full_rows_args, ld_q) == 80 &&
                   offsetof(inference_cuda_attn_full_rows_args, ld_gate) == 84 &&
                   offsetof(inference_cuda_attn_full_rows_args, ld_k) == 88 &&
                   offsetof(inference_cuda_attn_full_rows_args, ld_v) == 92 &&
                   offsetof(inference_cuda_attn_full_rows_args, ld_out) == 96 &&
                   offsetof(inference_cuda_attn_full_rows_args, scale) == 100,
               "inference_cuda_attn_full_rows_args layout");
#endif

#endif /* INFERENCE_CUDA_PREFILL_ATTN_FULL_ROWS_H */
