/* Opt-in post-RoPE / relative-attention Walsh-Hadamard KV transform and 4-bit packed KV kernels.
 * Supports head_dim = 256 (Qwen3.6 / Raon-1) and head_dim = 128 (Inkling 2).
 * Launch-only C ABI mirroring kv8_append.h; Rust mirrors live in native/resident/hadamard_kv.rs.
 */
#ifndef INFERENCE_CUDA_RESIDENT_HADAMARD_KV_H
#define INFERENCE_CUDA_RESIDENT_HADAMARD_KV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel sign_seed for kv4_pack_launch when inputs are already rotated. */
#define INFERENCE_CUDA_HADAMARD_SKIP_SEED UINT64_MAX

/* In-place orthogonal FWHT on [rows][n_head][head_dim] (head_dim in {128, 256}):
 *   inverse == 0: x -> H_d (D x)
 *   inverse == 1: x -> D (H_d x), and if proj != NULL, multiplies by sigmoid(gate)
 *                 from proj[t * ld + h * 2 * head_dim + head_dim + d]. */
typedef struct inference_cuda_hadamard_rows_args {
    void *x;
    const void *proj;
    uint64_t sign_seed;
    int rows;
    int n_head;
    int head_dim;
    int ld;
    int inverse;
    int reserved;
} inference_cuda_hadamard_rows_args;

/* Symmetric Int4G32 ([-7..7], scale = fp16(amax / 7)) append into kv8 carrier planes.
 * When sink_tokens > 0, positions abs_pos < sink_tokens use full Int8G32 ([-127..127]).
 * Decode uses pos_dev != NULL (and status != NULL); chunk uses pos_dev == NULL and host pos0. */
typedef struct inference_cuda_kv_int4_carrier_args {
    const void *k;
    const void *v;
    void *k_codes;
    void *k_scales;
    void *v_codes;
    void *v_scales;
    const void *pos_dev;
    void *status;
    int pos0;
    int rows;
    int n_kv_head;
    int head_dim;
    int cells;
    int sink_tokens;
} inference_cuda_kv_int4_carrier_args;

/* In-place post-RoPE Hadamard + asymmetric Int4G32 ([0..15], fp16 scale + fp16 min) round-trip
 * directly on Fp16 KV planes for exact full-vocab KLD comparison against Fp16/Int8/Int4_sym. */
typedef struct inference_cuda_kv_asym4_fp16_args {
    void *k_cache;
    void *v_cache;
    const void *pos_dev;
    void *status;
    uint64_t sign_seed;
    int pos0;
    int rows;
    int n_kv_head;
    int head_dim;
    int cells;
    int reserved;
} inference_cuda_kv_asym4_fp16_args;

/* Real nibble-packed Int4G32 symmetric KV append:
 *   k_packed/v_packed: uint8 [n_kv_head][cells][head_dim / 2] (two biased-8 nibbles per byte)
 *   k_scales/v_scales: fp16  [n_kv_head][cells][head_dim / 32]
 * Applies H_d (D x) before quantizing unless sign_seed == INFERENCE_CUDA_HADAMARD_SKIP_SEED. */
typedef struct inference_cuda_kv4_pack_args {
    const void *k;
    const void *v;
    void *k_packed;
    void *k_scales;
    void *v_packed;
    void *v_scales;
    uint64_t sign_seed;
    int pos0;
    int rows;
    int n_kv_head;
    int head_dim;
    int cells;
    int reserved;
} inference_cuda_kv4_pack_args;

/* Split-K direct 4-bit nibble decode attention (ungated; follow with hadamard_rows inverse+gate).
 * part: f32 [n_head][splits][2 + head_dim]. */
typedef struct inference_cuda_attn_decode_q4_args {
    const void *q;
    const void *k_packed;
    const void *k_scales;
    const void *v_packed;
    const void *v_scales;
    void *part;
    void *out;
    float scale;
    int n_head;
    int n_kv_head;
    int head_dim;
    int cells;
    int kv_len;
    int splits;
    int reserved;
} inference_cuda_attn_decode_q4_args;

#ifdef __cplusplus
static_assert(alignof(inference_cuda_hadamard_rows_args) == 8 &&
                  sizeof(inference_cuda_hadamard_rows_args) == 48 &&
                  offsetof(inference_cuda_hadamard_rows_args, sign_seed) == 16 &&
                  offsetof(inference_cuda_hadamard_rows_args, inverse) == 40,
              "inference_cuda_hadamard_rows_args layout");
static_assert(alignof(inference_cuda_kv_int4_carrier_args) == 8 &&
                  sizeof(inference_cuda_kv_int4_carrier_args) == 88 &&
                  offsetof(inference_cuda_kv_int4_carrier_args, pos_dev) == 48 &&
                  offsetof(inference_cuda_kv_int4_carrier_args, sink_tokens) == 84,
              "inference_cuda_kv_int4_carrier_args layout");
static_assert(alignof(inference_cuda_kv_asym4_fp16_args) == 8 &&
                  sizeof(inference_cuda_kv_asym4_fp16_args) == 64 &&
                  offsetof(inference_cuda_kv_asym4_fp16_args, sign_seed) == 32 &&
                  offsetof(inference_cuda_kv_asym4_fp16_args, cells) == 56,
              "inference_cuda_kv_asym4_fp16_args layout");
static_assert(alignof(inference_cuda_kv4_pack_args) == 8 &&
                  sizeof(inference_cuda_kv4_pack_args) == 80 &&
                  offsetof(inference_cuda_kv4_pack_args, sign_seed) == 48 &&
                  offsetof(inference_cuda_kv4_pack_args, cells) == 72,
              "inference_cuda_kv4_pack_args layout");
static_assert(alignof(inference_cuda_attn_decode_q4_args) == 8 &&
                  sizeof(inference_cuda_attn_decode_q4_args) == 88 &&
                  offsetof(inference_cuda_attn_decode_q4_args, out) == 48 &&
                  offsetof(inference_cuda_attn_decode_q4_args, splits) == 80,
              "inference_cuda_attn_decode_q4_args layout");
#endif

int inference_cuda_hadamard_rows_launch(const inference_cuda_hadamard_rows_args *args, void *stream,
                                        int *out_stage);
int inference_cuda_kv_int4_carrier_launch(const inference_cuda_kv_int4_carrier_args *args,
                                          void *stream, int *out_stage);
int inference_cuda_kv_asym4_fp16_launch(const inference_cuda_kv_asym4_fp16_args *args, void *stream,
                                        int *out_stage);
int inference_cuda_kv4_pack_launch(const inference_cuda_kv4_pack_args *args, void *stream,
                                   int *out_stage);
int inference_cuda_attn_decode_q4_launch(const inference_cuda_attn_decode_q4_args *args,
                                         void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif
#endif
