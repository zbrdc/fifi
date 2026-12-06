/* Opt-in shared H_128 Walsh-Hadamard + symmetric Int4G32 / Int8G32 relative-attention CUDA ABI
 * for Inkling 2 (head_dim = 128, learned relative bias, learned zero-value attention sinks,
 * per-channel sigmoid output gate).
 *
 * Preserves causal 4-tap convolution histories (transform runs post-relative_prep), learned
 * relative positional bias, learned sinks, and exact gated-attention invariance by fusing
 * inverse D_l * H_128 inside the 128-thread combine epilogue before sigmoid gating.
 */
#ifndef INFERENCE_CUDA_RESIDENT_RELATIVE_ATTENTION_H128_H
#define INFERENCE_CUDA_RESIDENT_RELATIVE_ATTENTION_H128_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Ring formats:
 *   INT8     (0): 136 B/head = int8[capacity][kv_heads][128] + fp16[capacity][kv_heads][4]
 *   INT4_SYM (1):  72 B/head = uint8[capacity][kv_heads][64] + fp16[capacity][kv_heads][4] (-47.1%) */
#define INFERENCE_CUDA_REL_H128_FMT_INT8 0
#define INFERENCE_CUDA_REL_H128_FMT_INT4_SYM 1

/* Sentinel sign_seed skipping FWHT (unrotated ablation for direct A/B comparison). */
#define INFERENCE_CUDA_REL_H128_SKIP_SEED UINT64_MAX

#define INFERENCE_CUDA_REL_H128_MAX_SPLITS 128
#define INFERENCE_CUDA_REL_H128_SPLIT_FLOATS (2 + 128)

typedef struct inference_cuda_relative_h128_args {
    float *out;
    void *keys;
    void *values;
    void *sink_keys;    /* NULL when sink_tokens == 0, else fp16[sink_tokens][kv_heads][128] */
    void *sink_values;  /* NULL when sink_tokens == 0, else fp16[sink_tokens][kv_heads][128] */
    float *split_scratch; /* [query_heads][splits][130] for split decode; NULL for tile */
    int *status;
    const float *q;
    const float *k;
    const float *v;
    const float *relative;
    const float *table;
    const float *sinks;
    const float *gates;
    const int *pos_dev; /* device pos for decode; NULL for tile */
    uint64_t sign_seed; /* 0 = plain H_128, non-zero = D_l*H_128, SKIP_SEED = identity */
    int query_heads;
    int kv_heads;
    int relative_dims;
    int relative_extent;
    int capacity;
    int kv_format;
    int sink_tokens;
    int splits;
    int first_pos;
    int rows;
} inference_cuda_relative_h128_args;

#ifdef __cplusplus
static_assert(alignof(inference_cuda_relative_h128_args) == 8 &&
                  sizeof(inference_cuda_relative_h128_args) == 168 &&
                  offsetof(inference_cuda_relative_h128_args, sign_seed) == 120 &&
                  offsetof(inference_cuda_relative_h128_args, query_heads) == 128 &&
                  offsetof(inference_cuda_relative_h128_args, rows) == 164,
              "inference_cuda_relative_h128_args ABI");
#endif

/* Split-K decode launch (rows == 1, pos_dev != NULL): rotates K/V & appends into packed ring
 * (plus optional F16 sink sidecar), rotates Q in shared memory, runs coalesced split-K relative
 * attention, and fuses inverse D_l * H_128 + sigmoid(gates) in the combine kernel. */
int inference_cuda_relative_h128_decode_launch(
    const inference_cuda_relative_h128_args *args, void *stream, int *out_stage);

/* Causal prefill tile launch (rows >= 1, pos_dev == NULL, positions first_pos..first_pos+rows). */
int inference_cuda_relative_h128_tile_launch(
    const inference_cuda_relative_h128_args *args, void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif
#endif
