/* Shared compile-time-specialized packed KV append and disjoint-register key-parallel peak
 * split-KV decode attention kernels (`kv_packed_attn.cu`).
 *
 * Covers Phase C P1 & P2 genuine packed representations across shared attention geometries
 * (head_dim in {128, 256}, GQA group G in {4, 8, 16}) with optional orthogonal D*H_d rotation
 * (`hadamard_fwht.cuh`), leading FP16 attention-sink sidecars (`sink_tokens`), independent K/V
 * plane modes (including K8V4 symmetric and asymmetric), and shared split-KV FP32 reduction
 * (`attn_split_reduce.cuh`).
 */
#ifndef INFERENCE_CUDA_RESIDENT_KV_PACKED_ATTN_H
#define INFERENCE_CUDA_RESIDENT_KV_PACKED_ATTN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel sign_seed disabling FWHT inside kv_packed_pack / attn_packed_decode. */
#define INFERENCE_CUDA_PACKED_HADAMARD_SKIP_SEED UINT64_MAX

/* Per-plane physical packing modes (derived from authoritative family::kv_format::KvFormat). */
enum inference_cuda_kv_packed_mode {
    /* 4-bit symmetric [-7..7] biased +8, 2 nibbles/byte (`D/2` B) + fp16 scale per 32 dims. */
    INFERENCE_CUDA_KV_PACKED_INT4_SYM_G32 = 0,
    /* 4-bit symmetric [-7..7] biased +8, 2 nibbles/byte (`D/2` B) + fp16 scale per 64 dims. */
    INFERENCE_CUDA_KV_PACKED_INT4_SYM_G64 = 1,
    /* 4-bit asymmetric [0..15] (`D/2` B) + fp16 (scale, min) half2 per 32 dims. */
    INFERENCE_CUDA_KV_PACKED_INT4_ASYM_G32 = 2,
    /* 6-bit symmetric [-31..31] biased +32, 4+2 split-plane (`D/2` lo4 + `D/4` hi2) + fp16 G32. */
    INFERENCE_CUDA_KV_PACKED_INT6_SYM_G32 = 3,
    /* 5-bit symmetric [-15..15] biased +16, 4+1 split-plane (`D/2` lo4 + `D/8` hi1) + fp16 G32. */
    INFERENCE_CUDA_KV_PACKED_INT5_SYM_G32 = 4,
    /* 8-bit symmetric [-127..127] (`D` B) + fp16 scale per 32 dims (enables K8V4 pairs). */
    INFERENCE_CUDA_KV_PACKED_INT8_SYM_G32 = 5,
};

/* Per-sequence descriptor for batched pooled-window decode (`slot_table != NULL`).
 * Mirrors `inference_cuda_step_params` (`resident/step_params.h`) via `params`. */
typedef struct inference_cuda_kv_packed_slot_row {
    void *k_lo;
    void *k_hi;
    void *k_scales;
    void *v_lo;
    void *v_hi;
    void *v_scales;
    void *k_sink;
    void *v_sink;
    void *params;
    int cells;
    int _pad;
} inference_cuda_kv_packed_slot_row;

/* Pack `[rows][n_kv_head][head_dim]` F32 K and V rows into genuine packed physical planes at
 * `[base_pos .. base_pos + rows)`, where `base_pos = (pos_ptr != NULL) ? *pos_ptr : pos0`.
 * When `slot_table != NULL`, row `r` packs into `slot_table[r]` at `slot_table[r].params->pos`
 * (batched multi-sequence pooled decode window).
 * When `pos_ptr != NULL` or `slot_table != NULL`, bounds are checked on device and out-of-range
 * writes set status flags (enabling CUDA graph capture/replay without host-device sync).
 * Applies orthogonal `H_d(D x)` before quantization unless
 * `sign_seed == INFERENCE_CUDA_PACKED_HADAMARD_SKIP_SEED`. When `sink_tokens > 0`, positions
 * `abs_pos < sink_tokens` are written verbatim (in rotated basis if active) to `k_sink`/`v_sink`
 * (`fp16 [n_kv_head][sink_tokens][head_dim]`). */
typedef struct inference_cuda_kv_packed_pack_args {
    const void *k;
    const void *v;
    void *k_lo;
    void *k_hi;
    void *k_scales;
    void *v_lo;
    void *v_hi;
    void *v_scales;
    void *k_sink;
    void *v_sink;
    const void *pos_ptr;
    void *status_ptr;
    const void *slot_table;
    uint64_t sign_seed;
    int k_mode;
    int v_mode;
    int pos0;
    int rows;
    int n_kv_head;
    int head_dim;
    int cells;
    int sink_tokens;
} inference_cuda_kv_packed_pack_args;

/* Split-KV disjoint-register peak decode (`attn_packed_decode`) and WMMA Tensor Core FA2 tiled
 * causal prefill (`attn_packed_prefill`) over genuine packed K/V planes with optional fused query
 * `H_d(D q)`, optional FP16 sink sidecar, shared `attn_split_reduce.cuh` merge, optional fused
 * inverse `D(H_d o)`, optional fused Qwen/LoopStep SiLU output gate (`proj`), and optional
 * pooled multi-sequence `slot_table`.
 *
 * Pooled slot-table mode (`slot_table != NULL`, decode): row `r` reads `slot_table[r]`'s plane
 * pointers, `cells`, and `params->kv_len`.
 * Device-pointer mode (`kv_len_ptr != NULL`, CUDA graph safe): token `t` in `0..m-1` attends to
 * `(*kv_len_ptr) + t` keys (matching `attn_decode_q8.cu`).
 * Host-scalar mode (`kv_len_ptr == NULL` and `slot_table == NULL`):
 *   - `attn_packed_decode`: token `t` attends to `kv_len + t` keys.
 *   - `attn_packed_prefill`: token `t` at logical position `p0 + t` attends causally to `p0 + t + 1`
 *     keys (clamped by `kv_len`), using split-KV `part` when `part != NULL && splits > 1`.
 *   - `q_rotated`: `1` when caller already applied `H_d(D q)` to `q`; `0` to rotate on-the-fly. */
typedef struct inference_cuda_attn_packed_decode_args {
    const void *q;
    const void *k_lo;
    const void *k_hi;
    const void *k_scales;
    const void *v_lo;
    const void *v_hi;
    const void *v_scales;
    const void *k_sink;
    const void *v_sink;
    void *part;
    void *out;
    const void *kv_len_ptr;
    const void *proj;
    const void *slot_table;
    /* NULL or raw unscaled per-query-head f32 [n_head] learned attention-sink logits (4B aligned),
     * folded exactly once into softmax normalization across split reductions. Strictly distinct
     * from `sink_tokens` (`k_sink`/`v_sink` FP16 leading-token sidecars). */
    const void *learned_sinks;
    uint64_t sign_seed;
    float scale;
    int k_mode;
    int v_mode;
    int n_head;
    int n_kv_head;
    int head_dim;
    int cells;
    int kv_len;
    int splits;
    int sink_tokens;
    int apply_inverse_out;
    int m;
    int ld;
    int p0;
    int q_rotated;
    int _pad;
} inference_cuda_attn_packed_decode_args;

#ifdef __cplusplus
static_assert(alignof(inference_cuda_kv_packed_slot_row) == 8 &&
                  sizeof(inference_cuda_kv_packed_slot_row) == 80 &&
                  offsetof(inference_cuda_kv_packed_slot_row, params) == 64 &&
                  offsetof(inference_cuda_kv_packed_slot_row, cells) == 72,
              "inference_cuda_kv_packed_slot_row layout");
static_assert(alignof(inference_cuda_kv_packed_pack_args) == 8 &&
                  sizeof(inference_cuda_kv_packed_pack_args) == 144 &&
                  offsetof(inference_cuda_kv_packed_pack_args, sign_seed) == 104 &&
                  offsetof(inference_cuda_kv_packed_pack_args, sink_tokens) == 140,
              "inference_cuda_kv_packed_pack_args layout");
static_assert(alignof(inference_cuda_attn_packed_decode_args) == 8 &&
                  sizeof(inference_cuda_attn_packed_decode_args) == 192 &&
                  offsetof(inference_cuda_attn_packed_decode_args, learned_sinks) == 112 &&
                  offsetof(inference_cuda_attn_packed_decode_args, sign_seed) == 120 &&
                  offsetof(inference_cuda_attn_packed_decode_args, q_rotated) == 184,
              "inference_cuda_attn_packed_decode_args layout");
#endif

int inference_cuda_kv_packed_pack_launch(const inference_cuda_kv_packed_pack_args *args,
                                         void *stream, int *out_stage);
int inference_cuda_attn_packed_decode_launch(const inference_cuda_attn_packed_decode_args *args,
                                             void *stream, int *out_stage);
int inference_cuda_attn_packed_prefill_launch(const inference_cuda_attn_packed_decode_args *args,
                                              void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif
#endif /* INFERENCE_CUDA_RESIDENT_KV_PACKED_ATTN_H */
