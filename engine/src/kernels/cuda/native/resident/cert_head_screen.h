/*
 * Launch entry of the lossless certified quantized greedy head screening kernel:
 * screens all vocabulary rows at int8 weight bandwidth using sound Cauchy-Schwarz
 * and Holder residual bounds in f64, finds the global maximum lower bound, and
 * compacts all surviving candidate vocabulary ids into cand_ids while counting
 * the full surviving set in cand_count.
 *
 * Launch-only: nothing here allocates, copies or synchronizes.
 */
#ifndef INFERENCE_CUDA_RESIDENT_CERT_HEAD_SCREEN_H
#define INFERENCE_CUDA_RESIDENT_CERT_HEAD_SCREEN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    INFERENCE_CUDA_CERT_HEAD_SCREEN_STATE_BYTES = 32,
    INFERENCE_CUDA_CERT_HEAD_SCREEN_MAX_VOCAB = 1 << 30,
    INFERENCE_CUDA_CERT_HEAD_SCREEN_MAX_HIDDEN = 1 << 24
};

/* Device state written by the launch: ordered-f64 bit encoding of the global
 * best lower bound, sound upper bounds on ||x||_2 and ||x||_1, and a non-finite
 * flag. Initialized inside the kernel; callers do not need to pre-zero it. */
typedef struct inference_cuda_cert_head_screen_state {
    unsigned long long best_lb_bits;
    double x_l2;
    double x_l1;
    uint32_t non_finite;
    uint32_t pad;
} inference_cuda_cert_head_screen_state;

typedef struct inference_cuda_cert_head_screen_args {
    const void *w_q;        /* i8 [vocab * hidden], 1-byte aligned, read */
    const void *row_scale;  /* f32 [vocab], 4-byte aligned, read */
    const void *err_l2;     /* f64 [vocab], 8-byte aligned, read */
    const void *err_linf;   /* f64 [vocab], 8-byte aligned, read */
    const void *x;          /* f32 [hidden], 4-byte aligned, read */
    void *bounds_out;       /* f64 [vocab * 2], 8-byte aligned, written: [lower[v], upper[v]] */
    void *state;            /* 32 bytes (cert_head_screen_state), 8-byte aligned, written */
    void *cand_ids;         /* u32 [max_candidates], 4-byte aligned, written */
    void *cand_count;       /* u32 [1], 4-byte aligned, written */
    size_t vocab;           /* 1..=2^30 */
    size_t hidden;          /* 1..=2^24 */
    size_t max_candidates;  /* 1..=2^30 */
} inference_cuda_cert_head_screen_args;

#ifdef __cplusplus
static_assert(sizeof(unsigned long long) == 8, "u64 width");
static_assert(
    sizeof(inference_cuda_cert_head_screen_state) == INFERENCE_CUDA_CERT_HEAD_SCREEN_STATE_BYTES &&
        offsetof(inference_cuda_cert_head_screen_state, best_lb_bits) == 0 &&
        offsetof(inference_cuda_cert_head_screen_state, x_l2) == 8 &&
        offsetof(inference_cuda_cert_head_screen_state, x_l1) == 16 &&
        offsetof(inference_cuda_cert_head_screen_state, non_finite) == 24 &&
        offsetof(inference_cuda_cert_head_screen_state, pad) == 28,
    "state layout");
static_assert(sizeof(inference_cuda_cert_head_screen_args) == 96 &&
                  offsetof(inference_cuda_cert_head_screen_args, w_q) == 0 &&
                  offsetof(inference_cuda_cert_head_screen_args, row_scale) == 8 &&
                  offsetof(inference_cuda_cert_head_screen_args, err_l2) == 16 &&
                  offsetof(inference_cuda_cert_head_screen_args, err_linf) == 24 &&
                  offsetof(inference_cuda_cert_head_screen_args, x) == 32 &&
                  offsetof(inference_cuda_cert_head_screen_args, bounds_out) == 40 &&
                  offsetof(inference_cuda_cert_head_screen_args, state) == 48 &&
                  offsetof(inference_cuda_cert_head_screen_args, cand_ids) == 56 &&
                  offsetof(inference_cuda_cert_head_screen_args, cand_count) == 64 &&
                  offsetof(inference_cuda_cert_head_screen_args, vocab) == 72 &&
                  offsetof(inference_cuda_cert_head_screen_args, hidden) == 80 &&
                  offsetof(inference_cuda_cert_head_screen_args, max_candidates) == 88,
              "args layout");
#else
_Static_assert(sizeof(unsigned long long) == 8, "u64 width");
_Static_assert(
    sizeof(inference_cuda_cert_head_screen_state) == INFERENCE_CUDA_CERT_HEAD_SCREEN_STATE_BYTES &&
        offsetof(inference_cuda_cert_head_screen_state, best_lb_bits) == 0 &&
        offsetof(inference_cuda_cert_head_screen_state, x_l2) == 8 &&
        offsetof(inference_cuda_cert_head_screen_state, x_l1) == 16 &&
        offsetof(inference_cuda_cert_head_screen_state, non_finite) == 24 &&
        offsetof(inference_cuda_cert_head_screen_state, pad) == 28,
    "state layout");
_Static_assert(sizeof(inference_cuda_cert_head_screen_args) == 96 &&
                   offsetof(inference_cuda_cert_head_screen_args, w_q) == 0 &&
                   offsetof(inference_cuda_cert_head_screen_args, row_scale) == 8 &&
                   offsetof(inference_cuda_cert_head_screen_args, err_l2) == 16 &&
                   offsetof(inference_cuda_cert_head_screen_args, err_linf) == 24 &&
                   offsetof(inference_cuda_cert_head_screen_args, x) == 32 &&
                   offsetof(inference_cuda_cert_head_screen_args, bounds_out) == 40 &&
                   offsetof(inference_cuda_cert_head_screen_args, state) == 48 &&
                   offsetof(inference_cuda_cert_head_screen_args, cand_ids) == 56 &&
                   offsetof(inference_cuda_cert_head_screen_args, cand_count) == 64 &&
                   offsetof(inference_cuda_cert_head_screen_args, vocab) == 72 &&
                   offsetof(inference_cuda_cert_head_screen_args, hidden) == 80 &&
                   offsetof(inference_cuda_cert_head_screen_args, max_candidates) == 88,
               "args layout");
#endif

/* Queues the screening stages on stream (must not be NULL). All four written
 * ranges (bounds_out, state, cand_ids, cand_count) must be mutually disjoint
 * and disjoint from every read range. Returns INFERENCE_CUDA_INVALID_ARGUMENT
 * before any CUDA call for a bad argument, else the launch status. */
int inference_cuda_cert_head_screen_launch(const inference_cuda_cert_head_screen_args *args,
                                           void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_CERT_HEAD_SCREEN_H */
