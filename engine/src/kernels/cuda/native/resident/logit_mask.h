/*
 * Launch entry of logit_mask: one kernel that applies a packed u32 bitmask in place
 * to rows of f32 logits, setting disallowed entries to -INFINITY and leaving allowed
 * entries bit-identical.
 *
 * Bit layout matches crate::tokenizer::lazy_grammar::LogitBitmask:
 *   mask_words = (vocab + 31) / 32 (computed without overflow as (vocab - 1) / 32 + 1)
 *   for row in 0..rows, col in 0..vocab:
 *     word = bitmask[row * mask_words + (col >> 5)]
 *     allowed = ((word >> (col & 31)) & 1u) != 0u
 *     if (!allowed) logits[row * vocab + col] = -INFINITY;
 *
 * Launch-only: nothing here allocates, copies or synchronizes, so it is safe to
 * capture in a CUDA graph. Explicit non-NULL stream required.
 */
#ifndef INFERENCE_CUDA_RESIDENT_LOGIT_MASK_H
#define INFERENCE_CUDA_RESIDENT_LOGIT_MASK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Applies packed bitmask in place to rows * vocab f32 logits on stream (must not be NULL).
 * logits holds rows * vocab f32 values (4-byte aligned, modified in place).
 * bitmask holds rows * mask_words u32 words (4-byte aligned, read only, disjoint from logits).
 * rows >= 1, vocab >= 1, mask_words == (vocab - 1) / 32 + 1.
 * Returns INFERENCE_CUDA_INVALID_ARGUMENT before any CUDA call for a bad argument,
 * else the launch status. */
int inference_cuda_resident_logit_mask(void *stream, float *logits, const uint32_t *bitmask,
                                       size_t rows, size_t vocab, size_t mask_words,
                                       int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_LOGIT_MASK_H */
