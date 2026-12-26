/* Shared Ampere+ (sm_80+) L2 cache persistence and stream access-policy window C ABI.
 *
 * Exposes documented CUDA runtime L2 residency controls behind C linkage:
 *   - Query L2 size, max persisting carveout, and max access-policy window size.
 *   - Set/reset context-wide cudaLimitPersistingL2CacheSize (clamped to device max).
 *   - Set/clear per-stream cudaStreamAttributeAccessPolicyWindow (KV cache / GDN state pinning).
 *
 * All validation runs before the CUDA call; invalid arguments return
 * INFERENCE_CUDA_INVALID_ARGUMENT without latching TERMINAL. On pre-Ampere devices
 * (max_persist_bytes == 0 / max_window_bytes == 0) set/clear behave as safe no-ops.
 */
#ifndef INFERENCE_CUDA_RESIDENT_L2_POLICY_H
#define INFERENCE_CUDA_RESIDENT_L2_POLICY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_l2_policy_caps {
    int l2_bytes;
    int max_persist_bytes;
    int max_window_bytes;
} inference_cuda_l2_policy_caps;

/* Access-policy property codes matching CUDA cudaAccessProperty. */
#define INFERENCE_CUDA_L2_PROP_NORMAL     0
#define INFERENCE_CUDA_L2_PROP_STREAMING  1
#define INFERENCE_CUDA_L2_PROP_PERSISTING 2

int inference_cuda_l2_policy_query(inference_cuda_l2_policy_caps *out_caps, int *out_stage);

/* Clamps requested_bytes down to a 256-byte multiple <= max_persist_bytes and updates
 * cudaLimitPersistingL2CacheSize. Passing 0 resets persisting lines and sets limit to 0.
 * Passing 1..=255 returns INFERENCE_CUDA_INVALID_ARGUMENT without resetting persisting lines. */
int inference_cuda_l2_persist_set(size_t requested_bytes, size_t *out_applied_bytes,
                                  int *out_stage);

/* Resets persisting L2 cache lines and restores cudaLimitPersistingL2CacheSize to 0. */
int inference_cuda_l2_persist_reset(int *out_stage);

/* Configures cudaStreamAttributeAccessPolicyWindow on stream. The CUDA runtime handles base_ptr
 * alignment internally. Passing num_bytes == 0 clears the window and sets base_ptr to NULL
 * (input base_ptr is ignored). */
int inference_cuda_stream_l2_window_set(void *stream, const void *base_ptr, size_t num_bytes,
                                        float hit_ratio, int hit_prop, int miss_prop,
                                        int *out_stage);

/* Clears cudaStreamAttributeAccessPolicyWindow on stream (num_bytes = 0). */
int inference_cuda_stream_l2_window_clear(void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_RESIDENT_L2_POLICY_H */
