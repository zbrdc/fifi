/*
 * Launch entry of moe_heat_tally: accumulates routed expert IDs (i32[total_ids]) into
 * monotonic wrapping u32[n_expert] counters on device via atomicAdd. CUDA-Graph-capturable,
 * zero host sync, and negative/out-of-range IDs are ignored safely.
 */
#ifndef INFERENCE_CUDA_RESIDENT_MOE_HEAT_TALLY_H
#define INFERENCE_CUDA_RESIDENT_MOE_HEAT_TALLY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inference_cuda_moe_heat_tally_args {
    const void *ids;
    void *counts;
    int total_ids;
    int n_expert;
} inference_cuda_moe_heat_tally_args;

#ifdef __cplusplus
static_assert(sizeof(inference_cuda_moe_heat_tally_args) == 24 &&
                  offsetof(inference_cuda_moe_heat_tally_args, ids) == 0 &&
                  offsetof(inference_cuda_moe_heat_tally_args, counts) == 8 &&
                  offsetof(inference_cuda_moe_heat_tally_args, total_ids) == 16 &&
                  offsetof(inference_cuda_moe_heat_tally_args, n_expert) == 20,
              "layout");
#else
_Static_assert(sizeof(inference_cuda_moe_heat_tally_args) == 24 &&
                   offsetof(inference_cuda_moe_heat_tally_args, ids) == 0 &&
                   offsetof(inference_cuda_moe_heat_tally_args, counts) == 8 &&
                   offsetof(inference_cuda_moe_heat_tally_args, total_ids) == 16 &&
                   offsetof(inference_cuda_moe_heat_tally_args, n_expert) == 20,
               "layout");
#endif

int inference_cuda_moe_heat_tally_launch(const inference_cuda_moe_heat_tally_args *args,
                                         void *stream, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif
