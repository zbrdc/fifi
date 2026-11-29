/* Entry of gelu_ffn on an explicit stream. Glue only, like the projector adapter. */
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "quant_blocks.h"
#include "resident/gelu_ffn.h"
#include "resident/q8_1_store.cuh"

namespace {

constexpr int64_t kMatrixRowPadding = 512;
constexpr int kThreads = 256;

bool aligned(const void *p, size_t a) { return (uintptr_t)p % a == 0; }
bool apart(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? ab <= y - x : bb <= x - y;
}

__device__ __forceinline__ float gelu_gate_up(float g, float u) {
    const float cube = g * g * g;
    const float inner = 0.7978845608028654f * (g + 0.044715f * cube);
    return 0.5f * g * (1.0f + tanhf(inner)) * u;
}

__global__ void gelu_ffn_kernel(float *out, const float *gate, const float *up, long long total) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = gelu_gate_up(gate[i], up[i]);
}

template <bool RoundedQ8>
__global__ void gelu_ffn_q8_kernel(block_q8_1 *__restrict__ out, const float *__restrict__ gate,
                                   const float *__restrict__ up, int n, int64_t blocks_per_row) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = (int64_t)blockIdx.x * (kThreads / 32) + warp;
    if (b >= blocks_per_row) return;
    const int64_t row = blockIdx.y;
    const int i = (int)(b * QK8_1) + lane;
    const float xi = i < n ? gelu_gate_up(gate[row * n + i], up[row * n + i]) : 0.0f;
    store_q8_1_block_mode<RoundedQ8>(&out[row * blocks_per_row + b], xi);
}

}  // namespace

extern "C" int inference_cuda_gelu_ffn_launch(const inference_cuda_gelu_ffn_args *args,
                                              void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (args->out == NULL || args->gate == NULL || args->up == NULL)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (args->m < 1 || args->m > 65535 || args->n < 32 || args->n > 65536 ||
            args->n % 32 != 0)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!aligned(args->out, 4) || !aligned(args->gate, 4) || !aligned(args->up, 4))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const long long total = (long long)args->m * args->n;
        const size_t bytes = (size_t)total * sizeof(float);
        if (!apart(args->out, bytes, args->gate, bytes) ||
            !apart(args->out, bytes, args->up, bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const int block = 256;
        const unsigned grid = (unsigned)((total + block - 1) / block);
        Failure failure;
        gelu_ffn_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (float *)args->out, (const float *)args->gate, (const float *)args->up, total);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gelu_ffn_q8_launch_mode(const inference_cuda_gelu_ffn_args *args,
                                                      void *stream, int *out_stage,
                                                      int rounded_q8) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || (rounded_q8 != 0 && rounded_q8 != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->out == NULL || args->gate == NULL || args->up == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->m < 1 || args->m > 64 || args->n < 32 || args->n > 65536 ||
            args->n % 32 != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!aligned(args->out, 4) || !aligned(args->gate, 4) || !aligned(args->up, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int64_t ne0 = ((int64_t)args->n + kMatrixRowPadding - 1) / kMatrixRowPadding *
                            kMatrixRowPadding;
        const int64_t blocks_per_row = ne0 / QK8_1;
        const size_t in_bytes = (size_t)((int64_t)args->m * args->n) * sizeof(float);
        const size_t out_bytes =
            (size_t)(blocks_per_row * (int64_t)sizeof(block_q8_1) * args->m);
        if (!apart(args->out, out_bytes, args->gate, in_bytes) ||
            !apart(args->out, out_bytes, args->up, in_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned blocks_x =
            (unsigned)((blocks_per_row + (kThreads / 32) - 1) / (kThreads / 32));
        const dim3 grid(blocks_x, (unsigned)args->m);
        const cudaStream_t s = (cudaStream_t)stream;
        if (rounded_q8) {
            gelu_ffn_q8_kernel<true><<<grid, kThreads, 0, s>>>(
                (block_q8_1 *)args->out, (const float *)args->gate, (const float *)args->up,
                args->n, blocks_per_row);
        } else {
            gelu_ffn_q8_kernel<false><<<grid, kThreads, 0, s>>>(
                (block_q8_1 *)args->out, (const float *)args->gate, (const float *)args->up,
                args->n, blocks_per_row);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
