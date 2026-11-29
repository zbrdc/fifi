/* Entry of logit_mask on an explicit stream. Glue and kernel only; no allocation or sync. */
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/logit_mask.h"

namespace {

constexpr unsigned kThreads = 256u;
constexpr unsigned kMaxGridDim = 65535u;

bool aligned(const void *p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }

bool apart(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? ab <= y - x : bb <= x - y;
}

__global__ void __launch_bounds__(kThreads)
logit_mask_kernel(float *__restrict__ logits, const uint32_t *__restrict__ bitmask, size_t rows,
                  size_t vocab, size_t mask_words) {
    const size_t col_start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t col_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float neg_inf = __uint_as_float(0xff800000u);
    for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
        float *row_logits = logits + row * vocab;
        const uint32_t *row_mask = bitmask + row * mask_words;
        for (size_t col = col_start; col < vocab; col += col_stride) {
            const uint32_t word = row_mask[col >> 5];
            const unsigned bit = static_cast<unsigned>(col & 31u);
            if (((word >> bit) & 1u) == 0u) {
                row_logits[col] = neg_inf;
            }
        }
    }
}

}  // namespace

extern "C" int inference_cuda_resident_logit_mask(void *stream, float *logits,
                                                  const uint32_t *bitmask, size_t rows,
                                                  size_t vocab, size_t mask_words,
                                                  int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (stream == NULL || logits == NULL || bitmask == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (rows == 0 || vocab == 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t expected_mask_words = (vocab - 1) / 32 + 1;
        if (mask_words != expected_mask_words) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (vocab > SIZE_MAX / rows || mask_words > SIZE_MAX / rows) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t total_logits = rows * vocab;
        const size_t total_mask_words = rows * mask_words;
        if (total_logits > SIZE_MAX / sizeof(float) ||
            total_mask_words > SIZE_MAX / sizeof(uint32_t)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t logits_bytes = total_logits * sizeof(float);
        const size_t mask_bytes = total_mask_words * sizeof(uint32_t);
        if (!aligned(logits, sizeof(float)) || !aligned(bitmask, sizeof(uint32_t))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (reinterpret_cast<uintptr_t>(logits) > UINTPTR_MAX - logits_bytes ||
            reinterpret_cast<uintptr_t>(bitmask) > UINTPTR_MAX - mask_bytes) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!apart(logits, logits_bytes, bitmask, mask_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t blocks_x = (vocab - 1) / kThreads + 1;
        const unsigned grid_x =
            blocks_x > kMaxGridDim ? kMaxGridDim : static_cast<unsigned>(blocks_x);
        const unsigned grid_y = rows > kMaxGridDim ? kMaxGridDim : static_cast<unsigned>(rows);
        const dim3 grid(grid_x, grid_y, 1u);
        Failure failure;
        logit_mask_kernel<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            logits, bitmask, rows, vocab, mask_words);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
