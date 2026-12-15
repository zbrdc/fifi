/*
 * The add_rmsnorm_q8 kernel and its launch entry. The kernel restates the math of the vendored
 * add_rmsnorm_pack_k (xavier-qwen ops.cu, MIT) for the f32 norm row — the same strided sum of
 * squares, the same block reduction order, the same rsqrtf and the same expression
 * row[i] * rstd * w[i], so norm_out is byte-identical to what add_rmsnorm_pack_k writes on the
 * same input — and quantizes that normalized row to
 * block_q8_1 with the vendored quantize_q8_1 block rule in IEEE arithmetic (this TU is in the
 * warnings-into-errors group WITHOUT -use_fast_math, unlike the vendored quantize.cu object).
 * Glue only: every exported function has C linkage, takes and returns C types only, and wraps
 * its body in try/catch, like the projector adapter.
 */
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <stddef.h>
#include <stdint.h>

#include "env_switch.cuh"
#include "abi.h"
#include "device.h"
#include "resident/add_rmsnorm_q8.h"

#include "quant_blocks.h"
#include "resident/q8_1_store.cuh"

namespace {

constexpr int kThreads = 256;  // add_rmsnorm_pack_k's block size (ops.cu)
constexpr int kVec128Threads = 128;  // vectorized 16B-aligned 2048-wide block (another float order)
// The opt-in block: a quarter of the strided rounds per row, another float order.
constexpr int kWideThreads = 1024;
constexpr int kMaxWidth = 32768;
constexpr int kMaxRows = 262144;  // one block per row; far past any head or batch loop
constexpr int64_t kMatrixRowPadding = 512;  // common.cuh, the MMVQ activation padding
constexpr int64_t kQk8_1 = 32;              // QK8_1

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

/* Sum of v over the block, returned to every thread: the order of kern::block_sum (ops.cu),
 * restated here so the f32 sum of squares is bit-identical to add_rmsnorm_pack_k's. Called once
 * per kernel launch, so no leading barrier is needed before writing red[warp]. */
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float red[32];
  v = warp_sum(v);
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < (int)blockDim.x / 32 ? red[lane] : 0.f;
  return warp_sum(v);
}

  /* Vectorized float4 path for 16B-aligned n == 2048 at 128 threads (16 contiguous floats per
   * thread, 2 threads cooperating per 32-element block_q8_1 via 1 lane^1 shuffle and 4-byte
   * qs stores). Adds in another float order than 256-thread strided accumulation. */
/* Generalized vectorized float4 path for any 16B-aligned n divisible by 512 (512..=8192):
 * launches n / 16 threads (multiple of 32 = whole warps), 16 contiguous floats (4 float4) per
 * thread, and 2 threads cooperating per 32-element block_q8_1 via 1 lane^1 shuffle. */
template <bool RoundedQ8, bool WriteQ8 = true>
__global__ void add_rmsnorm_q8_f4_k(float * __restrict__ base_h,
                                    const float *base_delta,
                                    const float *w,
                                    int n,
                                    float eps,
                                    float * __restrict__ base_norm_out,
                                    block_q8_1 * __restrict__ base_y,
                                    int64_t h_stride) {
  const int64_t r = blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int base = tid * 16;
  float * __restrict__ h = base_h + r * h_stride + base;
  const float *delta = base_delta != NULL ? base_delta + r * (int64_t)n + base : NULL;
  float * __restrict__ norm_out = base_norm_out + r * (int64_t)n + base;
  const float *wp = w + base;

  float4 hv[4];
  float4 wv[4];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    hv[j] = reinterpret_cast<const float4 *>(h)[j];
    wv[j] = __ldg(&reinterpret_cast<const float4 *>(wp)[j]);
    if (delta != NULL) {
      const float4 dv = __ldg(&reinterpret_cast<const float4 *>(delta)[j]);
      hv[j].x += dv.x;
      hv[j].y += dv.y;
      hv[j].z += dv.z;
      hv[j].w += dv.w;
      reinterpret_cast<float4 *>(h)[j] = hv[j];
    }
    ss += hv[j].x * hv[j].x + hv[j].y * hv[j].y + hv[j].z * hv[j].z + hv[j].w * hv[j].w;
  }

  const float rstd = rsqrtf(block_sum(ss) / (float)n + eps);

  float x[16];
  float4 ov[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ov[j].x = (hv[j].x * rstd) * wv[j].x;
    ov[j].y = (hv[j].y * rstd) * wv[j].y;
    ov[j].z = (hv[j].z * rstd) * wv[j].z;
    ov[j].w = (hv[j].w * rstd) * wv[j].w;
    reinterpret_cast<float4 *>(norm_out)[j] = ov[j];
    x[j * 4 + 0] = ov[j].x;
    x[j * 4 + 1] = ov[j].y;
    x[j * 4 + 2] = ov[j].z;
    x[j * 4 + 3] = ov[j].w;
  }

  if constexpr (WriteQ8) {
    float amax = fabsf(x[0]);
    float sum = x[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      const float ax = fabsf(x[i]);
      amax = (isnan(amax) || isnan(ax)) ? (amax + ax) : fmaxf(amax, ax);
      sum += x[i];
    }
    const float peer_amax = __shfl_xor_sync(0xffffffffu, amax, 1);
    amax = (isnan(amax) || isnan(peer_amax)) ? (amax + peer_amax) : fmaxf(amax, peer_amax);
    block_q8_1 *blk = base_y + r * ((int64_t)n / kQk8_1) + (tid >> 1);
    uint32_t *qs32 = reinterpret_cast<uint32_t *>(blk->qs) + (tid & 1) * 4;
    if constexpr (RoundedQ8) {
      const __half d_half = __float2half(amax / 127.0f);
      const float d = __half2float(d_half);
      const float id = d != 0.0f ? (1.0f / d) : 0.0f;
      int qsum = 0;
#pragma unroll
      for (int widx = 0; widx < 4; ++widx) {
        uint32_t packed = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int q_raw = __float2int_rn(x[widx * 4 + b] * id);
          const int q_clamped = q_raw < -127 ? -127 : (q_raw > 127 ? 127 : q_raw);
          qsum += q_clamped;
          packed |= ((uint32_t)(uint8_t)(int8_t)q_clamped) << (b * 8);
        }
        qs32[widx] = packed;
      }
      qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
      if ((tid & 1) == 0) {
        blk->ds = __halves2half2(d_half, __float2half(d * (float)qsum));
      }
    } else {
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      const float d = amax / 127.0f;
      const bool zero_scale = (amax == 0.0f || d == 0.0f);
#pragma unroll
      for (int widx = 0; widx < 4; ++widx) {
        uint32_t packed = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int8_t q = zero_scale ? 0 : (int8_t)roundf(x[widx * 4 + b] / d);
          packed |= ((uint32_t)(uint8_t)q) << (b * 8);
        }
        qs32[widx] = packed;
      }
      if ((tid & 1) == 0) {
        blk->ds = make_half2(d, sum);
      }
    }
  }
}

/* The fused producer: h += delta in place (when given), the f32 normalized row into norm_out
 * (byte-identical to add_rmsnorm_pack_k's norm_out), and the block_q8_1 quantization of the same
 * values into q8, one warp per 32-value block over the padded width (the tail past n is zeros:
 * d = 0, q = 0, s = 0). One block of 256 threads per row: the grid's x dimension is the row
 * count, every block strides h (and delta), norm_out and q8 by one row, and the rows share the
 * weight — a whole per-head or per-batch norm loop collapses into one launch. With 1024
 * threads the same block code runs a quarter of the strided rounds per row: the q8 blocks are
 * independent, but the sum of squares adds in another float order, so the last bits differ. */
template <bool RoundedQ8, bool WriteQ8 = true>
__global__ void add_rmsnorm_q8_k(float *base_h, const float *base_delta, const float *w, int n,
                                 float eps, float *base_norm_out, block_q8_1 *base_y, int64_t h_stride) {
  const int64_t padded =
      ((int64_t)n + kMatrixRowPadding - 1) / kMatrixRowPadding * kMatrixRowPadding;
  const int64_t r = blockIdx.x;
  float *h = base_h + r * h_stride;
  const float *delta = base_delta != NULL ? base_delta + r * n : NULL;
  float *norm_out = base_norm_out + r * n;
  const int nwarps = (int)blockDim.x / 32;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  /* Fast bit-identical register-cached path for n == 2048 at 256 threads: overlaps cold DRAM
   * norm-weight loads (__ldg) with the residual add and block_sum, and eliminates the second
   * global load of h[i]. Since threadIdx.x + k * 256 == (warp + k * 8) * 32 + lane, Pass 2
   * consumes the exact register values produced by Pass 1 in identical order. */
  if (n == 2048 && blockDim.x == kThreads) {
    float v_reg[8];
    float w_reg[8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = (int)threadIdx.x + k * kThreads;
      float v = h[i];
      w_reg[k] = __ldg(&w[i]);
      if (delta) {
        v += __ldg(&delta[i]);
        h[i] = v;
      }
      v_reg[k] = v;
      ss += v * v;
    }
    const float rstd = rsqrtf(block_sum(ss) / 2048.0f + eps);
    if constexpr (WriteQ8) {
      block_q8_1 *y = base_y + r * (2048 / kQk8_1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int64_t b = (int64_t)warp + (int64_t)k * 8;
        const int i = (int)threadIdx.x + k * kThreads;
        const float xi = v_reg[k] * rstd * w_reg[k];
        norm_out[i] = xi;
        store_q8_1_block_mode<RoundedQ8>(&y[b], xi);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = (int)threadIdx.x + k * kThreads;
        norm_out[i] = v_reg[k] * rstd * w_reg[k];
      }
    }
    return;
  }

  /* General register-cached path for n <= 16 * blockDim.x (at most 16 iterations per thread). */
  if (n <= 16 * (int)blockDim.x) {
    float v_reg[16];
    float w_reg[16];
    float ss = 0.f;
    for (int k = 0, i = (int)threadIdx.x; i < n; ++k, i += (int)blockDim.x) {
      float v = h[i];
      w_reg[k] = __ldg(&w[i]);
      if (delta) {
        v += __ldg(&delta[i]);
        h[i] = v;
      }
      v_reg[k] = v;
      ss += v * v;
    }
    const float rstd = rsqrtf(block_sum(ss) / n + eps);
    if constexpr (WriteQ8) {
      block_q8_1 *y = base_y + r * (padded / kQk8_1);
      for (int k = 0;; ++k) {
        const int64_t b = (int64_t)warp + (int64_t)k * nwarps;
        if (b >= padded / kQk8_1) break;
        const int i = (int)(b * kQk8_1) + lane;
        const float xi = i < n ? v_reg[k] * rstd * w_reg[k] : 0.0f;
        if (i < n) norm_out[i] = xi;
        store_q8_1_block_mode<RoundedQ8>(&y[b], xi);
      }
    } else {
      for (int k = 0, i = (int)threadIdx.x; i < n; ++k, i += (int)blockDim.x) {
        norm_out[i] = v_reg[k] * rstd * w_reg[k];
      }
    }
    return;
  }

  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = h[i];
    if (delta) {
      v += delta[i];
      h[i] = v;
    }
    ss += v * v;
  }
  float rstd = rsqrtf(block_sum(ss) / n + eps);
  if constexpr (WriteQ8) {
    block_q8_1 *y = base_y + r * (padded / kQk8_1);
    for (int64_t b = warp; b < padded / kQk8_1; b += nwarps) {
      const int i = (int)(b * kQk8_1) + lane;
      const float xi = i < n ? h[i] * rstd * w[i] : 0.0f;
      if (i < n) norm_out[i] = xi;
      store_q8_1_block_mode<RoundedQ8>(&y[b], xi);
    }
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      norm_out[i] = h[i] * rstd * w[i];
    }
  }
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

struct Extent {
    const void *p;
    size_t bytes;
};

/* Single-warp float4 f32-only RMSNorm for 16B-aligned n == 256 (8 floats = 2 float4/lane,
 * zero shared memory, zero __syncthreads barriers). */
__global__ void add_rmsnorm_f32_256_f4_32_k(float * __restrict__ base_h,
                                            const float *base_delta,
                                            const float *w,
                                            float eps,
                                            float * __restrict__ base_norm_out,
                                            int64_t h_stride) {
  const int64_t r = blockIdx.x;
  const int lane = (int)threadIdx.x;
  const int base = lane * 8;
  float * __restrict__ h = base_h + r * h_stride + base;
  const float *delta = base_delta != NULL ? base_delta + r * 256 + base : NULL;
  float * __restrict__ norm_out = base_norm_out + r * 256 + base;
  const float *wp = w + base;

  float4 hv0 = reinterpret_cast<const float4 *>(h)[0];
  float4 hv1 = reinterpret_cast<const float4 *>(h)[1];
  const float4 wv0 = __ldg(&reinterpret_cast<const float4 *>(wp)[0]);
  const float4 wv1 = __ldg(&reinterpret_cast<const float4 *>(wp)[1]);
  if (delta != NULL) {
    const float4 dv0 = __ldg(&reinterpret_cast<const float4 *>(delta)[0]);
    const float4 dv1 = __ldg(&reinterpret_cast<const float4 *>(delta)[1]);
    hv0.x += dv0.x; hv0.y += dv0.y; hv0.z += dv0.z; hv0.w += dv0.w;
    hv1.x += dv1.x; hv1.y += dv1.y; hv1.z += dv1.z; hv1.w += dv1.w;
    reinterpret_cast<float4 *>(h)[0] = hv0;
    reinterpret_cast<float4 *>(h)[1] = hv1;
  }
  const float ss =
      hv0.x * hv0.x + hv0.y * hv0.y + hv0.z * hv0.z + hv0.w * hv0.w +
      hv1.x * hv1.x + hv1.y * hv1.y + hv1.z * hv1.z + hv1.w * hv1.w;
  const float rstd = rsqrtf(warp_sum(ss) / 256.0f + eps);
  const float4 ov0 = make_float4((hv0.x * rstd) * wv0.x, (hv0.y * rstd) * wv0.y,
                                 (hv0.z * rstd) * wv0.z, (hv0.w * rstd) * wv0.w);
  const float4 ov1 = make_float4((hv1.x * rstd) * wv1.x, (hv1.y * rstd) * wv1.y,
                                 (hv1.z * rstd) * wv1.z, (hv1.w * rstd) * wv1.w);
  reinterpret_cast<float4 *>(norm_out)[0] = ov0;
  reinterpret_cast<float4 *>(norm_out)[1] = ov1;
}

bool device_qualified_for_rmsnorm_vec128() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    static std::atomic<int8_t> cache[64] = {};
    if (dev < 64) {
        const int8_t cached = cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) {
            return cached > 0;
        }
    }
    int major = 0, minor = 0, integrated = 1;
    const bool queried =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess;
    if (!queried) {
        (void)cudaGetLastError();
        return false;
    }
    const bool ok = integrated == 0 && major == 8 && (minor == 6 || minor == 9);
    if (dev < 64) {
        cache[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_relaxed);
    }
    return ok;
}

bool rmsnorm_vec128_enabled() {
    // Capability-scoped tri-state resolution (`env_override.unwrap_or(qualified_default)`):
    // automatically enabled on verified discrete sm_86 / sm_89 when unset; explicit =1 opts in
    // on other CUDA devices; explicit =0/false/off or malformed value rolls back fail-safe.
    static const fifi_cuda_env::SwitchOverride env_ov = fifi_cuda_env::parse_tri_state_named(
        "FIFI_CUDA_RMSNORM_VEC128", std::getenv("FIFI_CUDA_RMSNORM_VEC128"));
    if (env_ov == fifi_cuda_env::SwitchOverride::ForceOn) return true;
    if (env_ov == fifi_cuda_env::SwitchOverride::ForceOff) return false;
    return device_qualified_for_rmsnorm_vec128();
}

template <bool RoundedQ8, bool WriteQ8 = true>
int launch_add_rmsnorm_q8(const inference_cuda_add_rmsnorm_q8_args *args, void *stream,
                          int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int n = args->n;
        const int64_t rows = args->rows;
        if (args->h == NULL || args->w == NULL || args->norm_out == NULL ||
            (WriteQ8 && args->q8 == NULL) || n < 32 || n > kMaxWidth || n % 32 != 0 ||
            !std::isfinite(args->eps) || args->eps <= 0.0f || rows < 1 || rows > kMaxRows ||
            !aligned(args->h, 4) || (args->delta != NULL && !aligned(args->delta, 4)) ||
            !aligned(args->w, 4) || !aligned(args->norm_out, 16) ||
            (WriteQ8 && !aligned(args->q8, 4)) || args->h_stride < 0 ||
            (args->h_stride != 0 && args->h_stride < n) ||
            (args->threads != 0 && args->threads != kVec128Threads &&
             args->threads != kThreads && args->threads != kWideThreads)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // The kernel writes h, norm_out and (when WriteQ8) q8 (row-strided over `rows` blocks)
        // while it reads delta (row-strided) and w (one shared row); the guard needs the byte
        // counts (pad(n, 512)/32 blocks of 36 bytes) and must not wrap.
        const int64_t padded = ((int64_t)n + kMatrixRowPadding - 1) / kMatrixRowPadding * kMatrixRowPadding;
        const int64_t row = (int64_t)n * (int64_t)sizeof(float);
        const int64_t q8_bytes = padded / kQk8_1 * (int64_t)sizeof(block_q8_1);
        const int64_t h_stride = args->h_stride == 0 ? n : args->h_stride;
        const int n_written = WriteQ8 ? 3 : 2;
        const Extent written[3] = {{args->h, (size_t)((rows - 1) * h_stride * (int64_t)sizeof(float) + row)},
                                   {args->norm_out, (size_t)(row * rows)},
                                   {args->q8, (size_t)(q8_bytes * rows)}};
        const Extent read[2] = {{args->delta, (size_t)(row * rows)}, {args->w, (size_t)row}};
        for (int i = 0; i < n_written; ++i) {
            for (int j = i + 1; j < n_written; ++j) {
                if (!apart(written[i].p, written[i].bytes, written[j].p, written[j].bytes)) {
                    return INFERENCE_CUDA_INVALID_ARGUMENT;
                }
            }
            for (int j = 0; j < 2; ++j) {
                if (read[j].p != NULL &&
                    !apart(written[i].p, written[i].bytes, read[j].p, read[j].bytes)) {
                    return INFERENCE_CUDA_INVALID_ARGUMENT;
                }
            }
        }
        const bool f4_aligned = (h_stride & 3) == 0 && aligned(args->h, 16) &&
                                (args->delta == NULL || aligned(args->delta, 16)) &&
                                aligned(args->w, 16);
        const bool vec128_on = rmsnorm_vec128_enabled();
        const bool baseline_2048 = WriteQ8 && args->threads == kVec128Threads && n == 2048;
        const bool opt_f4 = args->threads == kVec128Threads && vec128_on &&
                            n >= 512 && n <= 8192 && (n % 512) == 0;
        if (f4_aligned && (baseline_2048 || opt_f4)) {
            add_rmsnorm_q8_f4_k<RoundedQ8, WriteQ8>
                <<<dim3((unsigned)rows), dim3((unsigned)(n / 16)), 0, (cudaStream_t)stream>>>(
                    (float *)args->h, (const float *)args->delta, (const float *)args->w, n,
                    args->eps, (float *)args->norm_out, (block_q8_1 *)args->q8, h_stride);
        } else if (!WriteQ8 && args->threads == kVec128Threads && vec128_on &&
                   f4_aligned && n == 256) {
            add_rmsnorm_f32_256_f4_32_k<<<dim3((unsigned)rows), dim3(32u), 0, (cudaStream_t)stream>>>(
                (float *)args->h, (const float *)args->delta, (const float *)args->w, args->eps,
                (float *)args->norm_out, h_stride);
        } else {
            unsigned fallback_threads = (args->threads == 0) ? (unsigned)kThreads : (unsigned)args->threads;
            if (args->threads == kVec128Threads) {
                fallback_threads = (WriteQ8 && n >= 4096) ? (unsigned)kWideThreads : (unsigned)kThreads;
            }
            add_rmsnorm_q8_k<RoundedQ8, WriteQ8><<<dim3((unsigned)rows), dim3(fallback_threads), 0, (cudaStream_t)stream>>>(
                (float *)args->h, (const float *)args->delta, (const float *)args->w, n, args->eps,
                (float *)args->norm_out, (block_q8_1 *)args->q8, h_stride);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

}  // namespace

extern "C" int inference_cuda_add_rmsnorm_q8_launch(
    const inference_cuda_add_rmsnorm_q8_args *args, void *stream, int *out_stage) {
    return launch_add_rmsnorm_q8<false, true>(args, stream, out_stage);
}

extern "C" int inference_cuda_add_rmsnorm_q8_rounded_launch(
    const inference_cuda_add_rmsnorm_q8_args *args, void *stream, int *out_stage) {
    return launch_add_rmsnorm_q8<true, true>(args, stream, out_stage);
}

extern "C" int inference_cuda_add_rmsnorm_f32_launch(
    const inference_cuda_add_rmsnorm_q8_args *args, void *stream, int *out_stage) {
    return launch_add_rmsnorm_q8<false, false>(args, stream, out_stage);
}
