/* The block_q8_1 writer shared by the fused producers (add_rmsnorm_q8, swiglu_q8, block_ops) and
 * the row quantizer (quantize_q8_1.cu): one warp quantizes one 32-value block in IEEE arithmetic
 * (d = amax / 127, q = roundf(x / d), 0 when amax is 0; or rounded fp16 scale + ties-to-even).
 * No reader in the engine uses ds.y, so both modes skip the dead sum/qsum warp reduction and store
 * +0.0h in ds.y while keeping sizeof(block_q8_1) == 36 until the SoA migration. Lane
 * `threadIdx.x % 32` holds element `lane` of the block; a value past the live width is passed as
 * 0 so padding blocks come out as zeros. */
#ifndef INFERENCE_CUDA_RESIDENT_Q8_1_STORE_CUH
#define INFERENCE_CUDA_RESIDENT_Q8_1_STORE_CUH

#ifndef QK8_1
#include "quant_blocks.h"
#endif

__device__ __forceinline__ void store_q8_1_block(block_q8_1 *y, float xi) {
  const int lane = threadIdx.x % 32;
  float amax = fabsf(xi);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  y->qs[lane] = q;
  if (lane == 0) y->ds = __halves2half2(__float2half(d), __ushort_as_half(0));
}

/* Scale-consistent block_q8_1 writer: rounds d to fp16 before quantizing q against
 * 1 / __half2float(d_half), leaving ds.y zeroed (no reader consumes ds.y). */
__device__ __forceinline__ void store_q8_1_block_rounded(block_q8_1 *y, float xi) {
  const int lane = threadIdx.x % 32;
  float amax = fabsf(xi);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  const __half d_half = __float2half(amax / 127.0f);
  const float d = __half2float(d_half);
  float id = 0.0f;
  if (lane == 0 && d != 0.0f) id = 1.0f / d;
  id = __shfl_sync(0xffffffffu, id, 0);
  const int q_raw = __float2int_rn(xi * id);
  const int q_clamped = q_raw < -127 ? -127 : (q_raw > 127 ? 127 : q_raw);
  y->qs[lane] = (int8_t)q_clamped;
  if (lane == 0) y->ds = __halves2half2(d_half, __ushort_as_half(0));
}

template <bool Rounded>
__device__ __forceinline__ void store_q8_1_block_mode(block_q8_1 *y, float xi) {
  if constexpr (Rounded) {
    store_q8_1_block_rounded(y, xi);
  } else {
    store_q8_1_block(y, xi);
  }
}

/* Shared warp-level block_q8_1 epilogue for decode attention kernels (attn_decode_q8,
 * attn_decode_gemma): writes block `(h * D) / 32 + warp_d` of row `t` when `out_q8 != nullptr`.
 * Callers validate `(n_head * D) % 512 == 0` and 4-byte alignment before launch. */
__device__ __forceinline__ void store_out_q8_warp(void *out_q8, bool rounded_q8, int t, int n_head,
                                                  int D, int h, int warp_d, float val) {
  if (out_q8 != nullptr) {
    const int width = n_head * D;
    const int blocks_per_row = (((width + 511) / 512) * 512) / 32;
    block_q8_1 *q8_row = reinterpret_cast<block_q8_1 *>(out_q8) + (size_t)t * blocks_per_row;
    block_q8_1 *dst = &q8_row[(h * D) / 32 + warp_d];
    if (rounded_q8) {
      store_q8_1_block_mode<true>(dst, val);
    } else {
      store_q8_1_block_mode<false>(dst, val);
    }
  }
}

#endif /* INFERENCE_CUDA_RESIDENT_Q8_1_STORE_CUH */
