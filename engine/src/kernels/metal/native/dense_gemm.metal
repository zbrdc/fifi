// Dense half-precision product of several rows, the prefill blocks: y[t][r] is the sum over
// the columns c of w[r][c] * x[t][c], for t below m and r below rows, every product one
// rounded multiply and add. A lane's operations for a row t are those of dense_gemv: eight
// columns a step of the vector path, the columns of a last partial step one a lane, then the
// fixed butterfly. So the bits of a row equal the bits of the one-row product.
//
// A column step of the rows stands in threadgroup memory, read once for every weight row of
// the threadgroup: eight SIMD groups (32 lanes), kRows weight rows a group, so the grid is
// rows / (8 * kRows). A row of activations past m is zeros in the tile and is never written.
// A weight that is not finite sets the flag and leaves its row unwritten for every t.
//
// The layout of GemmParams is the layout of the Rust GemmParams of resident/dense_gemm.rs.

#include <metal_stdlib>
using namespace metal;

struct GemmParams {
  uint m;
  uint rows;
  uint cols;
  uint ld_x;
  uint ld_y;
  uint vector;
};

constant constexpr uint kLanes = 32;
constant constexpr uint kGroups = 8;
constant constexpr uint kThreads = kLanes * kGroups;
// Columns in a step of the vector path, and floats in the tile of a step.
constant constexpr uint kColumns = kLanes * 8u;

// bfloat16 to float is exact: sixteen zero bits appended.
static inline float widen(ushort code) { return as_type<float>(uint(code) << 16); }

// binary16 to float is exact.
static inline float widen(half code) { return float(code); }

// Eight codes of one 16-byte load, in column order.
static inline void widen8(ushort /* tag */, uint4 packed, thread float *out) {
  const uint codes[4] = {packed.x, packed.y, packed.z, packed.w};
  for (uint i = 0; i < 4; ++i) {
    out[2 * i] = as_type<float>(codes[i] << 16);
    out[2 * i + 1] = as_type<float>(codes[i] & 0xffff0000u);
  }
}

static inline void widen8(half /* tag */, uint4 packed, thread float *out) {
  const float4 lo = float4(as_type<half4>(uint2(packed.x, packed.y)));
  const float4 hi = float4(as_type<half4>(uint2(packed.z, packed.w)));
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = lo.z;
  out[3] = lo.w;
  out[4] = hi.x;
  out[5] = hi.y;
  out[6] = hi.z;
  out[7] = hi.w;
}

// The sum of the 32 lanes, in every lane: the matvec's butterfly.
static inline float lane_sum(float v) {
  for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
    v += simd_shuffle_xor(v, ushort(mask));
  }
  return v;
}

// M is the rows of activations the tile holds, four to sixteen. Every thread of the
// threadgroup reaches both barriers of every step, whichever weight rows it owns.
template <typename Code, uint M, uint kRows>
static void dense_gemm_body(device const Code *w, device const float *x, device float *y,
                            device atomic_uint *nonfinite, constant GemmParams &p,
                            threadgroup float *tile, uint lane, uint group, uint tid, uint gid) {
  float acc[kRows][M];
  bool bad[kRows];
  for (uint k = 0; k < kRows; ++k) {
    bad[k] = false;
    for (uint t = 0; t < M; ++t) {
      acc[k][t] = 0.0f;
    }
  }
  const uint first = gid * (kGroups * kRows) + group;
  const uint wide = p.vector != 0u ? p.cols / kColumns * kColumns : 0u;
  const uint quads = kColumns / 4u;
  device const float4 *xq = reinterpret_cast<device const float4 *>(x);
  const uint ld_q = p.ld_x / 4u;
  threadgroup float4 *tileq = reinterpret_cast<threadgroup float4 *>(tile);
  for (uint base = 0; base < wide; base += kColumns) {
    // The step's columns of the M rows; a row past m is zeros.
    if (p.vector != 0u) {
      for (uint q = tid; q < M * quads; q += kThreads) {
        const uint t = q / quads;
        tileq[q] = t < p.m ? xq[size_t(t) * ld_q + base / 4u + q % quads] : float4(0.0f);
      }
    } else {
      for (uint j = tid; j < M * kColumns; j += kThreads) {
        const uint t = j / kColumns;
        tile[j] = t < p.m ? x[size_t(t) * p.ld_x + base + j % kColumns] : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.vector != 0u) {
      // The step's codes of the group's rows are widened first, then a row of activations is
      // loaded once for all of them and the chain of eight is written out. A load from the tile
      // is the kernel's largest cost, and the written-out chain keeps the one-row product's
      // order of operations, so its bits.
      float values[kRows][8];
      for (uint k = 0; k < kRows; ++k) {
        if (first + k * kGroups >= p.rows) continue;
        device const uint4 *wv =
            reinterpret_cast<device const uint4 *>(w + size_t(first + k * kGroups) * p.cols);
        widen8(Code(0), wv[base / 8u + lane], values[k]);
        for (uint i = 0; i < 8; ++i) {
          bad[k] |= !isfinite(values[k][i]);
        }
      }
      for (uint t = 0; t < M; ++t) {
        threadgroup const float *xv = tile + t * kColumns + lane * 8u;
        const float x0 = xv[0];
        const float x1 = xv[1];
        const float x2 = xv[2];
        const float x3 = xv[3];
        const float x4 = xv[4];
        const float x5 = xv[5];
        const float x6 = xv[6];
        const float x7 = xv[7];
        for (uint k = 0; k < kRows; ++k) {
          if (first + k * kGroups >= p.rows) continue;
          float a = acc[k][t];
          a = fma(values[k][0], x0, a);
          a = fma(values[k][1], x1, a);
          a = fma(values[k][2], x2, a);
          a = fma(values[k][3], x3, a);
          a = fma(values[k][4], x4, a);
          a = fma(values[k][5], x5, a);
          a = fma(values[k][6], x6, a);
          a = fma(values[k][7], x7, a);
          acc[k][t] = a;
        }
      }
    } else {
      for (uint k = 0; k < kRows; ++k) {
        const uint row = first + k * kGroups;
        if (row >= p.rows) continue;
        device const Code *wrow = w + size_t(row) * p.cols;
        for (uint c = base + lane; c < base + kColumns; c += kLanes) {
          const float value = widen(wrow[c]);
          bad[k] |= !isfinite(value);
          for (uint t = 0; t < M; ++t) {
            acc[k][t] = fma(value, tile[t * kColumns + c - base], acc[k][t]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // The columns of a last partial step, one a lane, read from device memory.
  for (uint k = 0; k < kRows; ++k) {
    const uint row = first + k * kGroups;
    if (row >= p.rows) continue;
    device const Code *wrow = w + size_t(row) * p.cols;
    for (uint c = wide + lane; c < p.cols; c += kLanes) {
      const float value = widen(wrow[c]);
      bad[k] |= !isfinite(value);
      for (uint t = 0; t < M; ++t) {
        if (t < p.m) {
          acc[k][t] = fma(value, x[size_t(t) * p.ld_x + c], acc[k][t]);
        }
      }
    }
  }
  for (uint k = 0; k < kRows; ++k) {
    bad[k] = simd_any(bad[k]);
    for (uint t = 0; t < M; ++t) {
      acc[k][t] = lane_sum(acc[k][t]);
    }
  }
  if (lane != 0u) return;
  for (uint k = 0; k < kRows; ++k) {
    const uint row = first + k * kGroups;
    if (row >= p.rows) continue;
    if (bad[k]) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
      continue;
    }
    for (uint t = 0; t < M; ++t) {
      if (t < p.m) {
        y[size_t(t) * p.ld_y + row] = acc[k][t];
      }
    }
  }
}

#define DENSE_GEMM_KERNEL(suffix, Code, M, kRows)                                      \
  kernel void dense_gemm_##suffix(                                                     \
      device const Code *w [[buffer(0)]], device const float *x [[buffer(1)]],         \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],      \
      constant GemmParams &p [[buffer(4)]],                                            \
      [[threadgroup(0)]] threadgroup float tile[M * kColumns],                         \
      uint lane [[thread_index_in_simdgroup]],                                         \
      uint group [[simdgroup_index_in_threadgroup]],                                   \
      uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) { \
    dense_gemm_body<Code, M, kRows>(w, x, y, nonfinite, p, tile, lane, group, tid, gid); \
  }

DENSE_GEMM_KERNEL(f16_m4_r1, half, 4, 1)
DENSE_GEMM_KERNEL(f16_m4_r2, half, 4, 2)
DENSE_GEMM_KERNEL(f16_m4_r4, half, 4, 4)
DENSE_GEMM_KERNEL(f16_m8_r1, half, 8, 1)
DENSE_GEMM_KERNEL(f16_m8_r2, half, 8, 2)
DENSE_GEMM_KERNEL(f16_m8_r4, half, 8, 4)
DENSE_GEMM_KERNEL(f16_m16_r1, half, 16, 1)
DENSE_GEMM_KERNEL(f16_m16_r2, half, 16, 2)
DENSE_GEMM_KERNEL(f16_m16_r4, half, 16, 4)
DENSE_GEMM_KERNEL(bf16_m4_r1, ushort, 4, 1)
DENSE_GEMM_KERNEL(bf16_m4_r2, ushort, 4, 2)
DENSE_GEMM_KERNEL(bf16_m4_r4, ushort, 4, 4)
DENSE_GEMM_KERNEL(bf16_m8_r1, ushort, 8, 1)
DENSE_GEMM_KERNEL(bf16_m8_r2, ushort, 8, 2)
DENSE_GEMM_KERNEL(bf16_m8_r4, ushort, 8, 4)
DENSE_GEMM_KERNEL(bf16_m16_r1, ushort, 16, 1)
DENSE_GEMM_KERNEL(bf16_m16_r2, ushort, 16, 2)
DENSE_GEMM_KERNEL(bf16_m16_r4, ushort, 16, 4)
