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

#include <metal_simdgroup_matrix>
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

// ============================================================================
// Shared Hardware simdgroup_float8x8 FP32 MMA Dense GEMM (F16 / BF16)
// Three-tier architecture matching `gguf_matvec.metal`:
//   - 32x32x32: 4 SGs (128 threads),  9.25 KiB TG SRAM (3 TGs/core on M4 Max)
//   - 64x32x32: 4 SGs (128 threads), 13.63 KiB TG SRAM (2 TGs/core on M4 Max)
//   - 64x64x32: 8 SGs (256 threads), 18.25 KiB TG SRAM (4x2 accumulators/SG)
// Supports arbitrary m >= 2 in a single dispatch, exact non-multiple-of-32 column tails,
// arbitrary ld_x/ld_y strides, and per-row nonfinite weight detection (bad rows unwritten).
// ============================================================================

static inline void mma_load_x8(device const float *x_row, uint k_off, uint cols,
                               threadgroup float *xdst) {
  if (k_off + 8u <= cols) {
    *(threadgroup float4 *)(xdst + 0u) = float4(*(device const packed_float4 *)(x_row + k_off));
    *(threadgroup float4 *)(xdst + 4u) =
        float4(*(device const packed_float4 *)(x_row + k_off + 4u));
  } else {
    for (uint i = 0u; i < 8u; ++i) {
      xdst[i] = (k_off + i < cols) ? x_row[k_off + i] : 0.0f;
    }
  }
}

static inline void mma_widen8(device const ushort *w_row, uint k_off, uint cols,
                              threadgroup float *wdst, thread bool &bad) {
  if (k_off + 8u <= cols) {
    const ushort4 lo = ushort4(*(device const packed_ushort4 *)(w_row + k_off));
    const ushort4 hi = ushort4(*(device const packed_ushort4 *)(w_row + k_off + 4u));
    const float4 f0 = float4(as_type<float>(uint(lo.x) << 16u), as_type<float>(uint(lo.y) << 16u),
                             as_type<float>(uint(lo.z) << 16u), as_type<float>(uint(lo.w) << 16u));
    const float4 f1 = float4(as_type<float>(uint(hi.x) << 16u), as_type<float>(uint(hi.y) << 16u),
                             as_type<float>(uint(hi.z) << 16u), as_type<float>(uint(hi.w) << 16u));
    bad |= !all(isfinite(f0)) || !all(isfinite(f1));
    *(threadgroup float4 *)(wdst + 0u) = f0;
    *(threadgroup float4 *)(wdst + 4u) = f1;
  } else {
    for (uint i = 0u; i < 8u; ++i) {
      if (k_off + i < cols) {
        const float v = widen(w_row[k_off + i]);
        bad |= !isfinite(v);
        wdst[i] = v;
      } else {
        wdst[i] = 0.0f;
      }
    }
  }
}

static inline void mma_widen8(device const half *w_row, uint k_off, uint cols,
                              threadgroup float *wdst, thread bool &bad) {
  if (k_off + 8u <= cols) {
    const float4 f0 = float4(half4(*(device const packed_half4 *)(w_row + k_off)));
    const float4 f1 = float4(half4(*(device const packed_half4 *)(w_row + k_off + 4u)));
    bad |= !all(isfinite(f0)) || !all(isfinite(f1));
    *(threadgroup float4 *)(wdst + 0u) = f0;
    *(threadgroup float4 *)(wdst + 4u) = f1;
  } else {
    for (uint i = 0u; i < 8u; ++i) {
      if (k_off + i < cols) {
        const float v = widen(w_row[k_off + i]);
        bad |= !isfinite(v);
        wdst[i] = v;
      } else {
        wdst[i] = 0.0f;
      }
    }
  }
}

// 32x32x32 FP32 MMA: 4 SGs (128 threads), 2x2 grid, each SG owns 16x16.
template <typename Code>
static void dense_gemm_mma32x32_body(device const Code *w, device const float *x, device float *y,
                                     device atomic_uint *nonfinite, constant GemmParams &p,
                                     threadgroup float *smem, threadgroup uint *row_bad, uint tid,
                                     uint sg, uint2 gid) {
  const uint r_base = gid.x * 32u;
  const uint t_base = gid.y * 32u;
  if (r_base >= p.rows || t_base >= p.m) return;

  threadgroup float *x_tile = smem;              // 32 * 36 = 1152 floats
  threadgroup float *w_tile = smem + 32u * 36u;  // 32 * 36 = 1152 floats

  const uint sg_m = sg & 1u;
  const uint sg_n = sg >> 1u;
  const uint m0 = sg_m * 16u;
  const uint n0 = sg_n * 16u;

  simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint row_local = tid >> 2u;  // 0..31
  const uint sub = tid & 3u;         // 0..3 -> 8 cols
  const uint t_idx = t_base + row_local;
  const uint r_idx = r_base + row_local;
  const bool t_valid = (t_idx < p.m);
  const bool r_valid = (r_idx < p.rows);
  device const float *x_row = t_valid ? (x + size_t(t_idx) * size_t(p.ld_x)) : x;
  device const Code *w_row = r_valid ? (w + size_t(r_idx) * size_t(p.cols)) : w;
  bool bad = false;

  for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
    const uint k_off = k_base + (sub << 3u);
    threadgroup float *xdst = x_tile + row_local * 36u + (sub << 3u);
    if (t_valid) {
      mma_load_x8(x_row, k_off, p.cols, xdst);
    } else {
      *(threadgroup float4 *)(xdst + 0u) = float4(0.0f);
      *(threadgroup float4 *)(xdst + 4u) = float4(0.0f);
    }

    threadgroup float *wdst = w_tile + row_local * 36u + (sub << 3u);
    if (r_valid) {
      mma_widen8(w_row, k_off, p.cols, wdst, bad);
    } else {
      *(threadgroup float4 *)(wdst + 0u) = float4(0.0f);
      *(threadgroup float4 *)(wdst + 4u) = float4(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 A0, A1, B0, B1;
      simdgroup_load(A0, x_tile + (m0 + 0u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A1, x_tile + (m0 + 8u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(B0, w_tile + (n0 + 0u) * 36u + kk, 36u, ulong2(0, 0), true);
      simdgroup_load(B1, w_tile + (n0 + 8u) * 36u + kk, 36u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(C00, A0, B0, C00);
      simdgroup_multiply_accumulate(C01, A0, B1, C01);
      simdgroup_multiply_accumulate(C10, A1, B0, C10);
      simdgroup_multiply_accumulate(C11, A1, B1, C11);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Exact per-row nonfinite flag across the 4 threads owning `row_local`.
  uint rbad = (r_valid && bad) ? 1u : 0u;
  rbad |= simd_shuffle_xor(rbad, ushort(2));
  rbad |= simd_shuffle_xor(rbad, ushort(1));
  if (sub == 0u) {
    row_bad[row_local] = rbad;
    if (rbad != 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
  }

  // 32x32 = 1024 outputs fit in smem (2304 floats) in a single store pass.
  simdgroup_store(C00, smem + (m0 + 0u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C01, smem + (m0 + 0u) * 32u + (n0 + 8u), 32u);
  simdgroup_store(C10, smem + (m0 + 8u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C11, smem + (m0 + 8u) * 32u + (n0 + 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_valid) {
    const uint rn0 = sub * 8u;
    device float *y_row = y + size_t(t_idx) * size_t(p.ld_y) + size_t(r_base + rn0);
    threadgroup const float *src = smem + row_local * 32u + rn0;
    for (uint i = 0u; i < 8u; ++i) {
      if (r_base + rn0 + i < p.rows && row_bad[rn0 + i] == 0u) {
        y_row[i] = src[i];
      }
    }
  }
}

// 64x32x32 FP32 MMA: 4 SGs (128 threads), 2x2 grid, each SG owns 32x16 (8 accumulators).
template <typename Code>
static void dense_gemm_mma64x32_body(device const Code *w, device const float *x, device float *y,
                                     device atomic_uint *nonfinite, constant GemmParams &p,
                                     threadgroup float *smem, threadgroup uint *row_bad, uint tid,
                                     uint sg, uint2 gid) {
  const uint r_base = gid.x * 32u;
  const uint t_base = gid.y * 64u;
  if (r_base >= p.rows || t_base >= p.m) return;

  threadgroup float *x_tile = smem;              // 64 * 36 = 2304 floats
  threadgroup float *w_tile = smem + 64u * 36u;  // 32 * 36 = 1152 floats

  const uint sg_m = sg & 1u;
  const uint sg_n = sg >> 1u;
  const uint m0 = sg_m * 32u;
  const uint n0 = sg_n * 16u;

  simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint row_local = tid >> 2u;  // 0..31
  const uint sub = tid & 3u;         // 0..3 -> 8 cols
  const uint t_idx0 = t_base + row_local;
  const uint t_idx1 = t_base + 32u + row_local;
  const uint r_idx = r_base + row_local;
  const bool t_valid0 = (t_idx0 < p.m);
  const bool t_valid1 = (t_idx1 < p.m);
  const bool r_valid = (r_idx < p.rows);
  device const float *x_row0 = t_valid0 ? (x + size_t(t_idx0) * size_t(p.ld_x)) : x;
  device const float *x_row1 = t_valid1 ? (x + size_t(t_idx1) * size_t(p.ld_x)) : x;
  device const Code *w_row = r_valid ? (w + size_t(r_idx) * size_t(p.cols)) : w;
  bool bad = false;

  for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
    const uint k_off = k_base + (sub << 3u);
    threadgroup float *xdst0 = x_tile + row_local * 36u + (sub << 3u);
    if (t_valid0) {
      mma_load_x8(x_row0, k_off, p.cols, xdst0);
    } else {
      *(threadgroup float4 *)(xdst0 + 0u) = float4(0.0f);
      *(threadgroup float4 *)(xdst0 + 4u) = float4(0.0f);
    }
    threadgroup float *xdst1 = x_tile + (32u + row_local) * 36u + (sub << 3u);
    if (t_valid1) {
      mma_load_x8(x_row1, k_off, p.cols, xdst1);
    } else {
      *(threadgroup float4 *)(xdst1 + 0u) = float4(0.0f);
      *(threadgroup float4 *)(xdst1 + 4u) = float4(0.0f);
    }

    threadgroup float *wdst = w_tile + row_local * 36u + (sub << 3u);
    if (r_valid) {
      mma_widen8(w_row, k_off, p.cols, wdst, bad);
    } else {
      *(threadgroup float4 *)(wdst + 0u) = float4(0.0f);
      *(threadgroup float4 *)(wdst + 4u) = float4(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 A0, A1, A2, A3, B0, B1;
      simdgroup_load(A0, x_tile + (m0 + 0u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A1, x_tile + (m0 + 8u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A2, x_tile + (m0 + 16u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A3, x_tile + (m0 + 24u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(B0, w_tile + (n0 + 0u) * 36u + kk, 36u, ulong2(0, 0), true);
      simdgroup_load(B1, w_tile + (n0 + 8u) * 36u + kk, 36u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(C00, A0, B0, C00);
      simdgroup_multiply_accumulate(C01, A0, B1, C01);
      simdgroup_multiply_accumulate(C10, A1, B0, C10);
      simdgroup_multiply_accumulate(C11, A1, B1, C11);
      simdgroup_multiply_accumulate(C20, A2, B0, C20);
      simdgroup_multiply_accumulate(C21, A2, B1, C21);
      simdgroup_multiply_accumulate(C30, A3, B0, C30);
      simdgroup_multiply_accumulate(C31, A3, B1, C31);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint rbad = (r_valid && bad) ? 1u : 0u;
  rbad |= simd_shuffle_xor(rbad, ushort(2));
  rbad |= simd_shuffle_xor(rbad, ushort(1));
  if (sub == 0u) {
    row_bad[row_local] = rbad;
    if (rbad != 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
  }

  // 64x32 = 2048 outputs fit in smem (3456 floats) in a single store pass.
  simdgroup_store(C00, smem + (m0 + 0u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C01, smem + (m0 + 0u) * 32u + (n0 + 8u), 32u);
  simdgroup_store(C10, smem + (m0 + 8u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C11, smem + (m0 + 8u) * 32u + (n0 + 8u), 32u);
  simdgroup_store(C20, smem + (m0 + 16u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C21, smem + (m0 + 16u) * 32u + (n0 + 8u), 32u);
  simdgroup_store(C30, smem + (m0 + 24u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C31, smem + (m0 + 24u) * 32u + (n0 + 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rn0 = sub * 8u;
  if (t_valid0) {
    device float *y_row = y + size_t(t_idx0) * size_t(p.ld_y) + size_t(r_base + rn0);
    threadgroup const float *src = smem + row_local * 32u + rn0;
    for (uint i = 0u; i < 8u; ++i) {
      if (r_base + rn0 + i < p.rows && row_bad[rn0 + i] == 0u) {
        y_row[i] = src[i];
      }
    }
  }
  if (t_valid1) {
    device float *y_row = y + size_t(t_idx1) * size_t(p.ld_y) + size_t(r_base + rn0);
    threadgroup const float *src = smem + (32u + row_local) * 32u + rn0;
    for (uint i = 0u; i < 8u; ++i) {
      if (r_base + rn0 + i < p.rows && row_bad[rn0 + i] == 0u) {
        y_row[i] = src[i];
      }
    }
  }
}

// 64x64x32 FP32 MMA: 8 SGs (256 threads), 2x4 grid, each SG owns 32x16 (8 accumulators).
template <typename Code>
static void dense_gemm_mma64x64_body(device const Code *w, device const float *x, device float *y,
                                     device atomic_uint *nonfinite, constant GemmParams &p,
                                     threadgroup float *smem, threadgroup uint *row_bad, uint tid,
                                     uint sg, uint2 gid) {
  const uint r_base = gid.x * 64u;
  const uint t_base = gid.y * 64u;
  if (r_base >= p.rows || t_base >= p.m) return;

  threadgroup float *x_tile = smem;              // 64 * 36 = 2304 floats
  threadgroup float *w_tile = smem + 64u * 36u;  // 64 * 36 = 2304 floats

  const uint sg_m = sg & 1u;   // 0..1 -> 32 tokens
  const uint sg_n = sg >> 1u;  // 0..3 -> 16 rows
  const uint m0 = sg_m * 32u;
  const uint n0 = sg_n * 16u;

  simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint row_local = tid >> 2u;  // 0..63
  const uint sub = tid & 3u;         // 0..3 -> 8 cols
  const uint t_idx = t_base + row_local;
  const uint r_idx = r_base + row_local;
  const bool t_valid = (t_idx < p.m);
  const bool r_valid = (r_idx < p.rows);
  device const float *x_row = t_valid ? (x + size_t(t_idx) * size_t(p.ld_x)) : x;
  device const Code *w_row = r_valid ? (w + size_t(r_idx) * size_t(p.cols)) : w;
  bool bad = false;

  for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
    const uint k_off = k_base + (sub << 3u);
    threadgroup float *xdst = x_tile + row_local * 36u + (sub << 3u);
    if (t_valid) {
      mma_load_x8(x_row, k_off, p.cols, xdst);
    } else {
      *(threadgroup float4 *)(xdst + 0u) = float4(0.0f);
      *(threadgroup float4 *)(xdst + 4u) = float4(0.0f);
    }

    threadgroup float *wdst = w_tile + row_local * 36u + (sub << 3u);
    if (r_valid) {
      mma_widen8(w_row, k_off, p.cols, wdst, bad);
    } else {
      *(threadgroup float4 *)(wdst + 0u) = float4(0.0f);
      *(threadgroup float4 *)(wdst + 4u) = float4(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 A0, A1, A2, A3, B0, B1;
      simdgroup_load(A0, x_tile + (m0 + 0u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A1, x_tile + (m0 + 8u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A2, x_tile + (m0 + 16u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(A3, x_tile + (m0 + 24u) * 36u + kk, 36u, ulong2(0, 0), false);
      simdgroup_load(B0, w_tile + (n0 + 0u) * 36u + kk, 36u, ulong2(0, 0), true);
      simdgroup_load(B1, w_tile + (n0 + 8u) * 36u + kk, 36u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(C00, A0, B0, C00);
      simdgroup_multiply_accumulate(C01, A0, B1, C01);
      simdgroup_multiply_accumulate(C10, A1, B0, C10);
      simdgroup_multiply_accumulate(C11, A1, B1, C11);
      simdgroup_multiply_accumulate(C20, A2, B0, C20);
      simdgroup_multiply_accumulate(C21, A2, B1, C21);
      simdgroup_multiply_accumulate(C30, A3, B0, C30);
      simdgroup_multiply_accumulate(C31, A3, B1, C31);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint rbad = (r_valid && bad) ? 1u : 0u;
  rbad |= simd_shuffle_xor(rbad, ushort(2));
  rbad |= simd_shuffle_xor(rbad, ushort(1));
  if (sub == 0u) {
    row_bad[row_local] = rbad;
    if (rbad != 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
  }

  // 64x64 = 4096 outputs fit in smem (4608 floats) in a single store pass.
  simdgroup_store(C00, smem + (m0 + 0u) * 64u + (n0 + 0u), 64u);
  simdgroup_store(C01, smem + (m0 + 0u) * 64u + (n0 + 8u), 64u);
  simdgroup_store(C10, smem + (m0 + 8u) * 64u + (n0 + 0u), 64u);
  simdgroup_store(C11, smem + (m0 + 8u) * 64u + (n0 + 8u), 64u);
  simdgroup_store(C20, smem + (m0 + 16u) * 64u + (n0 + 0u), 64u);
  simdgroup_store(C21, smem + (m0 + 16u) * 64u + (n0 + 8u), 64u);
  simdgroup_store(C30, smem + (m0 + 24u) * 64u + (n0 + 0u), 64u);
  simdgroup_store(C31, smem + (m0 + 24u) * 64u + (n0 + 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_valid) {
    const uint rn0 = sub * 16u;
    device float *y_row = y + size_t(t_idx) * size_t(p.ld_y) + size_t(r_base + rn0);
    threadgroup const float *src = smem + row_local * 64u + rn0;
    for (uint i = 0u; i < 16u; ++i) {
      if (r_base + rn0 + i < p.rows && row_bad[rn0 + i] == 0u) {
        y_row[i] = src[i];
      }
    }
  }
}

#define DENSE_GEMM_MMA_KERNELS(prefix, Code)                                                     \
  kernel void dense_gemm_##prefix##_mma32x32(                                                    \
      device const Code *w [[buffer(0)]], device const float *x [[buffer(1)]],                   \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                \
      constant GemmParams &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],            \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {  \
    threadgroup float smem[32u * 36u * 2u];                                                      \
    threadgroup uint row_bad[32u];                                                               \
    dense_gemm_mma32x32_body<Code>(w, x, y, nonfinite, p, smem, row_bad, tid, sg, gid);          \
  }                                                                                              \
  kernel void dense_gemm_##prefix##_mma64x32(                                                    \
      device const Code *w [[buffer(0)]], device const float *x [[buffer(1)]],                   \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                \
      constant GemmParams &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],            \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {  \
    threadgroup float smem[(64u + 32u) * 36u];                                                   \
    threadgroup uint row_bad[32u];                                                               \
    dense_gemm_mma64x32_body<Code>(w, x, y, nonfinite, p, smem, row_bad, tid, sg, gid);          \
  }                                                                                              \
  kernel void dense_gemm_##prefix##_mma64x64(                                                    \
      device const Code *w [[buffer(0)]], device const float *x [[buffer(1)]],                   \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                \
      constant GemmParams &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],            \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {  \
    threadgroup float smem[64u * 36u * 2u];                                                      \
    threadgroup uint row_bad[64u];                                                               \
    dense_gemm_mma64x64_body<Code>(w, x, y, nonfinite, p, smem, row_bad, tid, sg, gid);          \
  }

DENSE_GEMM_MMA_KERNELS(f16, half)
DENSE_GEMM_MMA_KERNELS(bf16, ushort)
