// Native GGUF quantized dense and routed-expert matvec/GEMM kernels over f32 activations.
//
// Supports seven GGUF block formats without an intermediate q8_1 activation quantize pass:
//   - Q8_0  (32 vals,  34 bytes/block)
//   - Q4_0  (32 vals,  18 bytes/block)
//   - Q5_0  (32 vals,  22 bytes/block)
//   - MXFP4 (32 vals,  17 bytes/block)
//   - Q4_K  (256 vals, 144 bytes/block)
//   - Q5_K  (256 vals, 176 bytes/block)
//   - Q6_K  (256 vals, 210 bytes/block)
//
// Single-row decode (`gguf_matvec_*`) uses one SIMD group (32 lanes) per weight row. Small-batch
// decode (`gguf_matvec_m{2,3,4}_*`) stages a BM x 512 activation tile in threadgroup memory and
// uses vectorized `accum_tile_vec` matching `Vec1` FMA order. Multi-row prefill
// (`gguf_gemm{4,8,16}_*`) caches a BM x 256 activation tile in threadgroup memory and decodes each
// quantized weight block once across all BM rows in exact single-row FMA order, cutting weight
// bandwidth by up to 16x while preserving bit-exact parity with m=1 decode.
// Non-finite block scales set the frame's nonfinite flag and leave the row unwritten. Out-of-range
// expert ids (< 0 or >= n_expert) write quiet NaN 0x7fc00000 without touching w_stack.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

struct GgufDenseParams {
  uint m;
  uint rows;
  uint cols;
  uint ld_x;
  uint ld_y;
  uint row_bytes;
};

struct GgufExpertParams {
  uint rows;
  uint cols;
  uint n_expert;
  uint n_used;
  uint y_slot_stride;
  uint x_per_slot;
  uint row_bytes;
  uint _pad;
};

struct GgufMoeGroupParams {
  uint n_tokens;
  uint top_k;
  uint n_expert;
  uint max_tiles;
};

struct GgufGroupedExpertParams {
  uint rows;
  uint cols;
  uint n_expert;
  uint y_slot_stride;
  uint y_col_off;
  uint x_per_slot;
  uint row_bytes;
  uint max_tiles;
};

constant constexpr uint kLanes = 32u;
constant constexpr uint kGroups = 8u;
constant constexpr uint kTileCols = 256u;
constant constexpr uint kSmallTileCols = 512u;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;

static inline float rd_half(device const uchar *p) {
  const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
  return float(as_type<half>(bits));
}

static inline uint rd_u32(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

// Doubled E2M1 integer lookup table matching GGML KVALUES_FP4 and weights/gguf_dequant.rs::mxfp4.
constant constexpr float kMxfp4Values[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

// Exact power-of-two inverse of the 2^24 boost used for subnormal/near-subnormal UE8M0 scales (e < 32).
constant constexpr float kMxfp4SubInvBoost = 5.9604644775390625e-8f; // 2^-24

static inline void scale_min_k4(device const uchar *scales, uint g, thread uint &sc,
                                thread uint &mn) {
  if (g < 4u) {
    sc = uint(scales[g]) & 63u;
    mn = uint(scales[g + 4u]) & 63u;
  } else {
    sc = (uint(scales[g + 4u]) & 0x0Fu) | ((uint(scales[g - 4u]) >> 6u) << 4u);
    mn = (uint(scales[g + 4u]) >> 4u) | ((uint(scales[g]) >> 6u) << 4u);
  }
}

static inline void scale_min_k4_vec(uint s0, uint s1, uint s2, uint g, thread uint &sc,
                                    thread uint &mn) {
  if (g < 4u) {
    const uint sh = 8u * g;
    sc = (s0 >> sh) & 63u;
    mn = (s1 >> sh) & 63u;
  } else {
    const uint sh = 8u * (g - 4u);
    const uint b0 = (s0 >> sh) & 0xFFu;
    const uint b1 = (s1 >> sh) & 0xFFu;
    const uint b2 = (s2 >> sh) & 0xFFu;
    sc = (b2 & 0x0Fu) | ((b0 >> 6u) << 4u);
    mn = (b2 >> 4u) | ((b1 >> 6u) << 4u);
  }
}

struct DotQ80 {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 32u;
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 34u;
      const float d = rd_half(blk);
      bad |= !isfinite(d);
      const float q = float(as_type<char>(blk[2u + lane]));
      acc = fma(d * q, xrow[b * 32u + lane], acc);
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint q_off = (lane & 7u) * 4u;
    for (uint b = blk_in_step; b < n_blocks; b += 4u) {
      const float4 xv = float4(*(device const packed_float4 *)(xrow + b * 32u + q_off));
      const size_t blk_off = size_t(b) * 34u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const float d = float(*(device const half *)blk);
        bad[r] |= !isfinite(d);
        const ushort2 q16 = ushort2(*(device const packed_ushort2 *)(blk + 2u + q_off));
        const char4 q4 = as_type<char4>(q16);
        float s = float(q4.w) * xv.w;
        s = fma(float(q4.z), xv.z, s);
        s = fma(float(q4.y), xv.y, s);
        s = fma(float(q4.x), xv.x, s);
        acc[r] = fma(d, s, acc[r]);
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint q_off = (lane & 7u) * 4u;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 34u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const ushort2 q16 = ushort2(*(device const packed_ushort2 *)(blk + 2u + q_off));
      const char4 q4 = as_type<char4>(q16);
      const uint x_col = sb * 32u + q_off;
      for (uint t = 0u; t < BM; ++t) {
        const float4 xv =
            float4(*(threadgroup const packed_float4 *)(x_tile + t * TILE_COLS + x_col));
        float s = float(q4.w) * xv.w;
        s = fma(float(q4.z), xv.z, s);
        s = fma(float(q4.y), xv.y, s);
        s = fma(float(q4.x), xv.x, s);
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint q_off = (lane & 7u) * 4u;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 34u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const ushort2 q16 = ushort2(*(device const packed_ushort2 *)(blk + 2u + q_off));
      const char4 q4 = as_type<char4>(q16);
      const float q0 = float(q4.x);
      const float q1 = float(q4.y);
      const float q2 = float(q4.z);
      const float q3 = float(q4.w);
      const uint x_col = sb * 32u + q_off;
      for (uint t = 0u; t < BM; ++t) {
        threadgroup const float *xp = x_tile + t * kTileCols + x_col;
        float s = q3 * xp[3];
        s = fma(q2, xp[2], s);
        s = fma(q1, xp[1], s);
        s = fma(q0, xp[0], s);
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }

  struct MmaCache {
    uint _unused;
  };

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 5u;
    device const uchar *blk = wrow + size_t(b) * 34u;
    const float d = float(*(device const half *)blk);
    bad |= !isfinite(d);
    const uint off = sub * 8u;
    const ushort4 q16 = ushort4(*(device const packed_ushort4 *)(blk + 2u + off));
    const char4 q0 = as_type<char4>(ushort2(q16.x, q16.y));
    const char4 q1 = as_type<char4>(ushort2(q16.z, q16.w));
    const float4 f0 = float4(q0) * d;
    const float4 f1 = float4(q1) * d;
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f0.z;
    out[3] = f0.w;
    out[4] = f1.x;
    out[5] = f1.y;
    out[6] = f1.z;
    out[7] = f1.w;
  }

  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &, thread float (&out)[8], thread bool &bad) {
    dequant8(wrow, k_base, sub, out, bad);
  }

  // Superblock-tiled (up to 256 cols) small-batch (1..4 tokens) accumulation using 4 threads/row
  // (`sub = 0..3`). Each thread owns full 32-element Q8_0 blocks `sb = sub, sub + 4`, loading each
  // `half d` scale once and applying it once per 32 elements instead of once per element.
  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint col_rem,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint b_base = col_base >> 5u;
    const uint n_sub = col_rem >> 5u;
    for (uint sb = sub; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 34u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const uint x_off = sb * 32u;
      char4 qs[8];
      for (uint g = 0u; g < 8u; ++g) {
        qs[g] = as_type<char4>(ushort2(*(device const packed_ushort2 *)(blk + 2u + g * 4u)));
      }
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xp = x_tile + t * 256u + x_off;
        float s = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
          const float4 xv = float4(xp[g * 4u + 0u], xp[g * 4u + 1u], xp[g * 4u + 2u],
                                   xp[g * 4u + 3u]);
          s += metal::dot(float4(qs[g]), xv);
        }
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }
};

struct DotQ40 {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 32u;
    const uint byte_idx = lane & 15u;
    const uint shift = 4u * (lane >> 4u);
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 18u;
      const float d = rd_half(blk);
      bad |= !isfinite(d);
      const uint nib = (uint(blk[2u + byte_idx]) >> shift) & 0x0Fu;
      const float w = float(int(nib) - 8) * d;
      acc = fma(w, xrow[b * 32u + lane], acc);
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    for (uint b = blk_in_step; b < n_blocks; b += 4u) {
      device const float *xb = xrow + b * 32u;
      const float2 x_lo = float2(*(device const packed_float2 *)(xb + 2u * k));
      const float2 x_hi = float2(*(device const packed_float2 *)(xb + 16u + 2u * k));
      const size_t blk_off = size_t(b) * 18u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const float d = float(*(device const half *)blk);
        bad[r] |= !isfinite(d);
        const uint q16 = uint(*(device const ushort *)(blk + 2u + 2u * k));
        const uint b0 = q16 & 0xFFu;
        const uint b1 = q16 >> 8u;
        float s = float(int(b0 & 0x0Fu) - 8) * x_lo.x;
        s = fma(float(int(b1 & 0x0Fu) - 8), x_lo.y, s);
        s = fma(float(int(b0 >> 4u) - 8), x_hi.x, s);
        s = fma(float(int(b1 >> 4u) - 8), x_hi.y, s);
        acc[r] = fma(d, s, acc[r]);
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 18u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const uint q16 = uint(*(device const ushort *)(blk + 2u + 2u * k));
      const uint b0 = q16 & 0xFFu;
      const uint b1 = q16 >> 8u;
      const float w0 = float(int(b0 & 0x0Fu) - 8);
      const float w1 = float(int(b1 & 0x0Fu) - 8);
      const float w2 = float(int(b0 >> 4u) - 8);
      const float w3 = float(int(b1 >> 4u) - 8);
      const uint x_col = sb * 32u + 2u * k;
      for (uint t = 0u; t < BM; ++t) {
        threadgroup const float *xb = x_tile + t * TILE_COLS + x_col;
        const float2 x_lo = float2(*(threadgroup const packed_float2 *)xb);
        const float2 x_hi = float2(*(threadgroup const packed_float2 *)(xb + 16u));
        float s = w0 * x_lo.x;
        s = fma(w1, x_lo.y, s);
        s = fma(w2, x_hi.x, s);
        s = fma(w3, x_hi.y, s);
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 18u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const uint q16 = uint(*(device const ushort *)(blk + 2u + 2u * k));
      const uint b0 = q16 & 0xFFu;
      const uint b1 = q16 >> 8u;
      const float w0 = float(int(b0 & 0x0Fu) - 8);
      const float w1 = float(int(b1 & 0x0Fu) - 8);
      const float w2 = float(int(b0 >> 4u) - 8);
      const float w3 = float(int(b1 >> 4u) - 8);
      const uint x_base = sb * 32u + 2u * k;
      for (uint t = 0u; t < BM; ++t) {
        threadgroup const float *xb = x_tile + t * kTileCols + x_base;
        float s = w0 * xb[0];
        s = fma(w1, xb[1], s);
        s = fma(w2, xb[16], s);
        s = fma(w3, xb[17], s);
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 5u;
    device const uchar *blk = wrow + size_t(b) * 18u;
    const float d = float(*(device const half *)blk);
    bad |= !isfinite(d);
    const uint hi = sub >> 1u;
    const uint byte_off = (sub & 1u) * 8u;
    const uint shift = hi * 4u;
    const ushort4 q16 = ushort4(*(device const packed_ushort4 *)(blk + 2u + byte_off));
    const uchar4 b0 = as_type<uchar4>(ushort2(q16.x, q16.y));
    const uchar4 b1 = as_type<uchar4>(ushort2(q16.z, q16.w));
    out[0] = d * float(int((b0.x >> shift) & 0x0Fu) - 8);
    out[1] = d * float(int((b0.y >> shift) & 0x0Fu) - 8);
    out[2] = d * float(int((b0.z >> shift) & 0x0Fu) - 8);
    out[3] = d * float(int((b0.w >> shift) & 0x0Fu) - 8);
    out[4] = d * float(int((b1.x >> shift) & 0x0Fu) - 8);
    out[5] = d * float(int((b1.y >> shift) & 0x0Fu) - 8);
    out[6] = d * float(int((b1.z >> shift) & 0x0Fu) - 8);
    out[7] = d * float(int((b1.w >> shift) & 0x0Fu) - 8);
  }
  struct MmaCache {
    uint _unused;
  };

  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &, thread float (&out)[8], thread bool &bad) {
    dequant8(wrow, k_base, sub, out, bad);
  }

  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint col_rem,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint n_sub = col_rem >> 5u;
    for (uint sb = 0u; sb < n_sub; ++sb) {
      float wv[8];
      dequant8(wrow, col_base + sb * 32u, sub, wv, bad);
      const uint x_off = sb * 32u + sub * 8u;
      const float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
      const float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xp = x_tile + t * 256u + x_off;
        acc[t] += metal::dot(w0, float4(xp[0], xp[1], xp[2], xp[3])) +
                  metal::dot(w1, float4(xp[4], xp[5], xp[6], xp[7]));
      }
    }
  }
};

struct DotQ50 {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 32u;
    const uint byte_idx = lane & 15u;
    const uint shift = 4u * (lane >> 4u);
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 22u;
      const float d = rd_half(blk);
      bad |= !isfinite(d);
      const uint qh = rd_u32(blk + 2u);
      const uint hi = ((qh >> lane) & 1u) << 4u;
      const uint lo = (uint(blk[6u + byte_idx]) >> shift) & 0x0Fu;
      const float w = float(int(lo | hi) - 16) * d;
      acc = fma(w, xrow[b * 32u + lane], acc);
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    const uint lo_bit = 2u * k;
    const uint hi_bit = 16u + 2u * k;
    for (uint b = blk_in_step; b < n_blocks; b += 4u) {
      device const float *xb = xrow + b * 32u;
      const float2 x_lo = float2(*(device const packed_float2 *)(xb + lo_bit));
      const float2 x_hi = float2(*(device const packed_float2 *)(xb + hi_bit));
      const size_t blk_off = size_t(b) * 22u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const float d = float(*(device const half *)blk);
        bad[r] |= !isfinite(d);
        const ushort2 qh16 = ushort2(*(device const packed_ushort2 *)(blk + 2u));
        const uint qh = uint(qh16.x) | (uint(qh16.y) << 16u);
        const uint q16 = uint(*(device const ushort *)(blk + 6u + 2u * k));
        const uint b0 = q16 & 0xFFu;
        const uint b1 = q16 >> 8u;
        const uint v0 = (b0 & 0x0Fu) | (((qh >> lo_bit) & 1u) << 4u);
        const uint v1 = (b1 & 0x0Fu) | (((qh >> (lo_bit + 1u)) & 1u) << 4u);
        const uint v2 = (b0 >> 4u) | (((qh >> hi_bit) & 1u) << 4u);
        const uint v3 = (b1 >> 4u) | (((qh >> (hi_bit + 1u)) & 1u) << 4u);
        float s = float(int(v0) - 16) * x_lo.x;
        s = fma(float(int(v1) - 16), x_lo.y, s);
        s = fma(float(int(v2) - 16), x_hi.x, s);
        s = fma(float(int(v3) - 16), x_hi.y, s);
        acc[r] = fma(d, s, acc[r]);
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    const uint lo_bit = 2u * k;
    const uint hi_bit = 16u + 2u * k;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 22u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const ushort2 qh16 = ushort2(*(device const packed_ushort2 *)(blk + 2u));
      const uint qh = uint(qh16.x) | (uint(qh16.y) << 16u);
      const uint q16 = uint(*(device const ushort *)(blk + 6u + 2u * k));
      const uint b0 = q16 & 0xFFu;
      const uint b1 = q16 >> 8u;
      const float w0 = float(int((b0 & 0x0Fu) | (((qh >> lo_bit) & 1u) << 4u)) - 16);
      const float w1 = float(int((b1 & 0x0Fu) | (((qh >> (lo_bit + 1u)) & 1u) << 4u)) - 16);
      const float w2 = float(int((b0 >> 4u) | (((qh >> hi_bit) & 1u) << 4u)) - 16);
      const float w3 = float(int((b1 >> 4u) | (((qh >> (hi_bit + 1u)) & 1u) << 4u)) - 16);
      const uint x_col = sb * 32u + lo_bit;
      for (uint t = 0u; t < BM; ++t) {
        threadgroup const float *xb = x_tile + t * TILE_COLS + x_col;
        const float2 x_lo = float2(*(threadgroup const packed_float2 *)xb);
        const float2 x_hi = float2(*(threadgroup const packed_float2 *)(xb + 16u));
        float s = w0 * x_lo.x;
        s = fma(w1, x_lo.y, s);
        s = fma(w2, x_hi.x, s);
        s = fma(w3, x_hi.y, s);
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    const uint lo_bit = 2u * k;
    const uint hi_bit = 16u + 2u * k;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 22u;
      const float d = float(*(device const half *)blk);
      bad |= !isfinite(d);
      const ushort2 qh16 = ushort2(*(device const packed_ushort2 *)(blk + 2u));
      const uint qh = uint(qh16.x) | (uint(qh16.y) << 16u);
      const uint q16 = uint(*(device const ushort *)(blk + 6u + 2u * k));
      const uint b0 = q16 & 0xFFu;
      const uint b1 = q16 >> 8u;
      const float w0 = float(int((b0 & 0x0Fu) | (((qh >> lo_bit) & 1u) << 4u)) - 16);
      const float w1 = float(int((b1 & 0x0Fu) | (((qh >> (lo_bit + 1u)) & 1u) << 4u)) - 16);
      const float w2 = float(int((b0 >> 4u) | (((qh >> hi_bit) & 1u) << 4u)) - 16);
      const float w3 = float(int((b1 >> 4u) | (((qh >> (hi_bit + 1u)) & 1u) << 4u)) - 16);
      const uint x_base = sb * 32u + lo_bit;
      for (uint t = 0u; t < BM; ++t) {
        threadgroup const float *xb = x_tile + t * kTileCols + x_base;
        float s = w0 * xb[0];
        s = fma(w1, xb[1], s);
        s = fma(w2, xb[16], s);
        s = fma(w3, xb[17], s);
        acc[t] = fma(d, s, acc[t]);
      }
    }
  }

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 5u;
    device const uchar *blk = wrow + size_t(b) * 22u;
    const float d = float(*(device const half *)blk);
    bad |= !isfinite(d);
    const ushort2 qh16 = ushort2(*(device const packed_ushort2 *)(blk + 2u));
    const uint qh = uint(qh16.x) | (uint(qh16.y) << 16u);
    const uint hi = sub >> 1u;
    const uint byte_off = (sub & 1u) * 8u;
    const uint shift = hi * 4u;
    const uint bit0 = sub * 8u;
    const ushort4 q16 = ushort4(*(device const packed_ushort4 *)(blk + 6u + byte_off));
    const uchar4 b0 = as_type<uchar4>(ushort2(q16.x, q16.y));
    const uchar4 b1 = as_type<uchar4>(ushort2(q16.z, q16.w));
    const uchar bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    for (uint i = 0u; i < 8u; ++i) {
      const uint v = ((uint(bs[i]) >> shift) & 0x0Fu) | (((qh >> (bit0 + i)) & 1u) << 4u);
      out[i] = d * float(int(v) - 16);
    }
  }
  struct MmaCache {
    uint _unused;
  };

  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &, thread float (&out)[8], thread bool &bad) {
    dequant8(wrow, k_base, sub, out, bad);
  }

  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint col_rem,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint n_sub = col_rem >> 5u;
    for (uint sb = 0u; sb < n_sub; ++sb) {
      float wv[8];
      dequant8(wrow, col_base + sb * 32u, sub, wv, bad);
      const uint x_off = sb * 32u + sub * 8u;
      const float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
      const float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xp = x_tile + t * 256u + x_off;
        acc[t] += metal::dot(w0, float4(xp[0], xp[1], xp[2], xp[3])) +
                  metal::dot(w1, float4(xp[4], xp[5], xp[6], xp[7]));
      }
    }
  }
};

struct DotQ4K {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 256u;
    const uint sub = lane >> 2u;       // 0..7
    const uint off = (lane & 3u) * 8u; // 0, 8, 16, 24
    const uint qs_base = 16u + 32u * (sub >> 1u) + off;
    const uint nib_shift = 4u * (sub & 1u);
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 144u;
      const float d = rd_half(blk);
      const float dmin = rd_half(blk + 2u);
      bad |= !isfinite(d) || !isfinite(dmin);
      uint sc = 0u;
      uint mn = 0u;
      scale_min_k4(blk + 4u, sub, sc, mn);
      const float d_sc = d * float(sc);
      const float d_mn = dmin * float(mn);
      device const uchar *qs = blk + qs_base;
      device const float *xp = xrow + b * 256u + sub * 32u + off;
      float sd = 0.0f;
      float sx = 0.0f;
      for (uint i = 0u; i < 8u; ++i) {
        const float xv = xp[i];
        const uint q = (uint(qs[i]) >> nib_shift) & 0x0Fu;
        sd = fma(float(q), xv, sd);
        sx += xv;
      }
      acc = fma(d_sc, sd, acc);
      acc = fma(-d_mn, sx, acc);
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 256u;
    const uint blk_in_step = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint pair = l16 >> 2u;       // 0..3 -> sub-blocks (2*pair, 2*pair + 1)
    const uint off = (l16 & 3u) * 8u;  // 0, 8, 16, 24
    const uint qs_base = 16u + 32u * pair + off;
    const uint x_lo_off = (2u * pair) * 32u + off;
    const uint x_hi_off = x_lo_off + 32u;
    const bool upper_pair = (pair >= 2u);
    const uint sh0 = 16u * (pair & 1u);
    for (uint b = blk_in_step; b < n_blocks; b += 2u) {
      device const float *xb = xrow + b * 256u;
      const float4 x_lo0 = float4(*(device const packed_float4 *)(xb + x_lo_off));
      const float4 x_lo1 = float4(*(device const packed_float4 *)(xb + x_lo_off + 4u));
      const float4 x_hi0 = float4(*(device const packed_float4 *)(xb + x_hi_off));
      const float4 x_hi1 = float4(*(device const packed_float4 *)(xb + x_hi_off + 4u));
      const float sx_lo =
          ((x_lo0.x + x_lo0.y) + (x_lo0.z + x_lo0.w)) + ((x_lo1.x + x_lo1.y) + (x_lo1.z + x_lo1.w));
      const float sx_hi =
          ((x_hi0.x + x_hi0.y) + (x_hi0.z + x_hi0.w)) + ((x_hi1.x + x_hi1.y) + (x_hi1.z + x_hi1.w));
      const size_t blk_off = size_t(b) * 144u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const half2 dd = *(device const half2 *)blk;
        const float d = float(dd.x);
        const float dmin = float(dd.y);
        bad[r] |= !isfinite(d) || !isfinite(dmin);
        device const uint *sc32 = (device const uint *)(blk + 4u);
        const uint s0 = sc32[0];
        const uint s1 = sc32[1];
        uint sc_lo, mn_lo, sc_hi, mn_hi;
        if (!upper_pair) {
          sc_lo = (s0 >> sh0) & 63u;
          sc_hi = (s0 >> (sh0 + 8u)) & 63u;
          mn_lo = (s1 >> sh0) & 63u;
          mn_hi = (s1 >> (sh0 + 8u)) & 63u;
        } else {
          const uint s2 = sc32[2];
          const uint b0_lo = (s0 >> sh0) & 0xFFu;
          const uint b0_hi = (s0 >> (sh0 + 8u)) & 0xFFu;
          const uint b1_lo = (s1 >> sh0) & 0xFFu;
          const uint b1_hi = (s1 >> (sh0 + 8u)) & 0xFFu;
          const uint b2_lo = (s2 >> sh0) & 0xFFu;
          const uint b2_hi = (s2 >> (sh0 + 8u)) & 0xFFu;
          sc_lo = (b2_lo & 0x0Fu) | ((b0_lo >> 6u) << 4u);
          mn_lo = (b2_lo >> 4u) | ((b1_lo >> 6u) << 4u);
          sc_hi = (b2_hi & 0x0Fu) | ((b0_hi >> 6u) << 4u);
          mn_hi = (b2_hi >> 4u) | ((b1_hi >> 6u) << 4u);
        }
        const uint2 q2 = uint2(*(device const packed_uint2 *)(blk + qs_base));
        const uchar4 bl0 = as_type<uchar4>(q2.x & 0x0F0F0F0Fu);
        const uchar4 bl1 = as_type<uchar4>(q2.y & 0x0F0F0F0Fu);
        const uchar4 bh0 = as_type<uchar4>((q2.x >> 4u) & 0x0F0F0F0Fu);
        const uchar4 bh1 = as_type<uchar4>((q2.y >> 4u) & 0x0F0F0F0Fu);
        const float sd_lo = metal::dot(float4(bl0), x_lo0) + metal::dot(float4(bl1), x_lo1);
        const float sd_hi = metal::dot(float4(bh0), x_hi0) + metal::dot(float4(bh1), x_hi1);
        acc[r] = fma(d * float(sc_lo), sd_lo, acc[r]);
        acc[r] = fma(-dmin * float(mn_lo), sx_lo, acc[r]);
        acc[r] = fma(d * float(sc_hi), sd_hi, acc[r]);
        acc[r] = fma(-dmin * float(mn_hi), sx_hi, acc[r]);
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint n_blk = col_rem / 256u;
    const uint blk_in_step = lane >> 4u;
    if (blk_in_step >= n_blk) return;
    const uint b = (col_base / 256u) + blk_in_step;
    const uint l16 = lane & 15u;
    const uint pair = l16 >> 2u;       // 0..3 -> sub-blocks (2*pair, 2*pair + 1)
    const uint off = (l16 & 3u) * 8u;  // 0, 8, 16, 24
    const uint qs_base = 16u + 32u * pair + off;
    const uint x_lo_off = (2u * pair) * 32u + off;
    const uint x_hi_off = x_lo_off + 32u;
    const bool upper_pair = (pair >= 2u);
    const uint sh0 = 16u * (pair & 1u);
    device const uchar *blk = wrow + size_t(b) * 144u;
    const half2 dd = *(device const half2 *)blk;
    const float d = float(dd.x);
    const float dmin = float(dd.y);
    bad |= !isfinite(d) || !isfinite(dmin);
    device const uint *sc32 = (device const uint *)(blk + 4u);
    const uint s0 = sc32[0];
    const uint s1 = sc32[1];
    uint sc_lo, mn_lo, sc_hi, mn_hi;
    if (!upper_pair) {
      sc_lo = (s0 >> sh0) & 63u;
      sc_hi = (s0 >> (sh0 + 8u)) & 63u;
      mn_lo = (s1 >> sh0) & 63u;
      mn_hi = (s1 >> (sh0 + 8u)) & 63u;
    } else {
      const uint s2 = sc32[2];
      const uint b0_lo = (s0 >> sh0) & 0xFFu;
      const uint b0_hi = (s0 >> (sh0 + 8u)) & 0xFFu;
      const uint b1_lo = (s1 >> sh0) & 0xFFu;
      const uint b1_hi = (s1 >> (sh0 + 8u)) & 0xFFu;
      const uint b2_lo = (s2 >> sh0) & 0xFFu;
      const uint b2_hi = (s2 >> (sh0 + 8u)) & 0xFFu;
      sc_lo = (b2_lo & 0x0Fu) | ((b0_lo >> 6u) << 4u);
      mn_lo = (b2_lo >> 4u) | ((b1_lo >> 6u) << 4u);
      sc_hi = (b2_hi & 0x0Fu) | ((b0_hi >> 6u) << 4u);
      mn_hi = (b2_hi >> 4u) | ((b1_hi >> 6u) << 4u);
    }
    const float d_sc_lo = d * float(sc_lo);
    const float neg_d_mn_lo = -dmin * float(mn_lo);
    const float d_sc_hi = d * float(sc_hi);
    const float neg_d_mn_hi = -dmin * float(mn_hi);
    const uint2 q2 = uint2(*(device const packed_uint2 *)(blk + qs_base));
    const uchar4 bl0 = as_type<uchar4>(q2.x & 0x0F0F0F0Fu);
    const uchar4 bl1 = as_type<uchar4>(q2.y & 0x0F0F0F0Fu);
    const uchar4 bh0 = as_type<uchar4>((q2.x >> 4u) & 0x0F0F0F0Fu);
    const uchar4 bh1 = as_type<uchar4>((q2.y >> 4u) & 0x0F0F0F0Fu);
    const uint x_blk_base = blk_in_step * 256u;
    for (uint t = 0u; t < BM; ++t) {
      threadgroup const float *xb = x_tile + t * TILE_COLS + x_blk_base;
      const float4 x_lo0 = float4(*(threadgroup const packed_float4 *)(xb + x_lo_off));
      const float4 x_lo1 = float4(*(threadgroup const packed_float4 *)(xb + x_lo_off + 4u));
      const float4 x_hi0 = float4(*(threadgroup const packed_float4 *)(xb + x_hi_off));
      const float4 x_hi1 = float4(*(threadgroup const packed_float4 *)(xb + x_hi_off + 4u));
      const float sx_lo = ((x_lo0.x + x_lo0.y) + (x_lo0.z + x_lo0.w)) +
                          ((x_lo1.x + x_lo1.y) + (x_lo1.z + x_lo1.w));
      const float sx_hi = ((x_hi0.x + x_hi0.y) + (x_hi0.z + x_hi0.w)) +
                          ((x_hi1.x + x_hi1.y) + (x_hi1.z + x_hi1.w));
      const float sd_lo = metal::dot(float4(bl0), x_lo0) + metal::dot(float4(bl1), x_lo1);
      const float sd_hi = metal::dot(float4(bh0), x_hi0) + metal::dot(float4(bh1), x_hi1);
      acc[t] = fma(d_sc_lo, sd_lo, acc[t]);
      acc[t] = fma(neg_d_mn_lo, sx_lo, acc[t]);
      acc[t] = fma(d_sc_hi, sd_hi, acc[t]);
      acc[t] = fma(neg_d_mn_hi, sx_hi, acc[t]);
    }
  }

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint /*col_rem*/,
                                uint lane, threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b = col_base / 256u;
    const uint sub = lane >> 2u;
    const uint off = (lane & 3u) * 8u;
    const uint qs_base = 16u + 32u * (sub >> 1u) + off;
    const uint nib_shift = 4u * (sub & 1u);
    device const uchar *blk = wrow + size_t(b) * 144u;
    const float d = rd_half(blk);
    const float dmin = rd_half(blk + 2u);
    bad |= !isfinite(d) || !isfinite(dmin);
    uint sc = 0u;
    uint mn = 0u;
    scale_min_k4(blk + 4u, sub, sc, mn);
    const float d_sc = d * float(sc);
    const float d_mn = dmin * float(mn);
    device const uchar *qs = blk + qs_base;
    float qv[8];
    for (uint i = 0u; i < 8u; ++i) {
      qv[i] = float((uint(qs[i]) >> nib_shift) & 0x0Fu);
    }
    const uint x_off = sub * 32u + off;
    for (uint t = 0u; t < BM; ++t) {
      threadgroup const float *xp = x_tile + t * kTileCols + x_off;
      float sd = 0.0f;
      float sx = 0.0f;
      for (uint i = 0u; i < 8u; ++i) {
        const float xv = xp[i];
        sd = fma(qv[i], xv, sd);
        sx += xv;
      }
      acc[t] = fma(d_sc, sd, acc[t]);
      acc[t] = fma(-d_mn, sx, acc[t]);
    }
  }

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 8u;
    const uint sb = (k_base >> 5u) & 7u;
    const uint off = sub * 8u;
    device const uchar *blk = wrow + size_t(b) * 144u;
    const half2 dd = *(device const half2 *)blk;
    const float d = float(dd.x);
    const float dmin = float(dd.y);
    bad |= !isfinite(d) || !isfinite(dmin);
    device const uint *sc32 = (device const uint *)(blk + 4u);
    uint sc = 0u;
    uint mn = 0u;
    scale_min_k4_vec(sc32[0], sc32[1], sc32[2], sb, sc, mn);
    const float d_sc = d * float(sc);
    const float neg_d_mn = -(dmin * float(mn));
    const uint qs_off = 16u + 32u * (sb >> 1u) + off;
    const uint shift = 4u * (sb & 1u);
    const uint2 q2 = uint2(*(device const packed_uint2 *)(blk + qs_off));
    const uchar4 c0 = as_type<uchar4>((q2.x >> shift) & 0x0F0F0F0Fu);
    const uchar4 c1 = as_type<uchar4>((q2.y >> shift) & 0x0F0F0F0Fu);
    out[0] = fma(d_sc, float(c0.x), neg_d_mn);
    out[1] = fma(d_sc, float(c0.y), neg_d_mn);
    out[2] = fma(d_sc, float(c0.z), neg_d_mn);
    out[3] = fma(d_sc, float(c0.w), neg_d_mn);
    out[4] = fma(d_sc, float(c1.x), neg_d_mn);
    out[5] = fma(d_sc, float(c1.y), neg_d_mn);
    out[6] = fma(d_sc, float(c1.z), neg_d_mn);
    out[7] = fma(d_sc, float(c1.w), neg_d_mn);
  }
  struct MmaCache {
    float d;
    float dmin;
    uint s0;
    uint s1;
    uint s2;
    uint2 q[4];
    float d_sc_hi;
    float neg_d_mn_hi;
  };

  // Burst-loads the entire 144-byte Q4_K superblock (header + all 4 `qs` pairs across the 4
  // threads/row) once per 256 columns into registers, achieving full cache-line utilization and
  // zero global weight traffic during the 8 inner 32-col MMA steps.
  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &c, thread float (&out)[8], thread bool &bad) {
    const uint sb = (k_base >> 5u) & 7u;
    if (sb == 0u) {
      const uint b = k_base >> 8u;
      device const uchar *blk = wrow + size_t(b) * 144u;
      const half2 dd = *(device const half2 *)blk;
      c.d = float(dd.x);
      c.dmin = float(dd.y);
      bad |= !isfinite(c.d) || !isfinite(c.dmin);
      device const uint *sc32 = (device const uint *)(blk + 4u);
      c.s0 = sc32[0];
      c.s1 = sc32[1];
      c.s2 = sc32[2];
      const uint off = sub * 8u;
      c.q[0] = uint2(*(device const packed_uint2 *)(blk + 16u + off));
      c.q[1] = uint2(*(device const packed_uint2 *)(blk + 48u + off));
      c.q[2] = uint2(*(device const packed_uint2 *)(blk + 80u + off));
      c.q[3] = uint2(*(device const packed_uint2 *)(blk + 112u + off));
    }
    const uint pair = sb >> 1u;
    const uint2 q2 =
        (pair == 0u) ? c.q[0] : ((pair == 1u) ? c.q[1] : ((pair == 2u) ? c.q[2] : c.q[3]));
    if ((sb & 1u) == 0u) {
      uint sc_lo, mn_lo, sc_hi, mn_hi;
      const uint sh0 = 16u * (pair & 1u);
      if (pair < 2u) {
        sc_lo = (c.s0 >> sh0) & 63u;
        sc_hi = (c.s0 >> (sh0 + 8u)) & 63u;
        mn_lo = (c.s1 >> sh0) & 63u;
        mn_hi = (c.s1 >> (sh0 + 8u)) & 63u;
      } else {
        const uint b0_lo = (c.s0 >> sh0) & 0xFFu;
        const uint b0_hi = (c.s0 >> (sh0 + 8u)) & 0xFFu;
        const uint b1_lo = (c.s1 >> sh0) & 0xFFu;
        const uint b1_hi = (c.s1 >> (sh0 + 8u)) & 0xFFu;
        const uint b2_lo = (c.s2 >> sh0) & 0xFFu;
        const uint b2_hi = (c.s2 >> (sh0 + 8u)) & 0xFFu;
        sc_lo = (b2_lo & 0x0Fu) | ((b0_lo >> 6u) << 4u);
        mn_lo = (b2_lo >> 4u) | ((b1_lo >> 6u) << 4u);
        sc_hi = (b2_hi & 0x0Fu) | ((b0_hi >> 6u) << 4u);
        mn_hi = (b2_hi >> 4u) | ((b1_hi >> 6u) << 4u);
      }
      const float d_sc_lo = c.d * float(sc_lo);
      const float neg_d_mn_lo = -(c.dmin * float(mn_lo));
      c.d_sc_hi = c.d * float(sc_hi);
      c.neg_d_mn_hi = -(c.dmin * float(mn_hi));
      const uchar4 c0 = as_type<uchar4>(q2.x & 0x0F0F0F0Fu);
      const uchar4 c1 = as_type<uchar4>(q2.y & 0x0F0F0F0Fu);
      const float4 f0 = fma(float4(c0), d_sc_lo, neg_d_mn_lo);
      const float4 f1 = fma(float4(c1), d_sc_lo, neg_d_mn_lo);
      out[0] = f0.x;
      out[1] = f0.y;
      out[2] = f0.z;
      out[3] = f0.w;
      out[4] = f1.x;
      out[5] = f1.y;
      out[6] = f1.z;
      out[7] = f1.w;
    } else {
      const uchar4 c0 = as_type<uchar4>((q2.x >> 4u) & 0x0F0F0F0Fu);
      const uchar4 c1 = as_type<uchar4>((q2.y >> 4u) & 0x0F0F0F0Fu);
      const float4 f0 = fma(float4(c0), c.d_sc_hi, c.neg_d_mn_hi);
      const float4 f1 = fma(float4(c1), c.d_sc_hi, c.neg_d_mn_hi);
      out[0] = f0.x;
      out[1] = f0.y;
      out[2] = f0.z;
      out[3] = f0.w;
      out[4] = f1.x;
      out[5] = f1.y;
      out[6] = f1.z;
      out[7] = f1.w;
    }
  }

  // Superblock-tiled (256 cols) small-batch (1..4 tokens) accumulation: loads header (d, dmin,
  // scales[12]) once per 256 cols and each `qs` byte once for both low & high nibbles, using
  // `metal::dot(float4, float4)` + `-d_mn * sx` without per-element dequant FMAs.
  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint /*col_rem*/,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint b = col_base >> 8u;
    device const uchar *blk = wrow + size_t(b) * 144u;
    const half2 dd = *(device const half2 *)blk;
    const float d = float(dd.x);
    const float dmin = float(dd.y);
    bad |= !isfinite(d) || !isfinite(dmin);
    device const uint *sc32 = (device const uint *)(blk + 4u);
    const uint s0 = sc32[0];
    const uint s1 = sc32[1];
    const uint s2 = sc32[2];
    const uint off = sub * 8u;
    for (uint pair = 0u; pair < 4u; ++pair) {
      uint sc_lo, mn_lo, sc_hi, mn_hi;
      const uint sh0 = 16u * (pair & 1u);
      if (pair < 2u) {
        sc_lo = (s0 >> sh0) & 63u;
        sc_hi = (s0 >> (sh0 + 8u)) & 63u;
        mn_lo = (s1 >> sh0) & 63u;
        mn_hi = (s1 >> (sh0 + 8u)) & 63u;
      } else {
        const uint b0_lo = (s0 >> sh0) & 0xFFu;
        const uint b0_hi = (s0 >> (sh0 + 8u)) & 0xFFu;
        const uint b1_lo = (s1 >> sh0) & 0xFFu;
        const uint b1_hi = (s1 >> (sh0 + 8u)) & 0xFFu;
        const uint b2_lo = (s2 >> sh0) & 0xFFu;
        const uint b2_hi = (s2 >> (sh0 + 8u)) & 0xFFu;
        sc_lo = (b2_lo & 0x0Fu) | ((b0_lo >> 6u) << 4u);
        mn_lo = (b2_lo >> 4u) | ((b1_lo >> 6u) << 4u);
        sc_hi = (b2_hi & 0x0Fu) | ((b0_hi >> 6u) << 4u);
        mn_hi = (b2_hi >> 4u) | ((b1_hi >> 6u) << 4u);
      }
      const float d_sc_lo = d * float(sc_lo);
      const float neg_d_mn_lo = -(dmin * float(mn_lo));
      const float d_sc_hi = d * float(sc_hi);
      const float neg_d_mn_hi = -(dmin * float(mn_hi));
      const uint2 q2 = uint2(*(device const packed_uint2 *)(blk + 16u + 32u * pair + off));
      const float4 bl0 = float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu));
      const float4 bl1 = float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu));
      const float4 bh0 = float4(as_type<uchar4>((q2.x >> 4u) & 0x0F0F0F0Fu));
      const float4 bh1 = float4(as_type<uchar4>((q2.y >> 4u) & 0x0F0F0F0Fu));
      const uint x_lo_off = pair * 64u + off;
      const uint x_hi_off = x_lo_off + 32u;
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xl = x_tile + t * 256u + x_lo_off;
        threadgroup const float *xh = x_tile + t * 256u + x_hi_off;
        const float4 xl0 = float4(xl[0], xl[1], xl[2], xl[3]);
        const float4 xl1 = float4(xl[4], xl[5], xl[6], xl[7]);
        const float4 xh0 = float4(xh[0], xh[1], xh[2], xh[3]);
        const float4 xh1 = float4(xh[4], xh[5], xh[6], xh[7]);
        const float sd_lo = metal::dot(bl0, xl0) + metal::dot(bl1, xl1);
        const float sx_lo = ((xl0.x + xl0.y) + (xl0.z + xl0.w)) +
                            ((xl1.x + xl1.y) + (xl1.z + xl1.w));
        const float sd_hi = metal::dot(bh0, xh0) + metal::dot(bh1, xh1);
        const float sx_hi = ((xh0.x + xh0.y) + (xh0.z + xh0.w)) +
                            ((xh1.x + xh1.y) + (xh1.z + xh1.w));
        float a = acc[t];
        a = fma(d_sc_lo, sd_lo, a);
        a = fma(neg_d_mn_lo, sx_lo, a);
        a = fma(d_sc_hi, sd_hi, a);
        a = fma(neg_d_mn_hi, sx_hi, a);
        acc[t] = a;
      }
    }
  }
};

struct DotQ5K {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 256u;
    const uint sub = lane >> 2u;       // 0..7
    const uint off = (lane & 3u) * 8u; // 0, 8, 16, 24
    const uint qh_base = 16u + off;
    const uint qs_base = 48u + 32u * (sub >> 1u) + off;
    const uint nib_shift = 4u * (sub & 1u);
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 176u;
      const float d = rd_half(blk);
      const float dmin = rd_half(blk + 2u);
      bad |= !isfinite(d) || !isfinite(dmin);
      uint sc = 0u;
      uint mn = 0u;
      scale_min_k4(blk + 4u, sub, sc, mn);
      const float d_sc = d * float(sc);
      const float d_mn = dmin * float(mn);
      device const uchar *qh = blk + qh_base;
      device const uchar *qs = blk + qs_base;
      device const float *xp = xrow + b * 256u + sub * 32u + off;
      float sd = 0.0f;
      float sx = 0.0f;
      for (uint i = 0u; i < 8u; ++i) {
        const float xv = xp[i];
        const uint lo = (uint(qs[i]) >> nib_shift) & 0x0Fu;
        const uint hi = ((uint(qh[i]) >> sub) & 1u) << 4u;
        sd = fma(float(lo | hi), xv, sd);
        sx += xv;
      }
      acc = fma(d_sc, sd, acc);
      acc = fma(-d_mn, sx, acc);
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 256u;
    const uint sub = lane >> 2u;
    const uint off = (lane & 3u) * 8u;
    const uint qh_base = 16u + off;
    const uint qs_base = 48u + 32u * (sub >> 1u) + off;
    const uint nib_shift = 4u * (sub & 1u);
    const uint x_lane_off = sub * 32u + off;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const float *xp = xrow + b * 256u + x_lane_off;
      const float4 x0 = float4(*(device const packed_float4 *)xp);
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      float sx = 0.0f;
      sx += x0.x;
      sx += x0.y;
      sx += x0.z;
      sx += x0.w;
      sx += x1.x;
      sx += x1.y;
      sx += x1.z;
      sx += x1.w;
      const size_t blk_off = size_t(b) * 176u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const half2 dd = *(device const half2 *)blk;
        const float d = float(dd.x);
        const float dmin = float(dd.y);
        bad[r] |= !isfinite(d) || !isfinite(dmin);
        device const uint *sc32 = (device const uint *)(blk + 4u);
        uint sc = 0u;
        uint mn = 0u;
        scale_min_k4_vec(sc32[0], sc32[1], sc32[2], sub, sc, mn);
        const float d_sc = d * float(sc);
        const float d_mn = dmin * float(mn);
        const uint2 qh2 = uint2(*(device const packed_uint2 *)(blk + qh_base));
        const uint2 qs2 = uint2(*(device const packed_uint2 *)(blk + qs_base));
        float sd = 0.0f;
        sd = fma(float(((qs2.x >> (nib_shift + 0u)) & 0x0Fu) |
                       (((qh2.x >> (sub + 0u)) & 1u) << 4u)),
                 x0.x, sd);
        sd = fma(float(((qs2.x >> (nib_shift + 8u)) & 0x0Fu) |
                       (((qh2.x >> (sub + 8u)) & 1u) << 4u)),
                 x0.y, sd);
        sd = fma(float(((qs2.x >> (nib_shift + 16u)) & 0x0Fu) |
                       (((qh2.x >> (sub + 16u)) & 1u) << 4u)),
                 x0.z, sd);
        sd = fma(float(((qs2.x >> (nib_shift + 24u)) & 0x0Fu) |
                       (((qh2.x >> (sub + 24u)) & 1u) << 4u)),
                 x0.w, sd);
        sd = fma(float(((qs2.y >> (nib_shift + 0u)) & 0x0Fu) |
                       (((qh2.y >> (sub + 0u)) & 1u) << 4u)),
                 x1.x, sd);
        sd = fma(float(((qs2.y >> (nib_shift + 8u)) & 0x0Fu) |
                       (((qh2.y >> (sub + 8u)) & 1u) << 4u)),
                 x1.y, sd);
        sd = fma(float(((qs2.y >> (nib_shift + 16u)) & 0x0Fu) |
                       (((qh2.y >> (sub + 16u)) & 1u) << 4u)),
                 x1.z, sd);
        sd = fma(float(((qs2.y >> (nib_shift + 24u)) & 0x0Fu) |
                       (((qh2.y >> (sub + 24u)) & 1u) << 4u)),
                 x1.w, sd);
        acc[r] = fma(d_sc, sd, acc[r]);
        acc[r] = fma(-d_mn, sx, acc[r]);
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint n_blk = col_rem / 256u;
    const uint sub = lane >> 2u;
    const uint off = (lane & 3u) * 8u;
    const uint qh_base = 16u + off;
    const uint qs_base = 48u + 32u * (sub >> 1u) + off;
    const uint nib_shift = 4u * (sub & 1u);
    const uint x_lane_off = sub * 32u + off;
    for (uint sb = 0u; sb < n_blk; ++sb) {
      const uint b = (col_base / 256u) + sb;
      device const uchar *blk = wrow + size_t(b) * 176u;
      const half2 dd = *(device const half2 *)blk;
      const float d = float(dd.x);
      const float dmin = float(dd.y);
      bad |= !isfinite(d) || !isfinite(dmin);
      device const uint *sc32 = (device const uint *)(blk + 4u);
      uint sc = 0u;
      uint mn = 0u;
      scale_min_k4_vec(sc32[0], sc32[1], sc32[2], sub, sc, mn);
      const float d_sc = d * float(sc);
      const float d_mn = dmin * float(mn);
      const uint2 qh2 = uint2(*(device const packed_uint2 *)(blk + qh_base));
      const uint2 qs2 = uint2(*(device const packed_uint2 *)(blk + qs_base));
      const uchar4 ql = as_type<uchar4>(((qs2.x >> nib_shift) & 0x0F0F0F0Fu) |
                                        (((qh2.x >> sub) & 0x01010101u) << 4u));
      const uchar4 qh = as_type<uchar4>(((qs2.y >> nib_shift) & 0x0F0F0F0Fu) |
                                        (((qh2.y >> sub) & 0x01010101u) << 4u));
      const uint x_col = sb * 256u + x_lane_off;
      for (uint t = 0u; t < BM; ++t) {
        threadgroup const float *xp = x_tile + t * TILE_COLS + x_col;
        const float4 x0 = float4(*(threadgroup const packed_float4 *)xp);
        const float4 x1 = float4(*(threadgroup const packed_float4 *)(xp + 4u));
        float sx = 0.0f;
        sx += x0.x;
        sx += x0.y;
        sx += x0.z;
        sx += x0.w;
        sx += x1.x;
        sx += x1.y;
        sx += x1.z;
        sx += x1.w;
        float sd = 0.0f;
        sd = fma(float(ql.x), x0.x, sd);
        sd = fma(float(ql.y), x0.y, sd);
        sd = fma(float(ql.z), x0.z, sd);
        sd = fma(float(ql.w), x0.w, sd);
        sd = fma(float(qh.x), x1.x, sd);
        sd = fma(float(qh.y), x1.y, sd);
        sd = fma(float(qh.z), x1.z, sd);
        sd = fma(float(qh.w), x1.w, sd);
        acc[t] = fma(d_sc, sd, acc[t]);
        acc[t] = fma(-d_mn, sx, acc[t]);
      }
    }
  }

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint /*col_rem*/,
                                uint lane, threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b = col_base / 256u;
    const uint sub = lane >> 2u;
    const uint off = (lane & 3u) * 8u;
    const uint qh_base = 16u + off;
    const uint qs_base = 48u + 32u * (sub >> 1u) + off;
    const uint nib_shift = 4u * (sub & 1u);
    device const uchar *blk = wrow + size_t(b) * 176u;
    const float d = rd_half(blk);
    const float dmin = rd_half(blk + 2u);
    bad |= !isfinite(d) || !isfinite(dmin);
    uint sc = 0u;
    uint mn = 0u;
    scale_min_k4(blk + 4u, sub, sc, mn);
    const float d_sc = d * float(sc);
    const float d_mn = dmin * float(mn);
    device const uchar *qh = blk + qh_base;
    device const uchar *qs = blk + qs_base;
    float qv[8];
    for (uint i = 0u; i < 8u; ++i) {
      const uint lo = (uint(qs[i]) >> nib_shift) & 0x0Fu;
      const uint hi = ((uint(qh[i]) >> sub) & 1u) << 4u;
      qv[i] = float(lo | hi);
    }
    const uint x_off = sub * 32u + off;
    for (uint t = 0u; t < BM; ++t) {
      threadgroup const float *xp = x_tile + t * kTileCols + x_off;
      float sd = 0.0f;
      float sx = 0.0f;
      for (uint i = 0u; i < 8u; ++i) {
        const float xv = xp[i];
        sd = fma(qv[i], xv, sd);
        sx += xv;
      }
      acc[t] = fma(d_sc, sd, acc[t]);
      acc[t] = fma(-d_mn, sx, acc[t]);
    }
  }

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 8u;
    const uint sb = (k_base >> 5u) & 7u;
    const uint off = sub * 8u;
    device const uchar *blk = wrow + size_t(b) * 176u;
    const half2 dd = *(device const half2 *)blk;
    const float d = float(dd.x);
    const float dmin = float(dd.y);
    bad |= !isfinite(d) || !isfinite(dmin);
    device const uint *sc32 = (device const uint *)(blk + 4u);
    uint sc = 0u;
    uint mn = 0u;
    scale_min_k4_vec(sc32[0], sc32[1], sc32[2], sb, sc, mn);
    const float d_sc = d * float(sc);
    const float neg_d_mn = -(dmin * float(mn));
    const uint shift = 4u * (sb & 1u);
    const uint2 qs2 = uint2(*(device const packed_uint2 *)(blk + 48u + 32u * (sb >> 1u) + off));
    const uint2 qh2 = uint2(*(device const packed_uint2 *)(blk + 16u + off));
    const uchar4 ls0 = as_type<uchar4>((qs2.x >> shift) & 0x0F0F0F0Fu);
    const uchar4 ls1 = as_type<uchar4>((qs2.y >> shift) & 0x0F0F0F0Fu);
    const uchar4 hs0 = as_type<uchar4>(((qh2.x >> sb) & 0x01010101u) << 4u);
    const uchar4 hs1 = as_type<uchar4>(((qh2.y >> sb) & 0x01010101u) << 4u);
    out[0] = fma(d_sc, float(ls0.x | hs0.x), neg_d_mn);
    out[1] = fma(d_sc, float(ls0.y | hs0.y), neg_d_mn);
    out[2] = fma(d_sc, float(ls0.z | hs0.z), neg_d_mn);
    out[3] = fma(d_sc, float(ls0.w | hs0.w), neg_d_mn);
    out[4] = fma(d_sc, float(ls1.x | hs1.x), neg_d_mn);
    out[5] = fma(d_sc, float(ls1.y | hs1.y), neg_d_mn);
    out[6] = fma(d_sc, float(ls1.z | hs1.z), neg_d_mn);
    out[7] = fma(d_sc, float(ls1.w | hs1.w), neg_d_mn);
  }
  struct MmaCache {
    uint _unused;
  };

  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &, thread float (&out)[8], thread bool &bad) {
    dequant8(wrow, k_base, sub, out, bad);
  }

  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint col_rem,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint n_sub = col_rem >> 5u;
    for (uint sb = 0u; sb < n_sub; ++sb) {
      float wv[8];
      dequant8(wrow, col_base + sb * 32u, sub, wv, bad);
      const uint x_off = sb * 32u + sub * 8u;
      const float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
      const float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xp = x_tile + t * 256u + x_off;
        acc[t] += metal::dot(w0, float4(xp[0], xp[1], xp[2], xp[3])) +
                  metal::dot(w1, float4(xp[4], xp[5], xp[6], xp[7]));
      }
    }
  }
};

struct DotQ6K {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 256u;
    const uint sub = lane >> 2u;       // 0..7 (half = sub >> 2, q = sub & 3)
    const uint off = (lane & 3u) * 8u; // 0, 8, 16, 24
    const uint h = sub >> 2u;
    const uint q = sub & 3u;
    const uint ql_base = 64u * h + 32u * (q & 1u) + off;
    const uint qh_base = 128u + 32u * h + off;
    const uint ql_shift = 4u * (q >> 1u);
    const uint qh_shift = 2u * q;
    const uint scale_idx = 8u * h + 2u * q + (off >> 4u);
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 210u;
      const float d = rd_half(blk + 208u);
      bad |= !isfinite(d);
      const float scale = d * float(as_type<char>(blk[192u + scale_idx]));
      device const uchar *ql = blk + ql_base;
      device const uchar *qh = blk + qh_base;
      device const float *xp = xrow + b * 256u + sub * 32u + off;
      float sd = 0.0f;
      for (uint i = 0u; i < 8u; ++i) {
        const uint lo = (uint(ql[i]) >> ql_shift) & 0x0Fu;
        const uint hi = ((uint(qh[i]) >> qh_shift) & 3u) << 4u;
        sd = fma(float(int(lo | hi) - 32), xp[i], sd);
      }
      acc = fma(scale, sd, acc);
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 256u;
    const uint blk_in_step = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint h = l16 >> 3u;
    const uint q01 = (l16 >> 2u) & 1u;
    const uint off = (l16 & 3u) * 8u;
    const uint ql_base = 64u * h + 32u * q01 + off;
    const uint qh_base = 128u + 32u * h + off;
    const uint qh_shift_lo = 2u * q01;
    const uint qh_shift_hi = 2u * (q01 + 2u);
    const uint scale_idx_lo = 8u * h + 2u * q01 + (off >> 4u);
    const uint scale_idx_hi = scale_idx_lo + 4u;
    const uint x_lo_off = (4u * h + q01) * 32u + off;
    const uint x_hi_off = x_lo_off + 64u;
    for (uint b = blk_in_step; b < n_blocks; b += 2u) {
      device const float *xb = xrow + b * 256u;
      const float4 x_lo0 = float4(*(device const packed_float4 *)(xb + x_lo_off));
      const float4 x_lo1 = float4(*(device const packed_float4 *)(xb + x_lo_off + 4u));
      const float4 x_hi0 = float4(*(device const packed_float4 *)(xb + x_hi_off));
      const float4 x_hi1 = float4(*(device const packed_float4 *)(xb + x_hi_off + 4u));
      const size_t blk_off = size_t(b) * 210u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const float d = float(*(device const half *)(blk + 208u));
        bad[r] |= !isfinite(d);
        const float scale_lo = d * float(as_type<char>(blk[192u + scale_idx_lo]));
        const float scale_hi = d * float(as_type<char>(blk[192u + scale_idx_hi]));
        const ushort4 ql4 = ushort4(*(device const packed_ushort4 *)(blk + ql_base));
        const ushort4 qh4 = ushort4(*(device const packed_ushort4 *)(blk + qh_base));
        const uint ql_u0 = uint(ql4.x) | (uint(ql4.y) << 16u);
        const uint ql_u1 = uint(ql4.z) | (uint(ql4.w) << 16u);
        const uint qh_u0 = uint(qh4.x) | (uint(qh4.y) << 16u);
        const uint qh_u1 = uint(qh4.z) | (uint(qh4.w) << 16u);
        const uchar4 bl0 = as_type<uchar4>(
            (ql_u0 & 0x0F0F0F0Fu) | (((qh_u0 >> qh_shift_lo) & 0x03030303u) << 4u));
        const uchar4 bl1 = as_type<uchar4>(
            (ql_u1 & 0x0F0F0F0Fu) | (((qh_u1 >> qh_shift_lo) & 0x03030303u) << 4u));
        const uchar4 bh0 = as_type<uchar4>(
            ((ql_u0 >> 4u) & 0x0F0F0F0Fu) | (((qh_u0 >> qh_shift_hi) & 0x03030303u) << 4u));
        const uchar4 bh1 = as_type<uchar4>(
            ((ql_u1 >> 4u) & 0x0F0F0F0Fu) | (((qh_u1 >> qh_shift_hi) & 0x03030303u) << 4u));
        const float sd_lo =
            metal::dot(float4(bl0) - 32.0f, x_lo0) + metal::dot(float4(bl1) - 32.0f, x_lo1);
        const float sd_hi =
            metal::dot(float4(bh0) - 32.0f, x_hi0) + metal::dot(float4(bh1) - 32.0f, x_hi1);
        acc[r] = fma(scale_lo, sd_lo, acc[r]);
        acc[r] = fma(scale_hi, sd_hi, acc[r]);
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint n_blk = col_rem / 256u;
    const uint blk_in_step = lane >> 4u;
    if (blk_in_step >= n_blk) return;
    const uint b = (col_base / 256u) + blk_in_step;
    const uint l16 = lane & 15u;
    const uint h = l16 >> 3u;
    const uint q01 = (l16 >> 2u) & 1u;
    const uint off = (l16 & 3u) * 8u;
    const uint ql_base = 64u * h + 32u * q01 + off;
    const uint qh_base = 128u + 32u * h + off;
    const uint qh_shift_lo = 2u * q01;
    const uint qh_shift_hi = 2u * (q01 + 2u);
    const uint scale_idx_lo = 8u * h + 2u * q01 + (off >> 4u);
    const uint scale_idx_hi = scale_idx_lo + 4u;
    const uint x_lo_off = (4u * h + q01) * 32u + off;
    const uint x_hi_off = x_lo_off + 64u;
    device const uchar *blk = wrow + size_t(b) * 210u;
    const float d = float(*(device const half *)(blk + 208u));
    bad |= !isfinite(d);
    const float scale_lo = d * float(as_type<char>(blk[192u + scale_idx_lo]));
    const float scale_hi = d * float(as_type<char>(blk[192u + scale_idx_hi]));
    const ushort4 ql4 = ushort4(*(device const packed_ushort4 *)(blk + ql_base));
    const ushort4 qh4 = ushort4(*(device const packed_ushort4 *)(blk + qh_base));
    const uint ql_u0 = uint(ql4.x) | (uint(ql4.y) << 16u);
    const uint ql_u1 = uint(ql4.z) | (uint(ql4.w) << 16u);
    const uint qh_u0 = uint(qh4.x) | (uint(qh4.y) << 16u);
    const uint qh_u1 = uint(qh4.z) | (uint(qh4.w) << 16u);
    const uchar4 bl0 =
        as_type<uchar4>((ql_u0 & 0x0F0F0F0Fu) | (((qh_u0 >> qh_shift_lo) & 0x03030303u) << 4u));
    const uchar4 bl1 =
        as_type<uchar4>((ql_u1 & 0x0F0F0F0Fu) | (((qh_u1 >> qh_shift_lo) & 0x03030303u) << 4u));
    const uchar4 bh0 = as_type<uchar4>(((ql_u0 >> 4u) & 0x0F0F0F0Fu) |
                                       (((qh_u0 >> qh_shift_hi) & 0x03030303u) << 4u));
    const uchar4 bh1 = as_type<uchar4>(((ql_u1 >> 4u) & 0x0F0F0F0Fu) |
                                       (((qh_u1 >> qh_shift_hi) & 0x03030303u) << 4u));
    const uint x_blk_base = blk_in_step * 256u;
    for (uint t = 0u; t < BM; ++t) {
      threadgroup const float *xb = x_tile + t * TILE_COLS + x_blk_base;
      const float4 x_lo0 = float4(*(threadgroup const packed_float4 *)(xb + x_lo_off));
      const float4 x_lo1 = float4(*(threadgroup const packed_float4 *)(xb + x_lo_off + 4u));
      const float4 x_hi0 = float4(*(threadgroup const packed_float4 *)(xb + x_hi_off));
      const float4 x_hi1 = float4(*(threadgroup const packed_float4 *)(xb + x_hi_off + 4u));
      const float sd_lo =
          metal::dot(float4(bl0) - 32.0f, x_lo0) + metal::dot(float4(bl1) - 32.0f, x_lo1);
      const float sd_hi =
          metal::dot(float4(bh0) - 32.0f, x_hi0) + metal::dot(float4(bh1) - 32.0f, x_hi1);
      acc[t] = fma(scale_lo, sd_lo, acc[t]);
      acc[t] = fma(scale_hi, sd_hi, acc[t]);
    }
  }

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint /*col_rem*/,
                                uint lane, threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b = col_base / 256u;
    const uint sub = lane >> 2u;
    const uint off = (lane & 3u) * 8u;
    const uint h = sub >> 2u;
    const uint q = sub & 3u;
    const uint ql_base = 64u * h + 32u * (q & 1u) + off;
    const uint qh_base = 128u + 32u * h + off;
    const uint ql_shift = 4u * (q >> 1u);
    const uint qh_shift = 2u * q;
    const uint scale_idx = 8u * h + 2u * q + (off >> 4u);
    device const uchar *blk = wrow + size_t(b) * 210u;
    const float d = rd_half(blk + 208u);
    bad |= !isfinite(d);
    const float scale = d * float(as_type<char>(blk[192u + scale_idx]));
    device const uchar *ql = blk + ql_base;
    device const uchar *qh = blk + qh_base;
    float qv[8];
    for (uint i = 0u; i < 8u; ++i) {
      const uint lo = (uint(ql[i]) >> ql_shift) & 0x0Fu;
      const uint hi = ((uint(qh[i]) >> qh_shift) & 3u) << 4u;
      qv[i] = float(int(lo | hi) - 32);
    }
    const uint x_off = sub * 32u + off;
    for (uint t = 0u; t < BM; ++t) {
      threadgroup const float *xp = x_tile + t * kTileCols + x_off;
      float sd = 0.0f;
      for (uint i = 0u; i < 8u; ++i) {
        sd = fma(qv[i], xp[i], sd);
      }
      acc[t] = fma(scale, sd, acc[t]);
    }
  }

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 8u;
    const uint sb = (k_base >> 5u) & 7u;
    const uint off = sub * 8u;
    const uint h = sb >> 2u;
    const uint q = sb & 3u;
    const uint ql_off = 64u * h + 32u * (q & 1u) + off;
    const uint qh_off = 128u + 32u * h + off;
    const uint ql_shift = 4u * (q >> 1u);
    const uint qh_shift = 2u * q;
    const uint scale_idx = 8u * h + 2u * q + (off >> 4u);
    device const uchar *blk = wrow + size_t(b) * 210u;
    const float d = rd_half(blk + 208u);
    bad |= !isfinite(d);
    const float scale = d * float(as_type<char>(blk[192u + scale_idx]));
    const ushort4 ql4 = ushort4(*(device const packed_ushort4 *)(blk + ql_off));
    const ushort4 qh4 = ushort4(*(device const packed_ushort4 *)(blk + qh_off));
    const uint ql_u0 = uint(ql4.x) | (uint(ql4.y) << 16u);
    const uint ql_u1 = uint(ql4.z) | (uint(ql4.w) << 16u);
    const uint qh_u0 = uint(qh4.x) | (uint(qh4.y) << 16u);
    const uint qh_u1 = uint(qh4.z) | (uint(qh4.w) << 16u);
    const uchar4 lo0 = as_type<uchar4>((ql_u0 >> ql_shift) & 0x0F0F0F0Fu);
    const uchar4 lo1 = as_type<uchar4>((ql_u1 >> ql_shift) & 0x0F0F0F0Fu);
    const uchar4 hi0 = as_type<uchar4>(((qh_u0 >> qh_shift) & 0x03030303u) << 4u);
    const uchar4 hi1 = as_type<uchar4>(((qh_u1 >> qh_shift) & 0x03030303u) << 4u);
    out[0] = scale * float(int(lo0.x | hi0.x) - 32);
    out[1] = scale * float(int(lo0.y | hi0.y) - 32);
    out[2] = scale * float(int(lo0.z | hi0.z) - 32);
    out[3] = scale * float(int(lo0.w | hi0.w) - 32);
    out[4] = scale * float(int(lo1.x | hi1.x) - 32);
    out[5] = scale * float(int(lo1.y | hi1.y) - 32);
    out[6] = scale * float(int(lo1.z | hi1.z) - 32);
    out[7] = scale * float(int(lo1.w | hi1.w) - 32);
  }
  struct MmaCache {
    uint _unused;
  };

  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &, thread float (&out)[8], thread bool &bad) {
    dequant8(wrow, k_base, sub, out, bad);
  }

  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint col_rem,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint n_sub = col_rem >> 5u;
    for (uint sb = 0u; sb < n_sub; ++sb) {
      float wv[8];
      dequant8(wrow, col_base + sb * 32u, sub, wv, bad);
      const uint x_off = sb * 32u + sub * 8u;
      const float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
      const float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xp = x_tile + t * 256u + x_off;
        acc[t] += metal::dot(w0, float4(xp[0], xp[1], xp[2], xp[3])) +
                  metal::dot(w1, float4(xp[4], xp[5], xp[6], xp[7]));
      }
    }
  }
};

// MXFP4 (32 vals, 17 bytes/block): odd block stride requires byte-safe `uchar` loads throughout.
// Subnormal or near-subnormal UE8M0 exponents (e < 32 -> <= 2^-97) are accumulated with a 2^24
// normal boost into `acc_sub` and scaled down by 2^-24 on reduction so Apple Silicon GPU FP32 FTZ
// does not zero out normal dot products or fractional-activation intermediates.
struct DotMxfp4 {
  static inline float dot(device const uchar *wrow, device const float *xrow, uint cols, uint lane,
                          thread bool &bad) {
    const uint n_blocks = cols / 32u;
    const uint byte_idx = lane & 15u;
    const uint shift = 4u * (lane >> 4u);
    float acc = 0.0f;
    float acc_sub = 0.0f;
    bool has_sub = false;
    for (uint b = 0u; b < n_blocks; ++b) {
      device const uchar *blk = wrow + size_t(b) * 17u;
      const uint e = uint(blk[0]);
      const uint nib = (uint(blk[1u + byte_idx]) >> shift) & 0x0Fu;
      const float kv = kMxfp4Values[nib];
      const float xv = xrow[b * 32u + lane];
      if (e >= 32u) {
        const float d = as_type<float>((e - 1u) << 23u);
        bad |= !isfinite(d);
        acc = fma(kv * d, xv, acc);
      } else {
        has_sub = true;
        const float d_hi = as_type<float>((e + 23u) << 23u);
        acc_sub = fma(kv * d_hi, xv, acc_sub);
      }
    }
    if (simd_any(has_sub)) {
      for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
        acc_sub += simd_shuffle_xor(acc_sub, ushort(mask));
      }
      if (lane == 0u) {
        acc += acc_sub * kMxfp4SubInvBoost;
      }
    }
    return acc;
  }

  template <uint NR>
  static inline void dot_vec(thread device const uchar *(&wrows)[NR], device const float *xrow,
                             uint cols, uint lane, thread float (&acc)[NR],
                             thread bool (&bad)[NR]) {
    const uint n_blocks = cols / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    float acc_sub[NR];
    for (uint r = 0u; r < NR; ++r) {
      acc_sub[r] = 0.0f;
    }
    bool has_sub = false;
    for (uint b = blk_in_step; b < n_blocks; b += 4u) {
      device const float *xb = xrow + b * 32u;
      const float2 x_lo = float2(*(device const packed_float2 *)(xb + 2u * k));
      const float2 x_hi = float2(*(device const packed_float2 *)(xb + 16u + 2u * k));
      const size_t blk_off = size_t(b) * 17u;
      for (uint r = 0u; r < NR; ++r) {
        device const uchar *blk = wrows[r] + blk_off;
        const uint e = uint(blk[0]);
        const uint b0 = uint(blk[1u + 2u * k]);
        const uint b1 = uint(blk[2u + 2u * k]);
        float s = kMxfp4Values[b0 & 0x0Fu] * x_lo.x;
        s = fma(kMxfp4Values[b1 & 0x0Fu], x_lo.y, s);
        s = fma(kMxfp4Values[b0 >> 4u], x_hi.x, s);
        s = fma(kMxfp4Values[b1 >> 4u], x_hi.y, s);
        if (e >= 32u) {
          const float d = as_type<float>((e - 1u) << 23u);
          bad[r] |= !isfinite(d);
          acc[r] = fma(d, s, acc[r]);
        } else {
          has_sub = true;
          const float d_hi = as_type<float>((e + 23u) << 23u);
          acc_sub[r] = fma(d_hi, s, acc_sub[r]);
        }
      }
    }
    if (simd_any(has_sub)) {
      for (uint r = 0u; r < NR; ++r) {
        float sub_sum = acc_sub[r];
        for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
          sub_sum += simd_shuffle_xor(sub_sum, ushort(mask));
        }
        if (lane == 0u) {
          acc[r] += sub_sum * kMxfp4SubInvBoost;
        }
      }
    }
  }

  template <uint BM, uint TILE_COLS>
  static inline void accum_tile_vec(device const uchar *wrow, uint col_base, uint col_rem,
                                    uint lane, threadgroup const float *x_tile,
                                    thread float (&acc)[BM], thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    float acc_sub[BM];
    for (uint t = 0u; t < BM; ++t) {
      acc_sub[t] = 0.0f;
    }
    bool has_sub = false;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 17u;
      const uint e = uint(blk[0]);
      const uint b0 = uint(blk[1u + 2u * k]);
      const uint b1 = uint(blk[2u + 2u * k]);
      const float w0 = kMxfp4Values[b0 & 0x0Fu];
      const float w1 = kMxfp4Values[b1 & 0x0Fu];
      const float w2 = kMxfp4Values[b0 >> 4u];
      const float w3 = kMxfp4Values[b1 >> 4u];
      const uint x_col = sb * 32u + 2u * k;
      if (e >= 32u) {
        const float d = as_type<float>((e - 1u) << 23u);
        bad |= !isfinite(d);
        for (uint t = 0u; t < BM; ++t) {
          threadgroup const float *xb = x_tile + t * TILE_COLS + x_col;
          const float2 x_lo = float2(*(threadgroup const packed_float2 *)xb);
          const float2 x_hi = float2(*(threadgroup const packed_float2 *)(xb + 16u));
          float s = w0 * x_lo.x;
          s = fma(w1, x_lo.y, s);
          s = fma(w2, x_hi.x, s);
          s = fma(w3, x_hi.y, s);
          acc[t] = fma(d, s, acc[t]);
        }
      } else {
        has_sub = true;
        const float d_hi = as_type<float>((e + 23u) << 23u);
        for (uint t = 0u; t < BM; ++t) {
          threadgroup const float *xb = x_tile + t * TILE_COLS + x_col;
          const float2 x_lo = float2(*(threadgroup const packed_float2 *)xb);
          const float2 x_hi = float2(*(threadgroup const packed_float2 *)(xb + 16u));
          float s = w0 * x_lo.x;
          s = fma(w1, x_lo.y, s);
          s = fma(w2, x_hi.x, s);
          s = fma(w3, x_hi.y, s);
          acc_sub[t] = fma(d_hi, s, acc_sub[t]);
        }
      }
    }
    if (simd_any(has_sub)) {
      for (uint t = 0u; t < BM; ++t) {
        float sub_sum = acc_sub[t];
        for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
          sub_sum += simd_shuffle_xor(sub_sum, ushort(mask));
        }
        if (lane == 0u) {
          acc[t] += sub_sum * kMxfp4SubInvBoost;
        }
      }
    }
  }

  // Folds `acc_sub * 2^-24` per 256-column tile rather than row-wide like `dot_vec`, which can
  // differ by ~1 ULP on multi-tile rows with `e < 32` scales.
  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint blk_in_step = lane >> 3u;
    const uint k = lane & 7u;
    float acc_sub[BM];
    for (uint t = 0u; t < BM; ++t) {
      acc_sub[t] = 0.0f;
    }
    bool has_sub = false;
    for (uint sb = blk_in_step; sb < n_sub; sb += 4u) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 17u;
      const uint e = uint(blk[0]);
      const uint b0 = uint(blk[1u + 2u * k]);
      const uint b1 = uint(blk[2u + 2u * k]);
      const float w0 = kMxfp4Values[b0 & 0x0Fu];
      const float w1 = kMxfp4Values[b1 & 0x0Fu];
      const float w2 = kMxfp4Values[b0 >> 4u];
      const float w3 = kMxfp4Values[b1 >> 4u];
      const uint x_base = sb * 32u + 2u * k;
      if (e >= 32u) {
        const float d = as_type<float>((e - 1u) << 23u);
        bad |= !isfinite(d);
        for (uint t = 0u; t < BM; ++t) {
          threadgroup const float *xb = x_tile + t * kTileCols + x_base;
          float s = w0 * xb[0];
          s = fma(w1, xb[1], s);
          s = fma(w2, xb[16], s);
          s = fma(w3, xb[17], s);
          acc[t] = fma(d, s, acc[t]);
        }
      } else {
        has_sub = true;
        const float d_hi = as_type<float>((e + 23u) << 23u);
        for (uint t = 0u; t < BM; ++t) {
          threadgroup const float *xb = x_tile + t * kTileCols + x_base;
          float s = w0 * xb[0];
          s = fma(w1, xb[1], s);
          s = fma(w2, xb[16], s);
          s = fma(w3, xb[17], s);
          acc_sub[t] = fma(d_hi, s, acc_sub[t]);
        }
      }
    }
    if (simd_any(has_sub)) {
      for (uint t = 0u; t < BM; ++t) {
        float sub_sum = acc_sub[t];
        for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
          sub_sum += simd_shuffle_xor(sub_sum, ushort(mask));
        }
        if (lane == 0u) {
          acc[t] += sub_sum * kMxfp4SubInvBoost;
        }
      }
    }
  }

  static inline void dequant8(device const uchar *wrow, uint k_base, uint sub,
                              thread float (&out)[8], thread bool &bad) {
    const uint b = k_base >> 5u;
    device const uchar *blk = wrow + size_t(b) * 17u;
    const uint e = uint(blk[0]);
    const uint hi = sub >> 1u;
    const uint byte_off = (sub & 1u) * 8u;
    const uint shift = hi * 4u;
    device const uchar *qs = blk + 1u + byte_off;
    if (e >= 2u) {
      const float d = as_type<float>((e - 1u) << 23u);
      bad |= !isfinite(d);
      for (uint i = 0u; i < 8u; ++i) {
        out[i] = d * kMxfp4Values[(uint(qs[i]) >> shift) & 0x0Fu];
      }
    } else {
      const float d_hi = as_type<float>((e + 1u) << 23u);
      for (uint i = 0u; i < 8u; ++i) {
        out[i] = (kMxfp4Values[(uint(qs[i]) >> shift) & 0x0Fu] * 0.25f) * d_hi;
      }
    }
  }

  struct MmaCache {
    uint _unused;
  };

  static inline void dequant8_cached(device const uchar *wrow, uint k_base, uint /*cols*/, uint sub,
                                     thread MmaCache &, thread float (&out)[8], thread bool &bad) {
    dequant8(wrow, k_base, sub, out, bad);
  }

  static inline void accum_small_tile(device const uchar *wrow, uint col_base, uint col_rem,
                                      uint sub, uint count, threadgroup const float *x_tile,
                                      thread float (&acc)[4], thread bool &bad) {
    const uint n_sub = col_rem >> 5u;
    for (uint sb = 0u; sb < n_sub; ++sb) {
      float wv[8];
      dequant8(wrow, col_base + sb * 32u, sub, wv, bad);
      const uint x_off = sb * 32u + sub * 8u;
      const float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
      const float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
      for (uint t = 0u; t < count; ++t) {
        threadgroup const float *xp = x_tile + t * 256u + x_off;
        acc[t] += metal::dot(w0, float4(xp[0], xp[1], xp[2], xp[3])) +
                  metal::dot(w1, float4(xp[4], xp[5], xp[6], xp[7]));
      }
    }
  }
};

template <typename Dot>
static void gguf_dense_body(device const uchar *w, device const float *x, device float *y,
                            device atomic_uint *nonfinite, constant GgufDenseParams &p, uint lane,
                            uint group, uint2 gid) {
  const uint row = gid.x * kGroups + group;
  const uint t = gid.y;
  if (row >= p.rows || t >= p.m) return;
  device const uchar *wrow = w + size_t(row) * size_t(p.row_bytes);
  device const float *xrow = x + size_t(t) * size_t(p.ld_x);
  bool bad = false;
  float acc = Dot::dot(wrow, xrow, p.cols, lane, bad);
  bad = simd_any(bad);
  for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
    acc += simd_shuffle_xor(acc, ushort(mask));
  }
  if (lane == 0u) {
    if (bad) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    } else {
      y[size_t(t) * size_t(p.ld_y) + size_t(row)] = acc;
    }
  }
}

template <typename Dot, uint NR>
static void gguf_dense_vec_body(device const uchar *w, device const float *x, device float *y,
                                device atomic_uint *nonfinite, constant GgufDenseParams &p,
                                uint lane, uint group, uint2 gid) {
  const uint row0 = gid.x * kGroups + group * NR;
  const uint t = gid.y;
  if (row0 >= p.rows || t >= p.m) return;
  const uint n_valid = min(NR, p.rows - row0);
  device const uchar *wrows[NR];
  float acc[NR];
  bool bad[NR];
  for (uint r = 0u; r < NR; ++r) {
    const uint row_idx = row0 + min(r, n_valid - 1u);
    wrows[r] = w + size_t(row_idx) * size_t(p.row_bytes);
    acc[r] = 0.0f;
    bad[r] = false;
  }
  device const float *xrow = x + size_t(t) * size_t(p.ld_x);
  Dot::template dot_vec<NR>(wrows, xrow, p.cols, lane, acc, bad);
  for (uint r = 0u; r < NR; ++r) {
    if (r >= n_valid) break;
    const bool row_bad = simd_any(bad[r]);
    float sum = acc[r];
    for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
      sum += simd_shuffle_xor(sum, ushort(mask));
    }
    if (lane == 0u) {
      if (row_bad) {
        atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
      } else {
        y[size_t(t) * size_t(p.ld_y) + size_t(row0 + r)] = sum;
      }
    }
  }
}

template <typename Dot, uint BM>
static void gguf_dense_tile_m_body(device const uchar *w, device const float *x, device float *y,
                                   device atomic_uint *nonfinite, constant GgufDenseParams &p,
                                   threadgroup float *x_tile, uint lane, uint group, uint tid,
                                   uint2 gid) {
  const uint row = gid.x * kGroups + group;
  const uint t_base = gid.y * BM;
  const bool row_valid = (row < p.rows);
  device const uchar *wrow = row_valid ? (w + size_t(row) * size_t(p.row_bytes)) : w;

  float acc[BM];
  for (uint t = 0u; t < BM; ++t) {
    acc[t] = 0.0f;
  }
  bool bad = false;

  const uint c2 = tid * 2u;
  for (uint col_base = 0u; col_base < p.cols; col_base += kSmallTileCols) {
    const uint col_rem = min(kSmallTileCols, p.cols - col_base);
    for (uint t = 0u; t < BM; ++t) {
      const uint row_x = t_base + t;
      threadgroup float *xd = x_tile + t * kSmallTileCols + c2;
      if (row_x < p.m && c2 < col_rem) {
        const float2 xv = float2(
            *(device const packed_float2 *)(x + size_t(row_x) * size_t(p.ld_x) +
                                            size_t(col_base + c2)));
        xd[0] = xv.x;
        xd[1] = xv.y;
      } else {
        xd[0] = 0.0f;
        xd[1] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_valid) {
      Dot::template accum_tile_vec<BM, kSmallTileCols>(wrow, col_base, col_rem, lane, x_tile, acc,
                                                       bad);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!row_valid) return;
  if (simd_any(bad)) {
    if (lane == 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
    return;
  }
  for (uint t = 0u; t < BM; ++t) {
    const uint row_y = t_base + t;
    if (row_y >= p.m) break;
    float sum = acc[t];
    for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
      sum += simd_shuffle_xor(sum, ushort(mask));
    }
    if (lane == 0u) {
      y[size_t(row_y) * size_t(p.ld_y) + size_t(row)] = sum;
    }
  }
}

template <typename Dot, uint BM>
static void gguf_gemm_body(device const uchar *w, device const float *x, device float *y,
                           device atomic_uint *nonfinite, constant GgufDenseParams &p,
                           threadgroup float *x_tile, uint lane, uint group, uint tid, uint2 gid) {
  const uint row = gid.x * kGroups + group;
  const uint t_base = gid.y * BM;
  const bool row_valid = (row < p.rows);
  device const uchar *wrow = row_valid ? (w + size_t(row) * size_t(p.row_bytes)) : w;

  float acc[BM];
  for (uint t = 0u; t < BM; ++t) {
    acc[t] = 0.0f;
  }
  bool bad = false;

  for (uint col_base = 0u; col_base < p.cols; col_base += kTileCols) {
    const uint col_rem = min(kTileCols, p.cols - col_base);
    for (uint t = 0u; t < BM; ++t) {
      const uint row_x = t_base + t;
      x_tile[t * kTileCols + tid] =
          (row_x < p.m && tid < col_rem)
              ? x[size_t(row_x) * size_t(p.ld_x) + size_t(col_base + tid)]
              : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_valid) {
      Dot::template accum_tile<BM>(wrow, col_base, col_rem, lane, x_tile, acc, bad);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!row_valid) return;
  bad = simd_any(bad);
  for (uint t = 0u; t < BM; ++t) {
    for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
      acc[t] += simd_shuffle_xor(acc[t], ushort(mask));
    }
  }
  if (lane == 0u) {
    if (bad) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    } else {
      for (uint t = 0u; t < BM; ++t) {
        const uint row_y = t_base + t;
        if (row_y < p.m) {
          y[size_t(row_y) * size_t(p.ld_y) + size_t(row)] = acc[t];
        }
      }
    }
  }
}

// Hardware simdgroup_float8x8 quantized dense GEMM for prefill (m >= 16).
// Tile: BM = 32 tokens x BN = 32 rows x BK = 32 cols, 128 threads/TG (4 simdgroups in 2x2 grid).
// Each SG computes a 16x16 output sub-tile (2x2 simdgroup_float8x8 accumulators) over cooperatively
// loaded x_tile[32][36] and dequantized w_tile[32][36] (9.2 KiB TG memory, full FP32 accuracy).
template <typename Dot>
static void gguf_gemm_mma_body(device const uchar *w, device const float *x, device float *y,
                               device atomic_uint *nonfinite, constant GgufDenseParams &p,
                               threadgroup float *x_tile, threadgroup float *w_tile,
                               threadgroup uint *sg_bad, uint tid, uint sg, uint2 gid) {
  const uint r_base = gid.x * 32u;
  const uint t_base = gid.y * 32u;
  if (r_base >= p.rows || t_base >= p.m) return;

  const uint sg_m = sg & 1u;
  const uint sg_n = sg >> 1u;
  const uint m0 = sg_m * 16u;
  const uint n0 = sg_n * 16u;

  simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint row_local = tid >> 2u;   // 0..31
  const uint sub = tid & 3u;          // 0..3 -> 8 cols
  const uint t_idx = t_base + row_local;
  const uint r_idx = r_base + row_local;
  const bool t_valid = (t_idx < p.m);
  const bool r_valid = (r_idx < p.rows);
  device const float *x_row = t_valid ? (x + size_t(t_idx) * size_t(p.ld_x)) : x;
  device const uchar *w_row = r_valid ? (w + size_t(r_idx) * size_t(p.row_bytes)) : w;
  bool bad = false;
  typename Dot::MmaCache mma_cache;

  for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
    const uint k_off = k_base + sub * 8u;
    threadgroup float *xdst = x_tile + row_local * 36u + sub * 8u;
    if (t_valid) {
      const float4 x0 = float4(*(device const packed_float4 *)(x_row + k_off));
      const float4 x1 = float4(*(device const packed_float4 *)(x_row + k_off + 4u));
      xdst[0] = x0.x;
      xdst[1] = x0.y;
      xdst[2] = x0.z;
      xdst[3] = x0.w;
      xdst[4] = x1.x;
      xdst[5] = x1.y;
      xdst[6] = x1.z;
      xdst[7] = x1.w;
    } else {
      for (uint i = 0u; i < 8u; ++i) xdst[i] = 0.0f;
    }

    threadgroup float *wdst = w_tile + row_local * 36u + sub * 8u;
    if (r_valid) {
      float wv[8];
      Dot::dequant8_cached(w_row, k_base, p.cols, sub, mma_cache, wv, bad);
      for (uint i = 0u; i < 8u; ++i) wdst[i] = wv[i];
    } else {
      for (uint i = 0u; i < 8u; ++i) wdst[i] = 0.0f;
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

  const bool sbad = simd_any(bad);
  if ((tid & 31u) == 0u) {
    sg_bad[sg] = sbad ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3]) != 0u) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
    return;
  }

  simdgroup_store(C00, x_tile + (m0 + 0u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C01, x_tile + (m0 + 0u) * 32u + (n0 + 8u), 32u);
  simdgroup_store(C10, x_tile + (m0 + 8u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C11, x_tile + (m0 + 8u) * 32u + (n0 + 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_valid) {
    const uint rn0 = sub * 8u;
    device float *y_row = y + size_t(t_idx) * size_t(p.ld_y) + size_t(r_base + rn0);
    threadgroup const float *src = x_tile + row_local * 32u + rn0;
    for (uint i = 0u; i < 8u; ++i) {
      if (r_base + rn0 + i < p.rows) {
        y_row[i] = src[i];
      }
    }
  }
}

// Wide-M hardware simdgroup_float8x8 quantized dense GEMM for prefill (m >= 48).
// Tile: BM = 64 tokens x BN = 32 rows x BK = 32 cols, 128 threads/TG (4 SGs in 2x2 grid).
// Each SG computes a 32x16 output sub-tile (4x2 = 8 simdgroup_float8x8 accumulators): halves
// weight DRAM reads and dequant ALU relative to 32x32 while keeping full BN = 32 TG parallelism
// and 13.5 KiB TG memory (2 TGs/core = 8 SGs/core) with full FP32 accuracy.
template <typename Dot>
static void gguf_gemm_mma64_body(device const uchar *w, device const float *x, device float *y,
                                 device atomic_uint *nonfinite, constant GgufDenseParams &p,
                                 threadgroup float *smem, threadgroup uint *sg_bad, uint tid,
                                 uint sg, uint2 gid) {
  const uint r_base = gid.x * 32u;
  const uint t_base = gid.y * 64u;
  if (r_base >= p.rows || t_base >= p.m) return;

  threadgroup float *x_tile = smem;               // 64 * 36 = 2304 floats
  threadgroup float *w_tile = smem + 64u * 36u;   // 32 * 36 = 1152 floats

  const uint sg_m = sg & 1u;   // 0..1 -> 32 tokens
  const uint sg_n = sg >> 1u;  // 0..1 -> 16 rows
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
  device const uchar *w_row = r_valid ? (w + size_t(r_idx) * size_t(p.row_bytes)) : w;
  bool bad = false;
  typename Dot::MmaCache mma_cache;

  for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
    const uint k_off = k_base + sub * 8u;
    threadgroup float *xdst0 = x_tile + row_local * 36u + sub * 8u;
    if (t_valid0) {
      const float4 x0 = float4(*(device const packed_float4 *)(x_row0 + k_off));
      const float4 x1 = float4(*(device const packed_float4 *)(x_row0 + k_off + 4u));
      xdst0[0] = x0.x;
      xdst0[1] = x0.y;
      xdst0[2] = x0.z;
      xdst0[3] = x0.w;
      xdst0[4] = x1.x;
      xdst0[5] = x1.y;
      xdst0[6] = x1.z;
      xdst0[7] = x1.w;
    } else {
      for (uint i = 0u; i < 8u; ++i) xdst0[i] = 0.0f;
    }
    threadgroup float *xdst1 = x_tile + (32u + row_local) * 36u + sub * 8u;
    if (t_valid1) {
      const float4 x0 = float4(*(device const packed_float4 *)(x_row1 + k_off));
      const float4 x1 = float4(*(device const packed_float4 *)(x_row1 + k_off + 4u));
      xdst1[0] = x0.x;
      xdst1[1] = x0.y;
      xdst1[2] = x0.z;
      xdst1[3] = x0.w;
      xdst1[4] = x1.x;
      xdst1[5] = x1.y;
      xdst1[6] = x1.z;
      xdst1[7] = x1.w;
    } else {
      for (uint i = 0u; i < 8u; ++i) xdst1[i] = 0.0f;
    }

    threadgroup float *wdst = w_tile + row_local * 36u + sub * 8u;
    if (r_valid) {
      float wv[8];
      Dot::dequant8_cached(w_row, k_base, p.cols, sub, mma_cache, wv, bad);
      for (uint i = 0u; i < 8u; ++i) wdst[i] = wv[i];
    } else {
      for (uint i = 0u; i < 8u; ++i) wdst[i] = 0.0f;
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

  const bool sbad = simd_any(bad);
  if ((tid & 31u) == 0u) {
    sg_bad[sg] = sbad ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3]) != 0u) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
    return;
  }

  // All 64x32 = 2048 outputs fit inside `smem` (3456 floats) in a single store pass.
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
      if (r_base + rn0 + i < p.rows) {
        y_row[i] = src[i];
      }
    }
  }
  if (t_valid1) {
    device float *y_row = y + size_t(t_idx1) * size_t(p.ld_y) + size_t(r_base + rn0);
    threadgroup const float *src = smem + (32u + row_local) * 32u + rn0;
    for (uint i = 0u; i < 8u; ++i) {
      if (r_base + rn0 + i < p.rows) {
        y_row[i] = src[i];
      }
    }
  }
}

// Wide-MN hardware simdgroup_float8x8 quantized dense GEMM for prefill (m >= 48).
// Tile: BM = 64 tokens x BN = 64 rows x BK = 32 cols, 256 threads/TG (8 SGs in 2x4 grid).
// Each SG computes a 32x16 output sub-tile (4x2 = 8 simdgroup_float8x8 accumulators): keeps full
// 8 SGs/core residency in 18 KiB TG memory while halving activation loads/TG writes per row and
// keeping dequant work at 8 weights/thread, with full FP32 accuracy.
template <typename Dot>
static void gguf_gemm_mma64x64_body(device const uchar *w, device const float *x, device float *y,
                                    device atomic_uint *nonfinite, constant GgufDenseParams &p,
                                    threadgroup float *smem, threadgroup uint *sg_bad, uint tid,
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
  device const uchar *w_row = r_valid ? (w + size_t(r_idx) * size_t(p.row_bytes)) : w;
  bool bad = false;
  typename Dot::MmaCache mma_cache;

  for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
    const uint k_off = k_base + sub * 8u;
    threadgroup float *xdst = x_tile + row_local * 36u + sub * 8u;
    if (t_valid) {
      *(threadgroup float4 *)(xdst + 0u) = float4(*(device const packed_float4 *)(x_row + k_off));
      *(threadgroup float4 *)(xdst + 4u) =
          float4(*(device const packed_float4 *)(x_row + k_off + 4u));
    } else {
      *(threadgroup float4 *)(xdst + 0u) = float4(0.0f);
      *(threadgroup float4 *)(xdst + 4u) = float4(0.0f);
    }

    threadgroup float *wdst = w_tile + row_local * 36u + sub * 8u;
    if (r_valid) {
      float wv[8];
      Dot::dequant8_cached(w_row, k_base, p.cols, sub, mma_cache, wv, bad);
      *(threadgroup float4 *)(wdst + 0u) = float4(wv[0], wv[1], wv[2], wv[3]);
      *(threadgroup float4 *)(wdst + 4u) = float4(wv[4], wv[5], wv[6], wv[7]);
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

  const bool sbad = simd_any(bad);
  if ((tid & 31u) == 0u) {
    sg_bad[sg] = sbad ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3] | sg_bad[4] | sg_bad[5] | sg_bad[6] |
       sg_bad[7]) != 0u) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    }
    return;
  }

  // All 64x64 = 4096 outputs fit inside `smem` (4608 floats) in a single store pass.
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
      if (r_base + rn0 + i < p.rows) {
        y_row[i] = src[i];
      }
    }
  }
}

template <typename Dot>
static void gguf_expert_body(device const uchar *w_stack, device const int *ids,
                             device const float *x, device float *y, device atomic_uint *nonfinite,
                             constant GgufExpertParams &p, uint lane, uint group, uint2 gid) {
  const uint row = gid.x * kGroups + group;
  const uint slot = gid.y;
  if (row >= p.rows || slot >= p.n_used) return;
  const int id = ids[slot];
  if (id < 0 || uint(id) >= p.n_expert) {
    if (lane == 0u) {
      y[size_t(slot) * size_t(p.y_slot_stride) + size_t(row)] = as_type<float>(kQuietNaNBits);
    }
    return;
  }
  const size_t expert_row = size_t(uint(id)) * size_t(p.rows) + size_t(row);
  device const uchar *wrow = w_stack + expert_row * size_t(p.row_bytes);
  device const float *xrow = (p.x_per_slot != 0u) ? (x + size_t(slot) * size_t(p.cols)) : x;
  bool bad = false;
  float acc = Dot::dot(wrow, xrow, p.cols, lane, bad);
  bad = simd_any(bad);
  for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
    acc += simd_shuffle_xor(acc, ushort(mask));
  }
  if (lane == 0u) {
    if (bad) {
      atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    } else {
      y[size_t(slot) * size_t(p.y_slot_stride) + size_t(row)] = acc;
    }
  }
}

template <typename Dot, uint NR>
static void gguf_expert_vec_body(device const uchar *w_stack, device const int *ids,
                                 device const float *x, device float *y,
                                 device atomic_uint *nonfinite, constant GgufExpertParams &p,
                                 uint lane, uint group, uint2 gid) {
  const uint row0 = gid.x * kGroups + group * NR;
  const uint slot = gid.y;
  if (row0 >= p.rows || slot >= p.n_used) return;
  const uint n_valid = min(NR, p.rows - row0);
  const int id = ids[slot];
  if (id < 0 || uint(id) >= p.n_expert) {
    if (lane == 0u) {
      for (uint r = 0u; r < n_valid; ++r) {
        y[size_t(slot) * size_t(p.y_slot_stride) + size_t(row0 + r)] = as_type<float>(kQuietNaNBits);
      }
    }
    return;
  }
  const size_t expert_base = size_t(uint(id)) * size_t(p.rows);
  device const uchar *wrows[NR];
  float acc[NR];
  bool bad[NR];
  for (uint r = 0u; r < NR; ++r) {
    const uint row_idx = row0 + min(r, n_valid - 1u);
    wrows[r] = w_stack + (expert_base + size_t(row_idx)) * size_t(p.row_bytes);
    acc[r] = 0.0f;
    bad[r] = false;
  }
  device const float *xrow = (p.x_per_slot != 0u) ? (x + size_t(slot) * size_t(p.cols)) : x;
  Dot::template dot_vec<NR>(wrows, xrow, p.cols, lane, acc, bad);
  for (uint r = 0u; r < NR; ++r) {
    if (r >= n_valid) break;
    const bool row_bad = simd_any(bad[r]);
    float sum = acc[r];
    for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
      sum += simd_shuffle_xor(sum, ushort(mask));
    }
    if (lane == 0u) {
      if (row_bad) {
        atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
      } else {
        y[size_t(slot) * size_t(p.y_slot_stride) + size_t(row0 + r)] = sum;
      }
    }
  }
}

static inline float gguf_silu(float gate) {
  return precise::divide(gate, 1.0f + precise::exp(-gate));
}

// Fused routed-expert gate + up + SwiGLU for single-token decode: reads each x vector once across
// NR gate rows and NR up rows (2*NR total rows per simdgroup), applies exact SwiGLU in registers,
// and writes directly to `act`, eliminating two dispatches and all gate_up intermediate traffic.
template <typename Dot, uint NR>
static void gguf_expert_swiglu_body(device const uchar *w_gate, device const uchar *w_up,
                                    device const int *ids, device const float *x,
                                    device float *act, device atomic_uint *nonfinite,
                                    constant GgufExpertParams &p, uint lane, uint group,
                                    uint2 gid) {
  const uint row0 = gid.x * kGroups + group * NR;
  const uint slot = gid.y;
  if (row0 >= p.rows || slot >= p.n_used) return;
  const uint n_valid = min(NR, p.rows - row0);
  const int id = ids[slot];
  if (id < 0 || uint(id) >= p.n_expert) {
    if (lane == 0u) {
      for (uint r = 0u; r < n_valid; ++r) {
        act[size_t(slot) * size_t(p.y_slot_stride) + size_t(row0 + r)] =
            as_type<float>(kQuietNaNBits);
      }
    }
    return;
  }
  const size_t expert_base = size_t(uint(id)) * size_t(p.rows);
  device const uchar *wrows[2u * NR];
  float acc[2u * NR];
  bool bad[2u * NR];
  for (uint r = 0u; r < NR; ++r) {
    const size_t row_off = (expert_base + size_t(row0 + min(r, n_valid - 1u))) * size_t(p.row_bytes);
    wrows[r] = w_gate + row_off;
    wrows[NR + r] = w_up + row_off;
    acc[r] = 0.0f;
    acc[NR + r] = 0.0f;
    bad[r] = false;
    bad[NR + r] = false;
  }
  device const float *xrow = (p.x_per_slot != 0u) ? (x + size_t(slot) * size_t(p.cols)) : x;
  Dot::template dot_vec<2u * NR>(wrows, xrow, p.cols, lane, acc, bad);
  for (uint r = 0u; r < NR; ++r) {
    if (r >= n_valid) break;
    const bool row_bad = simd_any(bad[r] || bad[NR + r]);
    float g = acc[r];
    float u = acc[NR + r];
    for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
      g += simd_shuffle_xor(g, ushort(mask));
      u += simd_shuffle_xor(u, ushort(mask));
    }
    if (lane == 0u) {
      if (row_bad) {
        atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
      } else {
        act[size_t(slot) * size_t(p.y_slot_stride) + size_t(row0 + r)] = gguf_silu(g) * u;
      }
    }
  }
}

static inline void emit_moe_work_tiles(device uint *tiles, uint max_tiles, uint e, uint off,
                                       uint c, thread uint &w0, thread uint &w1, thread uint &w2) {
  if (c == 0u) return;
  for (uint base = 0u; base < c; base += 32u) {
    const uint cnt = min(32u, c - base);
    uint pos;
    if (cnt > 16u) {
      pos = w0++;
    } else if (cnt >= 5u) {
      pos = w1++;
    } else {
      pos = w2++;
    }
    if (pos < max_tiles) {
      tiles[pos * 2u] = (e << 6u) | cnt;
      tiles[pos * 2u + 1u] = off + base;
    }
  }
}

// Computes each active lane's ascending rank and total multiplicity for equal expert ids across
// a 32-lane simdgroup. Keep `simd_shuffle` outside any lane-divergent branch.
static inline void moe_warp_match_rank(uint my_e, uint lane, thread uint &eq_before,
                                       thread uint &eq_total) {
  eq_before = 0u;
  eq_total = 0u;
  for (uint l = 0u; l < 32u; ++l) {
    const uint oe = simd_shuffle(my_e, ushort(l));
    if (my_e != 0xFFFFFFFFu && oe == my_e) {
      eq_total += 1u;
      if (l < lane) eq_before += 1u;
    }
  }
}

// Groups `n_tokens * top_k` routed-expert assignments by expert id on the device into CSR ranges
// `expert_bounds[0..n_expert+1]`, source token indices `ids_src[slot]`, destination slot indices
// `ids_dst[slot]`, and LPT-ordered flat `BM = 32` work tiles at `expert_bounds[n_expert+1..]`
// (`total_tiles`, followed by `(expert << 6 | count, base)` pairs ordered 17..32, 5..16, 1..4).
// For `n_expert <= 512`, eight simdgroups scan contiguous slot slices using 16,548 B of
// threadgroup memory (zero histogram/scatter atomics) and emit `ids_src`/`ids_dst` in exact
// ascending slot order. Larger expert counts use a deterministic serial fallback.
kernel void gguf_moe_group_ids(device const int *ids [[buffer(0)]],
                               device uint *expert_bounds [[buffer(1)]],
                               device uint *ids_src [[buffer(2)]],
                               device uint *ids_dst [[buffer(3)]],
                               device atomic_uint *nonfinite [[buffer(4)]],
                               constant GgufMoeGroupParams &p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint n_slots = p.n_tokens * p.top_k;
  device uint *tiles = expert_bounds + p.n_expert + 2u;
  if (p.n_expert <= 512u) {
    threadgroup uint tg_sg_hist[8u * 512u];
    threadgroup uint tg_sg_sums[16];
    threadgroup uint tg_b_sums[24];
    threadgroup atomic_uint tg_bad;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint hist_len = 8u * p.n_expert;

    if (tid == 0u) {
      atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
    }
    for (uint i = tid; i < hist_len; i += 256u) {
      tg_sg_hist[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partition [0, n_slots) into 8 contiguous ascending slices, one per simdgroup.
    const uint slice = (n_slots + 7u) >> 3u;
    const uint sg_start = min(sg * slice, n_slots);
    const uint sg_end = min(sg_start + slice, n_slots);
    threadgroup uint *my_hist = tg_sg_hist + sg * p.n_expert;

    // Pass 1: zero-atomic per-simdgroup histogram and bounds validation.
    for (uint base = sg_start; base < sg_end; base += 32u) {
      const uint s = base + lane;
      uint my_e = 0xFFFFFFFFu;
      if (s < sg_end) {
        const int id = ids[s];
        if (id < 0 || uint(id) >= p.n_expert) {
          atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
        } else {
          my_e = uint(id);
        }
      }
      uint eq_before, eq_total;
      moe_warp_match_rank(my_e, lane, eq_before, eq_total);
      if (my_e != 0xFFFFFFFFu && eq_before == 0u) {
        my_hist[my_e] += eq_total;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
        expert_bounds[p.n_expert + 1u] = 0u;
      }
      for (uint e = tid; e <= p.n_expert; e += 256u) {
        expert_bounds[e] = 0u;
      }
      return;
    }

    // Parallel exclusive prefix sum over experts 0..min(256, n_expert).
    uint c0 = 0u;
    if (tid < p.n_expert) {
      for (uint g = 0u; g < 8u; ++g) {
        c0 += tg_sg_hist[g * p.n_expert + tid];
      }
    }
    const uint pre0 = simd_prefix_exclusive_sum(c0);
    if (lane == 31u) {
      tg_sg_sums[sg] = pre0 + c0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint run = 0u;
      for (uint g = 0u; g < 8u; ++g) {
        const uint v = tg_sg_sums[g];
        tg_sg_sums[g] = run;
        run += v;
      }
      tg_sg_sums[8u] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off0 = 0u;
    if (tid < p.n_expert) {
      off0 = pre0 + tg_sg_sums[sg];
      expert_bounds[tid] = off0;
      uint run = off0;
      for (uint g = 0u; g < 8u; ++g) {
        const uint idx = g * p.n_expert + tid;
        const uint v = tg_sg_hist[idx];
        tg_sg_hist[idx] = run;
        run += v;
      }
    }

    // Second pass for experts 256..n_expert when n_expert > 256.
    uint c1 = 0u;
    uint off1 = 0u;
    if (p.n_expert > 256u) {
      const uint e1 = 256u + tid;
      if (e1 < p.n_expert) {
        for (uint g = 0u; g < 8u; ++g) {
          c1 += tg_sg_hist[g * p.n_expert + e1];
        }
      }
      const uint pre1 = simd_prefix_exclusive_sum(c1);
      if (lane == 31u) {
        tg_sg_sums[sg] = pre1 + c1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        uint run = tg_sg_sums[8u];
        for (uint g = 0u; g < 8u; ++g) {
          const uint v = tg_sg_sums[g];
          tg_sg_sums[g] = run;
          run += v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (e1 < p.n_expert) {
        off1 = pre1 + tg_sg_sums[sg];
        expert_bounds[e1] = off1;
        uint run = off1;
        for (uint g = 0u; g < 8u; ++g) {
          const uint idx = g * p.n_expert + e1;
          const uint v = tg_sg_hist[idx];
          tg_sg_hist[idx] = run;
          run += v;
        }
      }
    }

    if (tid == 0u) {
      expert_bounds[p.n_expert] = n_slots;
    }

    // Deterministic LPT work-tile prefix sum: bucket 0 (17..32), bucket 1 (5..16), bucket 2 (1..4).
    const uint r0 = c0 & 31u;
    const uint r1 = c1 & 31u;
    const uint b0 = (c0 >> 5u) + ((r0 > 16u) ? 1u : 0u) + (c1 >> 5u) + ((r1 > 16u) ? 1u : 0u);
    const uint b1 = ((r0 >= 5u && r0 <= 16u) ? 1u : 0u) + ((r1 >= 5u && r1 <= 16u) ? 1u : 0u);
    const uint b2 = ((r0 >= 1u && r0 <= 4u) ? 1u : 0u) + ((r1 >= 1u && r1 <= 4u) ? 1u : 0u);
    const uint p0 = simd_prefix_exclusive_sum(b0);
    const uint p1 = simd_prefix_exclusive_sum(b1);
    const uint p2 = simd_prefix_exclusive_sum(b2);
    if (lane == 31u) {
      tg_b_sums[sg] = p0 + b0;
      tg_b_sums[8u + sg] = p1 + b1;
      tg_b_sums[16u + sg] = p2 + b2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint run = 0u;
      for (uint g = 0u; g < 24u; ++g) {
        const uint v = tg_b_sums[g];
        tg_b_sums[g] = run;
        run += v;
      }
      expert_bounds[p.n_expert + 1u] = min(run, p.max_tiles);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint w0 = tg_b_sums[sg] + p0;
    uint w1 = tg_b_sums[8u + sg] + p1;
    uint w2 = tg_b_sums[16u + sg] + p2;
    if (tid < p.n_expert) {
      emit_moe_work_tiles(tiles, p.max_tiles, tid, off0, c0, w0, w1, w2);
    }
    if (p.n_expert > 256u && 256u + tid < p.n_expert) {
      emit_moe_work_tiles(tiles, p.max_tiles, 256u + tid, off1, c1, w0, w1, w2);
    }

    // Pass 2: 256-thread parallel deterministic ascending-slot scatter.
    for (uint base = sg_start; base < sg_end; base += 32u) {
      const uint s = base + lane;
      const uint my_e = (s < sg_end) ? uint(ids[s]) : 0xFFFFFFFFu;
      uint eq_before, eq_total;
      moe_warp_match_rank(my_e, lane, eq_before, eq_total);
      uint base_pos = 0u;
      if (my_e != 0xFFFFFFFFu) {
        base_pos = my_hist[my_e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (my_e != 0xFFFFFFFFu) {
        if (eq_before == 0u) {
          my_hist[my_e] = base_pos + eq_total;
        }
        const uint pos = base_pos + eq_before;
        ids_src[pos] = s / p.top_k;
        ids_dst[pos] = s;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  if (tid != 0u) return;
  for (uint e = 0u; e <= p.n_expert; ++e) {
    expert_bounds[e] = 0u;
  }
  bool bad = false;
  for (uint s = 0u; s < n_slots; ++s) {
    const int id = ids[s];
    if (id < 0 || uint(id) >= p.n_expert) {
      bad = true;
    } else {
      expert_bounds[uint(id) + 1u] += 1u;
    }
  }
  if (bad) {
    atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
    for (uint e = 0u; e <= p.n_expert; ++e) {
      expert_bounds[e] = 0u;
    }
    expert_bounds[p.n_expert + 1u] = 0u;
    return;
  }
  for (uint e = 1u; e <= p.n_expert; ++e) {
    expert_bounds[e] += expert_bounds[e - 1u];
  }
  for (uint s = 0u; s < n_slots; ++s) {
    const uint e = uint(ids[s]);
    const uint pos = expert_bounds[e];
    expert_bounds[e] = pos + 1u;
    ids_src[pos] = s / p.top_k;
    ids_dst[pos] = s;
  }
  for (uint e = p.n_expert; e > 0u; --e) {
    expert_bounds[e] = expert_bounds[e - 1u];
  }
  expert_bounds[0u] = 0u;

  uint out_tile = 0u;
  for (uint bucket = 0u; bucket < 3u; ++bucket) {
    for (uint e = 0u; e < p.n_expert; ++e) {
      const uint start = expert_bounds[e];
      const uint end = expert_bounds[e + 1u];
      for (uint base = start; base < end; base += 32u) {
        const uint cnt = min(32u, end - base);
        const uint b = (cnt > 16u) ? 0u : ((cnt >= 5u) ? 1u : 2u);
        if (b == bucket && out_tile < p.max_tiles) {
          tiles[out_tile * 2u] = (e << 6u) | cnt;
          tiles[out_tile * 2u + 1u] = base;
          out_tile += 1u;
        }
      }
    }
  }
  expert_bounds[p.n_expert + 1u] = out_tile;
}

template <typename Dot>
static void gguf_expert_grouped_body(device const uchar *w_stack,
                                     device const uint *expert_bounds,
                                     device const uint *ids_src, device const uint *ids_dst,
                                     device const float *x, device float *y,
                                     device atomic_uint *nonfinite,
                                     constant GgufGroupedExpertParams &p,
                                     threadgroup float *x_tile, uint lane, uint group, uint tid,
                                     uint2 gid) {
  const uint e = gid.y;
  if (e >= p.n_expert) return;
  const uint start = expert_bounds[e];
  const uint end = expert_bounds[e + 1u];
  if (start >= end) return;

  const uint row = gid.x * kGroups + group;
  const bool row_valid = (row < p.rows);
  const size_t expert_row = size_t(e) * size_t(p.rows) + size_t(row);
  device const uchar *wrow = row_valid ? (w_stack + expert_row * size_t(p.row_bytes)) : w_stack;

  for (uint base = start; base < end; base += 8u) {
    const uint count = min(8u, end - base);
    uint src_idx[8];
    uint dst_idx[8];
    for (uint t = 0u; t < count; ++t) {
      const uint slot = ids_dst[base + t];
      src_idx[t] = (p.x_per_slot != 0u) ? slot : ids_src[base + t];
      dst_idx[t] = slot;
    }

    float acc[8];
    for (uint t = 0u; t < 8u; ++t) {
      acc[t] = 0.0f;
    }
    bool bad = false;

    for (uint col_base = 0u; col_base < p.cols; col_base += kTileCols) {
      const uint col_rem = min(kTileCols, p.cols - col_base);
      for (uint t = 0u; t < 8u; ++t) {
        x_tile[t * kTileCols + tid] =
            (t < count && tid < col_rem)
                ? x[size_t(src_idx[t]) * size_t(p.cols) + size_t(col_base + tid)]
                : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row_valid) {
        Dot::template accum_tile<8u>(wrow, col_base, col_rem, lane, x_tile, acc, bad);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_valid) {
      bad = simd_any(bad);
      for (uint t = 0u; t < count; ++t) {
        for (uint mask = kLanes / 2u; mask > 0u; mask >>= 1u) {
          acc[t] += simd_shuffle_xor(acc[t], ushort(mask));
        }
      }
      if (lane == 0u) {
        if (bad) {
          atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
        } else {
          for (uint t = 0u; t < count; ++t) {
            y[size_t(dst_idx[t]) * size_t(p.y_slot_stride) + size_t(p.y_col_off) + size_t(row)] =
                acc[t];
          }
        }
      }
    }
  }
}

// Hybrid flat work-tile grouped routed-expert GEMM (BN = 32 rows, BM = 32 tokens, 128 threads/TG):
// - Consumes LPT-ordered flat `(expert, base, count)` tiles emitted by `gguf_moe_group_ids`, so
//   empty experts launch zero work, hot experts with count > 32 run in parallel across multiple
//   threadgroups, and heavy 17..32 tiles schedule before short 1..4 tails.
// - Keeps `tg_src[32]` / `tg_dst[32]` in threadgroup memory (zero per-thread dynamic-index spills).
// - When count <= 4 tokens, runs a superblock-tiled (BK = 256) zero-`w_tile` register path with
//   8x fewer barriers, single superblock header load, and single `qs` load per pair.
// - When count is 5..16, runs 4x1 `simdgroup_float8x8` MMA (each SG owns 8 rows x 16 tokens) with
//   superblock-cached Q4_K header and `qs` pair.
// - When count is 17..32, runs 2x2 `simdgroup_float8x8` MMA (each SG owns 16 rows x 16 tokens),
//   halving expert weight DRAM traffic for hot experts while staying within 9.3 KiB TG memory.
template <typename Dot>
static void gguf_expert_grouped_mma_body(device const uchar *w_stack,
                                         device const uint *expert_bounds,
                                         device const uint *ids_src, device const uint *ids_dst,
                                         device const float *x, device float *y,
                                         device atomic_uint *nonfinite,
                                         constant GgufGroupedExpertParams &p,
                                         threadgroup float *smem,
                                         threadgroup uint *tg_src, threadgroup uint *tg_dst,
                                         threadgroup uint *sg_bad, uint tid, uint sg, uint2 gid) {
  const uint total_tiles = min(expert_bounds[p.n_expert + 1u], p.max_tiles);
  const uint tile_id = gid.y;
  if (tile_id >= total_tiles) return;
  const uint tile_off = p.n_expert + 2u + tile_id * 2u;
  const uint meta0 = expert_bounds[tile_off];
  const uint base = expert_bounds[tile_off + 1u];
  const uint e = meta0 >> 6u;
  const uint count = meta0 & 63u;
  if (e >= p.n_expert || count == 0u || count > 32u) return;

  const uint r_base = gid.x * 32u;
  if (r_base >= p.rows) return;

  threadgroup float *x_tile = smem;
  threadgroup float *w_tile = smem + 32u * 36u;

  const uint rn = tid >> 2u;  // 0..31 row within tile
  const uint sub = tid & 3u;  // 0..3 quarter of 32-col K-tile
  const uint r_idx = r_base + rn;
  const bool r_valid = (r_idx < p.rows);
  const size_t expert_row = size_t(e) * size_t(p.rows) + size_t(r_idx);
  device const uchar *w_row = r_valid ? (w_stack + expert_row * size_t(p.row_bytes)) : w_stack;

  if (tid < count) {
    const uint slot = ids_dst[base + tid];
    tg_src[tid] = (p.x_per_slot != 0u) ? slot : ids_src[base + tid];
    tg_dst[tid] = slot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (count <= 4u) {
    // Superblock-tiled (BK = 256) register path for 1..4 tokens (zero w_tile traffic).
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool bad = false;
    const uint row_in_pair = tid >> 6u;  // 0 or 1
    const uint col4 = (tid & 63u) * 4u;  // 0, 4, ..., 252
    for (uint col_base = 0u; col_base < p.cols; col_base += 256u) {
      const uint col_rem = min(256u, p.cols - col_base);
      for (uint t0 = 0u; t0 < count; t0 += 2u) {
        const uint t = t0 + row_in_pair;
        if (t < count && col4 < col_rem) {
          const float4 xv = float4(*(device const packed_float4 *)(
              x + size_t(tg_src[t]) * size_t(p.cols) + size_t(col_base + col4)));
          threadgroup float *xd = x_tile + t * 256u + col4;
          xd[0] = xv.x;
          xd[1] = xv.y;
          xd[2] = xv.z;
          xd[3] = xv.w;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (r_valid) {
        Dot::accum_small_tile(w_row, col_base, col_rem, sub, count, x_tile, acc, bad);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_valid) {
      uint rb = bad ? 1u : 0u;
      rb |= simd_shuffle_xor(rb, ushort(2));
      rb |= simd_shuffle_xor(rb, ushort(1));
      for (uint t = 0u; t < count; ++t) {
        float s = acc[t];
        s += simd_shuffle_xor(s, ushort(2));
        s += simd_shuffle_xor(s, ushort(1));
        acc[t] = s;
      }
      if (sub == 0u) {
        if (rb != 0u) {
          atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
        } else {
          for (uint t = 0u; t < count; ++t) {
            y[size_t(tg_dst[t]) * size_t(p.y_slot_stride) + size_t(p.y_col_off) +
              size_t(r_idx)] = acc[t];
          }
        }
      }
    }
  } else if (count <= 16u) {
    // Hardware simdgroup_float8x8 MMA path for 5..16 tokens: 4 SGs each own 8 rows x 16 tokens.
    const uint n0 = sg * 8u;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool bad = false;
    typename Dot::MmaCache mma_cache;

    const uint xm = tid >> 3u;        // 0..15
    const uint xk = (tid & 7u) * 4u;  // 0, 4, ..., 28
    const bool xm_valid = (xm < count);
    device const float *x_src = xm_valid ? (x + size_t(tg_src[xm]) * size_t(p.cols)) : x;

    for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
      threadgroup float *xdst = x_tile + xm * 36u + xk;
      if (xm_valid) {
        const float4 xv = float4(*(device const packed_float4 *)(x_src + k_base + xk));
        xdst[0] = xv.x;
        xdst[1] = xv.y;
        xdst[2] = xv.z;
        xdst[3] = xv.w;
      } else {
        xdst[0] = 0.0f;
        xdst[1] = 0.0f;
        xdst[2] = 0.0f;
        xdst[3] = 0.0f;
      }

      threadgroup float *wdst = w_tile + rn * 36u + sub * 8u;
      if (r_valid) {
        float wv[8];
        Dot::dequant8_cached(w_row, k_base, p.cols, sub, mma_cache, wv, bad);
        for (uint i = 0u; i < 8u; ++i) wdst[i] = wv[i];
      } else {
        for (uint i = 0u; i < 8u; ++i) wdst[i] = 0.0f;
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (count <= 8u) {
        for (uint kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 A0, B;
          simdgroup_load(A0, x_tile + 0u * 36u + kk, 36u, ulong2(0, 0), false);
          simdgroup_load(B, w_tile + n0 * 36u + kk, 36u, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(C0, A0, B, C0);
        }
      } else {
        for (uint kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 A0, A1, B;
          simdgroup_load(A0, x_tile + 0u * 36u + kk, 36u, ulong2(0, 0), false);
          simdgroup_load(A1, x_tile + 8u * 36u + kk, 36u, ulong2(0, 0), false);
          simdgroup_load(B, w_tile + n0 * 36u + kk, 36u, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(C0, A0, B, C0);
          simdgroup_multiply_accumulate(C1, A1, B, C1);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool sbad = simd_any(bad);
    if ((tid & 31u) == 0u) {
      sg_bad[sg] = sbad ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3]) != 0u) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
      }
      return;
    }

    simdgroup_store(C0, w_tile + 0u * 32u + n0, 32u);
    if (count > 8u) {
      simdgroup_store(C1, w_tile + 8u * 32u + n0, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ym = tid >> 3u;         // 0..15
    const uint yr0 = (tid & 7u) * 4u;  // 0..28
    if (ym < count) {
      device float *ydst = y + size_t(tg_dst[ym]) * size_t(p.y_slot_stride) +
                           size_t(p.y_col_off) + size_t(r_base + yr0);
      threadgroup const float *src = w_tile + ym * 32u + yr0;
      for (uint i = 0u; i < 4u; ++i) {
        if (r_base + yr0 + i < p.rows) {
          ydst[i] = src[i];
        }
      }
    }
  } else {
    // Hardware simdgroup_float8x8 MMA path for 17..32 tokens: 2x2 SGs each own 16 rows x 16
    // tokens, halving weight DRAM reads on hot experts.
    const uint sg_m = sg & 1u;
    const uint sg_n = sg >> 1u;
    const uint m0 = sg_m * 16u;
    const uint n0 = sg_n * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool bad = false;
    typename Dot::MmaCache mma_cache;

    const bool xm_valid = (rn < count);
    device const float *x_src = xm_valid ? (x + size_t(tg_src[rn]) * size_t(p.cols)) : x;

    for (uint k_base = 0u; k_base < p.cols; k_base += 32u) {
      const uint k_off = k_base + sub * 8u;
      threadgroup float *xdst = x_tile + rn * 36u + sub * 8u;
      if (xm_valid) {
        const float4 x0 = float4(*(device const packed_float4 *)(x_src + k_off));
        const float4 x1 = float4(*(device const packed_float4 *)(x_src + k_off + 4u));
        xdst[0] = x0.x;
        xdst[1] = x0.y;
        xdst[2] = x0.z;
        xdst[3] = x0.w;
        xdst[4] = x1.x;
        xdst[5] = x1.y;
        xdst[6] = x1.z;
        xdst[7] = x1.w;
      } else {
        for (uint i = 0u; i < 8u; ++i) xdst[i] = 0.0f;
      }

      threadgroup float *wdst = w_tile + rn * 36u + sub * 8u;
      if (r_valid) {
        float wv[8];
        Dot::dequant8_cached(w_row, k_base, p.cols, sub, mma_cache, wv, bad);
        for (uint i = 0u; i < 8u; ++i) wdst[i] = wv[i];
      } else {
        for (uint i = 0u; i < 8u; ++i) wdst[i] = 0.0f;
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

    const bool sbad = simd_any(bad);
    if ((tid & 31u) == 0u) {
      sg_bad[sg] = sbad ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3]) != 0u) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(nonfinite, 1u, memory_order_relaxed);
      }
      return;
    }

    simdgroup_store(C00, x_tile + (m0 + 0u) * 32u + (n0 + 0u), 32u);
    simdgroup_store(C01, x_tile + (m0 + 0u) * 32u + (n0 + 8u), 32u);
    simdgroup_store(C10, x_tile + (m0 + 8u) * 32u + (n0 + 0u), 32u);
    simdgroup_store(C11, x_tile + (m0 + 8u) * 32u + (n0 + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (xm_valid) {
      const uint yr0 = sub * 8u;
      device float *ydst = y + size_t(tg_dst[rn]) * size_t(p.y_slot_stride) +
                           size_t(p.y_col_off) + size_t(r_base + yr0);
      threadgroup const float *src = x_tile + rn * 32u + yr0;
      for (uint i = 0u; i < 8u; ++i) {
        if (r_base + yr0 + i < p.rows) {
          ydst[i] = src[i];
        }
      }
    }
  }
}

#define DEFINE_GGUF_KERNELS(NAME, DOT)                                                             \
  kernel void gguf_matvec_##NAME(                                                                  \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
    gguf_dense_body<DOT>(w, x, y, nonfinite, p, lane, group, gid);                                 \
  }                                                                                                \
  kernel void gguf_matvec_vec1_##NAME(                                                             \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
    gguf_dense_vec_body<DOT, 1u>(w, x, y, nonfinite, p, lane, group, gid);                         \
  }                                                                                                \
  kernel void gguf_matvec_vec2_##NAME(                                                             \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
    gguf_dense_vec_body<DOT, 2u>(w, x, y, nonfinite, p, lane, group, gid);                         \
  }                                                                                                \
  kernel void gguf_matvec_vec4_##NAME(                                                             \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
    gguf_dense_vec_body<DOT, 4u>(w, x, y, nonfinite, p, lane, group, gid);                         \
  }                                                                                                \
  kernel void gguf_matvec_m2_##NAME(                                                               \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],     \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    threadgroup float x_tile[2u * kSmallTileCols];                                                 \
    gguf_dense_tile_m_body<DOT, 2u>(w, x, y, nonfinite, p, x_tile, lane, group, tid, gid);         \
  }                                                                                                \
  kernel void gguf_matvec_m3_##NAME(                                                               \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],     \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    threadgroup float x_tile[3u * kSmallTileCols];                                                 \
    gguf_dense_tile_m_body<DOT, 3u>(w, x, y, nonfinite, p, x_tile, lane, group, tid, gid);         \
  }                                                                                                \
  kernel void gguf_matvec_m4_##NAME(                                                               \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],     \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    threadgroup float x_tile[4u * kSmallTileCols];                                                 \
    gguf_dense_tile_m_body<DOT, 4u>(w, x, y, nonfinite, p, x_tile, lane, group, tid, gid);         \
  }                                                                                                \
  kernel void gguf_gemm4_##NAME(                                                                   \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],     \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    threadgroup float x_tile[4u * kTileCols];                                                      \
    gguf_gemm_body<DOT, 4u>(w, x, y, nonfinite, p, x_tile, lane, group, tid, gid);                 \
  }                                                                                                \
  kernel void gguf_gemm8_##NAME(                                                                   \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],     \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    threadgroup float x_tile[8u * kTileCols];                                                      \
    gguf_gemm_body<DOT, 8u>(w, x, y, nonfinite, p, x_tile, lane, group, tid, gid);                 \
  }                                                                                                \
  kernel void gguf_gemm16_##NAME(                                                                  \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],          \
      uint group [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],     \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    threadgroup float x_tile[16u * kTileCols];                                                     \
    gguf_gemm_body<DOT, 16u>(w, x, y, nonfinite, p, x_tile, lane, group, tid, gid);                \
  }                                                                                                \
  kernel void gguf_gemm_mma_##NAME(                                                                \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],         \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {    \
    threadgroup float x_tile[32u * 36u];                                                           \
    threadgroup float w_tile[32u * 36u];                                                           \
    threadgroup uint sg_bad[4];                                                                    \
    gguf_gemm_mma_body<DOT>(w, x, y, nonfinite, p, x_tile, w_tile, sg_bad, tid, sg, gid);          \
  }                                                                                                \
  kernel void gguf_gemm_mma64_##NAME(                                                              \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],         \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {    \
    threadgroup float smem[(64u + 32u) * 36u];                                                     \
    threadgroup uint sg_bad[4];                                                                    \
    gguf_gemm_mma64_body<DOT>(w, x, y, nonfinite, p, smem, sg_bad, tid, sg, gid);                  \
  }                                                                                                \
  kernel void gguf_gemm_mma64x64_##NAME(                                                           \
      device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                    \
      device float *y [[buffer(2)]], device atomic_uint *nonfinite [[buffer(3)]],                  \
      constant GgufDenseParams &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],         \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {    \
    threadgroup float smem[(64u + 64u) * 36u];                                                     \
    threadgroup uint sg_bad[8];                                                                    \
    gguf_gemm_mma64x64_body<DOT>(w, x, y, nonfinite, p, smem, sg_bad, tid, sg, gid);               \
  }                                                                                                \
  kernel void gguf_matvec_expert_##NAME(                                                           \
      device const uchar *w_stack [[buffer(0)]], device const int *ids [[buffer(1)]],              \
      device const float *x [[buffer(2)]], device float *y [[buffer(3)]],                          \
      device atomic_uint *nonfinite [[buffer(4)]], constant GgufExpertParams &p [[buffer(5)]],     \
      uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],      \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    gguf_expert_body<DOT>(w_stack, ids, x, y, nonfinite, p, lane, group, gid);                     \
  }                                                                                                \
  kernel void gguf_matvec_expert_vec1_##NAME(                                                      \
      device const uchar *w_stack [[buffer(0)]], device const int *ids [[buffer(1)]],              \
      device const float *x [[buffer(2)]], device float *y [[buffer(3)]],                          \
      device atomic_uint *nonfinite [[buffer(4)]], constant GgufExpertParams &p [[buffer(5)]],     \
      uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],      \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    gguf_expert_vec_body<DOT, 1u>(w_stack, ids, x, y, nonfinite, p, lane, group, gid);             \
  }                                                                                                \
  kernel void gguf_matvec_expert_vec2_##NAME(                                                      \
      device const uchar *w_stack [[buffer(0)]], device const int *ids [[buffer(1)]],              \
      device const float *x [[buffer(2)]], device float *y [[buffer(3)]],                          \
      device atomic_uint *nonfinite [[buffer(4)]], constant GgufExpertParams &p [[buffer(5)]],     \
      uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],      \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    gguf_expert_vec_body<DOT, 2u>(w_stack, ids, x, y, nonfinite, p, lane, group, gid);             \
  }                                                                                                \
  kernel void gguf_matvec_expert_vec4_##NAME(                                                      \
      device const uchar *w_stack [[buffer(0)]], device const int *ids [[buffer(1)]],              \
      device const float *x [[buffer(2)]], device float *y [[buffer(3)]],                          \
      device atomic_uint *nonfinite [[buffer(4)]], constant GgufExpertParams &p [[buffer(5)]],     \
      uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],      \
      uint2 gid [[threadgroup_position_in_grid]]) {                                                \
    gguf_expert_vec_body<DOT, 4u>(w_stack, ids, x, y, nonfinite, p, lane, group, gid);             \
  }                                                                                                \
  kernel void gguf_matvec_expert_swiglu_##NAME(                                                    \
      device const uchar *w_gate [[buffer(0)]], device const uchar *w_up [[buffer(1)]],            \
      device const int *ids [[buffer(2)]], device const float *x [[buffer(3)]],                    \
      device float *act [[buffer(4)]], device atomic_uint *nonfinite [[buffer(5)]],                \
      constant GgufExpertParams &p [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],         \
      uint group [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
    gguf_expert_swiglu_body<DOT, 1u>(w_gate, w_up, ids, x, act, nonfinite, p, lane, group, gid);   \
  }                                                                                                \
  kernel void gguf_gemm_expert_grouped_##NAME(                                                     \
      device const uchar *w_stack [[buffer(0)]], device const uint *expert_bounds [[buffer(1)]],   \
      device const uint *ids_src [[buffer(2)]], device const uint *ids_dst [[buffer(3)]],          \
      device const float *x [[buffer(4)]], device float *y [[buffer(5)]],                          \
      device atomic_uint *nonfinite [[buffer(6)]],                                                 \
      constant GgufGroupedExpertParams &p [[buffer(7)]],                                           \
      uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],      \
      uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {      \
    threadgroup float x_tile[8u * kTileCols];                                                      \
    gguf_expert_grouped_body<DOT>(w_stack, expert_bounds, ids_src, ids_dst, x, y, nonfinite, p,    \
                                  x_tile, lane, group, tid, gid);                                  \
  }                                                                                                \
  kernel void gguf_gemm_expert_grouped_mma_##NAME(                                                 \
      device const uchar *w_stack [[buffer(0)]], device const uint *expert_bounds [[buffer(1)]],   \
      device const uint *ids_src [[buffer(2)]], device const uint *ids_dst [[buffer(3)]],          \
      device const float *x [[buffer(4)]], device float *y [[buffer(5)]],                          \
      device atomic_uint *nonfinite [[buffer(6)]],                                                 \
      constant GgufGroupedExpertParams &p [[buffer(7)]], uint tid [[thread_index_in_threadgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {    \
    threadgroup float smem[32u * 36u * 2u];                                                        \
    threadgroup uint tg_src[32u];                                                                  \
    threadgroup uint tg_dst[32u];                                                                  \
    threadgroup uint sg_bad[4];                                                                    \
    gguf_expert_grouped_mma_body<DOT>(w_stack, expert_bounds, ids_src, ids_dst, x, y, nonfinite,   \
                                      p, smem, tg_src, tg_dst, sg_bad, tid, sg, gid);              \
  }

DEFINE_GGUF_KERNELS(q8_0, DotQ80)
DEFINE_GGUF_KERNELS(q4_0, DotQ40)
DEFINE_GGUF_KERNELS(q5_0, DotQ50)
DEFINE_GGUF_KERNELS(q4_k, DotQ4K)
DEFINE_GGUF_KERNELS(q5_k, DotQ5K)
DEFINE_GGUF_KERNELS(q6_k, DotQ6K)
DEFINE_GGUF_KERNELS(mxfp4, DotMxfp4)
