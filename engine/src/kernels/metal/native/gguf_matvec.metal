// Native GGUF quantized dense and routed-expert matvec/GEMM kernels over f32 activations.
//
// Supports six GGUF block formats without an intermediate q8_1 activation quantize pass:
//   - Q8_0 (32 vals,  34 bytes/block)
//   - Q4_0 (32 vals,  18 bytes/block)
//   - Q5_0 (32 vals,  22 bytes/block)
//   - Q4_K (256 vals, 144 bytes/block)
//   - Q5_K (256 vals, 176 bytes/block)
//   - Q6_K (256 vals, 210 bytes/block)
//
// Single-row decode (`gguf_matvec_*`) uses one SIMD group (32 lanes) per weight row. Multi-row
// prefill (`gguf_gemm{4,8,16}_*`) caches a BM x 256 activation tile in threadgroup memory and
// decodes each quantized weight block once across all BM rows in exact single-row FMA order,
// cutting weight bandwidth by up to 16x while preserving bit-exact parity with m=1 decode.
// Non-finite block scales set the frame's nonfinite flag and leave the row unwritten. Out-of-range
// expert ids (< 0 or >= n_expert) write quiet NaN 0x7fc00000 without touching w_stack.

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
  uint _pad;
};

struct GgufGroupedExpertParams {
  uint rows;
  uint cols;
  uint n_expert;
  uint y_slot_stride;
  uint y_col_off;
  uint x_per_slot;
  uint row_bytes;
  uint _pad;
};

constant constexpr uint kLanes = 32u;
constant constexpr uint kGroups = 8u;
constant constexpr uint kTileCols = 256u;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;

static inline float rd_half(device const uchar *p) {
  const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
  return float(as_type<half>(bits));
}

static inline uint rd_u32(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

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

// Groups `n_tokens * top_k` routed-expert assignments by expert id on the device (single thread,
// < 5 us for typical prefill chunks) into CSR ranges `expert_bounds[0..n_expert+1]`, source token
// indices `ids_src[slot]`, and destination slot indices `ids_dst[slot]`. Out-of-range expert ids
// set `nonfinite` so the frame fails closed on drain without reading out-of-bounds weights.
kernel void gguf_moe_group_ids(device const int *ids [[buffer(0)]],
                               device uint *expert_bounds [[buffer(1)]],
                               device uint *ids_src [[buffer(2)]],
                               device uint *ids_dst [[buffer(3)]],
                               device atomic_uint *nonfinite [[buffer(4)]],
                               constant GgufMoeGroupParams &p [[buffer(5)]],
                               uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) return;
  const uint n_slots = p.n_tokens * p.top_k;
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
    return;
  }
  // Prefix sum in-place: expert_bounds[e] becomes start offset of expert e.
  for (uint e = 1u; e <= p.n_expert; ++e) {
    expert_bounds[e] += expert_bounds[e - 1u];
  }
  // Scatter into ids_src / ids_dst using expert_bounds[e] as running cursor, then restore bounds.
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
  }

DEFINE_GGUF_KERNELS(q8_0, DotQ80)
DEFINE_GGUF_KERNELS(q4_0, DotQ40)
DEFINE_GGUF_KERNELS(q5_0, DotQ50)
DEFINE_GGUF_KERNELS(q4_k, DotQ4K)
DEFINE_GGUF_KERNELS(q5_k, DotQ5K)
DEFINE_GGUF_KERNELS(q6_k, DotQ6K)
