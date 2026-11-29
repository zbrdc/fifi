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

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    for (uint sb = 0u; sb < n_sub; ++sb) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 34u;
      const float d = rd_half(blk);
      bad |= !isfinite(d);
      const float dq = d * float(as_type<char>(blk[2u + lane]));
      const uint x_col = sb * 32u + lane;
      for (uint t = 0u; t < BM; ++t) {
        acc[t] = fma(dq, x_tile[t * kTileCols + x_col], acc[t]);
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

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint byte_idx = lane & 15u;
    const uint shift = 4u * (lane >> 4u);
    for (uint sb = 0u; sb < n_sub; ++sb) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 18u;
      const float d = rd_half(blk);
      bad |= !isfinite(d);
      const uint nib = (uint(blk[2u + byte_idx]) >> shift) & 0x0Fu;
      const float w = float(int(nib) - 8) * d;
      const uint x_col = sb * 32u + lane;
      for (uint t = 0u; t < BM; ++t) {
        acc[t] = fma(w, x_tile[t * kTileCols + x_col], acc[t]);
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

  template <uint BM>
  static inline void accum_tile(device const uchar *wrow, uint col_base, uint col_rem, uint lane,
                                threadgroup const float *x_tile, thread float (&acc)[BM],
                                thread bool &bad) {
    const uint b_base = col_base / 32u;
    const uint n_sub = col_rem / 32u;
    const uint byte_idx = lane & 15u;
    const uint shift = 4u * (lane >> 4u);
    for (uint sb = 0u; sb < n_sub; ++sb) {
      device const uchar *blk = wrow + size_t(b_base + sb) * 22u;
      const float d = rd_half(blk);
      bad |= !isfinite(d);
      const uint qh = rd_u32(blk + 2u);
      const uint hi = ((qh >> lane) & 1u) << 4u;
      const uint lo = (uint(blk[6u + byte_idx]) >> shift) & 0x0Fu;
      const float w = float(int(lo | hi) - 16) * d;
      const uint x_col = sb * 32u + lane;
      for (uint t = 0u; t < BM; ++t) {
        acc[t] = fma(w, x_tile[t * kTileCols + x_col], acc[t]);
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
