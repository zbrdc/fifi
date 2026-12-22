// Code-domain linear-attention kernel for fitted KVQ DerivedPages (K2V1 and general
// non-increasing 0..=8-bit component allocations) on Apple Silicon Metal.
// Optimized v2:
// - Parallel aux validation + prefix-sum bit offsets (zero tid==0 256-iter serial loop).
// - Cached threadgroup q_s[D] + parallel warp-reduced q_bias (zero tid==0 512-iter loop).
// - 8-warp-parallelized char4-vectorized Phase 0 (k_inv8) and Phase 2 (v_inv8) matvecs
//   (4x fewer loads, 8x higher MLP hiding L1/L2 latency; D is multiple of 32 and RANGE_ALIGN=4).
// - Supports up to MAX_SPLITS=256 so short-row-per-split parallelism saturates Apple GPU cores.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kWarp = 32u;
constant constexpr uint kWarps = 8u;
constant constexpr uint kThreads = kWarp * kWarps;  // 256
constant constexpr uint kMaxDim = 256u;
constant constexpr uint kMaxSteps = kMaxDim / kWarp;  // 8
constant constexpr uint kStatusInvalidStepState = 4u;

struct DerivedK2v1Params {
  uint head_dim;
  uint rows;
  uint k_row_words;
  uint v_row_words;
  uint n_splits;
  float scale;
};

static inline uint read_code(device const uint *row, uint bit_off, uint bits) {
  const uint w = bit_off >> 5u;
  const uint s = bit_off & 31u;
  uint u = row[w] >> s;
  if (s + bits > 32u) {
    u |= row[w + 1u] << (32u - s);
  }
  return u & ((1u << bits) - 1u);
}

static inline uint pack_code_meta(uint bit_off, uint bits) {
  if (bits == 0u) {
    return 0u;
  }
  const uint w = bit_off >> 5u;
  const uint sh = bit_off & 31u;
  const uint mask = (1u << bits) - 1u;
  const uint cross = (sh + bits > 32u) ? (1u << 24u) : 0u;
  return w | (sh << 8u) | (mask << 16u) | cross;
}

static inline uint read_code_meta(device const uint *row, uint meta) {
  const uint w = meta & 0xffu;
  const uint sh = (meta >> 8u) & 0x1fu;
  uint u = row[w] >> sh;
  if ((meta & (1u << 24u)) != 0u) {
    u |= row[w + 1u] << (32u - sh);
  }
  return u & ((meta >> 16u) & 0xffu);
}

// Extract a variable-width (0..=8 bit) code from a warp-preloaded row (<= 32 u32 words)
// without per-step device loads or cross-word branches.
static inline uint extract_warp_code(uint row_word, uint meta) {
  const uint w = meta & 0xffu;
  const uint sh = (meta >> 8u) & 0x1fu;
  const uint lo_w = simd_shuffle(row_word, ushort(w));
  const uint hi_w = simd_shuffle(row_word, ushort(min(w + 1u, 31u)));
  const uint hi_part = (sh == 0u) ? 0u : (hi_w << (32u - sh));
  return ((lo_w >> sh) | hi_part) & ((meta >> 16u) & 0xffu);
}

static inline float warp_sum(float v) {
  for (ushort o = ushort(16); o != 0; o >>= 1u) {
    v += simd_shuffle_xor(v, o);
  }
  return v;
}

static inline bool tg_any_bad(int bad, uint warp, uint lane, threadgroup uint *bad_lanes) {
  const uint any_w = simd_any(bad != 0) ? 1u : 0u;
  if (lane == 0u) {
    bad_lanes[warp] = any_w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint any_all = (bad_lanes[0] | bad_lanes[1] | bad_lanes[2] | bad_lanes[3]) |
                       (bad_lanes[4] | bad_lanes[5] | bad_lanes[6] | bad_lanes[7]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return any_all != 0u;
}

kernel void derived_k2v1_attn(device const float *q [[buffer(0)]],
                              device const uint *k_packed [[buffer(1)]],
                              device const int8_t *k_inv8 [[buffer(2)]],
                              device const float *k_aux [[buffer(3)]],
                              device const uint *v_packed [[buffer(4)]],
                              device const int8_t *v_inv8 [[buffer(5)]],
                              device const float *v_aux [[buffer(6)]],
                              device float *out_m [[buffer(7)]],
                              device float *out_l [[buffer(8)]],
                              device float *out_v [[buffer(9)]],
                              device atomic_uint *status [[buffer(10)]],
                              constant DerivedK2v1Params &p [[buffer(11)]],
                              uint split [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  const uint D = p.head_dim;
  const uint D4 = D >> 2u;  // D is a multiple of 32 -> D4 >= 8
  const uint steps = D >> 5u;

  threadgroup float q_s[kMaxDim];
  threadgroup float w_k[kMaxDim];
  threadgroup float off_k[kMaxDim];
  threadgroup float off_v[kMaxDim];
  threadgroup ushort bit_off_k[kMaxDim];
  threadgroup ushort bit_off_v[kMaxDim];
  threadgroup uchar bits_k[kMaxDim];
  threadgroup uchar bits_v[kMaxDim];
  threadgroup uint k_warp_sum[kWarps];
  threadgroup uint v_warp_sum[kWarps];
  threadgroup uint k_warp_base[kWarps];
  threadgroup uint v_warp_base[kWarps];
  threadgroup float q_bias_warp[kWarps];
  threadgroup float q_bias_s;
  threadgroup atomic_uint k_active_s;
  threadgroup atomic_uint v_active_s;
  threadgroup atomic_uint k_all_b2_s;
  threadgroup atomic_uint v_all_b1_s;
  threadgroup float wm[kWarps];
  threadgroup float wl[kWarps];
  threadgroup float wpg[kWarps];
  threadgroup float u_warp[kWarps][kMaxDim];
  threadgroup float shifted_v[kMaxDim];
  threadgroup float m_blk_s;
  threadgroup float l_blk_s;
  threadgroup uint bad_lanes[kWarps];
  // Shared accumulator tile for warp-parallel Phase 0 (k_inv8) & Phase 2 (v_inv8).
  // Reuses u_warp[kWarps][kMaxDim] (8 KiB) before Phase 1 writes it and after Phase 2 reads it.

  int bad = 0;
  // Parallel aux parse, validation, prefix-sum bit offsets, and q_s cache.
  uint bk_my = 0u;
  uint bv_my = 0u;
  if (tid < D) {
    q_s[tid] = q[tid];
    const float bkf = k_aux[2u * D + tid];
    const float bvf = v_aux[2u * D + tid];
    if (!isfinite(bkf) || bkf < 0.0f || bkf > 8.0f || floor(bkf) != bkf ||
        !isfinite(bvf) || bvf < 0.0f || bvf > 8.0f || floor(bvf) != bvf) {
      bad = 1;
    } else {
      bk_my = uint(bkf);
      bv_my = uint(bvf);
      bits_k[tid] = uchar(bk_my);
      bits_v[tid] = uchar(bv_my);
      off_k[tid] = (bk_my == 0u) ? 0.0f : (0.5f - float(1u << (bk_my - 1u)));
      off_v[tid] = (bv_my == 0u) ? 0.0f : (0.5f - float(1u << (bv_my - 1u)));
    }
  }
  const uint bk_ex = simd_prefix_exclusive_sum(bk_my);
  const uint bv_ex = simd_prefix_exclusive_sum(bv_my);
  const uint bk_ws = simd_sum(bk_my);
  const uint bv_ws = simd_sum(bv_my);
  if (lane == 0u) {
    k_warp_sum[warp] = bk_ws;
    v_warp_sum[warp] = bv_ws;
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  // Compute warp base offsets, active counts, and all-2/all-1 flags on tid 0 (8-item loop).
  if (tid == 0u) {
    uint ck = 0u;
    uint cv = 0u;
    for (uint w = 0u; w < kWarps; ++w) {
      k_warp_base[w] = ck;
      v_warp_base[w] = cv;
      if (w < steps) {
        ck += k_warp_sum[w];
        cv += v_warp_sum[w];
      }
    }
    if ((ck + 31u) / 32u > p.k_row_words || (cv + 31u) / 32u + 1u > p.v_row_words) {
      bad = 1;
    }
    atomic_store_explicit(&k_active_s, 0u, memory_order_relaxed);
    atomic_store_explicit(&v_active_s, 0u, memory_order_relaxed);
    atomic_store_explicit(&k_all_b2_s, 1u, memory_order_relaxed);
    atomic_store_explicit(&v_all_b1_s, 1u, memory_order_relaxed);
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  if (tid < D) {
    bit_off_k[tid] = ushort(k_warp_base[warp] + bk_ex);
    bit_off_v[tid] = ushort(v_warp_base[warp] + bv_ex);
    if (tid > 0u) {
      if (bk_my > 0u && bits_k[tid - 1u] == 0u) bad = 1;
      if (bv_my > 0u && bits_v[tid - 1u] == 0u) bad = 1;
    }
    if (bk_my > 0u) {
      atomic_fetch_max_explicit(&k_active_s, tid + 1u, memory_order_relaxed);
      if (bk_my != 2u) atomic_store_explicit(&k_all_b2_s, 0u, memory_order_relaxed);
    }
    if (bv_my > 0u) {
      atomic_fetch_max_explicit(&v_active_s, tid + 1u, memory_order_relaxed);
      if (bv_my != 1u) atomic_store_explicit(&v_all_b1_s, 0u, memory_order_relaxed);
    }
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const uint k_active = atomic_load_explicit(&k_active_s, memory_order_relaxed);
  const uint v_active = atomic_load_explicit(&v_active_s, memory_order_relaxed);
  const uint k_all_b2 = atomic_load_explicit(&k_all_b2_s, memory_order_relaxed);
  const uint v_all_b1 = atomic_load_explicit(&v_all_b1_s, memory_order_relaxed);

  // Phase 0: warp-parallel char4-coalesced k_inv8^T * q matvec.
  // Each warp handles a slice of i in 0..D and stores partials in u_warp[warp][c] across
  // D <= 256 so k_inv8 reads coalesce in 4-byte units.
  const uint i_lo = (warp * D) / kWarps;
  const uint i_hi = ((warp + 1u) * D) / kWarps;
  device const char4 *k_inv4 = (device const char4 *)k_inv8;
  for (uint c4 = lane; c4 < D4; c4 += kWarp) {
    const uint c0 = c4 << 2u;
    if (c0 < k_active) {
      float4 acc = float4(0.0f);
      for (uint i = i_lo; i < i_hi; ++i) {
        const char4 v = k_inv4[size_t(i) * size_t(D4) + size_t(c4)];
        acc = fma(float4(v), float4(q_s[i]), acc);
      }
      u_warp[warp][c0 + 0u] = acc.x;
      u_warp[warp][c0 + 1u] = acc.y;
      u_warp[warp][c0 + 2u] = acc.z;
      u_warp[warp][c0 + 3u] = acc.w;
    } else {
      u_warp[warp][c0 + 0u] = 0.0f;
      u_warp[warp][c0 + 1u] = 0.0f;
      u_warp[warp][c0 + 2u] = 0.0f;
      u_warp[warp][c0 + 3u] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce 8 warp partials -> w_k[c] and compute q_bias in parallel across warps.
  float qb_lane = 0.0f;
  if (tid < D) {
    const float qt = q_s[tid];
    qb_lane = qt * k_aux[D + tid];
    if (tid < k_active) {
      float sum = 0.0f;
      for (uint w = 0u; w < kWarps; ++w) {
        sum += u_warp[w][tid];
      }
      const float wc = sum * k_aux[tid];
      if (!isfinite(wc)) bad = 1;
      w_k[tid] = wc;
      qb_lane = fma(off_k[tid], wc, qb_lane);
    } else {
      w_k[tid] = 0.0f;
    }
  }
  const float qb_w = warp_sum(qb_lane);
  if (lane == 0u) {
    q_bias_warp[warp] = qb_w;
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (tid == 0u) {
    float qb = 0.0f;
    for (uint w = 0u; w < kWarps; ++w) {
      qb += q_bias_warp[w];
    }
    if (!isfinite(qb)) bad = 1;
    q_bias_s = qb;
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const ulong rows_per_split = (ulong(p.rows) + ulong(p.n_splits) - 1ul) / ulong(p.n_splits);
  const ulong row_lo_ul = ulong(split) * rows_per_split;
  const uint row_lo = uint(min(row_lo_ul, ulong(p.rows)));
  const uint row_hi = uint(min(row_lo_ul + rows_per_split, ulong(p.rows)));
  const float q_bias = q_bias_s;
  const uint v_gain_word = p.v_row_words - 1u;

  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  float pg_sum = 0.0f;
  float u_acc[kMaxSteps];
  for (uint s = 0u; s < kMaxSteps; ++s) {
    u_acc[s] = 0.0f;
  }

  // Phase 1: warps stripe over rows; lanes keep D/32 V accumulators purely in registers.
  for (uint r = row_lo + warp; r < row_hi; r += kWarps) {
    device const uint *kr = k_packed + size_t(r) * size_t(p.k_row_words);
    float dot_lane = 0.0f;
    if (k_all_b2 != 0u && k_active == D) {
      for (uint s = 0u; s < steps; ++s) {
        const uint c = s * kWarp + lane;
        const uint u = (kr[c >> 4u] >> ((c & 15u) * 2u)) & 3u;
        dot_lane = fma(float(u), w_k[c], dot_lane);
      }
    } else {
      for (uint s = 0u; s < steps; ++s) {
        const uint c = s * kWarp + lane;
        if (c < k_active) {
          const uint u = read_code(kr, uint(bit_off_k[c]), uint(bits_k[c]));
          dot_lane = fma(float(u), w_k[c], dot_lane);
        }
      }
    }
    const float dot_all = warp_sum(dot_lane);
    const float logit = (q_bias + dot_all) * p.scale;
    if (!isfinite(logit)) {
      bad = 1;
      break;
    }

    device const uint *vr = v_packed + size_t(r) * size_t(p.v_row_words);
    const float gain = float(as_type<half>(ushort(vr[v_gain_word] & 0xffffu)));
    if (!isfinite(gain)) {
      bad = 1;
      break;
    }

    float weight;
    if (logit > m_cur) {
      const float alpha = (m_cur == -INFINITY) ? 0.0f : precise::exp(m_cur - logit);
      l_cur *= alpha;
      pg_sum *= alpha;
      for (uint s = 0u; s < kMaxSteps; ++s) {
        u_acc[s] *= alpha;
      }
      m_cur = logit;
      weight = 1.0f;
    } else {
      weight = precise::exp(logit - m_cur);
    }
    l_cur += weight;
    const float pg = weight * gain;
    pg_sum += pg;

    if (v_all_b1 != 0u && v_active == D) {
      for (uint s = 0u; s < steps; ++s) {
        const uint c = s * kWarp + lane;
        if (((vr[c >> 5u] >> (c & 31u)) & 1u) != 0u) {
          u_acc[s] += pg;
        }
      }
    } else {
      for (uint s = 0u; s < steps; ++s) {
        const uint c = s * kWarp + lane;
        if (c < v_active) {
          const uint u = read_code(vr, uint(bit_off_v[c]), uint(bits_v[c]));
          u_acc[s] = fma(pg, float(u), u_acc[s]);
        }
      }
    }
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  if (lane == 0u) {
    wm[warp] = m_cur;
    wl[warp] = l_cur;
    wpg[warp] = pg_sum;
  }
  for (uint s = 0u; s < steps; ++s) {
    const uint c = s * kWarp + lane;
    u_warp[warp][c] = u_acc[s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: merge the 8 warps and run warp-parallel char4-coalesced inverse V transform.
  if (tid == 0u) {
    float mb = -INFINITY;
    for (uint w = 0u; w < kWarps; ++w) {
      mb = fmax(mb, wm[w]);
    }
    float lb = 0.0f;
    for (uint w = 0u; w < kWarps; ++w) {
      if (wm[w] != -INFINITY) {
        lb += wl[w] * precise::exp(wm[w] - mb);
      }
    }
    m_blk_s = mb;
    l_blk_s = lb;
    out_m[split] = mb;
    out_l[split] = lb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mb = m_blk_s;
  const float lb = l_blk_s;
  if (lb <= 0.0f || !isfinite(lb)) {
    for (uint i = tid; i < D; i += kThreads) {
      out_v[size_t(split) * size_t(D) + size_t(i)] = 0.0f;
    }
    return;
  }

  for (uint c = tid; c < D; c += kThreads) {
    if (c < v_active) {
      float ut = 0.0f;
      float pgt = 0.0f;
      for (uint w = 0u; w < kWarps; ++w) {
        if (wm[w] != -INFINITY) {
          const float sc = precise::exp(wm[w] - mb);
          ut = fma(u_warp[w][c], sc, ut);
          pgt = fma(wpg[w], sc, pgt);
        }
      }
      shifted_v[c] = (ut + off_v[c] * pgt) * v_aux[c];
    } else {
      shifted_v[c] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Warp-parallel char4-coalesced v_inv8^T * shifted_v (reuses u_warp after shifted_v is ready).
  const uint c_lo = (warp * v_active) / kWarps;
  const uint c_hi = ((warp + 1u) * v_active) / kWarps;
  device const char4 *v_inv4 = (device const char4 *)v_inv8;
  for (uint i4 = lane; i4 < D4; i4 += kWarp) {
    const uint i0 = i4 << 2u;
    float4 acc = float4(0.0f);
    for (uint c = c_lo; c < c_hi; ++c) {
      const char4 v = v_inv4[size_t(c) * size_t(D4) + size_t(i4)];
      acc = fma(float4(shifted_v[c]), float4(v), acc);
    }
    u_warp[warp][i0 + 0u] = acc.x;
    u_warp[warp][i0 + 1u] = acc.y;
    u_warp[warp][i0 + 2u] = acc.z;
    u_warp[warp][i0 + 3u] = acc.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < D; i += kThreads) {
    float acc = lb * v_aux[D + i];
    for (uint w = 0u; w < kWarps; ++w) {
      acc += u_warp[w][i];
    }
    if (!isfinite(acc)) bad = 1;
    out_v[size_t(split) * size_t(D) + size_t(i)] = acc;
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
  }
}

struct DerivedK2v1GqaParams {
  uint head_dim;
  uint rows;
  uint k_row_words;
  uint v_row_words;
  uint n_splits;
  uint gqa_group;
  uint n_pages;
  uint table_shared;
  float scale;
  uint n_kv_head;
  uint m_rows;
};

template <uint kTileG, uint kDimMax = kMaxDim>
struct GqaSmem {
  float w_k[kTileG][kDimMax];
  float u_warp[kWarps][kDimMax];
  float off_k[kDimMax];
  float off_v[kDimMax];
  uint meta_k[kDimMax];
  uint meta_v[kDimMax];
  uchar bits_k[kDimMax];
  uchar bits_v[kDimMax];
  uint k_warp_sum[kWarps];
  uint v_warp_sum[kWarps];
  uint k_warp_base[kWarps];
  uint v_warp_base[kWarps];
  float q_bias_warp[kWarps];
  float q_bias_s[kTileG];
  atomic_uint k_active_s;
  atomic_uint v_active_s;
  atomic_uint k_all_b2_s;
  atomic_uint v_all_b1_s;
  atomic_uint k_all_b4_s;
  atomic_uint v_all_b4_s;
  float wm[kWarps];
  float wl[kWarps];
  float wpg[kWarps];
  float m_blk_s[kTileG];
  float l_blk_s[kTileG];
  float acc_alpha_s[kTileG];
  float acc_beta_s[kTileG];
  uint bad_lanes[kWarps];
};

template <uint kTileG, bool kExactK2V1 = false, uint kDimMax = kMaxDim, bool kAccumPages = false>
static inline void derived_k2v1_attn_gqa_impl(
    device const float *q,
    device const uint *k_packed,
    device const int8_t *k_inv8,
    device const float *k_aux,
    device const uint *v_packed,
    device const int8_t *v_inv8,
    device const float *v_aux,
    device float *out_m,
    device float *out_l,
    device float *out_v,
    device atomic_uint *status,
    constant DerivedK2v1GqaParams &p,
    threadgroup GqaSmem<kTileG, kDimMax> &sm,
    uint3 tg_id,
    uint tid) {
  const uint split = tg_id.x;
  const uint H = p.n_kv_head;
  if (H == 0u) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  const uint g_tiles = (p.gqa_group + kTileG - 1u) / kTileG;
  const uint q_row = kAccumPages ? (tg_id.y / g_tiles) : 0u;
  const uint g_tile = kAccumPages ? (tg_id.y % g_tiles) : tg_id.y;
  const uint g_base = g_tile * kTileG;
  const uint kvh = kAccumPages ? tg_id.z : (tg_id.z % H);
  const uint page0 = kAccumPages ? 0u : (tg_id.z / H);
  constexpr uint kStepsMax = kDimMax / kWarp;
  if (kAccumPages) {
    if (q_row >= p.m_rows || kvh >= H) {
      return;
    }
  } else if (page0 >= p.n_pages) {
    return;
  }
  if (p.head_dim > kDimMax) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  const uint g_cnt = min(p.gqa_group - g_base, kTileG);
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  const uint D = p.head_dim;
  const uint D4 = D >> 2u;
  const uint steps = D >> 5u;

  const size_t k_page_words = size_t(p.rows) * size_t(p.k_row_words);
  const size_t v_page_words = size_t(p.rows) * size_t(p.v_row_words);
  const size_t inv_stride = size_t(D) * size_t(D);
  const size_t aux_stride = 3u * size_t(D);
  q += (size_t(q_row) * size_t(H) + size_t(kvh)) * size_t(p.gqa_group) * size_t(D);
  device const uint *const kp_base = k_packed;
  device const uint *const vp_base = v_packed;
  device const int8_t *const ki_base = k_inv8;
  device const int8_t *const vi_base = v_inv8;
  device const float *const ka_base = k_aux;
  device const float *const va_base = v_aux;
  const size_t out_slot = kAccumPages ? (size_t(q_row) * size_t(H) + size_t(kvh)) : size_t(tg_id.z);
  const size_t page_ml_base = out_slot * size_t(p.gqa_group) * size_t(p.n_splits);
  out_m += page_ml_base;
  out_l += page_ml_base;
  out_v += page_ml_base * size_t(D);

  // w_k is dead once Phase 1 completes and is reused as shifted_v in Phase 2 (zero extra bytes).
  threadgroup float (&w_k)[kTileG][kDimMax] = sm.w_k;
  threadgroup float (&u_warp)[kWarps][kDimMax] = sm.u_warp;
  threadgroup float (&off_k)[kDimMax] = sm.off_k;
  threadgroup float (&off_v)[kDimMax] = sm.off_v;
  threadgroup uint (&meta_k)[kDimMax] = sm.meta_k;
  threadgroup uint (&meta_v)[kDimMax] = sm.meta_v;
  threadgroup uchar (&bits_k)[kDimMax] = sm.bits_k;
  threadgroup uchar (&bits_v)[kDimMax] = sm.bits_v;
  threadgroup uint (&k_warp_sum)[kWarps] = sm.k_warp_sum;
  threadgroup uint (&v_warp_sum)[kWarps] = sm.v_warp_sum;
  threadgroup uint (&k_warp_base)[kWarps] = sm.k_warp_base;
  threadgroup uint (&v_warp_base)[kWarps] = sm.v_warp_base;
  threadgroup float (&q_bias_warp)[kWarps] = sm.q_bias_warp;
  threadgroup float (&q_bias_s)[kTileG] = sm.q_bias_s;
  threadgroup atomic_uint &k_active_s = sm.k_active_s;
  threadgroup atomic_uint &v_active_s = sm.v_active_s;
  threadgroup atomic_uint &k_all_b2_s = sm.k_all_b2_s;
  threadgroup atomic_uint &v_all_b1_s = sm.v_all_b1_s;
  threadgroup atomic_uint &k_all_b4_s = sm.k_all_b4_s;
  threadgroup atomic_uint &v_all_b4_s = sm.v_all_b4_s;
  threadgroup float (&wm)[kWarps] = sm.wm;
  threadgroup float (&wl)[kWarps] = sm.wl;
  threadgroup float (&wpg)[kWarps] = sm.wpg;
  threadgroup float (&m_blk_s)[kTileG] = sm.m_blk_s;
  threadgroup float (&l_blk_s)[kTileG] = sm.l_blk_s;
  threadgroup float (&acc_alpha_s)[kTileG] = sm.acc_alpha_s;
  threadgroup float (&acc_beta_s)[kTileG] = sm.acc_beta_s;
  threadgroup uint (&bad_lanes)[kWarps] = sm.bad_lanes;

  const uint pg_iters = kAccumPages ? p.n_pages : 1u;
  for (uint pg = 0u; pg < pg_iters; ++pg) {
    const uint page = kAccumPages ? pg : page0;
    const size_t page_kvh = size_t(page) * size_t(H) + size_t(kvh);
    k_packed = kp_base + page_kvh * k_page_words;
    v_packed = vp_base + page_kvh * v_page_words;
    const size_t tbl_idx = (p.table_shared == 0u) ? page_kvh : size_t(kvh);
    k_inv8 = ki_base + tbl_idx * inv_stride;
    v_inv8 = vi_base + tbl_idx * inv_stride;
    k_aux = ka_base + tbl_idx * aux_stride;
    v_aux = va_base + tbl_idx * aux_stride;
    if (kAccumPages && pg > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

  int bad = 0;
  uint bk_my = 0u;
  uint bv_my = 0u;
  if (tid < D) {
    const float bkf = k_aux[2u * D + tid];
    const float bvf = v_aux[2u * D + tid];
    if (!isfinite(bkf) || bkf < 0.0f || bkf > 8.0f || floor(bkf) != bkf ||
        !isfinite(bvf) || bvf < 0.0f || bvf > 8.0f || floor(bvf) != bvf) {
      bad = 1;
    } else {
      bk_my = uint(bkf);
      bv_my = uint(bvf);
      bits_k[tid] = uchar(bk_my);
      bits_v[tid] = uchar(bv_my);
      off_k[tid] = (bk_my == 0u) ? 0.0f : (0.5f - float(1u << (bk_my - 1u)));
      off_v[tid] = (bv_my == 0u) ? 0.0f : (0.5f - float(1u << (bv_my - 1u)));
    }
  }
  const uint bk_ex = simd_prefix_exclusive_sum(bk_my);
  const uint bv_ex = simd_prefix_exclusive_sum(bv_my);
  const uint bk_ws = simd_sum(bk_my);
  const uint bv_ws = simd_sum(bv_my);
  if (lane == 0u) {
    k_warp_sum[warp] = bk_ws;
    v_warp_sum[warp] = bv_ws;
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  if (tid == 0u) {
    uint ck = 0u;
    uint cv = 0u;
    for (uint w = 0u; w < kWarps; ++w) {
      k_warp_base[w] = ck;
      v_warp_base[w] = cv;
      if (w < steps) {
        ck += k_warp_sum[w];
        cv += v_warp_sum[w];
      }
    }
    if ((ck + 31u) / 32u > p.k_row_words || (cv + 31u) / 32u + 1u > p.v_row_words) {
      bad = 1;
    }
    atomic_store_explicit(&k_active_s, 0u, memory_order_relaxed);
    atomic_store_explicit(&v_active_s, 0u, memory_order_relaxed);
    atomic_store_explicit(&k_all_b2_s, 1u, memory_order_relaxed);
    atomic_store_explicit(&v_all_b1_s, 1u, memory_order_relaxed);
    atomic_store_explicit(&k_all_b4_s, 1u, memory_order_relaxed);
    atomic_store_explicit(&v_all_b4_s, 1u, memory_order_relaxed);
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  if (tid < D) {
    meta_k[tid] = pack_code_meta(k_warp_base[warp] + bk_ex, bk_my);
    meta_v[tid] = pack_code_meta(v_warp_base[warp] + bv_ex, bv_my);
    if (tid > 0u) {
      if (bk_my > 0u && bits_k[tid - 1u] == 0u) bad = 1;
      if (bv_my > 0u && bits_v[tid - 1u] == 0u) bad = 1;
    }
    if (bk_my > 0u) {
      atomic_fetch_max_explicit(&k_active_s, tid + 1u, memory_order_relaxed);
      if (bk_my != 2u) atomic_store_explicit(&k_all_b2_s, 0u, memory_order_relaxed);
      if (bk_my != 4u) atomic_store_explicit(&k_all_b4_s, 0u, memory_order_relaxed);
    }
    if (bv_my > 0u) {
      atomic_fetch_max_explicit(&v_active_s, tid + 1u, memory_order_relaxed);
      if (bv_my != 1u) atomic_store_explicit(&v_all_b1_s, 0u, memory_order_relaxed);
      if (bv_my != 4u) atomic_store_explicit(&v_all_b4_s, 0u, memory_order_relaxed);
    }
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const uint k_active = atomic_load_explicit(&k_active_s, memory_order_relaxed);
  const uint v_active = atomic_load_explicit(&v_active_s, memory_order_relaxed);
  const uint k_all_b2 = atomic_load_explicit(&k_all_b2_s, memory_order_relaxed);
  const uint v_all_b1 = atomic_load_explicit(&v_all_b1_s, memory_order_relaxed);
  const uint k_all_b4 = atomic_load_explicit(&k_all_b4_s, memory_order_relaxed);
  const uint v_all_b4 = atomic_load_explicit(&v_all_b4_s, memory_order_relaxed);
  if (kExactK2V1 &&
      (k_all_b2 == 0u || k_active != D || v_all_b1 == 0u || v_active != D)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  // Phase 0: read k_inv8 once across all g_cnt query heads in this tile, one 128-col pass at a time
  // so every threadgroup reduction covers all columns of D <= 256.
  const uint i_lo = (warp * D) / kWarps;
  const uint i_hi = ((warp + 1u) * D) / kWarps;
  const uint n_passes = (D4 + kWarp - 1u) / kWarp;
  device const char4 *k_inv4 = (device const char4 *)k_inv8;
  for (uint pass = 0u; pass < n_passes; ++pass) {
    const uint c4 = pass * kWarp + lane;
    const uint c0 = c4 << 2u;
    const uint col_lo = pass * 128u;
    const uint col_hi = min(col_lo + 128u, D);
    float4 acc[kTileG];
#pragma unroll
    for (uint g = 0u; g < kTileG; ++g) {
      acc[g] = float4(0.0f);
    }
    if (c4 < D4 && c0 < k_active) {
      for (uint i = i_lo; i < i_hi; ++i) {
        const float4 v = float4(k_inv4[size_t(i) * size_t(D4) + size_t(c4)]);
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          const uint g_idx = min(g_base + g, p.gqa_group - 1u);
          acc[g] = fma(v, float4(q[size_t(g_idx) * size_t(D) + size_t(i)]), acc[g]);
        }
      }
    }
#pragma unroll
    for (uint g = 0u; g < kTileG; ++g) {
      if (g < g_cnt) {
        if (c4 < D4) {
          u_warp[warp][c0 + 0u] = acc[g].x;
          u_warp[warp][c0 + 1u] = acc[g].y;
          u_warp[warp][c0 + 2u] = acc[g].z;
          u_warp[warp][c0 + 3u] = acc[g].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = col_lo + tid;
        if (col < col_hi) {
          if (col < k_active) {
            float sum = 0.0f;
            for (uint w = 0u; w < kWarps; ++w) {
              sum += u_warp[w][col];
            }
            const float wc = sum * k_aux[col];
            if (!isfinite(wc)) bad = 1;
            w_k[g][col] = wc;
          } else {
            w_k[g][col] = 0.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        const uint col = col_lo + tid;
        if (col < col_hi) {
          w_k[g][col] = 0.0f;
        }
      }
    }
  }
  for (uint g = 0u; g < g_cnt; ++g) {
    float qb_lane = 0.0f;
    if (tid < D) {
      const float qt = q[size_t(g_base + g) * size_t(D) + size_t(tid)];
      qb_lane = qt * k_aux[D + tid];
      if (tid < k_active) {
        qb_lane = fma(off_k[tid], w_k[g][tid], qb_lane);
      }
    }
    const float qb_w = warp_sum(qb_lane);
    if (lane == 0u) {
      q_bias_warp[warp] = qb_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float qb = 0.0f;
      for (uint w = 0u; w < kWarps; ++w) {
        qb += q_bias_warp[w];
      }
      if (!isfinite(qb)) bad = 1;
      q_bias_s[g] = qb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const ulong rows_per_split = (ulong(p.rows) + ulong(p.n_splits) - 1ul) / ulong(p.n_splits);
  const ulong row_lo_ul = ulong(split) * rows_per_split;
  const uint row_lo = uint(min(row_lo_ul, ulong(p.rows)));
  const uint row_hi = uint(min(row_lo_ul + rows_per_split, ulong(p.rows)));
  const uint v_gain_word = p.v_row_words - 1u;

  float m_cur[kTileG];
  float l_cur[kTileG];
  float pg_sum[kTileG];
  float u_acc[kTileG][kStepsMax];
#pragma unroll
  for (uint g = 0u; g < kTileG; ++g) {
    m_cur[g] = -INFINITY;
    l_cur[g] = 0.0f;
    pg_sum[g] = 0.0f;
#pragma unroll
    for (uint s = 0u; s < kStepsMax; ++s) {
      u_acc[g][s] = 0.0f;
    }
  }

  // Phase 1: stream k_packed, v_packed, and gain ONCE across all g_cnt query heads.
  // Unroll all inner loops over compile-time kTileG so acc/dot_lane/m_cur/l_cur/pg_sum/u_acc
  // stay strictly in hardware registers (zero dynamic-index stack spills).
  // Specialize the exact K2V1 (all-2-bit K, all-1-bit V) outer loop to pre-scale w_k and q_bias
  // in threadgroup memory (zero extra w_reg register pressure, keeping occupancy high), replace
  // per-row index multiplies and branches with pointer increments, broadcast vr[s], and use
  // branchless select + precise::exp2 (converting m_cur back by ln(2) before Phase 2a).
  const float scale_l2 = p.scale * 1.4426950408889634f;
  const float ln2 = 0.6931471805599453f;
  if (kTileG <= 4u && isfinite(scale_l2)) {
    float q_bias_r[kTileG];
#pragma unroll
    for (uint g = 0u; g < kTileG; ++g) {
      q_bias_r[g] = (g < g_cnt) ? (q_bias_s[g] * scale_l2) : 0.0f;
      if (g < g_cnt) {
        for (uint col = tid; col < D; col += kThreads) {
          w_k[g][col] *= scale_l2;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t k_stride = size_t(kWarps) * size_t(p.k_row_words);
    const size_t v_stride = size_t(kWarps) * size_t(p.v_row_words);
    device const uint *kr = k_packed + size_t(row_lo + warp) * size_t(p.k_row_words);
    device const uint *vr = v_packed + size_t(row_lo + warp) * size_t(p.v_row_words);
    uint r = row_lo + warp;
    const bool k_fast2 = kExactK2V1 || (k_all_b2 != 0u && k_active == D);
    const bool v_fast1 = kExactK2V1 || (v_all_b1 != 0u && v_active == D);
    const bool k_fast4 = !k_fast2 && (k_all_b4 != 0u && k_active == D);
    const bool v_fast4 = !v_fast1 && (v_all_b4 != 0u && v_active == D);
    const uint lane_hi = lane >> 4u;
    const uint k_shift = (lane & 15u) << 1u;
    const uint lane_div8 = lane >> 3u;
    const uint shift4 = (lane & 7u) << 2u;
    const uint v_bit = 1u << lane;
    // Optional 4-row ILP loop for compile-time exact K2V1 with 4 contiguous rows per warp
    // (row_lo + warp*4 + 32*j): keeps all 4 K/V rows in adjacent DRAM cache lines while
    // quartering TG w_k[g][c] loads and amortizing online-softmax rescales across 4 rows.
    // Remaining [quad_end, row_hi) (0..31 rows) drain through the 2-row loop and 1-row tail.
    if (kExactK2V1) {
      const uint quad_rows = 4u * kWarps;
      const uint n_quads = (row_hi - row_lo) / quad_rows;
      const uint quad_end = row_lo + n_quads * quad_rows;
      uint rq = row_lo + warp * 4u;
      device const uint *krq = k_packed + size_t(rq) * size_t(p.k_row_words);
      device const uint *vrq = v_packed + size_t(rq) * size_t(p.v_row_words);
      for (; rq < quad_end; rq += quad_rows, krq += 4u * k_stride, vrq += 4u * v_stride) {
        device const uint *kr1 = krq + size_t(p.k_row_words);
        device const uint *kr2 = kr1 + size_t(p.k_row_words);
        device const uint *kr3 = kr2 + size_t(p.k_row_words);
        device const uint *vr1 = vrq + size_t(p.v_row_words);
        device const uint *vr2 = vr1 + size_t(p.v_row_words);
        device const uint *vr3 = vr2 + size_t(p.v_row_words);
        float dot0[kTileG];
        float dot1[kTileG];
        float dot2[kTileG];
        float dot3[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          dot0[g] = 0.0f;
          dot1[g] = 0.0f;
          dot2[g] = 0.0f;
          dot3[g] = 0.0f;
        }
        for (uint s = 0u; s < steps; ++s) {
          const uint c = s * kWarp + lane;
          const uint kidx = (s << 1u) + lane_hi;
          const float uf0 = float((krq[kidx] >> k_shift) & 3u);
          const float uf1 = float((kr1[kidx] >> k_shift) & 3u);
          const float uf2 = float((kr2[kidx] >> k_shift) & 3u);
          const float uf3 = float((kr3[kidx] >> k_shift) & 3u);
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            const float wk = w_k[g][c];
            dot0[g] = fma(uf0, wk, dot0[g]);
            dot1[g] = fma(uf1, wk, dot1[g]);
            dot2[g] = fma(uf2, wk, dot2[g]);
            dot3[g] = fma(uf3, wk, dot3[g]);
          }
        }

        const float gain0 = float(as_type<half>(ushort(vrq[v_gain_word] & 0xffffu)));
        const float gain1 = float(as_type<half>(ushort(vr1[v_gain_word] & 0xffffu)));
        const float gain2 = float(as_type<half>(ushort(vr2[v_gain_word] & 0xffffu)));
        const float gain3 = float(as_type<half>(ushort(vr3[v_gain_word] & 0xffffu)));
        if (!isfinite(gain0) || !isfinite(gain1) || !isfinite(gain2) || !isfinite(gain3)) {
          bad = 1;
          break;
        }

        float pg0[kTileG];
        float pg1[kTileG];
        float pg2[kTileG];
        float pg3[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float l0 = q_bias_r[g] + simd_sum(dot0[g]);
            const float l1 = q_bias_r[g] + simd_sum(dot1[g]);
            const float l2 = q_bias_r[g] + simd_sum(dot2[g]);
            const float l3 = q_bias_r[g] + simd_sum(dot3[g]);
            if (!isfinite(l0) || !isfinite(l1) || !isfinite(l2) || !isfinite(l3)) {
              bad = 1;
              pg0[g] = 0.0f;
              pg1[g] = 0.0f;
              pg2[g] = 0.0f;
              pg3[g] = 0.0f;
            } else {
              const float m_quad = fmax(fmax(l0, l1), fmax(l2, l3));
              if (m_quad > m_cur[g]) {
                const float alpha =
                    (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - m_quad);
                l_cur[g] *= alpha;
                pg_sum[g] *= alpha;
#pragma unroll
                for (uint s = 0u; s < kStepsMax; ++s) {
                  u_acc[g][s] *= alpha;
                }
                m_cur[g] = m_quad;
              }
              const float w0 = precise::exp2(l0 - m_cur[g]);
              const float w1 = precise::exp2(l1 - m_cur[g]);
              const float w2 = precise::exp2(l2 - m_cur[g]);
              const float w3 = precise::exp2(l3 - m_cur[g]);
              l_cur[g] += (w0 + w1) + (w2 + w3);
              const float p0 = w0 * gain0;
              const float p1 = w1 * gain1;
              const float p2 = w2 * gain2;
              const float p3 = w3 * gain3;
              pg_sum[g] += (p0 + p1) + (p2 + p3);
              pg0[g] = p0;
              pg1[g] = p1;
              pg2[g] = p2;
              pg3[g] = p3;
            }
          } else {
            pg0[g] = 0.0f;
            pg1[g] = 0.0f;
            pg2[g] = 0.0f;
            pg3[g] = 0.0f;
          }
        }
        if (bad != 0) break;

        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < steps) {
            const bool on0 = (vrq[s] & v_bit) != 0u;
            const bool on1 = (vr1[s] & v_bit) != 0u;
            const bool on2 = (vr2[s] & v_bit) != 0u;
            const bool on3 = (vr3[s] & v_bit) != 0u;
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] += (select(0.0f, pg0[g], on0) + select(0.0f, pg1[g], on1)) +
                             (select(0.0f, pg2[g], on2) + select(0.0f, pg3[g], on3));
            }
          }
        }
      }
      if (bad == 0) {
        r = quad_end + warp;
        kr = k_packed + size_t(r) * size_t(p.k_row_words);
        vr = v_packed + size_t(r) * size_t(p.v_row_words);
      }
    }
    // Unified 2-row ILP loop (exact K2V1 and non-uniform fit_bits allocations): loads w_k and
    // packed threadgroup meta once across two rows, skips zero-bit trailing steps, uses hardware
    // simd_sum + precise::exp2, and merges online-softmax rescales at low register pressure.
    const uint k_steps = (k_active + 31u) >> 5u;
    const uint v_steps = (v_active + 31u) >> 5u;
    const bool k_warp = p.k_row_words <= kWarp;
    const bool v_warp = v_gain_word <= kWarp;
    if (!kExactK2V1 && k_fast4 && v_fast4 && D == 128u && kDimMax == 128u && kTileG <= 4u &&
        p.k_row_words == 16u && v_gain_word == 16u && p.v_row_words >= 17u) {
      // Zero-shuffle half-warp fast path for uniform K4V4 at head_dim=128: lanes 0..15 and 16..31
      // each own 1 full row (16 uint32 words = 64 B, 128 B coalesced load across 2 consecutive
      // rows per warp), unpacking all 8 local 4-bit nibbles directly in registers with zero
      // code simd_shuffles and reducing both rows simultaneously via 4-step xor butterfly.
      const uint hw = lane & 15u;
      const uint rh = lane >> 4u;
      const uint c_base = hw << 3u;
      float wk_r[kTileG][8];
      float u_hw[kTileG][8];
      float m_hw[kTileG];
      float l_hw[kTileG];
      float pg_hw[kTileG];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
        m_hw[g] = -INFINITY;
        l_hw[g] = 0.0f;
        pg_hw[g] = 0.0f;
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          wk_r[g][b] = w_k[g][c_base + b];
          u_hw[g][b] = 0.0f;
        }
      }
      const uint pair_rows = 2u * kWarps;
      const uint n_pairs = (row_hi - row_lo) / pair_rows;
      const uint pair_end = row_lo + n_pairs * pair_rows;
      const uint r_start = row_lo + warp * 2u + rh;
      device const uint *krp = k_packed + size_t(r_start) * 16u;
      device const uint *vrp = v_packed + size_t(r_start) * size_t(p.v_row_words);
      const size_t k_pair_stride = size_t(pair_rows) * 16u;
      const size_t v_pair_stride = size_t(pair_rows) * size_t(p.v_row_words);
      for (uint rp = 0u; rp < n_pairs; ++rp, krp += k_pair_stride, vrp += v_pair_stride) {
        uint kw = krp[hw];
        float dot[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          dot[g] = 0.0f;
        }
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          const float uf = (as_type<float>(0x4b000000u | (kw & 0xfu)) - 8388608.0f);
          kw >>= 4u;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot[g] = fma(uf, wk_r[g][b], dot[g]);
          }
        }
        uint vw = vrp[hw];
        const float gain = float(as_type<half>(ushort(vrp[16] & 0xffffu)));
        if (!isfinite(gain)) {
          bad = 1;
        }
        float pg[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          float s = dot[g];
          s += simd_shuffle_xor(s, ushort(8));
          s += simd_shuffle_xor(s, ushort(4));
          s += simd_shuffle_xor(s, ushort(2));
          s += simd_shuffle_xor(s, ushort(1));
          if (g < g_cnt) {
            const float lg = q_bias_r[g] + s;
            if (!isfinite(lg) || bad != 0) {
              bad = 1;
              pg[g] = 0.0f;
            } else {
              if (lg > m_hw[g]) {
                const float alpha =
                    (m_hw[g] == -INFINITY) ? 0.0f : precise::exp2(m_hw[g] - lg);
                l_hw[g] *= alpha;
                pg_hw[g] *= alpha;
#pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                  u_hw[g][b] *= alpha;
                }
                m_hw[g] = lg;
              }
              const float wg = precise::exp2(lg - m_hw[g]);
              l_hw[g] += wg;
              const float pgg = wg * gain;
              pg_hw[g] += pgg;
              pg[g] = pgg;
            }
          } else {
            pg[g] = 0.0f;
          }
        }
        if (simd_any(bad != 0)) {
          bad = 1;
          break;
        }
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          const float uv = (as_type<float>(0x4b000000u | (vw & 0xfu)) - 8388608.0f);
          vw >>= 4u;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            u_hw[g][b] = fma(pg[g], uv, u_hw[g][b]);
          }
        }
      }
      if (bad == 0 && n_pairs > 0u) {
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float m_other = simd_shuffle_xor(m_hw[g], ushort(16));
            const float l_other = simd_shuffle_xor(l_hw[g], ushort(16));
            const float pg_other = simd_shuffle_xor(pg_hw[g], ushort(16));
            const float m_pair = fmax(m_hw[g], m_other);
            const float a_me =
                (m_hw[g] == -INFINITY) ? 0.0f : precise::exp2(m_hw[g] - m_pair);
            const float a_other =
                (m_other == -INFINITY) ? 0.0f : precise::exp2(m_other - m_pair);
            m_cur[g] = m_pair;
            l_cur[g] = l_hw[g] * a_me + l_other * a_other;
            pg_sum[g] = pg_hw[g] * a_me + pg_other * a_other;
#pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
              const float v_me = u_hw[g][b] * a_me;
              const float v_pair = v_me + simd_shuffle_xor(v_me, ushort(16));
              if (rh == 0u) {
                u_warp[warp][c_base + b] = v_pair;
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint s = 0u; s < kStepsMax; ++s) {
              u_acc[g][s] = u_warp[warp][s * kWarp + lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
      if (bad == 0) {
        r = pair_end + warp;
        kr = k_packed + size_t(r) * size_t(p.k_row_words);
        vr = v_packed + size_t(r) * size_t(p.v_row_words);
      }
    } else if (!kExactK2V1 && k_fast4 && v_fast4 && D == 256u && kDimMax == 256u && kTileG <= 2u &&
               p.k_row_words == 32u && v_gain_word == 32u) {
      // Zero-shuffle full-warp fast path for uniform K4V4 at head_dim=256: all 32 lanes own one
      // full row (32 uint32 words = 128 B exact coalesced load), unpacking 8 local 4-bit nibbles
      // directly in registers with zero code simd_shuffles and a uniform scalar gain load at word 32.
      const uint c_base = lane << 3u;
      float wk_r[kTileG][8];
      float u_full[kTileG][8];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          wk_r[g][b] = w_k[g][c_base + b];
          u_full[g][b] = 0.0f;
        }
      }
      const size_t k_row_stride = size_t(kWarps) * 32u;
      const size_t v_row_stride = size_t(kWarps) * size_t(p.v_row_words);
      const uint pair_rows = 2u * kWarps;
      const uint n_pairs = (row_hi - row_lo) / pair_rows;
      const uint pair_end = row_lo + n_pairs * pair_rows;
      const uint rp_start = row_lo + warp * 2u;
      device const uint *krp2 = k_packed + size_t(rp_start) * 32u;
      device const uint *vrp2 = v_packed + size_t(rp_start) * size_t(p.v_row_words);
      const size_t k_pair_stride = 2u * k_row_stride;
      const size_t v_pair_stride = 2u * v_row_stride;
      for (uint rp = 0u; rp < n_pairs; ++rp, krp2 += k_pair_stride, vrp2 += v_pair_stride) {
        // Issue all 4 coalesced 128 B row loads up front to hide DRAM latency and fuse both
        // online-softmax rescales and simd_any checks into one pass per pair.
        uint kw0 = krp2[lane];
        uint kw1 = krp2[32u + lane];
        uint vw0 = vrp2[lane];
        uint vw1 = vrp2[size_t(p.v_row_words) + lane];
        const float gain0 = float(as_type<half>(ushort(vrp2[32] & 0xffffu)));
        const float gain1 =
            float(as_type<half>(ushort(vrp2[size_t(p.v_row_words) + 32u] & 0xffffu)));
        float dot0[kTileG];
        float dot1[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          dot0[g] = 0.0f;
          dot1[g] = 0.0f;
        }
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          const float uf0 = (as_type<float>(0x4b000000u | (kw0 & 0xfu)) - 8388608.0f);
          const float uf1 = (as_type<float>(0x4b000000u | (kw1 & 0xfu)) - 8388608.0f);
          kw0 >>= 4u;
          kw1 >>= 4u;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            const float wk = wk_r[g][b];
            dot0[g] = fma(uf0, wk, dot0[g]);
            dot1[g] = fma(uf1, wk, dot1[g]);
          }
        }
        if (!isfinite(gain0) || !isfinite(gain1)) {
          bad = 1;
          break;
        }
        float pg0[kTileG];
        float pg1[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float l0 = q_bias_r[g] + simd_sum(dot0[g]);
            const float l1 = q_bias_r[g] + simd_sum(dot1[g]);
            if (!isfinite(l0) || !isfinite(l1) || bad != 0) {
              bad = 1;
              pg0[g] = 0.0f;
              pg1[g] = 0.0f;
            } else {
              const float m_pair = fmax(l0, l1);
              if (m_pair > m_cur[g]) {
                const float alpha =
                    (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - m_pair);
                l_cur[g] *= alpha;
                pg_sum[g] *= alpha;
#pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                  u_full[g][b] *= alpha;
                }
                m_cur[g] = m_pair;
              }
              const float w0 = precise::exp2(l0 - m_cur[g]);
              const float w1 = precise::exp2(l1 - m_cur[g]);
              l_cur[g] += w0 + w1;
              const float p0 = w0 * gain0;
              const float p1 = w1 * gain1;
              pg_sum[g] += p0 + p1;
              pg0[g] = p0;
              pg1[g] = p1;
            }
          } else {
            pg0[g] = 0.0f;
            pg1[g] = 0.0f;
          }
        }
        if (simd_any(bad != 0)) {
          bad = 1;
          break;
        }
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          const float uv0 = (as_type<float>(0x4b000000u | (vw0 & 0xfu)) - 8388608.0f);
          const float uv1 = (as_type<float>(0x4b000000u | (vw1 & 0xfu)) - 8388608.0f);
          vw0 >>= 4u;
          vw1 >>= 4u;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            u_full[g][b] = fma(pg1[g], uv1, fma(pg0[g], uv0, u_full[g][b]));
          }
        }
      }
      const uint r_start = pair_end + warp;
      device const uint *krp = k_packed + size_t(r_start) * 32u;
      device const uint *vrp = v_packed + size_t(r_start) * size_t(p.v_row_words);
      for (uint rr = r_start; bad == 0 && rr < row_hi;
           rr += kWarps, krp += k_row_stride, vrp += v_row_stride) {
        uint kw = krp[lane];
        float dot[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          dot[g] = 0.0f;
        }
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          const float uf = (as_type<float>(0x4b000000u | (kw & 0xfu)) - 8388608.0f);
          kw >>= 4u;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot[g] = fma(uf, wk_r[g][b], dot[g]);
          }
        }
        uint vw = vrp[lane];
        const float gain = float(as_type<half>(ushort(vrp[32] & 0xffffu)));
        if (!isfinite(gain)) {
          bad = 1;
          break;
        }
        float pg[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float lg = q_bias_r[g] + simd_sum(dot[g]);
            if (!isfinite(lg) || bad != 0) {
              bad = 1;
              pg[g] = 0.0f;
            } else {
              if (lg > m_cur[g]) {
                const float alpha =
                    (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - lg);
                l_cur[g] *= alpha;
                pg_sum[g] *= alpha;
#pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                  u_full[g][b] *= alpha;
                }
                m_cur[g] = lg;
              }
              const float wg = precise::exp2(lg - m_cur[g]);
              l_cur[g] += wg;
              const float pgg = wg * gain;
              pg_sum[g] += pgg;
              pg[g] = pgg;
            }
          } else {
            pg[g] = 0.0f;
          }
        }
        if (simd_any(bad != 0)) {
          bad = 1;
          break;
        }
#pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
          const float uv = (as_type<float>(0x4b000000u | (vw & 0xfu)) - 8388608.0f);
          vw >>= 4u;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            u_full[g][b] = fma(pg[g], uv, u_full[g][b]);
          }
        }
      }
      if (bad == 0 && (n_pairs > 0u || r_start < row_hi)) {
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
#pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
              u_warp[warp][c_base + b] = u_full[g][b];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint s = 0u; s < kStepsMax; ++s) {
              u_acc[g][s] = u_warp[warp][s * kWarp + lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
      if (bad == 0) {
        r = row_hi;
        kr = k_packed + size_t(r) * size_t(p.k_row_words);
        vr = v_packed + size_t(r) * size_t(p.v_row_words);
      }
    } else if (!kExactK2V1 && k_fast4 && v_fast4 && k_warp && v_gain_word < kWarp &&
        p.k_row_words >= (steps << 2u) && v_gain_word >= (steps << 2u)) {
      // Hoisted branch-free 4-row ILP4 fast path for uniform K4V4 (hd <= 128 on Apple Silicon):
      // contiguous 4 rows/warp with single coalesced simd_shuffle LDG per row (K and V+gain) and
      // register-cached w_k[g][s] for kDimMax <= 128 && kTileG <= 4.
      float wk_r[kTileG][kStepsMax];
      if (kDimMax <= 128u && kTileG <= 4u) {
#pragma unroll
        for (uint s = 0u; s < kStepsMax; ++s) {
          const uint c = s * kWarp + lane;
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            wk_r[g][s] = (s < steps) ? w_k[g][c] : 0.0f;
          }
        }
      }
      const uint quad_rows = 4u * kWarps;
      const uint n_quads = (row_hi - row_lo) / quad_rows;
      const uint quad_end = row_lo + n_quads * quad_rows;
      uint rq = row_lo + warp * 4u;
      device const uint *krq = k_packed + size_t(rq) * size_t(p.k_row_words);
      device const uint *vrq = v_packed + size_t(rq) * size_t(p.v_row_words);
      for (; rq < quad_end; rq += quad_rows, krq += 4u * k_stride, vrq += 4u * v_stride) {
        device const uint *kr1 = krq + size_t(p.k_row_words);
        device const uint *kr2 = kr1 + size_t(p.k_row_words);
        device const uint *kr3 = kr2 + size_t(p.k_row_words);
        const uint kw0 = (lane < p.k_row_words) ? krq[lane] : 0u;
        const uint kw1 = (lane < p.k_row_words) ? kr1[lane] : 0u;
        const uint kw2 = (lane < p.k_row_words) ? kr2[lane] : 0u;
        const uint kw3 = (lane < p.k_row_words) ? kr3[lane] : 0u;
        float dot0[kTileG];
        float dot1[kTileG];
        float dot2[kTileG];
        float dot3[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          dot0[g] = 0.0f;
          dot1[g] = 0.0f;
          dot2[g] = 0.0f;
          dot3[g] = 0.0f;
        }
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < steps) {
            const uint kidx4 = (s << 2u) + lane_div8;
            const float uf0 = float((simd_shuffle(kw0, ushort(kidx4)) >> shift4) & 0xfu);
            const float uf1 = float((simd_shuffle(kw1, ushort(kidx4)) >> shift4) & 0xfu);
            const float uf2 = float((simd_shuffle(kw2, ushort(kidx4)) >> shift4) & 0xfu);
            const float uf3 = float((simd_shuffle(kw3, ushort(kidx4)) >> shift4) & 0xfu);
            const uint c = s * kWarp + lane;
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              const float wk = (kDimMax <= 128u && kTileG <= 4u) ? wk_r[g][s] : w_k[g][c];
              dot0[g] = fma(uf0, wk, dot0[g]);
              dot1[g] = fma(uf1, wk, dot1[g]);
              dot2[g] = fma(uf2, wk, dot2[g]);
              dot3[g] = fma(uf3, wk, dot3[g]);
            }
          }
        }

        device const uint *vr1 = vrq + size_t(p.v_row_words);
        device const uint *vr2 = vr1 + size_t(p.v_row_words);
        device const uint *vr3 = vr2 + size_t(p.v_row_words);
        const uint vw0 = (lane <= v_gain_word) ? vrq[lane] : 0u;
        const uint vw1 = (lane <= v_gain_word) ? vr1[lane] : 0u;
        const uint vw2 = (lane <= v_gain_word) ? vr2[lane] : 0u;
        const uint vw3 = (lane <= v_gain_word) ? vr3[lane] : 0u;
        const float gain0 =
            float(as_type<half>(ushort(simd_shuffle(vw0, ushort(v_gain_word)) & 0xffffu)));
        const float gain1 =
            float(as_type<half>(ushort(simd_shuffle(vw1, ushort(v_gain_word)) & 0xffffu)));
        const float gain2 =
            float(as_type<half>(ushort(simd_shuffle(vw2, ushort(v_gain_word)) & 0xffffu)));
        const float gain3 =
            float(as_type<half>(ushort(simd_shuffle(vw3, ushort(v_gain_word)) & 0xffffu)));
        if (!isfinite(gain0) || !isfinite(gain1) || !isfinite(gain2) || !isfinite(gain3)) {
          bad = 1;
          break;
        }

        float pg0[kTileG];
        float pg1[kTileG];
        float pg2[kTileG];
        float pg3[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float l0 = q_bias_r[g] + simd_sum(dot0[g]);
            const float l1 = q_bias_r[g] + simd_sum(dot1[g]);
            const float l2 = q_bias_r[g] + simd_sum(dot2[g]);
            const float l3 = q_bias_r[g] + simd_sum(dot3[g]);
            if (!isfinite(l0) || !isfinite(l1) || !isfinite(l2) || !isfinite(l3)) {
              bad = 1;
              pg0[g] = 0.0f;
              pg1[g] = 0.0f;
              pg2[g] = 0.0f;
              pg3[g] = 0.0f;
            } else {
              const float m_quad = fmax(fmax(l0, l1), fmax(l2, l3));
              if (m_quad > m_cur[g]) {
                const float alpha =
                    (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - m_quad);
                l_cur[g] *= alpha;
                pg_sum[g] *= alpha;
#pragma unroll
                for (uint s = 0u; s < kStepsMax; ++s) {
                  u_acc[g][s] *= alpha;
                }
                m_cur[g] = m_quad;
              }
              const float w0 = precise::exp2(l0 - m_cur[g]);
              const float w1 = precise::exp2(l1 - m_cur[g]);
              const float w2 = precise::exp2(l2 - m_cur[g]);
              const float w3 = precise::exp2(l3 - m_cur[g]);
              l_cur[g] += (w0 + w1) + (w2 + w3);
              const float p0 = w0 * gain0;
              const float p1 = w1 * gain1;
              const float p2 = w2 * gain2;
              const float p3 = w3 * gain3;
              pg_sum[g] += (p0 + p1) + (p2 + p3);
              pg0[g] = p0;
              pg1[g] = p1;
              pg2[g] = p2;
              pg3[g] = p3;
            }
          } else {
            pg0[g] = 0.0f;
            pg1[g] = 0.0f;
            pg2[g] = 0.0f;
            pg3[g] = 0.0f;
          }
        }
        if (bad != 0) break;

        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < steps) {
            const uint vidx4 = (s << 2u) + lane_div8;
            const float uf0 = float((simd_shuffle(vw0, ushort(vidx4)) >> shift4) & 0xfu);
            const float uf1 = float((simd_shuffle(vw1, ushort(vidx4)) >> shift4) & 0xfu);
            const float uf2 = float((simd_shuffle(vw2, ushort(vidx4)) >> shift4) & 0xfu);
            const float uf3 = float((simd_shuffle(vw3, ushort(vidx4)) >> shift4) & 0xfu);
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] = fma(pg3[g], uf3, fma(pg2[g], uf2, fma(pg1[g], uf1, fma(pg0[g], uf0, u_acc[g][s]))));
            }
          }
        }
      }
      if (bad == 0) {
        r = quad_end + warp;
        kr = k_packed + size_t(r) * size_t(p.k_row_words);
        vr = v_packed + size_t(r) * size_t(p.v_row_words);
      }
    } else if (!kExactK2V1 && !k_fast2 && !v_fast1 && k_warp && v_warp && v_gain_word < kWarp &&
               kDimMax <= 128u && kTileG <= 4u) {
      // Hoisted branch-free 4-row ILP4 fast path for variable-bit fit_bits KVQ pages (the actual
      // production path for K4V4/K*V* models): pre-unpacks meta_k/meta_v and w_k into registers
      // once before the row loop, skips cross-word simd_shuffle on non-crossing steps, and loads
      // 4 contiguous rows/warp with single coalesced LDGs per row (K and V+gain).
      float wk_r[kTileG][kStepsMax];
      ushort km_lo[kStepsMax], km_hi[kStepsMax];
      uint km_sh[kStepsMax], km_rsh[kStepsMax], km_mask[kStepsMax];
      bool km_cross[kStepsMax], k_step_cross[kStepsMax];
      ushort vm_lo[kStepsMax], vm_hi[kStepsMax];
      uint vm_sh[kStepsMax], vm_rsh[kStepsMax], vm_mask[kStepsMax];
      bool vm_cross[kStepsMax], v_step_cross[kStepsMax];
#pragma unroll
      for (uint s = 0u; s < kStepsMax; ++s) {
        const uint c = s * kWarp + lane;
        const bool ka = s < k_steps;
        const uint km = ka ? meta_k[c] : 0u;
        const uint kw = km & 0xffu;
        const uint ksh = (km >> 8u) & 0x1fu;
        const bool kc = ka && ((km & (1u << 24u)) != 0u);
        km_lo[s] = ushort(min(kw, 31u));
        km_hi[s] = ushort(min(kw + 1u, 31u));
        km_sh[s] = ksh;
        km_rsh[s] = kc ? (32u - ksh) : 0u;
        km_mask[s] = (km >> 16u) & 0xffu;
        km_cross[s] = kc;
        k_step_cross[s] = simd_any(kc);
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          wk_r[g][s] = ka ? w_k[g][c] : 0.0f;
        }
        const bool va = s < v_steps;
        const uint vm = va ? meta_v[c] : 0u;
        const uint vw = vm & 0xffu;
        const uint vsh = (vm >> 8u) & 0x1fu;
        const bool vc = va && ((vm & (1u << 24u)) != 0u);
        vm_lo[s] = ushort(min(vw, 31u));
        vm_hi[s] = ushort(min(vw + 1u, 31u));
        vm_sh[s] = vsh;
        vm_rsh[s] = vc ? (32u - vsh) : 0u;
        vm_mask[s] = (vm >> 16u) & 0xffu;
        vm_cross[s] = vc;
        v_step_cross[s] = simd_any(vc);
      }
      const uint quad_rows = 4u * kWarps;
      const uint n_quads = (row_hi - row_lo) / quad_rows;
      const uint quad_end = row_lo + n_quads * quad_rows;
      uint rq = row_lo + warp * 4u;
      device const uint *krq = k_packed + size_t(rq) * size_t(p.k_row_words);
      device const uint *vrq = v_packed + size_t(rq) * size_t(p.v_row_words);
      for (; rq < quad_end; rq += quad_rows, krq += 4u * k_stride, vrq += 4u * v_stride) {
        device const uint *kr1 = krq + size_t(p.k_row_words);
        device const uint *kr2 = kr1 + size_t(p.k_row_words);
        device const uint *kr3 = kr2 + size_t(p.k_row_words);
        const uint kw0 = (lane < p.k_row_words) ? krq[lane] : 0u;
        const uint kw1 = (lane < p.k_row_words) ? kr1[lane] : 0u;
        const uint kw2 = (lane < p.k_row_words) ? kr2[lane] : 0u;
        const uint kw3 = (lane < p.k_row_words) ? kr3[lane] : 0u;
        float dot0[kTileG];
        float dot1[kTileG];
        float dot2[kTileG];
        float dot3[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          dot0[g] = 0.0f;
          dot1[g] = 0.0f;
          dot2[g] = 0.0f;
          dot3[g] = 0.0f;
        }
#pragma unroll
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < k_steps) {
            uint u0 = simd_shuffle(kw0, km_lo[s]) >> km_sh[s];
            uint u1 = simd_shuffle(kw1, km_lo[s]) >> km_sh[s];
            uint u2 = simd_shuffle(kw2, km_lo[s]) >> km_sh[s];
            uint u3 = simd_shuffle(kw3, km_lo[s]) >> km_sh[s];
            if (k_step_cross[s]) {
              const uint h0 = simd_shuffle(kw0, km_hi[s]);
              const uint h1 = simd_shuffle(kw1, km_hi[s]);
              const uint h2 = simd_shuffle(kw2, km_hi[s]);
              const uint h3 = simd_shuffle(kw3, km_hi[s]);
              if (km_cross[s]) {
                u0 |= h0 << km_rsh[s];
                u1 |= h1 << km_rsh[s];
                u2 |= h2 << km_rsh[s];
                u3 |= h3 << km_rsh[s];
              }
            }
            const float uf0 = float(u0 & km_mask[s]);
            const float uf1 = float(u1 & km_mask[s]);
            const float uf2 = float(u2 & km_mask[s]);
            const float uf3 = float(u3 & km_mask[s]);
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              const float wk = wk_r[g][s];
              dot0[g] = fma(uf0, wk, dot0[g]);
              dot1[g] = fma(uf1, wk, dot1[g]);
              dot2[g] = fma(uf2, wk, dot2[g]);
              dot3[g] = fma(uf3, wk, dot3[g]);
            }
          }
        }

        device const uint *vr1 = vrq + size_t(p.v_row_words);
        device const uint *vr2 = vr1 + size_t(p.v_row_words);
        device const uint *vr3 = vr2 + size_t(p.v_row_words);
        const uint vw0 = (lane <= v_gain_word) ? vrq[lane] : 0u;
        const uint vw1 = (lane <= v_gain_word) ? vr1[lane] : 0u;
        const uint vw2 = (lane <= v_gain_word) ? vr2[lane] : 0u;
        const uint vw3 = (lane <= v_gain_word) ? vr3[lane] : 0u;
        const float gain0 =
            float(as_type<half>(ushort(simd_shuffle(vw0, ushort(v_gain_word)) & 0xffffu)));
        const float gain1 =
            float(as_type<half>(ushort(simd_shuffle(vw1, ushort(v_gain_word)) & 0xffffu)));
        const float gain2 =
            float(as_type<half>(ushort(simd_shuffle(vw2, ushort(v_gain_word)) & 0xffffu)));
        const float gain3 =
            float(as_type<half>(ushort(simd_shuffle(vw3, ushort(v_gain_word)) & 0xffffu)));
        if (!isfinite(gain0) || !isfinite(gain1) || !isfinite(gain2) || !isfinite(gain3)) {
          bad = 1;
          break;
        }

        float pg0[kTileG];
        float pg1[kTileG];
        float pg2[kTileG];
        float pg3[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float l0 = q_bias_r[g] + simd_sum(dot0[g]);
            const float l1 = q_bias_r[g] + simd_sum(dot1[g]);
            const float l2 = q_bias_r[g] + simd_sum(dot2[g]);
            const float l3 = q_bias_r[g] + simd_sum(dot3[g]);
            if (!isfinite(l0) || !isfinite(l1) || !isfinite(l2) || !isfinite(l3)) {
              bad = 1;
              pg0[g] = 0.0f;
              pg1[g] = 0.0f;
              pg2[g] = 0.0f;
              pg3[g] = 0.0f;
            } else {
              const float m_quad = fmax(fmax(l0, l1), fmax(l2, l3));
              if (m_quad > m_cur[g]) {
                const float alpha =
                    (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - m_quad);
                l_cur[g] *= alpha;
                pg_sum[g] *= alpha;
#pragma unroll
                for (uint s = 0u; s < kStepsMax; ++s) {
                  u_acc[g][s] *= alpha;
                }
                m_cur[g] = m_quad;
              }
              const float w0 = precise::exp2(l0 - m_cur[g]);
              const float w1 = precise::exp2(l1 - m_cur[g]);
              const float w2 = precise::exp2(l2 - m_cur[g]);
              const float w3 = precise::exp2(l3 - m_cur[g]);
              l_cur[g] += (w0 + w1) + (w2 + w3);
              const float p0 = w0 * gain0;
              const float p1 = w1 * gain1;
              const float p2 = w2 * gain2;
              const float p3 = w3 * gain3;
              pg_sum[g] += (p0 + p1) + (p2 + p3);
              pg0[g] = p0;
              pg1[g] = p1;
              pg2[g] = p2;
              pg3[g] = p3;
            }
          } else {
            pg0[g] = 0.0f;
            pg1[g] = 0.0f;
            pg2[g] = 0.0f;
            pg3[g] = 0.0f;
          }
        }
        if (bad != 0) break;

#pragma unroll
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < v_steps) {
            uint u0 = simd_shuffle(vw0, vm_lo[s]) >> vm_sh[s];
            uint u1 = simd_shuffle(vw1, vm_lo[s]) >> vm_sh[s];
            uint u2 = simd_shuffle(vw2, vm_lo[s]) >> vm_sh[s];
            uint u3 = simd_shuffle(vw3, vm_lo[s]) >> vm_sh[s];
            if (v_step_cross[s]) {
              const uint h0 = simd_shuffle(vw0, vm_hi[s]);
              const uint h1 = simd_shuffle(vw1, vm_hi[s]);
              const uint h2 = simd_shuffle(vw2, vm_hi[s]);
              const uint h3 = simd_shuffle(vw3, vm_hi[s]);
              if (vm_cross[s]) {
                u0 |= h0 << vm_rsh[s];
                u1 |= h1 << vm_rsh[s];
                u2 |= h2 << vm_rsh[s];
                u3 |= h3 << vm_rsh[s];
              }
            }
            const float uf0 = float(u0 & vm_mask[s]);
            const float uf1 = float(u1 & vm_mask[s]);
            const float uf2 = float(u2 & vm_mask[s]);
            const float uf3 = float(u3 & vm_mask[s]);
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] = fma(pg3[g], uf3,
                                fma(pg2[g], uf2, fma(pg1[g], uf1, fma(pg0[g], uf0, u_acc[g][s]))));
            }
          }
        }
      }
      if (bad == 0) {
        r = quad_end + warp;
        kr = k_packed + size_t(r) * size_t(p.k_row_words);
        vr = v_packed + size_t(r) * size_t(p.v_row_words);
      }
    }
    for (; bad == 0 && r + kWarps < row_hi;
         r += 2u * kWarps, kr += 2u * k_stride, vr += 2u * v_stride) {
      device const uint *kr1 = kr + k_stride;
      device const uint *vr1 = vr + v_stride;
      float dot0[kTileG];
      float dot1[kTileG];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
        dot0[g] = 0.0f;
        dot1[g] = 0.0f;
      }
      if (k_fast2) {
        for (uint s = 0u; s < steps; ++s) {
          const uint c = s * kWarp + lane;
          const uint kidx = (s << 1u) + lane_hi;
          const float uf0 = float((kr[kidx] >> k_shift) & 3u);
          const float uf1 = float((kr1[kidx] >> k_shift) & 3u);
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            const float wk = w_k[g][c];
            dot0[g] = fma(uf0, wk, dot0[g]);
            dot1[g] = fma(uf1, wk, dot1[g]);
          }
        }
      } else if (k_fast4) {
        for (uint s = 0u; s < steps; ++s) {
          const uint c = s * kWarp + lane;
          const uint kidx4 = (s << 2u) + lane_div8;
          const float uf0 = float((kr[kidx4] >> shift4) & 0xfu);
          const float uf1 = float((kr1[kidx4] >> shift4) & 0xfu);
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            const float wk = w_k[g][c];
            dot0[g] = fma(uf0, wk, dot0[g]);
            dot1[g] = fma(uf1, wk, dot1[g]);
          }
        }
      } else if (k_warp) {
        const uint kw0 = (lane < p.k_row_words) ? kr[lane] : 0u;
        const uint kw1 = (lane < p.k_row_words) ? kr1[lane] : 0u;
        for (uint s = 0u; s < k_steps; ++s) {
          const uint c = s * kWarp + lane;
          const uint km = meta_k[c];
          const float uf0 = float(extract_warp_code(kw0, km));
          const float uf1 = float(extract_warp_code(kw1, km));
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            const float wk = w_k[g][c];
            dot0[g] = fma(uf0, wk, dot0[g]);
            dot1[g] = fma(uf1, wk, dot1[g]);
          }
        }
      } else {
        for (uint s = 0u; s < k_steps; ++s) {
          const uint c = s * kWarp + lane;
          const uint km = meta_k[c];
          const float uf0 = float(read_code_meta(kr, km));
          const float uf1 = float(read_code_meta(kr1, km));
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            const float wk = w_k[g][c];
            dot0[g] = fma(uf0, wk, dot0[g]);
            dot1[g] = fma(uf1, wk, dot1[g]);
          }
        }
      }

      const float gain0 = float(as_type<half>(ushort(vr[v_gain_word] & 0xffffu)));
      const float gain1 = float(as_type<half>(ushort(vr1[v_gain_word] & 0xffffu)));
      if (!isfinite(gain0) || !isfinite(gain1)) {
        bad = 1;
        break;
      }

      float pg0[kTileG];
      float pg1[kTileG];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
        if (g < g_cnt) {
          const float l0 = q_bias_r[g] + simd_sum(dot0[g]);
          const float l1 = q_bias_r[g] + simd_sum(dot1[g]);
          if (!isfinite(l0) || !isfinite(l1)) {
            bad = 1;
            pg0[g] = 0.0f;
            pg1[g] = 0.0f;
          } else {
            const float m_pair = fmax(l0, l1);
            if (m_pair > m_cur[g]) {
              const float alpha =
                  (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - m_pair);
              l_cur[g] *= alpha;
              pg_sum[g] *= alpha;
#pragma unroll
              for (uint s = 0u; s < kStepsMax; ++s) {
                u_acc[g][s] *= alpha;
              }
              m_cur[g] = m_pair;
            }
            const float w0 = precise::exp2(l0 - m_cur[g]);
            const float w1 = precise::exp2(l1 - m_cur[g]);
            l_cur[g] += w0 + w1;
            const float p0 = w0 * gain0;
            const float p1 = w1 * gain1;
            pg_sum[g] += p0 + p1;
            pg0[g] = p0;
            pg1[g] = p1;
          }
        } else {
          pg0[g] = 0.0f;
          pg1[g] = 0.0f;
        }
      }
      if (bad != 0) break;

      if (v_fast1) {
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < steps) {
            const bool on0 = (vr[s] & v_bit) != 0u;
            const bool on1 = (vr1[s] & v_bit) != 0u;
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] += select(0.0f, pg0[g], on0) + select(0.0f, pg1[g], on1);
            }
          }
        }
      } else if (v_fast4) {
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < steps) {
            const uint vidx4 = (s << 2u) + lane_div8;
            const float uf0 = float((vr[vidx4] >> shift4) & 0xfu);
            const float uf1 = float((vr1[vidx4] >> shift4) & 0xfu);
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] = fma(pg0[g], uf0, fma(pg1[g], uf1, u_acc[g][s]));
            }
          }
        }
      } else if (v_warp) {
        const uint vw0 = (lane < v_gain_word) ? vr[lane] : 0u;
        const uint vw1 = (lane < v_gain_word) ? vr1[lane] : 0u;
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < v_steps) {
            const uint c = s * kWarp + lane;
            const uint vm = meta_v[c];
            const float uf0 = float(extract_warp_code(vw0, vm));
            const float uf1 = float(extract_warp_code(vw1, vm));
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] = fma(pg0[g], uf0, fma(pg1[g], uf1, u_acc[g][s]));
            }
          }
        }
      } else {
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < v_steps) {
            const uint c = s * kWarp + lane;
            const uint vm = meta_v[c];
            const float uf0 = float(read_code_meta(vr, vm));
            const float uf1 = float(read_code_meta(vr1, vm));
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] = fma(pg0[g], uf0, fma(pg1[g], uf1, u_acc[g][s]));
            }
          }
        }
      }
    }
    if (bad == 0 && r < row_hi) {
      float dot_lane[kTileG];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
        dot_lane[g] = 0.0f;
      }
      if (k_fast2) {
        for (uint s = 0u; s < steps; ++s) {
          const uint c = s * kWarp + lane;
          const float uf = float((kr[(s << 1u) + lane_hi] >> k_shift) & 3u);
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot_lane[g] = fma(uf, w_k[g][c], dot_lane[g]);
          }
        }
      } else if (k_fast4) {
        for (uint s = 0u; s < steps; ++s) {
          const uint c = s * kWarp + lane;
          const float uf = float((kr[(s << 2u) + lane_div8] >> shift4) & 0xfu);
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot_lane[g] = fma(uf, w_k[g][c], dot_lane[g]);
          }
        }
      } else {
        for (uint s = 0u; s < k_steps; ++s) {
          const uint c = s * kWarp + lane;
          const float uf = float(read_code_meta(kr, meta_k[c]));
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot_lane[g] = fma(uf, w_k[g][c], dot_lane[g]);
          }
        }
      }
      const float gain = float(as_type<half>(ushort(vr[v_gain_word] & 0xffffu)));
      if (!isfinite(gain)) {
        bad = 1;
      } else {
        float pg[kTileG];
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          if (g < g_cnt) {
            const float logit_l2 = q_bias_r[g] + simd_sum(dot_lane[g]);
            if (!isfinite(logit_l2)) {
              bad = 1;
              pg[g] = 0.0f;
            } else {
              float weight;
              if (logit_l2 > m_cur[g]) {
                const float alpha =
                    (m_cur[g] == -INFINITY) ? 0.0f : precise::exp2(m_cur[g] - logit_l2);
                l_cur[g] *= alpha;
                pg_sum[g] *= alpha;
#pragma unroll
                for (uint s = 0u; s < kStepsMax; ++s) {
                  u_acc[g][s] *= alpha;
                }
                m_cur[g] = logit_l2;
                weight = 1.0f;
              } else {
                weight = precise::exp2(logit_l2 - m_cur[g]);
              }
              l_cur[g] += weight;
              const float pg_g = weight * gain;
              pg_sum[g] += pg_g;
              pg[g] = pg_g;
            }
          } else {
            pg[g] = 0.0f;
          }
        }
        if (bad == 0) {
          if (v_fast1) {
            for (uint s = 0u; s < kStepsMax; ++s) {
              if (s < steps) {
                const bool on = (vr[s] & v_bit) != 0u;
#pragma unroll
                for (uint g = 0u; g < kTileG; ++g) {
                  u_acc[g][s] += select(0.0f, pg[g], on);
                }
              }
            }
          } else if (v_fast4) {
            for (uint s = 0u; s < kStepsMax; ++s) {
              if (s < steps) {
                const float uf = float((vr[(s << 2u) + lane_div8] >> shift4) & 0xfu);
#pragma unroll
                for (uint g = 0u; g < kTileG; ++g) {
                  u_acc[g][s] = fma(pg[g], uf, u_acc[g][s]);
                }
              }
            }
          } else {
            for (uint s = 0u; s < kStepsMax; ++s) {
              if (s < v_steps) {
                const uint c = s * kWarp + lane;
                const float uf = float(read_code_meta(vr, meta_v[c]));
#pragma unroll
                for (uint g = 0u; g < kTileG; ++g) {
                  u_acc[g][s] = fma(pg[g], uf, u_acc[g][s]);
                }
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (uint g = 0u; g < kTileG; ++g) {
      if (m_cur[g] != -INFINITY) {
        m_cur[g] *= ln2;
      }
    }
  } else {
    const uint k_steps = (k_active + 31u) >> 5u;
    const uint v_steps = (v_active + 31u) >> 5u;
    for (uint r = row_lo + warp; r < row_hi; r += kWarps) {
      device const uint *kr = k_packed + size_t(r) * size_t(p.k_row_words);
      float dot_lane[kTileG];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
        dot_lane[g] = 0.0f;
      }
      if (k_all_b2 != 0u && k_active == D) {
        for (uint s = 0u; s < steps; ++s) {
          const uint c = s * kWarp + lane;
          const float uf = float((kr[c >> 4u] >> ((c & 15u) * 2u)) & 3u);
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot_lane[g] = fma(uf, w_k[g][c], dot_lane[g]);
          }
        }
      } else {
        for (uint s = 0u; s < k_steps; ++s) {
          const uint c = s * kWarp + lane;
          const float uf = float(read_code_meta(kr, meta_k[c]));
#pragma unroll
          for (uint g = 0u; g < kTileG; ++g) {
            dot_lane[g] = fma(uf, w_k[g][c], dot_lane[g]);
          }
        }
      }

      device const uint *vr = v_packed + size_t(r) * size_t(p.v_row_words);
      const float gain = float(as_type<half>(ushort(vr[v_gain_word] & 0xffffu)));
      if (!isfinite(gain)) {
        bad = 1;
        break;
      }

      float pg[kTileG];
#pragma unroll
      for (uint g = 0u; g < kTileG; ++g) {
        if (g < g_cnt) {
          const float dot_all = warp_sum(dot_lane[g]);
          const float logit = (q_bias_s[g] + dot_all) * p.scale;
          if (!isfinite(logit)) {
            bad = 1;
            pg[g] = 0.0f;
          } else {
            float weight;
            if (logit > m_cur[g]) {
              const float alpha = (m_cur[g] == -INFINITY) ? 0.0f : precise::exp(m_cur[g] - logit);
              l_cur[g] *= alpha;
              pg_sum[g] *= alpha;
#pragma unroll
              for (uint s = 0u; s < kStepsMax; ++s) {
                u_acc[g][s] *= alpha;
              }
              m_cur[g] = logit;
              weight = 1.0f;
            } else {
              weight = precise::exp(logit - m_cur[g]);
            }
            l_cur[g] += weight;
            const float pg_g = weight * gain;
            pg_sum[g] += pg_g;
            pg[g] = pg_g;
          }
        } else {
          pg[g] = 0.0f;
        }
      }
      if (bad != 0) break;

      // Keep outer s loop rolled to match the empirically faster v1 instruction footprint
      // (135.48 us / 495.35 GB/s F16-eq vs 155.43 us / 431.75 GB/s with s unrolled).
      if (v_all_b1 != 0u && v_active == D) {
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < steps) {
            const uint c = s * kWarp + lane;
            if (((vr[c >> 5u] >> (c & 31u)) & 1u) != 0u) {
#pragma unroll
              for (uint g = 0u; g < kTileG; ++g) {
                u_acc[g][s] += pg[g];
              }
            }
          }
        }
      } else {
        for (uint s = 0u; s < kStepsMax; ++s) {
          if (s < v_steps) {
            const uint c = s * kWarp + lane;
            const float uf = float(read_code_meta(vr, meta_v[c]));
#pragma unroll
            for (uint g = 0u; g < kTileG; ++g) {
              u_acc[g][s] = fma(pg[g], uf, u_acc[g][s]);
            }
          }
        }
      }
    }
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  // Phase 2a: merge the 8 warps per head into shifted_v (reusing w_k storage).
#pragma unroll
  for (uint g = 0u; g < kTileG; ++g) {
    if (g < g_cnt) {
      if (lane == 0u) {
        wm[warp] = m_cur[g];
        wl[warp] = l_cur[g];
        wpg[warp] = pg_sum[g];
      }
#pragma unroll
      for (uint s = 0u; s < kStepsMax; ++s) {
        if (s < steps) {
          u_warp[warp][s * kWarp + lane] = u_acc[g][s];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float mb = -INFINITY;
        for (uint w = 0u; w < kWarps; ++w) {
          mb = fmax(mb, wm[w]);
        }
        float lb = 0.0f;
        for (uint w = 0u; w < kWarps; ++w) {
          if (wm[w] != -INFINITY) {
            lb += wl[w] * precise::exp(wm[w] - mb);
          }
        }
        m_blk_s[g] = mb;
        l_blk_s[g] = lb;
        const size_t ml_off = size_t(g_base + g) * size_t(p.n_splits) + size_t(split);
        if (kAccumPages) {
          if (pg == 0u) {
            acc_alpha_s[g] = 0.0f;
            acc_beta_s[g] = (lb > 0.0f && isfinite(lb)) ? 1.0f : 0.0f;
            out_m[ml_off] = mb;
            out_l[ml_off] = lb;
          } else {
            const float m_prev = out_m[ml_off];
            const float l_prev = out_l[ml_off];
            const bool has_prev = l_prev > 0.0f && isfinite(l_prev) && isfinite(m_prev);
            const bool has_cur = lb > 0.0f && isfinite(lb) && isfinite(mb);
            if (!has_cur) {
              acc_alpha_s[g] = has_prev ? 1.0f : 0.0f;
              acc_beta_s[g] = 0.0f;
            } else if (!has_prev) {
              acc_alpha_s[g] = 0.0f;
              acc_beta_s[g] = 1.0f;
              out_m[ml_off] = mb;
              out_l[ml_off] = lb;
            } else {
              const float m_new = fmax(m_prev, mb);
              const float alpha = precise::exp(m_prev - m_new);
              const float beta = precise::exp(mb - m_new);
              acc_alpha_s[g] = alpha;
              acc_beta_s[g] = beta;
              out_m[ml_off] = m_new;
              out_l[ml_off] = l_prev * alpha + lb * beta;
            }
          }
        } else {
          out_m[ml_off] = mb;
          out_l[ml_off] = lb;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float mb = m_blk_s[g];
      const float lb = l_blk_s[g];
      if (lb <= 0.0f || !isfinite(lb)) {
        const size_t v_off =
            (size_t(g_base + g) * size_t(p.n_splits) + size_t(split)) * size_t(D);
        for (uint i = tid; i < D; i += kThreads) {
          if (!kAccumPages || pg == 0u) {
            out_v[v_off + size_t(i)] = 0.0f;
          }
          w_k[g][i] = 0.0f;
        }
      } else {
        for (uint c = tid; c < D; c += kThreads) {
          if (c < v_active) {
            float ut = 0.0f;
            float pgt = 0.0f;
            for (uint w = 0u; w < kWarps; ++w) {
              if (wm[w] != -INFINITY) {
                const float sc = precise::exp(wm[w] - mb);
                ut = fma(u_warp[w][c], sc, ut);
                pgt = fma(wpg[w], sc, pgt);
              }
            }
            w_k[g][c] = (ut + off_v[c] * pgt) * v_aux[c];
          } else {
            w_k[g][c] = 0.0f;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Phase 2b: read v_inv8 once across all g_cnt heads in this tile, one 128-col pass at a time.
  const uint c_lo = (warp * v_active) / kWarps;
  const uint c_hi = ((warp + 1u) * v_active) / kWarps;
  device const char4 *v_inv4 = (device const char4 *)v_inv8;
  for (uint pass = 0u; pass < n_passes; ++pass) {
    const uint i4 = pass * kWarp + lane;
    const uint i0 = i4 << 2u;
    const uint col_lo = pass * 128u;
    const uint col_hi = min(col_lo + 128u, D);
    float4 acc[kTileG];
#pragma unroll
    for (uint g = 0u; g < kTileG; ++g) {
      acc[g] = float4(0.0f);
    }
    if (i4 < D4) {
      for (uint c = c_lo; c < c_hi; ++c) {
        const float4 v = float4(v_inv4[size_t(c) * size_t(D4) + size_t(i4)]);
#pragma unroll
        for (uint g = 0u; g < kTileG; ++g) {
          const float sc = (g < g_cnt) ? w_k[g][c] : 0.0f;
          acc[g] = fma(float4(sc), v, acc[g]);
        }
      }
    }
#pragma unroll
    for (uint g = 0u; g < kTileG; ++g) {
      if (g < g_cnt) {
        if (i4 < D4) {
          u_warp[warp][i0 + 0u] = acc[g].x;
          u_warp[warp][i0 + 1u] = acc[g].y;
          u_warp[warp][i0 + 2u] = acc[g].z;
          u_warp[warp][i0 + 3u] = acc[g].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float lb = l_blk_s[g];
        const uint col = col_lo + tid;
        if (lb > 0.0f && isfinite(lb) && col < col_hi) {
          const size_t v_off =
              (size_t(g_base + g) * size_t(p.n_splits) + size_t(split)) * size_t(D);
          float res = lb * v_aux[D + col];
          for (uint w = 0u; w < kWarps; ++w) {
            res += u_warp[w][col];
          }
          if (!isfinite(res)) bad = 1;
          if (kAccumPages && pg > 0u) {
            const float a_s = acc_alpha_s[g];
            const float b_s = acc_beta_s[g];
            const float prev = (a_s > 0.0f) ? out_v[v_off + size_t(col)] : 0.0f;
            const float merged = fma(prev, a_s, res * b_s);
            if (!isfinite(merged)) bad = 1;
            out_v[v_off + size_t(col)] = merged;
          } else {
            out_v[v_off + size_t(col)] = res;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  }
}

kernel void derived_k2v1_attn_gqa2(device const float *q [[buffer(0)]],
                                   device const uint *k_packed [[buffer(1)]],
                                   device const int8_t *k_inv8 [[buffer(2)]],
                                   device const float *k_aux [[buffer(3)]],
                                   device const uint *v_packed [[buffer(4)]],
                                   device const int8_t *v_inv8 [[buffer(5)]],
                                   device const float *v_aux [[buffer(6)]],
                                   device float *out_m [[buffer(7)]],
                                   device float *out_l [[buffer(8)]],
                                   device float *out_v [[buffer(9)]],
                                   device atomic_uint *status [[buffer(10)]],
                                   constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                   uint3 tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<2u> sm;
  derived_k2v1_attn_gqa_impl<2u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux, out_m, out_l,
                                 out_v, status, p, sm, tg_id, tid);
}

kernel void derived_k2v1_attn_gqa4(device const float *q [[buffer(0)]],
                                   device const uint *k_packed [[buffer(1)]],
                                   device const int8_t *k_inv8 [[buffer(2)]],
                                   device const float *k_aux [[buffer(3)]],
                                   device const uint *v_packed [[buffer(4)]],
                                   device const int8_t *v_inv8 [[buffer(5)]],
                                   device const float *v_aux [[buffer(6)]],
                                   device float *out_m [[buffer(7)]],
                                   device float *out_l [[buffer(8)]],
                                   device float *out_v [[buffer(9)]],
                                   device atomic_uint *status [[buffer(10)]],
                                   constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                   uint3 tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<4u> sm;
  derived_k2v1_attn_gqa_impl<4u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux, out_m, out_l,
                                 out_v, status, p, sm, tg_id, tid);
}

kernel void derived_k2v1_attn_gqa8(device const float *q [[buffer(0)]],
                                   device const uint *k_packed [[buffer(1)]],
                                   device const int8_t *k_inv8 [[buffer(2)]],
                                   device const float *k_aux [[buffer(3)]],
                                   device const uint *v_packed [[buffer(4)]],
                                   device const int8_t *v_inv8 [[buffer(5)]],
                                   device const float *v_aux [[buffer(6)]],
                                   device float *out_m [[buffer(7)]],
                                   device float *out_l [[buffer(8)]],
                                   device float *out_v [[buffer(9)]],
                                   device atomic_uint *status [[buffer(10)]],
                                   constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                   uint3 tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<8u> sm;
  derived_k2v1_attn_gqa_impl<8u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux, out_m, out_l,
                                 out_v, status, p, sm, tg_id, tid);
}

kernel void derived_k2v1_attn_gqa2_exact(device const float *q [[buffer(0)]],
                                         device const uint *k_packed [[buffer(1)]],
                                         device const int8_t *k_inv8 [[buffer(2)]],
                                         device const float *k_aux [[buffer(3)]],
                                         device const uint *v_packed [[buffer(4)]],
                                         device const int8_t *v_inv8 [[buffer(5)]],
                                         device const float *v_aux [[buffer(6)]],
                                         device float *out_m [[buffer(7)]],
                                         device float *out_l [[buffer(8)]],
                                         device float *out_v [[buffer(9)]],
                                         device atomic_uint *status [[buffer(10)]],
                                         constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                         uint3 tg_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<2u> sm;
  derived_k2v1_attn_gqa_impl<2u, true>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux, out_m,
                                       out_l, out_v, status, p, sm, tg_id, tid);
}

kernel void derived_k2v1_attn_gqa4_exact(device const float *q [[buffer(0)]],
                                         device const uint *k_packed [[buffer(1)]],
                                         device const int8_t *k_inv8 [[buffer(2)]],
                                         device const float *k_aux [[buffer(3)]],
                                         device const uint *v_packed [[buffer(4)]],
                                         device const int8_t *v_inv8 [[buffer(5)]],
                                         device const float *v_aux [[buffer(6)]],
                                         device float *out_m [[buffer(7)]],
                                         device float *out_l [[buffer(8)]],
                                         device float *out_v [[buffer(9)]],
                                         device atomic_uint *status [[buffer(10)]],
                                         constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                         uint3 tg_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<4u> sm;
  derived_k2v1_attn_gqa_impl<4u, true>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux, out_m,
                                       out_l, out_v, status, p, sm, tg_id, tid);
}

kernel void derived_k2v1_attn_gqa8_exact(device const float *q [[buffer(0)]],
                                         device const uint *k_packed [[buffer(1)]],
                                         device const int8_t *k_inv8 [[buffer(2)]],
                                         device const float *k_aux [[buffer(3)]],
                                         device const uint *v_packed [[buffer(4)]],
                                         device const int8_t *v_inv8 [[buffer(5)]],
                                         device const float *v_aux [[buffer(6)]],
                                         device float *out_m [[buffer(7)]],
                                         device float *out_l [[buffer(8)]],
                                         device float *out_v [[buffer(9)]],
                                         device atomic_uint *status [[buffer(10)]],
                                         constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                         uint3 tg_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<8u> sm;
  derived_k2v1_attn_gqa_impl<8u, true>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux, out_m,
                                       out_l, out_v, status, p, sm, tg_id, tid);
}

kernel void derived_k2v1_attn_gqa2_d128(device const float *q [[buffer(0)]],
                                             device const uint *k_packed [[buffer(1)]],
                                             device const int8_t *k_inv8 [[buffer(2)]],
                                             device const float *k_aux [[buffer(3)]],
                                             device const uint *v_packed [[buffer(4)]],
                                             device const int8_t *v_inv8 [[buffer(5)]],
                                             device const float *v_aux [[buffer(6)]],
                                             device float *out_m [[buffer(7)]],
                                             device float *out_l [[buffer(8)]],
                                             device float *out_v [[buffer(9)]],
                                             device atomic_uint *status [[buffer(10)]],
                                             constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                             uint3 tg_id [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<2u, 128u> sm;
  derived_k2v1_attn_gqa_impl<2u, false, 128u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8,
                                                  v_aux, out_m, out_l, out_v, status, p, sm, tg_id,
                                                  tid);
}

kernel void derived_k2v1_attn_gqa2_exact_d128(device const float *q [[buffer(0)]],
                                             device const uint *k_packed [[buffer(1)]],
                                             device const int8_t *k_inv8 [[buffer(2)]],
                                             device const float *k_aux [[buffer(3)]],
                                             device const uint *v_packed [[buffer(4)]],
                                             device const int8_t *v_inv8 [[buffer(5)]],
                                             device const float *v_aux [[buffer(6)]],
                                             device float *out_m [[buffer(7)]],
                                             device float *out_l [[buffer(8)]],
                                             device float *out_v [[buffer(9)]],
                                             device atomic_uint *status [[buffer(10)]],
                                             constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                             uint3 tg_id [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<2u, 128u> sm;
  derived_k2v1_attn_gqa_impl<2u, true, 128u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8,
                                                  v_aux, out_m, out_l, out_v, status, p, sm, tg_id,
                                                  tid);
}

kernel void derived_k2v1_attn_gqa4_d128(device const float *q [[buffer(0)]],
                                             device const uint *k_packed [[buffer(1)]],
                                             device const int8_t *k_inv8 [[buffer(2)]],
                                             device const float *k_aux [[buffer(3)]],
                                             device const uint *v_packed [[buffer(4)]],
                                             device const int8_t *v_inv8 [[buffer(5)]],
                                             device const float *v_aux [[buffer(6)]],
                                             device float *out_m [[buffer(7)]],
                                             device float *out_l [[buffer(8)]],
                                             device float *out_v [[buffer(9)]],
                                             device atomic_uint *status [[buffer(10)]],
                                             constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                             uint3 tg_id [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<4u, 128u> sm;
  derived_k2v1_attn_gqa_impl<4u, false, 128u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8,
                                                  v_aux, out_m, out_l, out_v, status, p, sm, tg_id,
                                                  tid);
}

kernel void derived_k2v1_attn_gqa4_exact_d128(device const float *q [[buffer(0)]],
                                             device const uint *k_packed [[buffer(1)]],
                                             device const int8_t *k_inv8 [[buffer(2)]],
                                             device const float *k_aux [[buffer(3)]],
                                             device const uint *v_packed [[buffer(4)]],
                                             device const int8_t *v_inv8 [[buffer(5)]],
                                             device const float *v_aux [[buffer(6)]],
                                             device float *out_m [[buffer(7)]],
                                             device float *out_l [[buffer(8)]],
                                             device float *out_v [[buffer(9)]],
                                             device atomic_uint *status [[buffer(10)]],
                                             constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                             uint3 tg_id [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<4u, 128u> sm;
  derived_k2v1_attn_gqa_impl<4u, true, 128u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8,
                                                  v_aux, out_m, out_l, out_v, status, p, sm, tg_id,
                                                  tid);
}

kernel void derived_k2v1_attn_gqa8_d128(device const float *q [[buffer(0)]],
                                             device const uint *k_packed [[buffer(1)]],
                                             device const int8_t *k_inv8 [[buffer(2)]],
                                             device const float *k_aux [[buffer(3)]],
                                             device const uint *v_packed [[buffer(4)]],
                                             device const int8_t *v_inv8 [[buffer(5)]],
                                             device const float *v_aux [[buffer(6)]],
                                             device float *out_m [[buffer(7)]],
                                             device float *out_l [[buffer(8)]],
                                             device float *out_v [[buffer(9)]],
                                             device atomic_uint *status [[buffer(10)]],
                                             constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                             uint3 tg_id [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<8u, 128u> sm;
  derived_k2v1_attn_gqa_impl<8u, false, 128u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8,
                                                  v_aux, out_m, out_l, out_v, status, p, sm, tg_id,
                                                  tid);
}

kernel void derived_k2v1_attn_gqa8_exact_d128(device const float *q [[buffer(0)]],
                                             device const uint *k_packed [[buffer(1)]],
                                             device const int8_t *k_inv8 [[buffer(2)]],
                                             device const float *k_aux [[buffer(3)]],
                                             device const uint *v_packed [[buffer(4)]],
                                             device const int8_t *v_inv8 [[buffer(5)]],
                                             device const float *v_aux [[buffer(6)]],
                                             device float *out_m [[buffer(7)]],
                                             device float *out_l [[buffer(8)]],
                                             device float *out_v [[buffer(9)]],
                                             device atomic_uint *status [[buffer(10)]],
                                             constant DerivedK2v1GqaParams &p [[buffer(11)]],
                                             uint3 tg_id [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GqaSmem<8u, 128u> sm;
  derived_k2v1_attn_gqa_impl<8u, true, 128u>(q, k_packed, k_inv8, k_aux, v_packed, v_inv8,
                                                  v_aux, out_m, out_l, out_v, status, p, sm, tg_id,
                                                  tid);
}

#define DEFINE_PREFILL_GQA(NAME, TILE, EXACT, DMAX)                                             \
  kernel void NAME(device const float *q [[buffer(0)]],                                         \
                   device const uint *k_packed [[buffer(1)]],                                   \
                   device const int8_t *k_inv8 [[buffer(2)]],                                   \
                   device const float *k_aux [[buffer(3)]],                                     \
                   device const uint *v_packed [[buffer(4)]],                                   \
                   device const int8_t *v_inv8 [[buffer(5)]],                                   \
                   device const float *v_aux [[buffer(6)]],                                     \
                   device float *out_m [[buffer(7)]],                                           \
                   device float *out_l [[buffer(8)]],                                           \
                   device float *out_v [[buffer(9)]],                                           \
                   device atomic_uint *status [[buffer(10)]],                                   \
                   constant DerivedK2v1GqaParams &p [[buffer(11)]],                             \
                   uint3 tg_id [[threadgroup_position_in_grid]],                                \
                   uint tid [[thread_index_in_threadgroup]]) {                                  \
    threadgroup GqaSmem<TILE, DMAX> sm;                                                         \
    derived_k2v1_attn_gqa_impl<TILE, EXACT, DMAX, true>(q, k_packed, k_inv8, k_aux, v_packed,   \
                                                        v_inv8, v_aux, out_m, out_l, out_v,     \
                                                        status, p, sm, tg_id, tid);             \
  }

DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa2, 2u, false, kMaxDim)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa4, 4u, false, kMaxDim)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa8, 8u, false, kMaxDim)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa2_d128, 2u, false, 128u)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa4_d128, 4u, false, 128u)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa8_d128, 8u, false, 128u)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa2_exact, 2u, true, kMaxDim)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa4_exact, 4u, true, kMaxDim)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa8_exact, 8u, true, kMaxDim)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa2_exact_d128, 2u, true, 128u)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa4_exact_d128, 4u, true, 128u)
DEFINE_PREFILL_GQA(derived_k2v1_attn_prefill_gqa8_exact_d128, 8u, true, 128u)
#undef DEFINE_PREFILL_GQA

// Q-tiled (QT=16 queries, KT=32 KV rows) hardware simdgroup_half8x8 prefill kernel for
// head_dim=128 when n_splits == 1 and rows % 32 == 0.
// - Reuses every unpacked K/V row and K_inv8/V_inv8 matmul across 16 flattened (q_row, g) queries.
// - Uses exact IEEE-754 half representation of integer codes (0..=255 bit-exact) and per-row
//   dynamic scaling for w_k_h (zero overflow/underflow) on hardware simdgroup_half8x8 AMX.
// - Keeps w_k in half8x8 registers and O accumulators in float8x8 registers (zero acc_u SMEM
//   round-trips across KV tiles), running all 8 warps on S[16][32], softmax, and O[16][128].
// - SMEM: 26,608 B (< 32 KiB) for 256 threads (8 simdgroups).
struct PrefillQt16Smem {
  float s_sh[16][32];     // 2,048 B
  float off_k[128];       //   512 B
  float off_v[128];       //   512 B
  uint meta_k[128];       //   512 B
  uint meta_v[128];       //   512 B
  float q_bias[16];       //    64 B
  float w_scale[16];      //    64 B
  float m_cur[16];        //    64 B
  float l_cur[16];        //    64 B
  float pg_cur[16];       //    64 B
  float alpha_s[16];      //    64 B
  float beta_s[16];       //    64 B
  float gain_sh[32];      //   128 B
  uint k_warp_sum[kWarps];
  uint v_warp_sum[kWarps];
  uint k_warp_base[kWarps];
  uint v_warp_base[kWarps];
  uint bad_lanes[kWarps];
  uchar bits_k[128];
  uchar bits_v[128];
  atomic_uint k_active_s;
  atomic_uint v_active_s;
  atomic_uint k_all_b4_s;
  atomic_uint v_all_b4_s;
  // Offset 5,104 B (16-byte aligned: 5104 / 16 = 319).
  float o_sh[16][128];    // 8,192 B (Phase 0: Q[16][128]; Phase 2a: stored o_acc)
  half kv_h[32][128];     // 8,192 B (Phase 0/2b: float[16][128] w_k / shifted_v; Phase 1: K/V)
  half w_k_h[16][128];    // 4,096 B (Phase 0/2b: float red[8][128]; Phase 0->1: w_k hi/lo)
  half p_sh[16][32];      // 1,024 B (Phase 1: P * gain)
};

kernel void derived_k2v1_attn_prefill_qt16_d128(
    device const float *q [[buffer(0)]],
    device const uint *k_packed [[buffer(1)]],
    device const int8_t *k_inv8 [[buffer(2)]],
    device const float *k_aux [[buffer(3)]],
    device const uint *v_packed [[buffer(4)]],
    device const int8_t *v_inv8 [[buffer(5)]],
    device const float *v_aux [[buffer(6)]],
    device float *out_m [[buffer(7)]],
    device float *out_l [[buffer(8)]],
    device float *out_v [[buffer(9)]],
    device atomic_uint *status [[buffer(10)]],
    constant DerivedK2v1GqaParams &p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 128u;
  constexpr uint D4 = 32u;
  constexpr uint QT = 16u;
  constexpr uint KT = 32u;
  constexpr uint kSteps = 4u;
  constexpr uint kDTiles = 4u;
  const uint H = p.n_kv_head;
  const uint G = p.gqa_group;
  const uint kvh = tg_id.z;
  const uint q_base = tg_id.y * QT;
  const uint total_q = p.m_rows * G;
  if (H == 0u || G == 0u || p.head_dim != D || p.n_splits != 1u || (p.rows & (KT - 1u)) != 0u ||
      kvh >= H || q_base >= total_q) {
    if (tid == 0u && (H == 0u || G == 0u || p.head_dim != D || p.n_splits != 1u ||
                      (p.rows & (KT - 1u)) != 0u)) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  const uint q_cnt = min(total_q - q_base, QT);
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r_warp = (warp >> 2u) * 8u;
  const uint s_col = (warp & 3u) * 8u;
  const uint o_cgrp = (warp & 3u) * 32u;
  const size_t k_page_words = size_t(p.rows) * size_t(p.k_row_words);
  const size_t v_page_words = size_t(p.rows) * size_t(p.v_row_words);
  const size_t inv_stride = size_t(D) * size_t(D);
  const size_t aux_stride = 3u * size_t(D);

  threadgroup PrefillQt16Smem sm;
  // Portable lane->row probe for in-register simdgroup_float8x8 rescaling.
  threadgroup float *my_probe = &sm.s_sh[warp * 2u][0];
  {
    const uint r_el = lane >> 2u;
    const uint c_el = (lane & 3u) * 2u;
    my_probe[r_el * 8u + c_el + 0u] = float(r_el);
    my_probe[r_el * 8u + c_el + 1u] = float(r_el);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 row_probe;
  simdgroup_load(row_probe, my_probe, 8u, ulong2(0, 0), false);
  const uint my_r0 = uint(row_probe.thread_elements()[0]);
  const uint my_r1 = uint(row_probe.thread_elements()[1]);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float *wk_f = (threadgroup float *)sm.kv_h;
  threadgroup float *red = (threadgroup float *)sm.w_k_h;

  for (uint pg = 0u; pg < p.n_pages; ++pg) {
    if (pg > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const size_t page_kvh = size_t(pg) * size_t(H) + size_t(kvh);
    device const uint *kp = k_packed + page_kvh * k_page_words;
    device const uint *vp = v_packed + page_kvh * v_page_words;
    const size_t tbl_idx = (p.table_shared == 0u) ? page_kvh : size_t(kvh);
    device const int8_t *ki = k_inv8 + tbl_idx * inv_stride;
    device const int8_t *vi = v_inv8 + tbl_idx * inv_stride;
    device const float *ka = k_aux + tbl_idx * aux_stride;
    device const float *va = v_aux + tbl_idx * aux_stride;

    int bad = 0;
    uint bk_my = 0u;
    uint bv_my = 0u;
    if (tid < D) {
      const float bkf = ka[2u * D + tid];
      const float bvf = va[2u * D + tid];
      if (!isfinite(bkf) || bkf < 0.0f || bkf > 8.0f || floor(bkf) != bkf ||
          !isfinite(bvf) || bvf < 0.0f || bvf > 8.0f || floor(bvf) != bvf) {
        bad = 1;
      } else {
        bk_my = uint(bkf);
        bv_my = uint(bvf);
        sm.bits_k[tid] = uchar(bk_my);
        sm.bits_v[tid] = uchar(bv_my);
        sm.off_k[tid] = (bk_my == 0u) ? 0.0f : (0.5f - float(1u << (bk_my - 1u)));
        sm.off_v[tid] = (bv_my == 0u) ? 0.0f : (0.5f - float(1u << (bv_my - 1u)));
      }
    }
    const uint bk_ex = simd_prefix_exclusive_sum(bk_my);
    const uint bv_ex = simd_prefix_exclusive_sum(bv_my);
    const uint bk_ws = simd_sum(bk_my);
    const uint bv_ws = simd_sum(bv_my);
    if (lane == 0u) {
      sm.k_warp_sum[warp] = bk_ws;
      sm.v_warp_sum[warp] = bv_ws;
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    if (tid == 0u) {
      uint ck = 0u;
      uint cv = 0u;
      for (uint w = 0u; w < kWarps; ++w) {
        sm.k_warp_base[w] = ck;
        sm.v_warp_base[w] = cv;
        if (w < kSteps) {
          ck += sm.k_warp_sum[w];
          cv += sm.v_warp_sum[w];
        }
      }
      if ((ck + 31u) / 32u > p.k_row_words || (cv + 31u) / 32u + 1u > p.v_row_words) {
        bad = 1;
      }
      atomic_store_explicit(&sm.k_active_s, 0u, memory_order_relaxed);
      atomic_store_explicit(&sm.v_active_s, 0u, memory_order_relaxed);
      atomic_store_explicit(&sm.k_all_b4_s, 1u, memory_order_relaxed);
      atomic_store_explicit(&sm.v_all_b4_s, 1u, memory_order_relaxed);
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    if (tid < D) {
      const float ak = ka[tid];
      const float mk = ka[D + tid];
      const float av = va[tid];
      const float mv = va[D + tid];
      if (!isfinite(ak) || !isfinite(mk) || !isfinite(av) || !isfinite(mv)) {
        bad = 1;
      } else {
        const uint kbit = sm.k_warp_base[warp] + bk_ex;
        const uint vbit = sm.v_warp_base[warp] + bv_ex;
        sm.meta_k[tid] = pack_code_meta(kbit, bk_my);
        sm.meta_v[tid] = pack_code_meta(vbit, bv_my);
        if (bk_my != 0u) {
          atomic_fetch_max_explicit(&sm.k_active_s, tid + 1u, memory_order_relaxed);
        }
        if (bk_my != 4u) {
          atomic_store_explicit(&sm.k_all_b4_s, 0u, memory_order_relaxed);
        }
        if (bv_my != 0u) {
          atomic_fetch_max_explicit(&sm.v_active_s, tid + 1u, memory_order_relaxed);
        }
        if (bv_my != 4u) {
          atomic_store_explicit(&sm.v_all_b4_s, 0u, memory_order_relaxed);
        }
      }
    }
    // Load QT queries into sm.o_sh (dead during Phase 1) and validate finiteness.
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 7u;
      const uint d = i & 127u;
      float qv = 0.0f;
      if (t < q_cnt) {
        const uint qi = q_base + t;
        const uint q_row = qi / G;
        const uint g = qi - q_row * G;
        qv = q[((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) * size_t(D) +
               size_t(g) * size_t(D) + size_t(d)];
        if (!isfinite(qv)) bad = 1;
      }
      sm.o_sh[t][d] = qv;
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }

    const uint k_active = atomic_load_explicit(&sm.k_active_s, memory_order_relaxed);
    const uint v_active = atomic_load_explicit(&sm.v_active_s, memory_order_relaxed);
    const uint k_all_b4 = atomic_load_explicit(&sm.k_all_b4_s, memory_order_relaxed);
    const uint v_all_b4 = atomic_load_explicit(&sm.v_all_b4_s, memory_order_relaxed);
    const uint v_gain_word = p.v_row_words - 1u;
    const bool k_fast4 = (k_all_b4 != 0u && k_active == D && p.k_row_words == 16u);
    const bool v_fast4 =
        (v_all_b4 != 0u && v_active == D && v_gain_word == 16u && p.v_row_words >= 17u);

    // Phase 0: wk_f[16][128] = Q[16][128] @ K_inv8[128][128] (two 8-query char4 passes).
    device const char4 *k_inv4 = (device const char4 *)ki;
    const uint c4 = lane;
    const uint c0 = c4 << 2u;
    for (uint pass_q = 0u; pass_q < 2u; ++pass_q) {
      const uint qt0 = pass_q * 8u;
      float4 acc[8];
#pragma unroll
      for (uint t = 0u; t < 8u; ++t) acc[t] = float4(0.0f);
      const uint i_lo = warp * 16u;
      const uint i_hi = i_lo + 16u;
      if (c0 < k_active) {
        for (uint i = i_lo; i < i_hi; ++i) {
          const float4 kv = float4(k_inv4[size_t(i) * size_t(D4) + size_t(c4)]);
#pragma unroll
          for (uint t = 0u; t < 8u; ++t) {
            acc[t] = fma(kv, float4(sm.o_sh[qt0 + t][i]), acc[t]);
          }
        }
      }
#pragma unroll
      for (uint t = 0u; t < 8u; ++t) {
        red[warp * D + c0 + 0u] = acc[t].x;
        red[warp * D + c0 + 1u] = acc[t].y;
        red[warp * D + c0 + 2u] = acc[t].z;
        red[warp * D + c0 + 3u] = acc[t].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D) {
          float sum = 0.0f;
          if (tid < k_active) {
            for (uint w = 0u; w < kWarps; ++w) sum += red[w * D + tid];
            sum *= ka[tid];
            if (!isfinite(sum)) bad = 1;
          }
          wk_f[(qt0 + t) * D + tid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    // Compute q_bias[t] and per-row dynamic half scale w_scale[t] so w_k_h retains full half
    // precision without overflow or underflow.
    if (tid < QT) {
      const uint t = tid;
      float qb = 0.0f;
      float w_max = 0.0f;
      if (t < q_cnt) {
        for (uint c = 0u; c < k_active; ++c) {
          const float wc = wk_f[t * D + c];
          qb = fma(wc, sm.off_k[c], qb);
          w_max = fmax(w_max, fabs(wc));
        }
        for (uint d = 0u; d < D; ++d) {
          qb = fma(sm.o_sh[t][d], ka[D + d], qb);
        }
        qb *= p.scale;
        if (!isfinite(qb) || !isfinite(w_max)) bad = 1;
      }
      sm.q_bias[t] = qb;
      sm.w_scale[t] = (w_max > 0.0f) ? (w_max * (1.0f / 512.0f)) : 1.0f;
      sm.m_cur[t] = -INFINITY;
      sm.l_cur[t] = 0.0f;
      sm.pg_cur[t] = 0.0f;
      sm.alpha_s[t] = 0.0f;
      sm.beta_s[t] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pack wk_f into two half slices (hi + lo, ~22-bit mantissa) reusing sm.w_k_h (0 extra SMEM)
    // so S[16][32] = (w_k_hi + w_k_lo) @ K_u^T preserves FP32 accuracy on hardware half8x8 AMX.
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 7u;
      const uint c = i & 127u;
      const float inv_s = (sm.w_scale[t] > 0.0f) ? (1.0f / sm.w_scale[t]) : 0.0f;
      const half wh = half(wk_f[i] * inv_s);
      if (!isfinite(float(wh))) bad = 1;
      sm.w_k_h[t][c] = wh;
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }

    simdgroup_half8x8 w_k_hi[16];
    simdgroup_half8x8 w_k_lo[16];
#pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      simdgroup_load(w_k_hi[kk], &sm.w_k_h[r_warp][kk * 8u], D, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 7u;
      const uint c = i & 127u;
      const float inv_s = (sm.w_scale[t] > 0.0f) ? (1.0f / sm.w_scale[t]) : 0.0f;
      const float ws = wk_f[i] * inv_s;
      const float wl_f = ws - float(half(ws));
      sm.w_k_h[t][c] = half(wl_f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 o_acc[kDTiles];
#pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      simdgroup_load(w_k_lo[kk], &sm.w_k_h[r_warp][kk * 8u], D, ulong2(0, 0), false);
    }
#pragma unroll
    for (uint jt = 0u; jt < kDTiles; ++jt) {
      o_acc[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    bool has_o = false;

    // Phase 1: stream KT=32 KV rows using hardware simdgroup_half8x8 AMX (exact integer codes).
    const uint rr0 = tid >> 4u;
    const uint cc = tid & 15u;
    const uint c_base = cc << 3u;
    for (uint row_base = 0u; row_base < p.rows; row_base += KT) {
      // Unpack KT=32 K rows into sm.kv_h[32][128] (2 rows/thread).
#pragma unroll
      for (uint rs = 0u; rs < 2u; ++rs) {
        const uint rr = rr0 + rs * 16u;
        device const uint *kr = kp + size_t(row_base + rr) * size_t(p.k_row_words);
        if (k_fast4) {
          const uint kw = kr[cc];
          const ushort4 lo = ushort4(ushort(kw & 0xfu), ushort((kw >> 4u) & 0xfu),
                                     ushort((kw >> 8u) & 0xfu), ushort((kw >> 12u) & 0xfu));
          const ushort4 hi = ushort4(ushort((kw >> 16u) & 0xfu), ushort((kw >> 20u) & 0xfu),
                                     ushort((kw >> 24u) & 0xfu), ushort((kw >> 28u) & 0xfu));
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = as_type<half4>(lo | ushort4(0x6400u)) - half4(1024.0h);
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = as_type<half4>(hi | ushort4(0x6400u)) - half4(1024.0h);
        } else {
          half4 h0, h1;
          h0.x = (c_base + 0u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 0u])) : 0.0h;
          h0.y = (c_base + 1u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 1u])) : 0.0h;
          h0.z = (c_base + 2u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 2u])) : 0.0h;
          h0.w = (c_base + 3u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 3u])) : 0.0h;
          h1.x = (c_base + 4u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 4u])) : 0.0h;
          h1.y = (c_base + 5u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 5u])) : 0.0h;
          h1.z = (c_base + 6u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 6u])) : 0.0h;
          h1.w = (c_base + 7u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 7u])) : 0.0h;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = h0;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = h1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // S[16][32] = (w_k_hi + w_k_lo) @ kv_h[32][128]^T across all 8 simdgroups (22-bit precision).
      simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 S_lo = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
      for (uint kk = 0u; kk < 16u; ++kk) {
        simdgroup_half8x8 B;
        simdgroup_load(B, &sm.kv_h[s_col][kk * 8u], D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S, w_k_hi[kk], B, S);
        simdgroup_multiply_accumulate(S_lo, w_k_lo[kk], B, S_lo);
      }
      S.thread_elements()[0] += S_lo.thread_elements()[0];
      S.thread_elements()[1] += S_lo.thread_elements()[1];
      simdgroup_store(S, &sm.s_sh[r_warp][s_col], KT);
      if (tid < KT) {
        device const uint *vr_g = vp + size_t(row_base + tid) * size_t(p.v_row_words);
        const float gv = float(as_type<half>(ushort(vr_g[v_gain_word] & 0xffffu)));
        if (!isfinite(gv)) bad = 1;
        sm.gain_sh[tid] = gv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Online softmax across all 8 simdgroups (2 rows/warp, 1 lane = 1 KV column) in natural log.
#pragma unroll
      for (uint ri = 0u; ri < 2u; ++ri) {
        const uint t = warp + ri * 8u;
        if (t < q_cnt) {
          const float eff_s = sm.w_scale[t] * p.scale;
          const float lval = sm.q_bias[t] + sm.s_sh[t][lane] * eff_s;
          if (!isfinite(lval)) bad = 1;
          const float m_tile = simd_max(lval);
          const float m_prev = sm.m_cur[t];
          const float m_new = fmax(m_prev, m_tile);
          const float alpha = (m_prev == -INFINITY)
                                  ? 0.0f
                                  : ((m_new == m_prev) ? 1.0f : exp2((m_prev - m_new) * 1.4426950408889634f));
          const float pj = exp2((lval - m_new) * 1.4426950408889634f);
          const float pgj = pj * sm.gain_sh[lane];
          const half pgh = half(pgj);
          if (!isfinite(float(pgh))) bad = 1;
          sm.p_sh[t][lane] = pgh;
          const float l_tile = simd_sum(pj);
          const float pg_tile = simd_sum(pgj);
          if (lane == 0u) {
            sm.alpha_s[t] = alpha;
            sm.m_cur[t] = m_new;
            sm.l_cur[t] = fma(sm.l_cur[t], alpha, l_tile);
            sm.pg_cur[t] = fma(sm.pg_cur[t], alpha, pg_tile);
          }
        } else {
          sm.p_sh[t][lane] = 0.0h;
          if (lane == 0u) sm.alpha_s[t] = 0.0f;
        }
      }

      // Unpack KT=32 V rows into sm.kv_h[32][128] (overwriting K; K reads finished above).
#pragma unroll
      for (uint rs = 0u; rs < 2u; ++rs) {
        const uint rr = rr0 + rs * 16u;
        device const uint *vr = vp + size_t(row_base + rr) * size_t(p.v_row_words);
        if (v_fast4) {
          const uint vw = vr[cc];
          const ushort4 lo = ushort4(ushort(vw & 0xfu), ushort((vw >> 4u) & 0xfu),
                                     ushort((vw >> 8u) & 0xfu), ushort((vw >> 12u) & 0xfu));
          const ushort4 hi = ushort4(ushort((vw >> 16u) & 0xfu), ushort((vw >> 20u) & 0xfu),
                                     ushort((vw >> 24u) & 0xfu), ushort((vw >> 28u) & 0xfu));
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = as_type<half4>(lo | ushort4(0x6400u)) - half4(1024.0h);
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = as_type<half4>(hi | ushort4(0x6400u)) - half4(1024.0h);
        } else {
          half4 h0, h1;
          h0.x = (c_base + 0u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 0u])) : 0.0h;
          h0.y = (c_base + 1u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 1u])) : 0.0h;
          h0.z = (c_base + 2u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 2u])) : 0.0h;
          h0.w = (c_base + 3u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 3u])) : 0.0h;
          h1.x = (c_base + 4u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 4u])) : 0.0h;
          h1.y = (c_base + 5u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 5u])) : 0.0h;
          h1.z = (c_base + 6u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 6u])) : 0.0h;
          h1.w = (c_base + 7u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 7u])) : 0.0h;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = h0;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = h1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (has_o) {
        const float a0 = sm.alpha_s[r_warp + my_r0];
        const float a1 = sm.alpha_s[r_warp + my_r1];
        if (a0 != 1.0f || a1 != 1.0f) {
#pragma unroll
          for (uint jt = 0u; jt < kDTiles; ++jt) {
            o_acc[jt].thread_elements()[0] *= a0;
            o_acc[jt].thread_elements()[1] *= a1;
          }
        }
      }
      has_o = true;

      // O[16][128] += p_sh[16][32] @ kv_h[32][128] across all 8 simdgroups.
      simdgroup_half8x8 p0, p1, p2, p3;
      simdgroup_load(p0, &sm.p_sh[r_warp][0u], KT, ulong2(0, 0), false);
      simdgroup_load(p1, &sm.p_sh[r_warp][8u], KT, ulong2(0, 0), false);
      simdgroup_load(p2, &sm.p_sh[r_warp][16u], KT, ulong2(0, 0), false);
      simdgroup_load(p3, &sm.p_sh[r_warp][24u], KT, ulong2(0, 0), false);
#pragma unroll
      for (uint jt = 0u; jt < kDTiles; ++jt) {
        const uint col0 = o_cgrp + jt * 8u;
        simdgroup_half8x8 v0, v1, v2, v3;
        simdgroup_load(v0, &sm.kv_h[0u][col0], D, ulong2(0, 0), false);
        simdgroup_load(v1, &sm.kv_h[8u][col0], D, ulong2(0, 0), false);
        simdgroup_load(v2, &sm.kv_h[16u][col0], D, ulong2(0, 0), false);
        simdgroup_load(v3, &sm.kv_h[24u][col0], D, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o_acc[jt], p0, v0, o_acc[jt]);
        simdgroup_multiply_accumulate(o_acc[jt], p1, v1, o_acc[jt]);
        simdgroup_multiply_accumulate(o_acc[jt], p2, v2, o_acc[jt]);
        simdgroup_multiply_accumulate(o_acc[jt], p3, v3, o_acc[jt]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2a: fail closed on any bad KV/score/weight before writing outputs.
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    // Phase 2a: store o_acc to sm.o_sh, merge page (m_cur, l_cur) into global out_m/out_l, and
    // compute shifted_v in wk_f (reusing sm.kv_h).
#pragma unroll
    for (uint jt = 0u; jt < kDTiles; ++jt) {
      simdgroup_store(o_acc[jt], &sm.o_sh[r_warp][o_cgrp + jt * 8u], D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < q_cnt) {
      const uint t = tid;
      const uint qi = q_base + t;
      const uint q_row = qi / G;
      const uint g = qi - q_row * G;
      const size_t ml_off = ((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g);
      const float mb = sm.m_cur[t];
      const float lb = sm.l_cur[t];
      if (pg == 0u) {
        sm.alpha_s[t] = 0.0f;
        sm.beta_s[t] = (lb > 0.0f && isfinite(lb)) ? 1.0f : 0.0f;
        out_m[ml_off] = mb;
        out_l[ml_off] = lb;
      } else {
        const float m_prev = out_m[ml_off];
        const float l_prev = out_l[ml_off];
        const bool has_prev = l_prev > 0.0f && isfinite(l_prev) && isfinite(m_prev);
        const bool has_cur = lb > 0.0f && isfinite(lb) && isfinite(mb);
        if (!has_cur) {
          sm.alpha_s[t] = has_prev ? 1.0f : 0.0f;
          sm.beta_s[t] = 0.0f;
        } else if (!has_prev) {
          sm.alpha_s[t] = 0.0f;
          sm.beta_s[t] = 1.0f;
          out_m[ml_off] = mb;
          out_l[ml_off] = lb;
        } else {
          const float m_new = fmax(m_prev, mb);
          const float a_p = precise::exp(m_prev - m_new);
          const float b_p = precise::exp(mb - m_new);
          sm.alpha_s[t] = a_p;
          sm.beta_s[t] = b_p;
          out_m[ml_off] = m_new;
          out_l[ml_off] = l_prev * a_p + lb * b_p;
        }
      }
    }
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 7u;
      const uint c = i & 127u;
      if (t < q_cnt && c < v_active && sm.l_cur[t] > 0.0f && isfinite(sm.l_cur[t])) {
        wk_f[i] = (sm.o_sh[t][c] + sm.off_v[c] * sm.pg_cur[t]) * va[c];
      } else {
        wk_f[i] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2b: out_v = shifted_v[16][128] @ V_inv8[128][128] (two 8-query char4 passes).
    device const char4 *v_inv4 = (device const char4 *)vi;
    const uint c_lo = (warp * v_active) / kWarps;
    const uint c_hi = ((warp + 1u) * v_active) / kWarps;
    for (uint pass_q = 0u; pass_q < 2u; ++pass_q) {
      const uint qt0 = pass_q * 8u;
      float4 acc[8];
#pragma unroll
      for (uint t = 0u; t < 8u; ++t) acc[t] = float4(0.0f);
      for (uint c = c_lo; c < c_hi; ++c) {
        const float4 vv = float4(v_inv4[size_t(c) * size_t(D4) + size_t(c4)]);
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
          acc[t] = fma(float4(wk_f[(qt0 + t) * D + c]), vv, acc[t]);
        }
      }
#pragma unroll
      for (uint t = 0u; t < 8u; ++t) {
        const uint qt = qt0 + t;
        red[warp * D + c0 + 0u] = acc[t].x;
        red[warp * D + c0 + 1u] = acc[t].y;
        red[warp * D + c0 + 2u] = acc[t].z;
        red[warp * D + c0 + 3u] = acc[t].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qt < q_cnt && tid < D) {
          const uint qi = q_base + qt;
          const uint q_row = qi / G;
          const uint g = qi - q_row * G;
          const size_t v_off =
              (((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g)) * size_t(D) +
              size_t(tid);
          const float lb = sm.l_cur[qt];
          if (lb <= 0.0f || !isfinite(lb)) {
            if (pg == 0u) out_v[v_off] = 0.0f;
          } else {
            float res = lb * va[D + tid];
            for (uint w = 0u; w < kWarps; ++w) res += red[w * D + tid];
            if (!isfinite(res)) bad = 1;
            if (pg > 0u) {
              const float a_p = sm.alpha_s[qt];
              const float b_p = sm.beta_s[qt];
              const float prev = (a_p > 0.0f) ? out_v[v_off] : 0.0f;
              const float merged = fma(prev, a_p, res * b_p);
              if (!isfinite(merged)) bad = 1;
              out_v[v_off] = merged;
            } else {
              out_v[v_off] = res;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
  }
}

// Q-tiled (QT=16 queries, KT=16 KV rows) split-K=2 hardware simdgroup_half8x8 prefill kernel for
// head_dim=256 when n_splits == 1 and rows % 16 == 0.
// - Mirrors derived_k2v1_attn_prefill_qt16_d128 with Ozaki 2-slice (w_k_hi + w_k_lo) precision.
// - Reuses s_sh[2][16][16] (2,048 B) as red[8][64] during Phase 0/2b and aliases kv_h + main_f
//   (24,576 B total) cleanly across Phase 0, Phase 1, and Phase 2a/2b.
// - SMEM: 31,408 B (< 32,768 B, 1,360 B headroom) for 256 threads (8 simdgroups).
struct PrefillQt16D256Smem {
  // Header: 6,832 B (16-byte aligned: 6832 / 16 = 427).
  float s_sh[2][16][16];    // 2,048 B (split-K=2 S[16][16] and Phase 0/2b red[8][64])
  float off_k[256];         // 1,024 B
  float off_v[256];         // 1,024 B
  uint meta_k[256];         // 1,024 B
  uint meta_v[256];         // 1,024 B
  float q_bias[16];         //    64 B
  float w_scale[16];        //    64 B
  float m_cur[16];          //    64 B
  float l_cur[16];          //    64 B
  float pg_cur[16];         //    64 B
  float alpha_s[16];        //    64 B
  float beta_s[16];         //    64 B
  float gain_sh[16];        //    64 B
  uint k_warp_sum[kWarps];  //    32 B
  uint v_warp_sum[kWarps];  //    32 B
  uint k_warp_base[kWarps]; //    32 B
  uint v_warp_base[kWarps]; //    32 B
  uint bad_lanes[kWarps];   //    32 B
  atomic_uint k_active_s;   //     4 B
  atomic_uint v_active_s;   //     4 B
  atomic_uint k_all_b4_s;   //     4 B
  atomic_uint v_all_b4_s;   //     4 B
  // Body: 24,576 B (offset 6,832 B, 16-byte aligned).
  half kv_h[16][256];       // 8,192 B (Phase 0->1: w_k_hi/lo; Phase 1: K then V)
  float main_f[16][256];    // 16,384 B (Phase 0: wk_f; Phase 1: p_sh[16][16] at +0; Phase 2: o_sh)
};

kernel void derived_k2v1_attn_prefill_qt16_d256(
    device const float *q [[buffer(0)]],
    device const uint *k_packed [[buffer(1)]],
    device const int8_t *k_inv8 [[buffer(2)]],
    device const float *k_aux [[buffer(3)]],
    device const uint *v_packed [[buffer(4)]],
    device const int8_t *v_inv8 [[buffer(5)]],
    device const float *v_aux [[buffer(6)]],
    device float *out_m [[buffer(7)]],
    device float *out_l [[buffer(8)]],
    device float *out_v [[buffer(9)]],
    device atomic_uint *status [[buffer(10)]],
    constant DerivedK2v1GqaParams &p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 256u;
  constexpr uint D4 = 64u;
  constexpr uint QT = 16u;
  constexpr uint KT = 16u;
  constexpr uint kSteps = 8u;
  constexpr uint kDTiles = 8u;
  const uint H = p.n_kv_head;
  const uint G = p.gqa_group;
  const uint kvh = tg_id.z;
  const uint q_base = tg_id.y * QT;
  const uint total_q = p.m_rows * G;
  if (H == 0u || G == 0u || p.head_dim != D || p.n_splits != 1u || (p.rows & (KT - 1u)) != 0u ||
      kvh >= H || q_base >= total_q) {
    if (tid == 0u && (H == 0u || G == 0u || p.head_dim != D || p.n_splits != 1u ||
                      (p.rows & (KT - 1u)) != 0u)) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  const uint q_cnt = min(total_q - q_base, QT);
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  // Q@K^T split-K=2: 8 warps = 2 q-row halves x 2 k-col halves x 2 K-dim splits (16 tiles/warp).
  const uint s_r = ((warp >> 1u) & 1u) * 8u;
  const uint s_c = (warp & 1u) * 8u;
  const uint k_split = warp >> 2u;
  const uint k_off = k_split * 128u;
  // P@V: 8 warps = 2 q-row halves x 4 d-col quarters (8 x 64 = 8 tiles/warp).
  const uint o_r = (warp >> 2u) * 8u;
  const uint o_c = (warp & 3u) * 64u;
  const size_t k_page_words = size_t(p.rows) * size_t(p.k_row_words);
  const size_t v_page_words = size_t(p.rows) * size_t(p.v_row_words);
  const size_t inv_stride = size_t(D) * size_t(D);
  const size_t aux_stride = 3u * size_t(D);

  threadgroup PrefillQt16D256Smem sm;
  // Disjoint 64-float lane->row probe per warp across s_sh[2][16][16] (8 * 64 = 512 floats).
  threadgroup float *my_probe = &sm.s_sh[warp >> 2u][(warp & 3u) * 4u][0];
  {
    const uint r_el = lane >> 2u;
    const uint c_el = (lane & 3u) * 2u;
    my_probe[r_el * 8u + c_el + 0u] = float(r_el);
    my_probe[r_el * 8u + c_el + 1u] = float(r_el);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 row_probe;
  simdgroup_load(row_probe, my_probe, 8u, ulong2(0, 0), false);
  const uint my_r0 = uint(row_probe.thread_elements()[0]);
  const uint my_r1 = uint(row_probe.thread_elements()[1]);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float *red = (threadgroup float *)sm.s_sh;  // 8 x 64 floats = 2,048 B
  threadgroup half *p_sh = (threadgroup half *)sm.main_f; // 16 x 16 halfs = 512 B

  for (uint pg = 0u; pg < p.n_pages; ++pg) {
    if (pg > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const size_t page_kvh = size_t(pg) * size_t(H) + size_t(kvh);
    device const uint *kp = k_packed + page_kvh * k_page_words;
    device const uint *vp = v_packed + page_kvh * v_page_words;
    const size_t tbl_idx = (p.table_shared == 0u) ? page_kvh : size_t(kvh);
    device const int8_t *ki = k_inv8 + tbl_idx * inv_stride;
    device const int8_t *vi = v_inv8 + tbl_idx * inv_stride;
    device const float *ka = k_aux + tbl_idx * aux_stride;
    device const float *va = v_aux + tbl_idx * aux_stride;

    int bad = 0;
    uint bk_my = 0u;
    uint bv_my = 0u;
    if (tid < D) {
      const float bkf = ka[2u * D + tid];
      const float bvf = va[2u * D + tid];
      if (!isfinite(bkf) || bkf < 0.0f || bkf > 8.0f || floor(bkf) != bkf ||
          !isfinite(bvf) || bvf < 0.0f || bvf > 8.0f || floor(bvf) != bvf) {
        bad = 1;
      } else {
        bk_my = uint(bkf);
        bv_my = uint(bvf);
        sm.off_k[tid] = (bk_my == 0u) ? 0.0f : (0.5f - float(1u << (bk_my - 1u)));
        sm.off_v[tid] = (bv_my == 0u) ? 0.0f : (0.5f - float(1u << (bv_my - 1u)));
      }
    }
    const uint bk_ex = simd_prefix_exclusive_sum(bk_my);
    const uint bv_ex = simd_prefix_exclusive_sum(bv_my);
    const uint bk_ws = simd_sum(bk_my);
    const uint bv_ws = simd_sum(bv_my);
    if (lane == 0u) {
      sm.k_warp_sum[warp] = bk_ws;
      sm.v_warp_sum[warp] = bv_ws;
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    if (tid == 0u) {
      uint ck = 0u;
      uint cv = 0u;
      for (uint w = 0u; w < kWarps; ++w) {
        sm.k_warp_base[w] = ck;
        sm.v_warp_base[w] = cv;
        if (w < kSteps) {
          ck += sm.k_warp_sum[w];
          cv += sm.v_warp_sum[w];
        }
      }
      if ((ck + 31u) / 32u > p.k_row_words || (cv + 31u) / 32u + 1u > p.v_row_words) {
        bad = 1;
      }
      atomic_store_explicit(&sm.k_active_s, 0u, memory_order_relaxed);
      atomic_store_explicit(&sm.v_active_s, 0u, memory_order_relaxed);
      atomic_store_explicit(&sm.k_all_b4_s, 1u, memory_order_relaxed);
      atomic_store_explicit(&sm.v_all_b4_s, 1u, memory_order_relaxed);
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    if (tid < D) {
      const float ak = ka[tid];
      const float mk = ka[D + tid];
      const float av = va[tid];
      const float mv = va[D + tid];
      if (!isfinite(ak) || !isfinite(mk) || !isfinite(av) || !isfinite(mv)) {
        bad = 1;
      } else {
        sm.meta_k[tid] = pack_code_meta(sm.k_warp_base[warp] + bk_ex, bk_my);
        sm.meta_v[tid] = pack_code_meta(sm.v_warp_base[warp] + bv_ex, bv_my);
        if (bk_my != 0u) {
          atomic_fetch_max_explicit(&sm.k_active_s, tid + 1u, memory_order_relaxed);
        }
        if (bk_my != 4u) {
          atomic_store_explicit(&sm.k_all_b4_s, 0u, memory_order_relaxed);
        }
        if (bv_my != 0u) {
          atomic_fetch_max_explicit(&sm.v_active_s, tid + 1u, memory_order_relaxed);
        }
        if (bv_my != 4u) {
          atomic_store_explicit(&sm.v_all_b4_s, 0u, memory_order_relaxed);
        }
      }
    }
    // Validate QT queries in L1-cached global memory (16 KiB total fits in M4 Max L1).
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 8u;
      const uint d = i & 255u;
      if (t < q_cnt) {
        const uint qi = q_base + t;
        const uint q_row = qi / G;
        const uint g = qi - q_row * G;
        const float qv = q[((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) * size_t(D) +
                           size_t(g) * size_t(D) + size_t(d)];
        if (!isfinite(qv)) bad = 1;
      }
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }

    const uint k_active = atomic_load_explicit(&sm.k_active_s, memory_order_relaxed);
    const uint v_active = atomic_load_explicit(&sm.v_active_s, memory_order_relaxed);
    const uint k_all_b4 = atomic_load_explicit(&sm.k_all_b4_s, memory_order_relaxed);
    const uint v_all_b4 = atomic_load_explicit(&sm.v_all_b4_s, memory_order_relaxed);
    const uint v_gain_word = p.v_row_words - 1u;
    const bool k_fast4 = (k_all_b4 != 0u && k_active == D && p.k_row_words == 32u);
    const bool v_fast4 =
        (v_all_b4 != 0u && v_active == D && v_gain_word == 32u && p.v_row_words >= 33u);

    // Phase 0: main_f[16][256] = Q[16][256] @ K_inv8[256][256] (4 queries/pass, 2 col-halves).
    device const char4 *k_inv4 = (device const char4 *)ki;
    const uint i_lo = warp * 32u;
    const uint i_hi = i_lo + 32u;
    for (uint pass_c = 0u; pass_c < 2u; ++pass_c) {
      const uint c4 = pass_c * 32u + lane;
      const uint c0 = c4 << 2u;
      for (uint pass_q = 0u; pass_q < 4u; ++pass_q) {
        const uint qt0 = pass_q * 4u;
        float4 acc[4];
#pragma unroll
        for (uint t = 0u; t < 4u; ++t) acc[t] = float4(0.0f);
        if (c0 < k_active) {
          for (uint i = i_lo; i < i_hi; ++i) {
            const float4 kv = float4(k_inv4[size_t(i) * size_t(D4) + size_t(c4)]);
#pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
              const uint qt = qt0 + t;
              float qv = 0.0f;
              if (qt < q_cnt) {
                const uint qi = q_base + qt;
                const uint q_row = qi / G;
                const uint g = qi - q_row * G;
                qv = q[((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) * size_t(D) +
                       size_t(g) * size_t(D) + size_t(i)];
              }
              acc[t] = fma(kv, float4(qv), acc[t]);
            }
          }
        }
#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
          const uint qt = qt0 + t;
          for (uint h = 0u; h < 2u; ++h) {
            const uint c_base_h = pass_c * 128u + h * 64u;
            if ((lane >> 4u) == h) {
              const uint cl = (lane & 15u) << 2u;
              red[warp * 64u + cl + 0u] = acc[t].x;
              red[warp * 64u + cl + 1u] = acc[t].y;
              red[warp * 64u + cl + 2u] = acc[t].z;
              red[warp * 64u + cl + 3u] = acc[t].w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
              const uint col = c_base_h + tid;
              float sum = 0.0f;
              if (col < k_active) {
                for (uint w = 0u; w < kWarps; ++w) sum += red[w * 64u + tid];
                sum *= ka[col];
                if (!isfinite(sum)) bad = 1;
              }
              sm.main_f[qt][col] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
    }

    // Compute q_bias[t] (FP32) and per-row dynamic half scale w_scale[t].
    if (tid < QT) {
      const uint t = tid;
      float qb = 0.0f;
      float w_max = 0.0f;
      if (t < q_cnt) {
        for (uint c = 0u; c < k_active; ++c) {
          const float wc = sm.main_f[t][c];
          qb = fma(wc, sm.off_k[c], qb);
          w_max = fmax(w_max, fabs(wc));
        }
        const uint qi = q_base + t;
        const uint q_row = qi / G;
        const uint g = qi - q_row * G;
        device const float *qr =
            q + ((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) * size_t(D) +
            size_t(g) * size_t(D);
        for (uint d = 0u; d < D; ++d) {
          qb = fma(qr[d], ka[D + d], qb);
        }
        qb *= p.scale;
        if (!isfinite(qb) || !isfinite(w_max)) bad = 1;
      }
      sm.q_bias[t] = qb;
      sm.w_scale[t] = (w_max > 0.0f) ? (w_max * (1.0f / 512.0f)) : 1.0f;
      sm.m_cur[t] = -INFINITY;
      sm.l_cur[t] = 0.0f;
      sm.pg_cur[t] = 0.0f;
      sm.alpha_s[t] = 0.0f;
      sm.beta_s[t] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Ozaki 2-slice (w_k_hi + w_k_lo, ~22-bit mantissa) into register half8x8 slices via sm.kv_h.
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 8u;
      const uint c = i & 255u;
      const float inv_s = (sm.w_scale[t] > 0.0f) ? (1.0f / sm.w_scale[t]) : 0.0f;
      const half wh = half(sm.main_f[t][c] * inv_s);
      if (!isfinite(float(wh))) bad = 1;
      sm.kv_h[t][c] = wh;
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    simdgroup_half8x8 w_k_hi[16];
    simdgroup_half8x8 w_k_lo[16];
#pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      simdgroup_load(w_k_hi[kk], &sm.kv_h[s_r][k_off + kk * 8u], D, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 8u;
      const uint c = i & 255u;
      const float inv_s = (sm.w_scale[t] > 0.0f) ? (1.0f / sm.w_scale[t]) : 0.0f;
      const float ws = sm.main_f[t][c] * inv_s;
      sm.kv_h[t][c] = half(ws - float(half(ws)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      simdgroup_load(w_k_lo[kk], &sm.kv_h[s_r][k_off + kk * 8u], D, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_acc[kDTiles];
#pragma unroll
    for (uint jt = 0u; jt < kDTiles; ++jt) {
      o_acc[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    bool has_o = false;

    // Phase 1: stream KT=16 KV rows using hardware simdgroup_half8x8 AMX (split-K=2).
    const uint rr0 = tid >> 5u;
    const uint cc = tid & 31u;
    const uint c_base = cc << 3u;
    for (uint row_base = 0u; row_base < p.rows; row_base += KT) {
#pragma unroll
      for (uint rs = 0u; rs < 2u; ++rs) {
        const uint rr = rr0 + rs * 8u;
        device const uint *kr = kp + size_t(row_base + rr) * size_t(p.k_row_words);
        if (k_fast4) {
          const uint kw = kr[cc];
          const ushort4 lo = ushort4(ushort(kw & 0xfu), ushort((kw >> 4u) & 0xfu),
                                     ushort((kw >> 8u) & 0xfu), ushort((kw >> 12u) & 0xfu));
          const ushort4 hi = ushort4(ushort((kw >> 16u) & 0xfu), ushort((kw >> 20u) & 0xfu),
                                     ushort((kw >> 24u) & 0xfu), ushort((kw >> 28u) & 0xfu));
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = as_type<half4>(lo | ushort4(0x6400u)) - half4(1024.0h);
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = as_type<half4>(hi | ushort4(0x6400u)) - half4(1024.0h);
        } else {
          half4 h0, h1;
          h0.x = (c_base + 0u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 0u])) : 0.0h;
          h0.y = (c_base + 1u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 1u])) : 0.0h;
          h0.z = (c_base + 2u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 2u])) : 0.0h;
          h0.w = (c_base + 3u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 3u])) : 0.0h;
          h1.x = (c_base + 4u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 4u])) : 0.0h;
          h1.y = (c_base + 5u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 5u])) : 0.0h;
          h1.z = (c_base + 6u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 6u])) : 0.0h;
          h1.w = (c_base + 7u < k_active) ? half(read_code_meta(kr, sm.meta_k[c_base + 7u])) : 0.0h;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = h0;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = h1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 S_lo = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
      for (uint kk = 0u; kk < 16u; ++kk) {
        simdgroup_half8x8 B;
        simdgroup_load(B, &sm.kv_h[s_c][k_off + kk * 8u], D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S, w_k_hi[kk], B, S);
        simdgroup_multiply_accumulate(S_lo, w_k_lo[kk], B, S_lo);
      }
      S.thread_elements()[0] += S_lo.thread_elements()[0];
      S.thread_elements()[1] += S_lo.thread_elements()[1];
      simdgroup_store(S, &sm.s_sh[k_split][s_r][s_c], KT);
      if (tid < KT) {
        device const uint *vr_g = vp + size_t(row_base + tid) * size_t(p.v_row_words);
        const float gv = float(as_type<half>(ushort(vr_g[v_gain_word] & 0xffffu)));
        if (!isfinite(gv)) bad = 1;
        sm.gain_sh[tid] = gv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool in_k = (lane < KT);
#pragma unroll
      for (uint ri = 0u; ri < 2u; ++ri) {
        const uint t = warp + ri * 8u;
        if (t < q_cnt) {
          const float eff_s = sm.w_scale[t] * p.scale;
          const float raw_s = in_k ? (sm.s_sh[0][t][lane] + sm.s_sh[1][t][lane]) : 0.0f;
          const float lval = in_k ? (sm.q_bias[t] + raw_s * eff_s) : -INFINITY;
          if (in_k && !isfinite(lval)) bad = 1;
          const float m_tile = simd_max(lval);
          const float m_prev = sm.m_cur[t];
          const float m_new = fmax(m_prev, m_tile);
          const float alpha = (m_prev == -INFINITY)
                                  ? 0.0f
                                  : ((m_new == m_prev) ? 1.0f : exp2((m_prev - m_new) * 1.4426950408889634f));
          const float pj = (in_k && m_new > -INFINITY) ? exp2((lval - m_new) * 1.4426950408889634f) : 0.0f;
          const float pgj = in_k ? (pj * sm.gain_sh[lane]) : 0.0f;
          const half pgh = half(pgj);
          if (in_k && !isfinite(float(pgh))) bad = 1;
          if (in_k) {
            p_sh[t * KT + lane] = pgh;
          }
          const float l_tile = simd_sum(pj);
          const float pg_tile = simd_sum(pgj);
          if (lane == 0u) {
            sm.alpha_s[t] = alpha;
            sm.m_cur[t] = m_new;
            sm.l_cur[t] = fma(sm.l_cur[t], alpha, l_tile);
            sm.pg_cur[t] = fma(sm.pg_cur[t], alpha, pg_tile);
          }
        } else {
          if (in_k) {
            p_sh[t * KT + lane] = 0.0h;
          }
          if (lane == 0u) sm.alpha_s[t] = 0.0f;
        }
      }

      // Unpack KT=16 V rows into sm.kv_h (K reads finished before barrier above).
#pragma unroll
      for (uint rs = 0u; rs < 2u; ++rs) {
        const uint rr = rr0 + rs * 8u;
        device const uint *vr = vp + size_t(row_base + rr) * size_t(p.v_row_words);
        if (v_fast4) {
          const uint vw = vr[cc];
          const ushort4 lo = ushort4(ushort(vw & 0xfu), ushort((vw >> 4u) & 0xfu),
                                     ushort((vw >> 8u) & 0xfu), ushort((vw >> 12u) & 0xfu));
          const ushort4 hi = ushort4(ushort((vw >> 16u) & 0xfu), ushort((vw >> 20u) & 0xfu),
                                     ushort((vw >> 24u) & 0xfu), ushort((vw >> 28u) & 0xfu));
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = as_type<half4>(lo | ushort4(0x6400u)) - half4(1024.0h);
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = as_type<half4>(hi | ushort4(0x6400u)) - half4(1024.0h);
        } else {
          half4 h0, h1;
          h0.x = (c_base + 0u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 0u])) : 0.0h;
          h0.y = (c_base + 1u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 1u])) : 0.0h;
          h0.z = (c_base + 2u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 2u])) : 0.0h;
          h0.w = (c_base + 3u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 3u])) : 0.0h;
          h1.x = (c_base + 4u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 4u])) : 0.0h;
          h1.y = (c_base + 5u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 5u])) : 0.0h;
          h1.z = (c_base + 6u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 6u])) : 0.0h;
          h1.w = (c_base + 7u < v_active) ? half(read_code_meta(vr, sm.meta_v[c_base + 7u])) : 0.0h;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base]) = h0;
          *(threadgroup half4 *)(&sm.kv_h[rr][c_base + 4u]) = h1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (has_o) {
        const float a0 = sm.alpha_s[o_r + my_r0];
        const float a1 = sm.alpha_s[o_r + my_r1];
        if (a0 != 1.0f || a1 != 1.0f) {
#pragma unroll
          for (uint jt = 0u; jt < kDTiles; ++jt) {
            o_acc[jt].thread_elements()[0] *= a0;
            o_acc[jt].thread_elements()[1] *= a1;
          }
        }
      }
      has_o = true;

      simdgroup_half8x8 p0, p1;
      simdgroup_load(p0, p_sh + o_r * KT + 0u, KT, ulong2(0, 0), false);
      simdgroup_load(p1, p_sh + o_r * KT + 8u, KT, ulong2(0, 0), false);
#pragma unroll
      for (uint jt = 0u; jt < kDTiles; ++jt) {
        const uint col0 = o_c + jt * 8u;
        simdgroup_half8x8 v0, v1;
        simdgroup_load(v0, &sm.kv_h[0u][col0], D, ulong2(0, 0), false);
        simdgroup_load(v1, &sm.kv_h[8u][col0], D, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o_acc[jt], p0, v0, o_acc[jt]);
        simdgroup_multiply_accumulate(o_acc[jt], p1, v1, o_acc[jt]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2a: fail closed on any bad KV/score/weight before writing outputs.
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
    // Phase 2a: store o_acc into main_f (p_sh is dead), merge (m_cur, l_cur), transform in place.
#pragma unroll
    for (uint jt = 0u; jt < kDTiles; ++jt) {
      simdgroup_store(o_acc[jt], &sm.main_f[o_r][o_c + jt * 8u], D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < q_cnt) {
      const uint t = tid;
      const uint qi = q_base + t;
      const uint q_row = qi / G;
      const uint g = qi - q_row * G;
      const size_t ml_off = ((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g);
      const float mb = sm.m_cur[t];
      const float lb = sm.l_cur[t];
      if (pg == 0u) {
        sm.alpha_s[t] = 0.0f;
        sm.beta_s[t] = (lb > 0.0f && isfinite(lb)) ? 1.0f : 0.0f;
        out_m[ml_off] = mb;
        out_l[ml_off] = lb;
      } else {
        const float m_prev = out_m[ml_off];
        const float l_prev = out_l[ml_off];
        const bool has_prev = l_prev > 0.0f && isfinite(l_prev) && isfinite(m_prev);
        const bool has_cur = lb > 0.0f && isfinite(lb) && isfinite(mb);
        if (!has_cur) {
          sm.alpha_s[t] = has_prev ? 1.0f : 0.0f;
          sm.beta_s[t] = 0.0f;
        } else if (!has_prev) {
          sm.alpha_s[t] = 0.0f;
          sm.beta_s[t] = 1.0f;
          out_m[ml_off] = mb;
          out_l[ml_off] = lb;
        } else {
          const float m_new = fmax(m_prev, mb);
          const float a_p = precise::exp(m_prev - m_new);
          const float b_p = precise::exp(mb - m_new);
          sm.alpha_s[t] = a_p;
          sm.beta_s[t] = b_p;
          out_m[ml_off] = m_new;
          out_l[ml_off] = l_prev * a_p + lb * b_p;
        }
      }
    }
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 8u;
      const uint c = i & 255u;
      if (t < q_cnt && c < v_active && sm.l_cur[t] > 0.0f && isfinite(sm.l_cur[t])) {
        sm.main_f[t][c] = (sm.main_f[t][c] + sm.off_v[c] * sm.pg_cur[t]) * va[c];
      } else {
        sm.main_f[t][c] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2b: out_v = shifted_v[16][256] @ V_inv8[256][256] (4 queries/pass, 2 col-halves).
    device const char4 *v_inv4 = (device const char4 *)vi;
    const uint c_lo = (warp * v_active) / kWarps;
    const uint c_hi = ((warp + 1u) * v_active) / kWarps;
    for (uint pass_c = 0u; pass_c < 2u; ++pass_c) {
      const uint c4 = pass_c * 32u + lane;
      for (uint pass_q = 0u; pass_q < 4u; ++pass_q) {
        const uint qt0 = pass_q * 4u;
        float4 acc[4];
#pragma unroll
        for (uint t = 0u; t < 4u; ++t) acc[t] = float4(0.0f);
        for (uint c = c_lo; c < c_hi; ++c) {
          const float4 vv = float4(v_inv4[size_t(c) * size_t(D4) + size_t(c4)]);
#pragma unroll
          for (uint t = 0u; t < 4u; ++t) {
            acc[t] = fma(float4(sm.main_f[qt0 + t][c]), vv, acc[t]);
          }
        }
#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
          const uint qt = qt0 + t;
          for (uint h = 0u; h < 2u; ++h) {
            const uint c_base_h = pass_c * 128u + h * 64u;
            if ((lane >> 4u) == h) {
              const uint cl = (lane & 15u) << 2u;
              red[warp * 64u + cl + 0u] = acc[t].x;
              red[warp * 64u + cl + 1u] = acc[t].y;
              red[warp * 64u + cl + 2u] = acc[t].z;
              red[warp * 64u + cl + 3u] = acc[t].w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qt < q_cnt && tid < 64u) {
              const uint col = c_base_h + tid;
              const uint qi = q_base + qt;
              const uint q_row = qi / G;
              const uint g = qi - q_row * G;
              const size_t v_off =
                  (((size_t)q_row * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g)) * size_t(D) +
                  size_t(col);
              const float lb = sm.l_cur[qt];
              if (lb <= 0.0f || !isfinite(lb)) {
                if (pg == 0u) out_v[v_off] = 0.0f;
              } else {
                float res = lb * va[D + col];
                for (uint w = 0u; w < kWarps; ++w) res += red[w * 64u + tid];
                if (!isfinite(res)) bad = 1;
                if (pg > 0u) {
                  const float a_p = sm.alpha_s[qt];
                  const float b_p = sm.beta_s[qt];
                  const float prev = (a_p > 0.0f) ? out_v[v_off] : 0.0f;
                  const float merged = fma(prev, a_p, res * b_p);
                  if (!isfinite(merged)) bad = 1;
                  out_v[v_off] = merged;
                } else {
                  out_v[v_off] = res;
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
    }
    if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      }
      return;
    }
  }
}

struct DerivedK2v1MergeParams {
  uint head_dim;
  uint gqa_group;
  uint n_pages;
  uint n_splits;
  float sink_logit;
};

static inline uint merge_tg_any_bad(int bad, threadgroup uint *bad_lanes, uint tid) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const bool wbad = simd_any(bad != 0);
  if (lane == 0u) {
    bad_lanes[warp] = wbad ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any = 0u;
  if (warp == 0u) {
    const uint v = (lane < kWarps) ? bad_lanes[lane] : 0u;
    any = simd_any(v != 0u) ? 1u : 0u;
    if (lane == 0u) {
      bad_lanes[0] = any;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return bad_lanes[0];
}

// Reduces `[n_pages][gqa_group][n_splits]` `(out_m, out_l, out_v)` partials into normalized
// `[gqa_group][head_dim]` outputs on device (matching `AttentionPartial::finish(sink_logit)`),
// avoiding transferring split partials back to host (`48.375x` smaller output at G=8, s=48, D=256).
// 2-D grid `(gqa_group, head_dim / 32)` keeps all GPU cores busy at small GQA groups while 8 warps
// per threadgroup stride `total_parts` in parallel with coalesced 128-byte lane loads over `d`.
kernel void derived_k2v1_merge(device const float *in_m [[buffer(0)]],
                               device const float *in_l [[buffer(1)]],
                               device const float *in_v [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               device atomic_uint *status [[buffer(4)]],
                               constant DerivedK2v1MergeParams &p [[buffer(5)]],
                               uint2 tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const size_t g = (size_t)tg_id.x;
  const size_t d_tile = (size_t)tg_id.y;
  const size_t D = (size_t)p.head_dim;
  const size_t G = (size_t)p.gqa_group;
  const size_t S = (size_t)p.n_splits;
  if (g >= G || d_tile * 32u >= D) {
    return;
  }
  const size_t total_parts = (size_t)p.n_pages * S;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const size_t d = d_tile * 32u + (size_t)lane;

  threadgroup float warp_m[kWarps];
  threadgroup float warp_l[kWarps];
  threadgroup float warp_v[kWarps][32];
  threadgroup float s_w[kThreads];
  threadgroup float m_max_s;
  threadgroup float inv_l_s;
  threadgroup uint bad_lanes[kWarps];

  const size_t ml_page_gap = (G - 1u) * S;
  const size_t v_page_gap = ml_page_gap * D;
  const size_t v_step = (size_t)kWarps * D;
  const bool has_sink = isfinite(p.sink_logit);
  int bad = (isnan(p.sink_logit) || p.sink_logit == INFINITY) ? 1 : 0;
  float m_loc = -INFINITY;
  if ((size_t)tid < total_parts) {
    size_t p_cur = (size_t)tid / S;
    size_t s_cur = (size_t)tid - p_cur * S;
    size_t off = (p_cur * G + g) * S + s_cur;
    for (size_t idx = (size_t)tid; idx < total_parts; idx += (size_t)kThreads) {
      const float m = in_m[off];
      const float l = in_l[off];
      if (isnan(m) || isnan(l) || m == INFINITY || !isfinite(l) || l < 0.0f ||
          (m == -INFINITY && l > 0.0f)) {
        bad = 1;
      } else if (l > 0.0f) {
        m_loc = fmax(m_loc, m);
      }
      if (idx + (size_t)kThreads < total_parts) {
        s_cur += (size_t)kThreads;
        off += (size_t)kThreads;
        while (s_cur >= S) {
          s_cur -= S;
          off += ml_page_gap;
        }
      }
    }
  }
  if (tg_any_bad(bad, tid >> 5u, tid & 31u, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  float wm = simd_max(m_loc);
  if (lane == 0u) {
    warp_m[warp] = wm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float v = (lane < kWarps) ? warp_m[lane] : -INFINITY;
    v = simd_max(v);
    if (lane == 0u) {
      m_max_s = has_sink ? fmax(v, p.sink_logit) : v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m_max = m_max_s;

  if (m_max == -INFINITY) {
    if (warp == 0u && d < D) {
      out[g * D + d] = 0.0f;
    }
    return;
  }

  float l_loc = 0.0f;
  if ((size_t)tid < total_parts) {
    size_t p_cur = (size_t)tid / S;
    size_t s_cur = (size_t)tid - p_cur * S;
    size_t off = (p_cur * G + g) * S + s_cur;
    for (size_t idx = (size_t)tid; idx < total_parts; idx += (size_t)kThreads) {
      const float l = in_l[off];
      if (l > 0.0f) {
        l_loc += l * precise::exp(in_m[off] - m_max);
      }
      if (idx + (size_t)kThreads < total_parts) {
        s_cur += (size_t)kThreads;
        off += (size_t)kThreads;
        while (s_cur >= S) {
          s_cur -= S;
          off += ml_page_gap;
        }
      }
    }
  }
  float wl = simd_sum(l_loc);
  if (lane == 0u) {
    warp_l[warp] = wl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float v = (lane < kWarps) ? warp_l[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) {
      const float tot = has_sink ? (v + precise::exp(p.sink_logit - m_max)) : v;
      inv_l_s = (isfinite(tot) && tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_l = inv_l_s;
  if (!(inv_l > 0.0f) || !isfinite(inv_l)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  float acc = 0.0f;
  size_t w_p = (size_t)tid / S;
  size_t w_s = (size_t)tid - w_p * S;
  size_t w_off = (w_p * G + g) * S + w_s;
  for (size_t base = 0u; base < total_parts; base += (size_t)kThreads) {
    const size_t idx = base + (size_t)tid;
    float w = 0.0f;
    if (idx < total_parts) {
      const float l = in_l[w_off];
      if (l > 0.0f) {
        w = precise::exp(in_m[w_off] - m_max);
      }
      if (idx + (size_t)kThreads < total_parts) {
        w_s += (size_t)kThreads;
        w_off += (size_t)kThreads;
        while (w_s >= S) {
          w_s -= S;
          w_off += ml_page_gap;
        }
      }
    }
    s_w[tid] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t rem = total_parts - base;
    const uint chunk = (rem < (size_t)kThreads) ? (uint)rem : kThreads;
    if (d < D && warp < chunk) {
      size_t p_cur = (base + (size_t)warp) / S;
      size_t s_cur = (base + (size_t)warp) - p_cur * S;
      device const float *v_ptr = in_v + ((p_cur * G + g) * S + s_cur) * D + d;
      for (uint k = warp; k < chunk; k += kWarps) {
        const float w_k = s_w[k];
        if (w_k > 0.0f) {
          const float v = *v_ptr;
          if (!isfinite(v)) {
            bad = 1;
          } else {
            acc = fma(v, w_k, acc);
          }
        }
        if (k + kWarps < chunk) {
          s_cur += kWarps;
          v_ptr += v_step;
          while (s_cur >= S) {
            s_cur -= S;
            v_ptr += v_page_gap;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  warp_v[warp][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = 0.0f;
  if (warp == 0u && d < D) {
    float sum = 0.0f;
    for (uint w = 0u; w < kWarps; ++w) {
      sum += warp_v[w][lane];
    }
    res = sum * inv_l;
    if (!isfinite(res)) {
      bad = 1;
    }
  }
  if (tg_any_bad(bad, tid >> 5u, tid & 31u, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (warp == 0u && d < D) {
    out[g * D + d] = res;
  }
}

constant constexpr uint kMaxGqa = 16u;
constant constexpr uint kMaxExactSplits = 64u;

struct DerivedExactTailParams {
  uint head_dim;
  uint gqa_group;
  uint n_kv_head;
  uint cache_rows;
  uint sink_exact;
  uint sealed_rows;
  uint n_splits;
  uint ring_mode;
  int p0;
  uint m_rows;
  uint has_sinks;
  uint has_kv_len;
  float scale;
  uint pad;
};

struct DerivedK2v1MergeCombineParams {
  uint head_dim;
  uint gqa_group;
  uint n_pages;
  uint n_splits;
  uint exact_splits;
  uint head_base;
  uint ld;
  uint n_kv_head;
  uint m_rows;
  uint has_drv;
  uint has_sinks;
  uint has_proj;
};

static inline void write_exact_head_status(device float *out_m, device float *out_l,
                                           constant DerivedExactTailParams &p, uint q_row,
                                           uint kvh, uint split, float m_val) {
  const size_t G = (size_t)p.gqa_group;
  const size_t S = (size_t)p.n_splits;
  const size_t base = ((size_t)q_row * (size_t)p.n_kv_head + (size_t)kvh) * G * S + (size_t)split;
  for (size_t g = 0u; g < G; ++g) {
    out_m[base + g * S] = m_val;
    out_l[base + g * S] = 0.0f;
  }
}

template <uint kDimMax>
static inline void derived_exact_tail_impl(
    device const float *q, device const half *k_cache, device const half *v_cache,
    device const half *sink_k, device const half *sink_v, device const int *kv_len,
    device float *out_m, device float *out_l, device float *out_v, device atomic_uint *status,
    constant DerivedExactTailParams &p, threadgroup float *q_sh, threadgroup half *k_sh,
    threadgroup half *v_sh, threadgroup uint *bad_lanes, uint3 tg_id, uint tid) {
  constexpr uint kStepsMax = kDimMax / kWarp;
  constexpr uint kExactTileK = kWarps;  // 8 rows cooperatively cached per step across G
  const uint split = tg_id.x;
  const uint kvh = tg_id.y;
  const uint q_row = (p.p0 >= 0) ? tg_id.z : 0u;
  if (p.p0 >= 0 && q_row >= p.m_rows) {
    return;
  }
  if (p.head_dim > kDimMax || p.gqa_group > kMaxGqa || (p.p0 < 0 && p.has_kv_len == 0u)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      write_exact_head_status(out_m, out_l, p, q_row, kvh, split, NAN);
    }
    return;
  }
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const uint D = p.head_dim;
  const uint G = p.gqa_group;
  const uint S = p.n_splits;
  const uint d_iters = D >> 5u;

  const bool p0_ok = p.p0 >= 0;
  const bool p0_overflow = p0_ok && ((size_t)p.p0 + (size_t)q_row + 1u > 2147483647u);
  const int len = p0_overflow ? 0 : (p0_ok ? (int)((size_t)p.p0 + (size_t)q_row + 1u) : kv_len[0]);
  const size_t sealed_end = (size_t)p.sink_exact + (size_t)p.sealed_rows;
  const bool sealed_bad =
      p.sealed_rows > 0u && (len < 1 || sealed_end > (size_t)len);
  if (p0_overflow || len < 1 || sealed_bad) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      write_exact_head_status(out_m, out_l, p, q_row, kvh, split, NAN);
    }
    return;
  }
  const int sink_end = (p.sealed_rows == 0u) ? 0 : (int)min((size_t)p.sink_exact, (size_t)len);
  const size_t tail_start = (p.sealed_rows == 0u) ? 0u : sealed_end;
  const size_t tail_len = (size_t)len - tail_start;
  const bool cap_bad = (p.ring_mode != 0u) ? (tail_len > (size_t)p.cache_rows) : ((size_t)len > (size_t)p.cache_rows);
  const bool sink_bad = (p.ring_mode != 0u) && sink_end > 0 && p.has_sinks == 0u;
  if (cap_bad || sink_bad) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      write_exact_head_status(out_m, out_l, p, q_row, kvh, split, NAN);
    }
    return;
  }
  const size_t n_exact = (size_t)sink_end + tail_len;
  const size_t chunk = (n_exact + (size_t)S - 1u) / (size_t)S;
  const size_t e_begin = (size_t)split * chunk;
  const size_t e_end = min(e_begin + chunk, n_exact);
  if (e_begin >= e_end) {
    if (tid == 0u) {
      write_exact_head_status(out_m, out_l, p, q_row, kvh, split, -INFINITY);
    }
    return;
  }

  const uint q_elems = G * D;
  device const float *q_src =
      q + ((size_t)q_row * (size_t)p.n_kv_head + (size_t)kvh) * (size_t)q_elems;
  int bad_q = 0;
  for (uint i = tid; i < q_elems; i += kThreads) {
    const float qv = q_src[i];
    if (!isfinite(qv)) {
      bad_q = 1;
    }
    q_sh[i] = qv;
  }
  if (merge_tg_any_bad(bad_q, bad_lanes, tid) != 0u) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      write_exact_head_status(out_m, out_l, p, q_row, kvh, split, NAN);
    }
    return;
  }

  const size_t kv_stride = (size_t)p.n_kv_head * (size_t)D;
  const size_t head_off = (size_t)kvh * (size_t)D;
  const uint d4_iters = D >> 2u;
  const bool use_h4 = ((D & 3u) == 0u);
  constexpr float kLog2E = 1.4426950408889634f;
  for (uint g_base = 0u; g_base < G; g_base += kWarps) {
    const uint g = g_base + warp;
    const bool active = (g < G);
    threadgroup const float *qg = active ? (q_sh + (size_t)g * (size_t)D) : q_sh;
    float acc[kStepsMax];
    for (uint k = 0u; k < kStepsMax; ++k) {
      acc[k] = 0.0f;
    }
    float m_w = -INFINITY;
    float l_w = 0.0f;
    int lbad = 0;

    // Cooperatively load kExactTileK == 8 FP16 K/V rows into shared memory once per step
    // (1 row/warp, half4 vectorized), eliminating G-fold redundant DRAM/L2 loads.
    for (size_t e0 = e_begin; e0 < e_end; e0 += kExactTileK) {
      const uint tile_cnt = (uint)min((size_t)kExactTileK, e_end - e0);
      if (warp < tile_cnt) {
        const size_t e = e0 + (size_t)warp;
        device const half *kr;
        device const half *vr;
        if (e < (size_t)sink_end && p.ring_mode != 0u) {
          const size_t soff = e * kv_stride + head_off;
          kr = sink_k + soff;
          vr = sink_v + soff;
        } else {
          const size_t r_abs = (e < (size_t)sink_end) ? e : (tail_start + (e - (size_t)sink_end));
          const size_t r = (p.ring_mode != 0u) ? (r_abs % (size_t)p.cache_rows) : r_abs;
          const size_t roff = r * kv_stride + head_off;
          kr = k_cache + roff;
          vr = v_cache + roff;
        }
        threadgroup half *ks = k_sh + (size_t)warp * (size_t)D;
        threadgroup half *vs = v_sh + (size_t)warp * (size_t)D;
        if (use_h4 && (((ulong)kr | (ulong)vr | (ulong)ks | (ulong)vs) & 7ul) == 0ul) {
          device const half4 *kr4 = (device const half4 *)kr;
          device const half4 *vr4 = (device const half4 *)vr;
          threadgroup half4 *ks4 = (threadgroup half4 *)ks;
          threadgroup half4 *vs4 = (threadgroup half4 *)vs;
          for (uint d4 = lane; d4 < d4_iters; d4 += kWarp) {
            const half4 kv4 = kr4[d4];
            const half4 vv4 = vr4[d4];
            if (!isfinite(float(kv4.x)) || !isfinite(float(kv4.y)) ||
                !isfinite(float(kv4.z)) || !isfinite(float(kv4.w)) ||
                !isfinite(float(vv4.x)) || !isfinite(float(vv4.y)) ||
                !isfinite(float(vv4.z)) || !isfinite(float(vv4.w))) {
              lbad = 1;
            }
            ks4[d4] = kv4;
            vs4[d4] = vv4;
          }
        } else {
          for (uint d = lane; d < D; d += kWarp) {
            const half kv = kr[d];
            const half vv = vr[d];
            if (!isfinite(float(kv)) || !isfinite(float(vv))) {
              lbad = 1;
            }
            ks[d] = kv;
            vs[d] = vv;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (active) {
        for (uint r = 0u; r < tile_cnt; ++r) {
          threadgroup const half *ks = k_sh + (size_t)r * (size_t)D;
          threadgroup const half *vs = v_sh + (size_t)r * (size_t)D;
          float dot = 0.0f;
          float v_reg[kStepsMax];
          for (uint k = 0u; k < d_iters; ++k) {
            const uint d = lane + k * kWarp;
            dot = fma(qg[d], float(ks[d]), dot);
            v_reg[k] = float(vs[d]);
          }
          dot = warp_sum(dot) * p.scale;
          if (!isfinite(dot)) {
            lbad = 1;
          } else if (dot > m_w) {
            const float c = (l_w > 0.0f) ? exp2((m_w - dot) * kLog2E) : 0.0f;
            l_w = fma(l_w, c, 1.0f);
            m_w = dot;
            for (uint k = 0u; k < d_iters; ++k) {
              acc[k] = fma(acc[k], c, v_reg[k]);
            }
          } else {
            const float w = exp2((dot - m_w) * kLog2E);
            l_w += w;
            for (uint k = 0u; k < d_iters; ++k) {
              acc[k] = fma(w, v_reg[k], acc[k]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int vbad = lbad;
    if (active) {
      if (!isfinite(m_w) || !isfinite(l_w) || l_w <= 0.0f) {
        vbad = 1;
      }
      for (uint k = 0u; k < d_iters; ++k) {
        if (!isfinite(acc[k])) {
          vbad = 1;
        }
      }
    }
    if (merge_tg_any_bad(vbad, bad_lanes, tid) != 0u) {
      if (tid == 0u) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
        write_exact_head_status(out_m, out_l, p, q_row, kvh, split, NAN);
      }
      return;
    }
    if (active) {
      const size_t ml_idx =
          (((size_t)q_row * (size_t)p.n_kv_head + (size_t)kvh) * (size_t)G + (size_t)g) *
              (size_t)S +
          (size_t)split;
      if (lane == 0u) {
        out_m[ml_idx] = m_w;
        out_l[ml_idx] = l_w;
      }
      device float *v_out = out_v + ml_idx * (size_t)D;
      for (uint k = 0u; k < d_iters; ++k) {
        v_out[lane + k * kWarp] = acc[k];
      }
    }
    if (g_base + kWarps < G) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

kernel void derived_exact_tail(device const float *q [[buffer(0)]],
                               device const half *k_cache [[buffer(1)]],
                               device const half *v_cache [[buffer(2)]],
                               device const half *sink_k [[buffer(3)]],
                               device const half *sink_v [[buffer(4)]],
                               device const int *kv_len [[buffer(5)]],
                               device float *out_m [[buffer(6)]],
                               device float *out_l [[buffer(7)]],
                               device float *out_v [[buffer(8)]],
                               device atomic_uint *status [[buffer(9)]],
                               constant DerivedExactTailParams &p [[buffer(10)]],
                               uint3 tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float q_sh[kMaxGqa * kMaxDim];
  threadgroup half k_sh[kWarps * kMaxDim];
  threadgroup half v_sh[kWarps * kMaxDim];
  threadgroup uint bad_lanes[kWarps];
  derived_exact_tail_impl<kMaxDim>(q, k_cache, v_cache, sink_k, sink_v, kv_len, out_m, out_l, out_v,
                                  status, p, q_sh, k_sh, v_sh, bad_lanes, tg_id, tid);
}

kernel void derived_exact_tail_d128(device const float *q [[buffer(0)]],
                                    device const half *k_cache [[buffer(1)]],
                                    device const half *v_cache [[buffer(2)]],
                                    device const half *sink_k [[buffer(3)]],
                                    device const half *sink_v [[buffer(4)]],
                                    device const int *kv_len [[buffer(5)]],
                                    device float *out_m [[buffer(6)]],
                                    device float *out_l [[buffer(7)]],
                                    device float *out_v [[buffer(8)]],
                                    device atomic_uint *status [[buffer(9)]],
                                    constant DerivedExactTailParams &p [[buffer(10)]],
                                    uint3 tg_id [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float q_sh[kMaxGqa * 128u];
  threadgroup half k_sh[kWarps * 128u];
  threadgroup half v_sh[kWarps * 128u];
  threadgroup uint bad_lanes[kWarps];
  derived_exact_tail_impl<128u>(q, k_cache, v_cache, sink_k, sink_v, kv_len, out_m, out_l, out_v,
                                status, p, q_sh, k_sh, v_sh, bad_lanes, tg_id, tid);
}

static inline bool half4_all_finite(half4 v) {
  return isfinite(float(v.x)) && isfinite(float(v.y)) &&
         isfinite(float(v.z)) && isfinite(float(v.w));
}

// Q-tiled (QT=16 flattened (q_row, g) queries, KT=32 KV rows) hardware simdgroup_half8x8
// FlashAttention kernel for prefill exact sink+tail at head_dim=128 when p0 >= 0, n_splits == 1,
// and m_rows >= 2. Keeps Q in half8x8 registers, O accumulators in float8x8 registers (zero
// global/SMEM O traffic), uses coalesced half4 ring loads (zero % inside fast tiles), and writes
// natural-log (out_m, out_l, out_v) matching derived_exact_tail_d128.
// SMEM: 15,776 B (< 16 KiB) for 256 threads (8 simdgroups).
struct ExactTailQt16Smem {
  float s_sh[16][32];
  float m_cur[16];
  float l_cur[16];
  float alpha_s[16];
  uint n_exact_q[16];
  uint q_row_sh[16];
  uint g_sh[16];
  uint bad_lanes[kWarps];
  half kv_h[32][128];  // Reused as float[16][128] in epilogue.
  half q_h[16][128];
  half p_sh[16][32];
};

static inline void load_exact_tail_tile_h4(device const half *cache, device const half *sink,
                                           size_t kv_stride, size_t head_off, uint cache_rows,
                                           uint ring_mode, size_t sink_end, size_t tail_start,
                                           uint e_base, uint min_n_exact, uint max_n_exact,
                                           threadgroup half kv_h[32][128], uint tid,
                                           thread int &bad) {
  constexpr uint kKT = 32u;
  constexpr uint kD4 = 32u;  // 128 / 4
  const bool no_sink = (size_t(e_base) >= sink_end);
  const bool all_valid = (e_base + kKT <= min_n_exact);
  const size_t r_start =
      (no_sink && ring_mode != 0u && cache_rows > 0u)
          ? ((tail_start + (size_t(e_base) - sink_end)) % size_t(cache_rows))
          : (no_sink ? (tail_start + (size_t(e_base) - sink_end)) : 0u);
  const bool direct_tile =
      no_sink && all_valid && (ring_mode == 0u || (r_start + kKT <= size_t(cache_rows)));
  if (direct_tile) {
    device const half *base = cache + r_start * kv_stride + head_off;
    for (uint idx = tid; idx < kKT * kD4; idx += kThreads) {
      const uint r = idx >> 5u;
      const uint c4 = (idx & 31u) << 2u;
      const half4 v = *(device const half4 *)(base + size_t(r) * kv_stride + size_t(c4));
      if (!half4_all_finite(v)) {
        bad = 1;
      }
      *(threadgroup half4 *)(&kv_h[r][c4]) = v;
    }
    return;
  }
  for (uint idx = tid; idx < kKT * kD4; idx += kThreads) {
    const uint r = idx >> 5u;
    const uint c4 = (idx & 31u) << 2u;
    const uint e = e_base + r;
    half4 v = half4(0.0h);
    if (e < max_n_exact) {
      device const half *row;
      if (size_t(e) < sink_end && ring_mode != 0u) {
        row = sink + size_t(e) * kv_stride + head_off;
      } else {
        const size_t r_abs = (size_t(e) < sink_end)
                                 ? size_t(e)
                                 : (tail_start + (size_t(e) - sink_end));
        const size_t rp = (ring_mode != 0u) ? (r_abs % size_t(cache_rows)) : r_abs;
        row = cache + rp * kv_stride + head_off;
      }
      v = *(device const half4 *)(row + size_t(c4));
      if (!half4_all_finite(v)) {
        bad = 1;
      }
    }
    *(threadgroup half4 *)(&kv_h[r][c4]) = v;
  }
}

kernel void derived_exact_tail_prefill_qt16_d128(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const half *sink_k [[buffer(3)]],
    device const half *sink_v [[buffer(4)]],
    device const int *kv_len [[buffer(5)]],
    device float *out_m [[buffer(6)]],
    device float *out_l [[buffer(7)]],
    device float *out_v [[buffer(8)]],
    device atomic_uint *status [[buffer(9)]],
    constant DerivedExactTailParams &p [[buffer(10)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 128u;
  constexpr uint QT = 16u;
  constexpr uint KT = 32u;
  constexpr uint kDTiles = 4u;
  (void)kv_len;
  const uint H = p.n_kv_head;
  const uint G = p.gqa_group;
  const uint kvh = tg_id.z;
  const uint q_base = tg_id.y * QT;
  const uint total_q = p.m_rows * G;
  if (p.head_dim != D || p.n_splits != 1u || p.p0 < 0 || H == 0u || G == 0u || G > kMaxGqa) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (kvh >= H || q_base >= total_q) {
    return;
  }
  const uint q_cnt = min(total_q - q_base, QT);
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup ExactTailQt16Smem sm;
  const uint qr_0 = q_base / G;
  const uint qr_last = (q_base + q_cnt - 1u) / G;
  const bool ovf_last = (size_t(p.p0) + size_t(qr_last) + 1u) > 2147483647u;
  const size_t len_0 = size_t(p.p0) + size_t(qr_0) + 1u;
  const size_t len_last = ovf_last ? 0u : (size_t(p.p0) + size_t(qr_last) + 1u);
  const size_t sealed_end = size_t(p.sink_exact) + size_t(p.sealed_rows);
  const bool sealed_bad = (p.sealed_rows > 0u) && (len_0 < 1u || sealed_end > len_0);
  const size_t sink_end = (p.sealed_rows == 0u) ? 0u : min(size_t(p.sink_exact), len_last);
  const size_t tail_start = (p.sealed_rows == 0u) ? 0u : sealed_end;
  const size_t tail_len_last = (len_last >= tail_start) ? (len_last - tail_start) : 0u;
  const bool cap_bad = (p.ring_mode != 0u) ? (tail_len_last > size_t(p.cache_rows))
                                           : (len_last > size_t(p.cache_rows));
  const bool sink_bad = (p.ring_mode != 0u) && sink_end > 0u && p.has_sinks == 0u;
  if (ovf_last || len_0 < 1u || sealed_bad || cap_bad || sink_bad) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      for (uint t = 0u; t < q_cnt; ++t) {
        const uint qi = q_base + t;
        const uint qr = qi / G;
        const uint g = qi - qr * G;
        const size_t ml_idx = (size_t(qr) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g);
        out_m[ml_idx] = NAN;
        out_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  // Portable lane->row probe for in-register simdgroup_float8x8 rescaling.
  threadgroup float *my_probe = &sm.s_sh[warp * 2u][0];
  {
    const uint r_el = lane >> 2u;
    const uint c_el = (lane & 3u) * 2u;
    my_probe[r_el * 8u + c_el + 0u] = float(r_el);
    my_probe[r_el * 8u + c_el + 1u] = float(r_el);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 row_probe;
  simdgroup_load(row_probe, my_probe, 8u, ulong2(0, 0), false);
  const uint my_r0 = uint(row_probe.thread_elements()[0]);
  const uint my_r1 = uint(row_probe.thread_elements()[1]);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  int bad = 0;
  if (tid < QT) {
    if (tid < q_cnt) {
      const uint qi = q_base + tid;
      const uint qr = qi / G;
      const uint g = qi - qr * G;
      const size_t len_t = size_t(p.p0) + size_t(qr) + 1u;
      const size_t se_t = (p.sealed_rows == 0u) ? 0u : min(size_t(p.sink_exact), len_t);
      sm.q_row_sh[tid] = qr;
      sm.g_sh[tid] = g;
      sm.n_exact_q[tid] = uint(se_t + (len_t - tail_start));
    } else {
      sm.q_row_sh[tid] = 0u;
      sm.g_sh[tid] = 0u;
      sm.n_exact_q[tid] = 0u;
    }
    sm.m_cur[tid] = -INFINITY;
    sm.l_cur[tid] = 0.0f;
    sm.alpha_s[tid] = 0.0f;
  }
  for (uint i = tid; i < QT * D; i += kThreads) {
    const uint t = i >> 7u;
    const uint d = i & 127u;
    half qh = 0.0h;
    if (t < q_cnt) {
      const uint qi = q_base + t;
      const uint qr = qi / G;
      const uint g = qi - qr * G;
      const float qv = q[((size_t(qr) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g)) *
                             size_t(D) +
                         size_t(d)];
      qh = half(qv);
      if (!isfinite(qv) || !isfinite(float(qh))) {
        bad = 1;
      }
    }
    sm.q_h[t][d] = qh;
  }
  if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      for (uint t = 0u; t < q_cnt; ++t) {
        const size_t ml_idx =
            (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
        out_m[ml_idx] = NAN;
        out_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  const uint min_n_exact = sm.n_exact_q[0];
  const uint max_n_exact = sm.n_exact_q[q_cnt - 1u];
  if (max_n_exact == 0u) {
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 7u;
      const uint d = i & 127u;
      if (t < q_cnt) {
        const size_t ml_idx =
            (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
        if (d == 0u) {
          out_m[ml_idx] = -INFINITY;
          out_l[ml_idx] = 0.0f;
        }
        out_v[ml_idx * size_t(D) + size_t(d)] = 0.0f;
      }
    }
    return;
  }

  const uint r_warp = (warp >> 2u) * 8u;
  const uint s_col = (warp & 3u) * 8u;
  const uint o_cgrp = (warp & 3u) * 32u;
  simdgroup_half8x8 q_reg[16];
  simdgroup_float8x8 o_acc[kDTiles];
#pragma unroll
  for (uint kk = 0u; kk < 16u; ++kk) {
    simdgroup_load(q_reg[kk], &sm.q_h[r_warp][kk * 8u], D, ulong2(0, 0), false);
  }
#pragma unroll
  for (uint jt = 0u; jt < kDTiles; ++jt) {
    o_acc[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const size_t kv_stride = size_t(H) * size_t(D);
  const size_t head_off = size_t(kvh) * size_t(D);
  bool has_o = false;

  for (uint e_base = 0u; e_base < max_n_exact; e_base += KT) {
    load_exact_tail_tile_h4(k_cache, sink_k, kv_stride, head_off, p.cache_rows, p.ring_mode,
                            sink_end, tail_start, e_base, min_n_exact, max_n_exact, sm.kv_h, tid,
                            bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S[16][32] = Q[16][128] @ K[32][128]^T across all 8 simdgroups.
    simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      simdgroup_half8x8 B;
      simdgroup_load(B, &sm.kv_h[s_col][kk * 8u], D, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(S, q_reg[kk], B, S);
    }
    simdgroup_store(S, &sm.s_sh[r_warp][s_col], KT);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax (2 rows per simdgroup, 1 lane = 1 KV column) in natural log.
    const bool tile_unmasked = (e_base + KT <= min_n_exact) && (q_cnt == QT);
#pragma unroll
    for (uint ri = 0u; ri < 2u; ++ri) {
      const uint t = warp + ri * 8u;
      if (t < q_cnt) {
        const bool valid = tile_unmasked || (e_base + lane < sm.n_exact_q[t]);
        const float raw_s = sm.s_sh[t][lane];
        if (valid && !isfinite(raw_s)) {
          bad = 1;
        }
        const float sv = valid ? (raw_s * p.scale) : -INFINITY;
        const float bmax = simd_max(sv);
        const float old_m = sm.m_cur[t];
        const float new_m = fmax(old_m, bmax);
        const float alpha = (old_m == -INFINITY)
                                ? 0.0f
                                : ((new_m == old_m) ? 1.0f : exp2((old_m - new_m) * 1.4426950408889634f));
        const float pv = (valid && new_m > -INFINITY) ? exp2((sv - new_m) * 1.4426950408889634f) : 0.0f;
        sm.p_sh[t][lane] = half(pv);
        const float l_tile = simd_sum(pv);
        if (lane == 0u) {
          sm.alpha_s[t] = alpha;
          sm.m_cur[t] = new_m;
          sm.l_cur[t] = fma(sm.l_cur[t], alpha, l_tile);
        }
      } else {
        sm.p_sh[t][lane] = 0.0h;
        if (lane == 0u) {
          sm.alpha_s[t] = 0.0f;
        }
      }
    }

    // Load V tile into sm.kv_h (overwriting K; K reads finished before the barrier above).
    load_exact_tail_tile_h4(v_cache, sink_v, kv_stride, head_off, p.cache_rows, p.ring_mode,
                            sink_end, tail_start, e_base, min_n_exact, max_n_exact, sm.kv_h, tid,
                            bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_o) {
      const float a0 = sm.alpha_s[r_warp + my_r0];
      const float a1 = sm.alpha_s[r_warp + my_r1];
      if (a0 != 1.0f || a1 != 1.0f) {
#pragma unroll
        for (uint jt = 0u; jt < kDTiles; ++jt) {
          o_acc[jt].thread_elements()[0] *= a0;
          o_acc[jt].thread_elements()[1] *= a1;
        }
      }
    }
    has_o = true;

    // O[16][128] += P[16][32] @ V[32][128] across all 8 simdgroups.
    simdgroup_half8x8 p0, p1, p2, p3;
    simdgroup_load(p0, &sm.p_sh[r_warp][0u], KT, ulong2(0, 0), false);
    simdgroup_load(p1, &sm.p_sh[r_warp][8u], KT, ulong2(0, 0), false);
    simdgroup_load(p2, &sm.p_sh[r_warp][16u], KT, ulong2(0, 0), false);
    simdgroup_load(p3, &sm.p_sh[r_warp][24u], KT, ulong2(0, 0), false);
#pragma unroll
    for (uint jt = 0u; jt < kDTiles; ++jt) {
      const uint col0 = o_cgrp + jt * 8u;
      simdgroup_half8x8 v0, v1, v2, v3;
      simdgroup_load(v0, &sm.kv_h[0u][col0], D, ulong2(0, 0), false);
      simdgroup_load(v1, &sm.kv_h[8u][col0], D, ulong2(0, 0), false);
      simdgroup_load(v2, &sm.kv_h[16u][col0], D, ulong2(0, 0), false);
      simdgroup_load(v3, &sm.kv_h[24u][col0], D, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(o_acc[jt], p0, v0, o_acc[jt]);
      simdgroup_multiply_accumulate(o_acc[jt], p1, v1, o_acc[jt]);
      simdgroup_multiply_accumulate(o_acc[jt], p2, v2, o_acc[jt]);
      simdgroup_multiply_accumulate(o_acc[jt], p3, v3, o_acc[jt]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: reuse sm.kv_h (8,192 B) as float[16][128] for coalesced, checked global stores.
  threadgroup float *o_sh = (threadgroup float *)sm.kv_h;
#pragma unroll
  for (uint jt = 0u; jt < kDTiles; ++jt) {
    simdgroup_store(o_acc[jt], o_sh + r_warp * D + o_cgrp + jt * 8u, D);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < QT * D; i += kThreads) {
    const uint t = i >> 7u;
    const uint d = i & 127u;
    if (t < q_cnt) {
      const size_t ml_idx =
          (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
      if (sm.n_exact_q[t] == 0u) {
        if (d == 0u) {
          out_m[ml_idx] = -INFINITY;
          out_l[ml_idx] = 0.0f;
        }
        out_v[ml_idx * size_t(D) + size_t(d)] = 0.0f;
      } else {
        const float ov = o_sh[t * D + d];
        if (!isfinite(ov)) {
          bad = 1;
        }
        out_v[ml_idx * size_t(D) + size_t(d)] = ov;
        if (d == 0u) {
          const float mv = sm.m_cur[t];
          const float lv = sm.l_cur[t];
          if (!isfinite(mv) || !isfinite(lv) || lv <= 0.0f) {
            bad = 1;
          } else {
            out_m[ml_idx] = mv;
            out_l[ml_idx] = lv;
          }
        }
      }
    }
  }
  if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      for (uint t = 0u; t < q_cnt; ++t) {
        const size_t ml_idx =
            (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
        out_m[ml_idx] = NAN;
        out_l[ml_idx] = 0.0f;
      }
    }
  }
}

// SMEM: 19,360 B (< 32 KiB) for 256 threads (8 simdgroups), head_dim=256, QT=16, KT=16.
// `kv_h` + `q_h` are contiguous (16,384 B) and reused as `float o_sh[16][256]` in the epilogue.
struct ExactTailQt16D256Smem {
  float s_sh[2][16][16];  // 2,048 B (split-K=2 partial S[16][16] tiles)
  float m_cur[16];        //    64 B
  float l_cur[16];        //    64 B
  float alpha_s[16];      //    64 B
  uint n_exact_q[16];     //    64 B
  uint q_row_sh[16];      //    64 B
  uint g_sh[16];          //    64 B
  uint bad_lanes[kWarps]; //    32 B -> offset 2,464 B (16-byte aligned: 2464 / 16 = 154)
  half kv_h[16][256];     // 8,192 B
  half q_h[16][256];      // 8,192 B
  half p_sh[16][16];      //   512 B
};

static inline void load_exact_tail_tile_d256_h4(device const half *cache, device const half *sink,
                                                size_t kv_stride, size_t head_off, uint cache_rows,
                                                uint ring_mode, size_t sink_end, size_t tail_start,
                                                uint e_base, uint min_n_exact, uint max_n_exact,
                                                threadgroup half kv_h[16][256], uint tid,
                                                thread int &bad) {
  constexpr uint kKT = 16u;
  constexpr uint kD4 = 64u;  // 256 / 4
  const bool no_sink = (size_t(e_base) >= sink_end);
  const bool all_valid = (e_base + kKT <= min_n_exact);
  const size_t r_start =
      (no_sink && ring_mode != 0u && cache_rows > 0u)
          ? ((tail_start + (size_t(e_base) - sink_end)) % size_t(cache_rows))
          : (no_sink ? (tail_start + (size_t(e_base) - sink_end)) : 0u);
  const bool direct_tile =
      no_sink && all_valid && (ring_mode == 0u || (r_start + kKT <= size_t(cache_rows)));
  if (direct_tile) {
    device const half *base = cache + r_start * kv_stride + head_off;
    for (uint idx = tid; idx < kKT * kD4; idx += kThreads) {
      const uint r = idx >> 6u;
      const uint c4 = (idx & 63u) << 2u;
      const half4 v = *(device const half4 *)(base + size_t(r) * kv_stride + size_t(c4));
      if (!half4_all_finite(v)) {
        bad = 1;
      }
      *(threadgroup half4 *)(&kv_h[r][c4]) = v;
    }
    return;
  }
  for (uint idx = tid; idx < kKT * kD4; idx += kThreads) {
    const uint r = idx >> 6u;
    const uint c4 = (idx & 63u) << 2u;
    const uint e = e_base + r;
    half4 v = half4(0.0h);
    if (e < max_n_exact) {
      device const half *row;
      if (size_t(e) < sink_end && ring_mode != 0u) {
        row = sink + size_t(e) * kv_stride + head_off;
      } else {
        const size_t r_abs = (size_t(e) < sink_end)
                                 ? size_t(e)
                                 : (tail_start + (size_t(e) - sink_end));
        const size_t rp = (ring_mode != 0u) ? (r_abs % size_t(cache_rows)) : r_abs;
        row = cache + rp * kv_stride + head_off;
      }
      v = *(device const half4 *)(row + size_t(c4));
      if (!half4_all_finite(v)) {
        bad = 1;
      }
    }
    *(threadgroup half4 *)(&kv_h[r][c4]) = v;
  }
}

kernel void derived_exact_tail_prefill_qt16_d256(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const half *sink_k [[buffer(3)]],
    device const half *sink_v [[buffer(4)]],
    device const int *kv_len [[buffer(5)]],
    device float *out_m [[buffer(6)]],
    device float *out_l [[buffer(7)]],
    device float *out_v [[buffer(8)]],
    device atomic_uint *status [[buffer(9)]],
    constant DerivedExactTailParams &p [[buffer(10)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 256u;
  constexpr uint QT = 16u;
  constexpr uint KT = 16u;
  constexpr uint kDTiles = 8u;
  (void)kv_len;
  const uint H = p.n_kv_head;
  const uint G = p.gqa_group;
  const uint kvh = tg_id.z;
  const uint q_base = tg_id.y * QT;
  const uint total_q = p.m_rows * G;
  if (p.head_dim != D || p.n_splits != 1u || p.p0 < 0 || H == 0u || G == 0u || G > kMaxGqa) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (kvh >= H || q_base >= total_q) {
    return;
  }
  const uint q_cnt = min(total_q - q_base, QT);
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup ExactTailQt16D256Smem sm;
  const uint qr_0 = q_base / G;
  const uint qr_last = (q_base + q_cnt - 1u) / G;
  const bool ovf_last = (size_t(p.p0) + size_t(qr_last) + 1u) > 2147483647u;
  const size_t len_0 = size_t(p.p0) + size_t(qr_0) + 1u;
  const size_t len_last = ovf_last ? 0u : (size_t(p.p0) + size_t(qr_last) + 1u);
  const size_t sealed_end = size_t(p.sink_exact) + size_t(p.sealed_rows);
  const bool sealed_bad = (p.sealed_rows > 0u) && (len_0 < 1u || sealed_end > len_0);
  const size_t sink_end = (p.sealed_rows == 0u) ? 0u : min(size_t(p.sink_exact), len_last);
  const size_t tail_start = (p.sealed_rows == 0u) ? 0u : sealed_end;
  const size_t tail_len_last = (len_last >= tail_start) ? (len_last - tail_start) : 0u;
  const bool cap_bad = (p.ring_mode != 0u) ? (tail_len_last > size_t(p.cache_rows))
                                           : (len_last > size_t(p.cache_rows));
  const bool sink_bad = (p.ring_mode != 0u) && sink_end > 0u && p.has_sinks == 0u;
  if (ovf_last || len_0 < 1u || sealed_bad || cap_bad || sink_bad) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      for (uint t = 0u; t < q_cnt; ++t) {
        const uint qi = q_base + t;
        const uint qr = qi / G;
        const uint g = qi - qr * G;
        const size_t ml_idx = (size_t(qr) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g);
        out_m[ml_idx] = NAN;
        out_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  // Portable lane->row probe for in-register simdgroup_float8x8 rescaling.
  // Each warp uses 4 disjoint rows x 16 floats = 64 floats across s_sh[2][16][16].
  threadgroup float *my_probe = &sm.s_sh[warp >> 2u][(warp & 3u) * 4u][0];
  {
    const uint r_el = lane >> 2u;
    const uint c_el = (lane & 3u) * 2u;
    my_probe[r_el * 8u + c_el + 0u] = float(r_el);
    my_probe[r_el * 8u + c_el + 1u] = float(r_el);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 row_probe;
  simdgroup_load(row_probe, my_probe, 8u, ulong2(0, 0), false);
  const uint my_r0 = uint(row_probe.thread_elements()[0]);
  const uint my_r1 = uint(row_probe.thread_elements()[1]);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  int bad = 0;
  if (tid < QT) {
    if (tid < q_cnt) {
      const uint qi = q_base + tid;
      const uint qr = qi / G;
      const uint g = qi - qr * G;
      const size_t len_t = size_t(p.p0) + size_t(qr) + 1u;
      const size_t se_t = (p.sealed_rows == 0u) ? 0u : min(size_t(p.sink_exact), len_t);
      sm.q_row_sh[tid] = qr;
      sm.g_sh[tid] = g;
      sm.n_exact_q[tid] = uint(se_t + (len_t - tail_start));
    } else {
      sm.q_row_sh[tid] = 0u;
      sm.g_sh[tid] = 0u;
      sm.n_exact_q[tid] = 0u;
    }
    sm.m_cur[tid] = -INFINITY;
    sm.l_cur[tid] = 0.0f;
    sm.alpha_s[tid] = 0.0f;
  }
  for (uint i = tid; i < QT * D; i += kThreads) {
    const uint t = i >> 8u;
    const uint d = i & 255u;
    half qh = 0.0h;
    if (t < q_cnt) {
      const uint qi = q_base + t;
      const uint qr = qi / G;
      const uint g = qi - qr * G;
      const float qv = q[((size_t(qr) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(g)) *
                             size_t(D) +
                         size_t(d)];
      qh = half(qv);
      if (!isfinite(qv) || !isfinite(float(qh))) {
        bad = 1;
      }
    }
    sm.q_h[t][d] = qh;
  }
  if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      for (uint t = 0u; t < q_cnt; ++t) {
        const size_t ml_idx =
            (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
        out_m[ml_idx] = NAN;
        out_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  const uint min_n_exact = sm.n_exact_q[0];
  const uint max_n_exact = sm.n_exact_q[q_cnt - 1u];
  if (max_n_exact == 0u) {
    for (uint i = tid; i < QT * D; i += kThreads) {
      const uint t = i >> 8u;
      const uint d = i & 255u;
      if (t < q_cnt) {
        const size_t ml_idx =
            (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
        if (d == 0u) {
          out_m[ml_idx] = -INFINITY;
          out_l[ml_idx] = 0.0f;
        }
        out_v[ml_idx * size_t(D) + size_t(d)] = 0.0f;
      }
    }
    return;
  }

  // Q@K^T: 8 warps = 2 q-row halves x 2 k-col halves x 2 K-dim splits (each warp holds 16 tiles).
  const uint s_r = ((warp >> 1u) & 1u) * 8u;
  const uint s_c = (warp & 1u) * 8u;
  const uint k_split = warp >> 2u;
  const uint k_off = k_split * 128u;
  // P@V: 8 warps = 2 q-row halves x 4 d-col quarters (each warp holds 8 x 64 = 8 tiles).
  const uint o_r = (warp >> 2u) * 8u;
  const uint o_c = (warp & 3u) * 64u;
  simdgroup_half8x8 q_reg[16];
  simdgroup_float8x8 o_acc[kDTiles];
#pragma unroll
  for (uint kk = 0u; kk < 16u; ++kk) {
    simdgroup_load(q_reg[kk], &sm.q_h[s_r][k_off + kk * 8u], D, ulong2(0, 0), false);
  }
#pragma unroll
  for (uint jt = 0u; jt < kDTiles; ++jt) {
    o_acc[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const size_t kv_stride = size_t(H) * size_t(D);
  const size_t head_off = size_t(kvh) * size_t(D);
  bool has_o = false;

  for (uint e_base = 0u; e_base < max_n_exact; e_base += KT) {
    load_exact_tail_tile_d256_h4(k_cache, sink_k, kv_stride, head_off, p.cache_rows, p.ring_mode,
                                 sink_end, tail_start, e_base, min_n_exact, max_n_exact, sm.kv_h,
                                 tid, bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S_split[16][16] = Q[16][128] @ K[16][128]^T across all 8 simdgroups.
    simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint kk = 0u; kk < 16u; ++kk) {
      simdgroup_half8x8 B;
      simdgroup_load(B, &sm.kv_h[s_c][k_off + kk * 8u], D, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(S, q_reg[kk], B, S);
    }
    simdgroup_store(S, &sm.s_sh[k_split][s_r][s_c], KT);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax (2 rows per simdgroup, lanes 0..15 hold KV columns) in natural log.
    const bool tile_unmasked = (e_base + KT <= min_n_exact) && (q_cnt == QT);
    const bool in_k = (lane < KT);
#pragma unroll
    for (uint ri = 0u; ri < 2u; ++ri) {
      const uint t = warp + ri * 8u;
      if (t < q_cnt) {
        const bool valid = in_k && (tile_unmasked || (e_base + lane < sm.n_exact_q[t]));
        const float raw_s = in_k ? (sm.s_sh[0][t][lane] + sm.s_sh[1][t][lane]) : 0.0f;
        if (valid && !isfinite(raw_s)) {
          bad = 1;
        }
        const float sv = valid ? (raw_s * p.scale) : -INFINITY;
        const float bmax = simd_max(sv);
        const float old_m = sm.m_cur[t];
        const float new_m = fmax(old_m, bmax);
        const float alpha = (old_m == -INFINITY)
                                ? 0.0f
                                : ((new_m == old_m) ? 1.0f : exp2((old_m - new_m) * 1.4426950408889634f));
        const float pv = (valid && new_m > -INFINITY) ? exp2((sv - new_m) * 1.4426950408889634f) : 0.0f;
        if (in_k) {
          sm.p_sh[t][lane] = half(pv);
        }
        const float l_tile = simd_sum(pv);
        if (lane == 0u) {
          sm.alpha_s[t] = alpha;
          sm.m_cur[t] = new_m;
          sm.l_cur[t] = fma(sm.l_cur[t], alpha, l_tile);
        }
      } else {
        if (in_k) {
          sm.p_sh[t][lane] = 0.0h;
        }
        if (lane == 0u) {
          sm.alpha_s[t] = 0.0f;
        }
      }
    }

    // Load V tile into sm.kv_h (K reads finished before the barrier above).
    load_exact_tail_tile_d256_h4(v_cache, sink_v, kv_stride, head_off, p.cache_rows, p.ring_mode,
                                 sink_end, tail_start, e_base, min_n_exact, max_n_exact, sm.kv_h,
                                 tid, bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_o) {
      const float a0 = sm.alpha_s[o_r + my_r0];
      const float a1 = sm.alpha_s[o_r + my_r1];
      if (a0 != 1.0f || a1 != 1.0f) {
#pragma unroll
        for (uint jt = 0u; jt < kDTiles; ++jt) {
          o_acc[jt].thread_elements()[0] *= a0;
          o_acc[jt].thread_elements()[1] *= a1;
        }
      }
    }
    has_o = true;

    // O[16][256] += P[16][16] @ V[16][256] across all 8 simdgroups.
    simdgroup_half8x8 p0, p1;
    simdgroup_load(p0, &sm.p_sh[o_r][0u], KT, ulong2(0, 0), false);
    simdgroup_load(p1, &sm.p_sh[o_r][8u], KT, ulong2(0, 0), false);
#pragma unroll
    for (uint jt = 0u; jt < kDTiles; ++jt) {
      const uint col0 = o_c + jt * 8u;
      simdgroup_half8x8 v0, v1;
      simdgroup_load(v0, &sm.kv_h[0u][col0], D, ulong2(0, 0), false);
      simdgroup_load(v1, &sm.kv_h[8u][col0], D, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(o_acc[jt], p0, v0, o_acc[jt]);
      simdgroup_multiply_accumulate(o_acc[jt], p1, v1, o_acc[jt]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: reuse contiguous sm.kv_h + sm.q_h (16,384 B) as float[16][256].
  threadgroup float *o_sh = (threadgroup float *)sm.kv_h;
#pragma unroll
  for (uint jt = 0u; jt < kDTiles; ++jt) {
    simdgroup_store(o_acc[jt], o_sh + o_r * D + o_c + jt * 8u, D);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < QT * D; i += kThreads) {
    const uint t = i >> 8u;
    const uint d = i & 255u;
    if (t < q_cnt) {
      const size_t ml_idx =
          (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
      if (sm.n_exact_q[t] == 0u) {
        if (d == 0u) {
          out_m[ml_idx] = -INFINITY;
          out_l[ml_idx] = 0.0f;
        }
        out_v[ml_idx * size_t(D) + size_t(d)] = 0.0f;
      } else {
        const float ov = o_sh[t * D + d];
        if (!isfinite(ov)) {
          bad = 1;
        }
        out_v[ml_idx * size_t(D) + size_t(d)] = ov;
        if (d == 0u) {
          const float mv = sm.m_cur[t];
          const float lv = sm.l_cur[t];
          if (!isfinite(mv) || !isfinite(lv) || lv <= 0.0f) {
            bad = 1;
          } else {
            out_m[ml_idx] = mv;
            out_l[ml_idx] = lv;
          }
        }
      }
    }
  }
  if (tg_any_bad(bad, warp, lane, sm.bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
      for (uint t = 0u; t < q_cnt; ++t) {
        const size_t ml_idx =
            (size_t(sm.q_row_sh[t]) * size_t(H) + size_t(kvh)) * size_t(G) + size_t(sm.g_sh[t]);
        out_m[ml_idx] = NAN;
        out_l[ml_idx] = 0.0f;
      }
    }
  }
}

kernel void derived_k2v1_merge_combine(device const float *drv_m [[buffer(0)]],
                                       device const float *drv_l [[buffer(1)]],
                                       device const float *drv_v [[buffer(2)]],
                                       device const float *ex_m [[buffer(3)]],
                                       device const float *ex_l [[buffer(4)]],
                                       device const float *ex_v [[buffer(5)]],
                                       device const float *sinks [[buffer(6)]],
                                       device const float *proj [[buffer(7)]],
                                       device float *out [[buffer(8)]],
                                       device atomic_uint *status [[buffer(9)]],
                                       constant DerivedK2v1MergeCombineParams &p [[buffer(10)]],
                                       uint3 tg_id [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  const size_t g = (size_t)tg_id.x;
  const size_t d_tile = (size_t)tg_id.y;
  const size_t D = (size_t)p.head_dim;
  const size_t G = (size_t)p.gqa_group;
  const size_t H = (p.n_kv_head > 1u) ? (size_t)p.n_kv_head : 1u;
  const size_t q_row = (p.m_rows > 1u) ? ((size_t)tg_id.z / H) : 0u;
  const size_t kvh = (p.m_rows > 1u) ? ((size_t)tg_id.z % H) : (size_t)tg_id.z;
  const size_t S = (size_t)p.n_splits;
  const size_t E = (size_t)p.exact_splits;
  if (kvh >= H || g >= G || d_tile * 32u >= D) {
    return;
  }
  if (E > kMaxExactSplits) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (p.m_rows > 1u) {
    if (q_row >= (size_t)p.m_rows) {
      return;
    }
    const size_t drv_row_ml = (size_t)p.n_pages * H * G * S;
    const size_t ex_row_ml = H * G * E;
    if (p.has_drv != 0u) {
      drv_m += q_row * drv_row_ml;
      drv_l += q_row * drv_row_ml;
      drv_v += q_row * drv_row_ml * D;
    }
    ex_m += q_row * ex_row_ml;
    ex_l += q_row * ex_row_ml;
    ex_v += q_row * ex_row_ml * D;
    if (p.has_proj != 0u) {
      proj += q_row * (size_t)p.ld;
    }
    out += q_row * H * G * D;
  }
  const size_t hg = kvh * G + g;
  const size_t drv_parts = (p.has_drv != 0u) ? ((size_t)p.n_pages * S) : 0u;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const size_t d = d_tile * 32u + (size_t)lane;

  threadgroup float warp_m[kWarps];
  threadgroup float warp_l[kWarps];
  threadgroup float warp_v[kWarps][32];
  threadgroup float s_w[kThreads];
  threadgroup float m_max_s;
  threadgroup float inv_l_s;
  threadgroup uint bad_lanes[kWarps];

  const float sink_logit = (p.has_sinks != 0u) ? sinks[hg] : -INFINITY;
  const bool has_sink = isfinite(sink_logit);
  int bad = (isnan(sink_logit) || sink_logit == INFINITY) ? 1 : 0;

  const size_t ml_page_gap = (H * G - 1u) * S;
  const size_t v_page_gap = ml_page_gap * D;
  const size_t v_step = (size_t)kWarps * D;
  const size_t ex_ml_base = hg * E;
  const size_t ex_v_base = ex_ml_base * D;

  float m_loc = -INFINITY;
  if (drv_parts > 0u && (size_t)tid < drv_parts) {
    size_t p_cur = (size_t)tid / S;
    size_t s_cur = (size_t)tid - p_cur * S;
    size_t off = ((p_cur * H + kvh) * G + g) * S + s_cur;
    for (size_t idx = (size_t)tid; idx < drv_parts; idx += (size_t)kThreads) {
      const float m = drv_m[off];
      const float l = drv_l[off];
      if (isnan(m) || isnan(l) || m == INFINITY || !isfinite(l) || l < 0.0f ||
          (m == -INFINITY && l > 0.0f)) {
        bad = 1;
      } else if (l > 0.0f) {
        m_loc = fmax(m_loc, m);
      }
      if (idx + (size_t)kThreads < drv_parts) {
        s_cur += (size_t)kThreads;
        off += (size_t)kThreads;
        while (s_cur >= S) {
          s_cur -= S;
          off += ml_page_gap;
        }
      }
    }
  }
  if ((size_t)tid < E) {
    const float m = ex_m[ex_ml_base + (size_t)tid];
    const float l = ex_l[ex_ml_base + (size_t)tid];
    if (isnan(m) || isnan(l) || m == INFINITY || !isfinite(l) || l < 0.0f ||
        (m == -INFINITY && l > 0.0f)) {
      bad = 1;
    } else if (l > 0.0f) {
      m_loc = fmax(m_loc, m);
    }
  }
  if (tg_any_bad(bad, tid >> 5u, tid & 31u, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const float wm = simd_max(m_loc);
  if (lane == 0u) {
    warp_m[warp] = wm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float v = (lane < kWarps) ? warp_m[lane] : -INFINITY;
    v = simd_max(v);
    if (lane == 0u) {
      m_max_s = has_sink ? fmax(v, sink_logit) : v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m_max = m_max_s;
  if (!isfinite(m_max)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  float l_loc = 0.0f;
  if (drv_parts > 0u && (size_t)tid < drv_parts) {
    size_t p_cur = (size_t)tid / S;
    size_t s_cur = (size_t)tid - p_cur * S;
    size_t off = ((p_cur * H + kvh) * G + g) * S + s_cur;
    for (size_t idx = (size_t)tid; idx < drv_parts; idx += (size_t)kThreads) {
      const float l = drv_l[off];
      if (l > 0.0f) {
        l_loc += l * precise::exp(drv_m[off] - m_max);
      }
      if (idx + (size_t)kThreads < drv_parts) {
        s_cur += (size_t)kThreads;
        off += (size_t)kThreads;
        while (s_cur >= S) {
          s_cur -= S;
          off += ml_page_gap;
        }
      }
    }
  }
  float w_ex = 0.0f;
  if ((size_t)tid < E) {
    const float l = ex_l[ex_ml_base + (size_t)tid];
    if (l > 0.0f) {
      w_ex = precise::exp(ex_m[ex_ml_base + (size_t)tid] - m_max);
      l_loc += l * w_ex;
    }
  }
  const float wl = simd_sum(l_loc);
  if (lane == 0u) {
    warp_l[warp] = wl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float v = (lane < kWarps) ? warp_l[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) {
      const float tot = has_sink ? (v + precise::exp(sink_logit - m_max)) : v;
      inv_l_s = (isfinite(tot) && tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_l = inv_l_s;
  if (!(inv_l > 0.0f) || !isfinite(inv_l)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  float acc = 0.0f;
  if (drv_parts > 0u) {
    size_t w_p = (size_t)tid / S;
    size_t w_s = (size_t)tid - w_p * S;
    size_t w_off = ((w_p * H + kvh) * G + g) * S + w_s;
    for (size_t base = 0u; base < drv_parts; base += (size_t)kThreads) {
      const size_t idx = base + (size_t)tid;
      float w = 0.0f;
      if (idx < drv_parts) {
        const float l = drv_l[w_off];
        if (l > 0.0f) {
          w = precise::exp(drv_m[w_off] - m_max);
        }
        if (idx + (size_t)kThreads < drv_parts) {
          w_s += (size_t)kThreads;
          w_off += (size_t)kThreads;
          while (w_s >= S) {
            w_s -= S;
            w_off += ml_page_gap;
          }
        }
      }
      s_w[tid] = w;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const size_t rem = drv_parts - base;
      const uint chunk = (rem < (size_t)kThreads) ? (uint)rem : kThreads;
      if (d < D && warp < chunk) {
        size_t p_cur = (base + (size_t)warp) / S;
        size_t s_cur = (base + (size_t)warp) - p_cur * S;
        device const float *v_ptr = drv_v + (((p_cur * H + kvh) * G + g) * S + s_cur) * D + d;
        for (uint k = warp; k < chunk; k += kWarps) {
          const float w_k = s_w[k];
          if (w_k > 0.0f) {
            const float v = *v_ptr;
            if (!isfinite(v)) {
              bad = 1;
            } else {
              acc = fma(v, w_k, acc);
            }
          }
          if (k + kWarps < chunk) {
            s_cur += kWarps;
            v_ptr += v_step;
            while (s_cur >= S) {
              s_cur -= S;
              v_ptr += v_page_gap;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  s_w[tid] = w_ex;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d < D) {
    device const float *ev_ptr = ex_v + ex_v_base + d;
    for (uint k = warp; k < (uint)E; k += kWarps) {
      const float w_k = s_w[k];
      if (w_k > 0.0f) {
        const float v = ev_ptr[(size_t)k * D];
        if (!isfinite(v)) {
          bad = 1;
        } else {
          acc = fma(v, w_k, acc);
        }
      }
    }
  }
  warp_v[warp][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = 0.0f;
  if (warp == 0u && d < D) {
    float sum = 0.0f;
    for (uint w = 0u; w < kWarps; ++w) {
      sum += warp_v[w][lane];
    }
    res = sum * inv_l;
    if (p.has_proj != 0u) {
      const float gate = proj[((size_t)p.head_base + hg) * (2u * D) + D + d];
      if (!isfinite(gate)) {
        bad = 1;
      } else {
        res *= 1.0f / (1.0f + precise::exp(-gate));
      }
    }
    if (!isfinite(res)) {
      bad = 1;
    }
  }
  if (tg_any_bad(bad, tid >> 5u, tid & 31u, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (warp == 0u && d < D) {
    out[hg * D + d] = res;
  }
}

struct DerivedKvPackParams {
  uint first_row;
  uint n_rows;
  uint cache_rows;
  uint n_kv_head;
  uint head_dim;
  uint row_words;
  uint ring_mode;
  uint is_v;
  uint pad;
};

static inline float2 df_two_sum(float a, float b) {
  const float s = a + b;
  const float bb = s - a;
  const float e = (a - (s - bb)) + (b - bb);
  return float2(s, e);
}

static inline float2 df_add(float2 a, float2 b) {
  float2 s = df_two_sum(a.x, b.x);
  const float t = a.y + b.y + s.y;
  return df_two_sum(s.x, t);
}

// Uses float exponent range: |yc| > sqrt(FLT_MAX) (~1.8447e19) overflows p to +inf,
// making e NaN and tripping fail-closed status |= 4 (CUDA double stays finite past that).
static inline float2 df_sq(float x) {
  const float p = x * x;
  const float e = fma(x, x, -p);
  return float2(p, e);
}

static inline size_t ring_abs_row_u(uint first_row, uint r, uint cache_rows, uint ring_mode) {
  const size_t abs_r = (size_t)first_row + (size_t)r;
  return (ring_mode != 0u) ? (abs_r % (size_t)cache_rows) : abs_r;
}

// Transforms, quantizes, and bit-packs FP16 K/V rows directly into device u32 code words.
// Uses Apple Silicon hardware AMX simdgroup_float8x8 (8xD @ DxD) with 4 simdgroups (128 threads,
// 100% active at both d=128 and d=256), hoisting metadata validation once per 8-row tile, and
// packing via zero-atomic fast_b4 or parallel threadgroup atomic_fetch_or (zero global RMWs).
constant uint kKvPackAmxRows = 8u;
constant uint kKvPackAmxWarps = 4u;
constant uint kKvPackAmxThreads = 128u;
constant uint kKvPackMaxDataWords = 64u;

static inline bool tg_any_bad4(int bad, uint warp, uint lane, threadgroup uint *bad_lanes) {
  const uint any_w = simd_any(bad != 0) ? 1u : 0u;
  if (lane == 0u) {
    bad_lanes[warp] = any_w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint any_all = bad_lanes[0] | bad_lanes[1] | bad_lanes[2] | bad_lanes[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return any_all != 0u;
}

template <uint kDimMax>
static inline void derived_kv_encode_pack_impl(
    device const half *kv_cache, device const float *mu, device const float *fwd,
    device const float *step, device const uchar *bits, device const ushort *perm,
    device const float *gain_den, device uint *out_packed, device atomic_uint *status,
    constant DerivedKvPackParams &p, threadgroup float *sm_xc, threadgroup float *sm_yc,
    threadgroup float2 *sm_ss, threadgroup float *sm_g, threadgroup float *sm_step,
    threadgroup uchar *sm_bits, threadgroup ushort *sm_perm, threadgroup uint *sm_off,
    threadgroup char *sm_code, threadgroup atomic_uint *sm_out, threadgroup uint *sm_meta,
    threadgroup uint *bad_lanes, uint3 tg_id, uint tid) {
  const uint r_base = tg_id.x * kKvPackAmxRows;
  const uint kvh = tg_id.y;
  const uint hd = p.head_dim;
  if (r_base >= p.n_rows || kvh >= p.n_kv_head) {
    return;
  }
  const uint r_cnt = min(kKvPackAmxRows, p.n_rows - r_base);
  if (hd > kDimMax || (hd & 31u) != 0u || (p.is_v != 0u && p.row_words < 2u) || p.row_words < 1u) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  const size_t stride = (size_t)p.n_kv_head * (size_t)hd;
  const size_t h_off = (size_t)kvh * (size_t)hd;
  device const float *mu_h = mu + h_off;
  device const float *fwd_h = fwd + h_off * (size_t)hd;
  device const float *step_h = step + h_off;
  device const uchar *bits_h = bits + h_off;
  device const ushort *perm_h = perm + h_off;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;

  int bad = 0;
  for (uint d = tid; d < hd; d += kKvPackAmxThreads) {
    const float mu_d = mu_h[d];
    const uchar b = bits_h[d];
    const ushort pc = perm_h[d];
    sm_bits[d] = b;
    sm_perm[d] = pc;
    if (!isfinite(mu_d) || b > 8u) {
      bad = 1;
    } else if (b > 0u) {
      const float st = step_h[d];
      if (!(st > 0.0f) || !isfinite(st)) {
        bad = 1;
      }
      sm_step[d] = st;
    } else {
      sm_step[d] = 0.0f;
    }
  }
  float gden = 0.0f;
  if (p.is_v != 0u) {
    gden = gain_den[kvh];
    if (!(gden > 0.0f) || !isfinite(gden)) {
      bad = 1;
    }
  }
  if (tg_any_bad4(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (tid == 0u) {
    uint o = 0u;
    uint fast_b4 = ((hd & 7u) == 0u) ? 1u : 0u;
    for (uint idx = 0u; idx < hd; ++idx) {
      const uint pc = (uint)sm_perm[idx];
      if (pc >= hd) {
        bad = 1;
        break;
      }
      const uint b = (uint)sm_bits[pc];
      if (b > 8u) {
        bad = 1;
        break;
      }
      if (b != 4u || pc != idx) {
        fast_b4 = 0u;
      }
      sm_off[idx] = o;
      o += b;
    }
    const uint need_words = (o + 31u) / 32u + ((p.is_v != 0u) ? 1u : 0u);
    if (need_words > p.row_words) {
      bad = 1;
    }
    sm_meta[0] = fast_b4;
  }
  // Load centered rows into sm_xc[8][kDimMax], zero-padding inactive tail rows.
  for (uint d = tid; d < hd; d += kKvPackAmxThreads) {
    const float mu_d = mu_h[d];
    for (uint rr = 0u; rr < kKvPackAmxRows; ++rr) {
      if (rr < r_cnt) {
        const size_t row = ring_abs_row_u(p.first_row, r_base + rr, p.cache_rows, p.ring_mode);
        const float xv = float(kv_cache[row * stride + h_off + (size_t)d]);
        if (!isfinite(xv)) {
          bad = 1;
        }
        sm_xc[rr * kDimMax + d] = xv - mu_d;
      } else {
        sm_xc[rr * kDimMax + d] = 0.0f;
      }
    }
  }
  if (tg_any_bad4(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  // AMX matrix multiply: (8 x hd) @ (hd x hd) -> sm_yc[8][kDimMax].
  // When hd is 128 or 256, each SG holds 4 output tiles (8x32) to reuse A 4x per kk step.
  if (hd == 128u || hd == 256u) {
    for (uint n_base = 0u; n_base < hd; n_base += 128u) {
      const uint n0 = n_base + warp * 32u;
      simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kk = 0u; kk < hd; kk += 8u) {
        simdgroup_float8x8 a, b0, b1, b2, b3;
        simdgroup_load(a, sm_xc + kk, kDimMax);
        simdgroup_load(b0, fwd_h + (size_t)kk * (size_t)hd + (n0 + 0u), hd);
        simdgroup_load(b1, fwd_h + (size_t)kk * (size_t)hd + (n0 + 8u), hd);
        simdgroup_load(b2, fwd_h + (size_t)kk * (size_t)hd + (n0 + 16u), hd);
        simdgroup_load(b3, fwd_h + (size_t)kk * (size_t)hd + (n0 + 24u), hd);
        simdgroup_multiply_accumulate(c0, a, b0, c0);
        simdgroup_multiply_accumulate(c1, a, b1, c1);
        simdgroup_multiply_accumulate(c2, a, b2, c2);
        simdgroup_multiply_accumulate(c3, a, b3, c3);
      }
      simdgroup_store(c0, sm_yc + (n0 + 0u), kDimMax);
      simdgroup_store(c1, sm_yc + (n0 + 8u), kDimMax);
      simdgroup_store(c2, sm_yc + (n0 + 16u), kDimMax);
      simdgroup_store(c3, sm_yc + (n0 + 24u), kDimMax);
    }
  } else {
    for (uint n0 = warp * 8u; n0 < hd; n0 += kKvPackAmxWarps * 8u) {
      simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kk = 0u; kk < hd; kk += 8u) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, sm_xc + kk, kDimMax);
        simdgroup_load(b, fwd_h + (size_t)kk * (size_t)hd + n0, hd);
        simdgroup_multiply_accumulate(c, a, b, c);
      }
      simdgroup_store(c, sm_yc + n0, kDimMax);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint rr = 0u; rr < r_cnt; ++rr) {
    for (uint d = tid; d < hd; d += kKvPackAmxThreads) {
      if (!isfinite(sm_yc[rr * kDimMax + d])) {
        bad = 1;
      }
    }
  }
  if (p.is_v != 0u) {
    for (uint rr = 0u; rr < r_cnt; ++rr) {
      float2 part = float2(0.0f, 0.0f);
      for (uint d = tid; d < hd; d += kKvPackAmxThreads) {
        part = df_add(part, df_sq(sm_yc[rr * kDimMax + d]));
      }
      for (ushort off = ushort(16); off > ushort(0); off >>= 1u) {
        const float2 other = float2(simd_shuffle_down(part.x, off), simd_shuffle_down(part.y, off));
        part = df_add(part, other);
      }
      if (lane == 0u) {
        sm_ss[rr * kKvPackAmxWarps + warp] = part;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < r_cnt) {
      float2 ss = float2(0.0f, 0.0f);
      for (uint w = 0u; w < kKvPackAmxWarps; ++w) {
        ss = df_add(ss, sm_ss[tid * kKvPackAmxWarps + w]);
      }
      const float total_ss = ss.x + ss.y;
      const float g =
          (gden > 0.0f && isfinite(gden) && total_ss >= 0.0f && isfinite(total_ss))
              ? (sqrt(total_ss / gden) + 1e-8f)
              : 0.0f;
      if (!(g > 0.0f) || !isfinite(g)) {
        bad = 1;
      }
      sm_g[tid] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tg_any_bad4(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const uint fast_b4 = sm_meta[0];
  const uint data_words = min(p.row_words, kKvPackMaxDataWords);
  const uint write_words = (p.is_v != 0u) ? (p.row_words - 1u) : p.row_words;
  for (uint rr = 0u; rr < r_cnt; ++rr) {
    const float inv_g = (p.is_v != 0u) ? (1.0f / sm_g[rr]) : 1.0f;
    for (uint d = tid; d < hd; d += kKvPackAmxThreads) {
      const uint b = (uint)sm_bits[d];
      if (b == 0u) {
        sm_code[d] = char(0);
      } else {
        const float yc = (p.is_v != 0u) ? (sm_yc[rr * kDimMax + d] * inv_g) : sm_yc[rr * kDimMax + d];
        const float half_rng = (float)(1u << (b - 1u));
        float q = floor(yc / sm_step[d]);
        if (q < -half_rng) {
          q = -half_rng;
        }
        if (q > half_rng - 1.0f) {
          q = half_rng - 1.0f;
        }
        sm_code[d] = char((int)q);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *out_row =
        out_packed + ((size_t)kvh * (size_t)p.n_rows + (size_t)(r_base + rr)) * (size_t)p.row_words;
    if (fast_b4 != 0u) {
      const uint n_b4_words = hd >> 3u;
      if (tid < n_b4_words) {
        const uint base = tid << 3u;
        uint packed = 0u;
        for (uint k = 0u; k < 8u; ++k) {
          const uint u = ((uint)((int)sm_code[base + k] + 8)) & 0xfu;
          packed |= u << (k << 2u);
        }
        out_row[tid] = packed;
      }
      for (uint w = n_b4_words + tid; w < write_words; w += kKvPackAmxThreads) {
        out_row[w] = 0u;
      }
    } else {
      if (tid < data_words) {
        atomic_store_explicit(&sm_out[tid], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < hd; idx += kKvPackAmxThreads) {
        const uint pc = (uint)sm_perm[idx];
        const uint b = (uint)sm_bits[pc];
        if (b != 0u) {
          const uint o = sm_off[idx];
          const uint u = ((uint)((int)sm_code[pc] + (int)(1u << (b - 1u)))) & ((1u << b) - 1u);
          const uint word = o >> 5u;
          const uint shift = o & 31u;
          atomic_fetch_or_explicit(&sm_out[word], u << shift, memory_order_relaxed);
          if (shift + b > 32u) {
            atomic_fetch_or_explicit(&sm_out[word + 1u], u >> (32u - shift), memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint w = tid; w < write_words; w += kKvPackAmxThreads) {
        out_row[w] = (w < data_words) ? atomic_load_explicit(&sm_out[w], memory_order_relaxed) : 0u;
      }
    }
    if (p.is_v != 0u && tid == 0u) {
      out_row[p.row_words - 1u] = (uint)as_type<ushort>(half(sm_g[rr]));
    }
    if (rr + 1u < r_cnt) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

kernel void derived_kv_encode_pack(device const half *kv_cache [[buffer(0)]],
                                   device const float *mu [[buffer(1)]],
                                   device const float *fwd [[buffer(2)]],
                                   device const float *step [[buffer(3)]],
                                   device const uchar *bits [[buffer(4)]],
                                   device const ushort *perm [[buffer(5)]],
                                   device const float *gain_den [[buffer(6)]],
                                   device uint *out_packed [[buffer(7)]],
                                   device atomic_uint *status [[buffer(8)]],
                                   constant DerivedKvPackParams &p [[buffer(9)]],
                                   uint3 tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm_xc[kKvPackAmxRows * kMaxDim];
  threadgroup float sm_yc[kKvPackAmxRows * kMaxDim];
  threadgroup float2 sm_ss[kKvPackAmxRows * kKvPackAmxWarps];
  threadgroup float sm_g[kKvPackAmxRows];
  threadgroup float sm_step[kMaxDim];
  threadgroup uchar sm_bits[kMaxDim];
  threadgroup ushort sm_perm[kMaxDim];
  threadgroup uint sm_off[kMaxDim];
  threadgroup char sm_code[kMaxDim];
  threadgroup atomic_uint sm_out[kKvPackMaxDataWords];
  threadgroup uint sm_meta[1];
  threadgroup uint bad_lanes[kKvPackAmxWarps];
  derived_kv_encode_pack_impl<kMaxDim>(kv_cache, mu, fwd, step, bits, perm, gain_den, out_packed,
                                       status, p, sm_xc, sm_yc, sm_ss, sm_g, sm_step, sm_bits,
                                       sm_perm, sm_off, sm_code, sm_out, sm_meta, bad_lanes, tg_id,
                                       tid);
}

kernel void derived_kv_encode_pack_d128(device const half *kv_cache [[buffer(0)]],
                                        device const float *mu [[buffer(1)]],
                                        device const float *fwd [[buffer(2)]],
                                        device const float *step [[buffer(3)]],
                                        device const uchar *bits [[buffer(4)]],
                                        device const ushort *perm [[buffer(5)]],
                                        device const float *gain_den [[buffer(6)]],
                                        device uint *out_packed [[buffer(7)]],
                                        device atomic_uint *status [[buffer(8)]],
                                        constant DerivedKvPackParams &p [[buffer(9)]],
                                        uint3 tg_id [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sm_xc[kKvPackAmxRows * 128u];
  threadgroup float sm_yc[kKvPackAmxRows * 128u];
  threadgroup float2 sm_ss[kKvPackAmxRows * kKvPackAmxWarps];
  threadgroup float sm_g[kKvPackAmxRows];
  threadgroup float sm_step[128u];
  threadgroup uchar sm_bits[128u];
  threadgroup ushort sm_perm[128u];
  threadgroup uint sm_off[128u];
  threadgroup char sm_code[128u];
  threadgroup atomic_uint sm_out[kKvPackMaxDataWords];
  threadgroup uint sm_meta[1];
  threadgroup uint bad_lanes[kKvPackAmxWarps];
  derived_kv_encode_pack_impl<128u>(kv_cache, mu, fwd, step, bits, perm, gain_den, out_packed,
                                    status, p, sm_xc, sm_yc, sm_ss, sm_g, sm_step, sm_bits, sm_perm,
                                    sm_off, sm_code, sm_out, sm_meta, bad_lanes, tg_id, tid);
}
