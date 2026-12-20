// Code-domain linear-attention kernel for fitted KVQ DerivedPages (K2V1 and general
// non-increasing 0..=8-bit component allocations) on Apple Silicon Metal.
// Optimized v2:
// - Parallel aux validation + prefix-sum bit offsets (zero tid==0 256-iter serial loop).
// - Cached threadgroup q_s[D] + parallel warp-reduced q_bias (zero tid==0 512-iter loop).
// - 8-warp-parallelized char4-vectorized Phase 0 (k_inv8) and Phase 2 (v_inv8) matvecs
//   (4x fewer loads, 8x higher MLP hiding L1/L2 latency; D is multiple of 32 and RANGE_ALIGN=4).
// - Supports up to MAX_SPLITS=256 so short-row-per-split parallelism saturates Apple GPU cores.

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
  // Each warp handles a slice of i in 0..D and accumulates all D4 char4 columns.
  // Wait: reuse u_warp[warp][c] across the 8 warps so D<=256, k_inv8 read coalesced in 4-byte units.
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
