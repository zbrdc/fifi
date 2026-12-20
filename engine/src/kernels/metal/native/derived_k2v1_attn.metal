// Code-domain linear-attention kernel for fitted KVQ DerivedPages (K2V1 and general
// non-increasing 0..=8-bit component allocations) on Apple Silicon Metal.
// Mirrors CUDA's native/resident/derived_k2v1_attn.cu contract:
//
//   sum_r p_r * x_r[i] = (sum_r p_r) * mu_v[i]
//     + sum_c ((u_acc[c] + off_v[c] * pg_sum) * aux_v[c]) * inv8_v[c * head_dim + i]
//
// so the D x D inverse V transform executes once per split instead of once per row
// (8192/33 = 248.2424x fewer V-transform MACs at D=256, R=8192).
//
// Output layout per split s in 0..n_splits:
//   out_m[s], out_l[s], out_v[s * head_dim .. (s + 1) * head_dim] (weighted sum).
//   Any non-finite input/intermediate or bad aux bit layout ORs mask 4 into *status.
//
// Static threadgroup footprint at kMaxDim=256, kWarps=8: 13,948 B + 32 B bad_lanes = 13,980 B
// (~13.7 KiB, well within Metal's 32 KiB threadgroup memory limit).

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
  const uint steps = D >> 5u;

  threadgroup float w_k[kMaxDim];
  threadgroup float off_k[kMaxDim];
  threadgroup float off_v[kMaxDim];
  threadgroup ushort bit_off_k[kMaxDim];
  threadgroup ushort bit_off_v[kMaxDim];
  threadgroup uchar bits_k[kMaxDim];
  threadgroup uchar bits_v[kMaxDim];
  threadgroup float q_bias_s;
  threadgroup uint k_active_s;
  threadgroup uint v_active_s;
  threadgroup uint k_all_b2_s;
  threadgroup uint v_all_b1_s;
  threadgroup float wm[kWarps];
  threadgroup float wl[kWarps];
  threadgroup float wpg[kWarps];
  threadgroup float u_warp[kWarps][kMaxDim];
  threadgroup float shifted_v[kMaxDim];
  threadgroup float m_blk_s;
  threadgroup float l_blk_s;
  threadgroup uint bad_lanes[kWarps];

  int bad = 0;
  if (tid == 0u) {
    uint cur_k = 0u;
    uint cur_v = 0u;
    uint act_k = 0u;
    uint act_v = 0u;
    uint seen_zk = 0u;
    uint seen_zv = 0u;
    uint all_b2 = 1u;
    uint all_b1 = 1u;
    for (uint c = 0u; c < D; ++c) {
      const float bkf = k_aux[2u * D + c];
      const float bvf = v_aux[2u * D + c];
      if (!isfinite(bkf) || bkf < 0.0f || bkf > 8.0f || floor(bkf) != bkf ||
          !isfinite(bvf) || bvf < 0.0f || bvf > 8.0f || floor(bvf) != bvf) {
        bad = 1;
        break;
      }
      const uchar bk = uchar(bkf);
      const uchar bv = uchar(bvf);
      if (bk == 0u) {
        seen_zk = 1u;
      } else {
        if (seen_zk != 0u) {
          bad = 1;
          break;
        }
        act_k = c + 1u;
        if (bk != 2u) all_b2 = 0u;
      }
      if (bv == 0u) {
        seen_zv = 1u;
      } else {
        if (seen_zv != 0u) {
          bad = 1;
          break;
        }
        act_v = c + 1u;
        if (bv != 1u) all_b1 = 0u;
      }
      bits_k[c] = bk;
      bits_v[c] = bv;
      bit_off_k[c] = ushort(cur_k);
      bit_off_v[c] = ushort(cur_v);
      off_k[c] = (bk == 0u) ? 0.0f : (0.5f - float(1u << (uint(bk) - 1u)));
      off_v[c] = (bv == 0u) ? 0.0f : (0.5f - float(1u << (uint(bv) - 1u)));
      cur_k += uint(bk);
      cur_v += uint(bv);
    }
    if ((cur_k + 31u) / 32u > p.k_row_words || (cur_v + 31u) / 32u + 1u > p.v_row_words) {
      bad = 1;
    }
    k_active_s = act_k;
    v_active_s = act_v;
    k_all_b2_s = all_b2;
    v_all_b1_s = all_b1;
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }

  const uint k_active = k_active_s;
  const uint v_active = v_active_s;
  const uint k_all_b2 = k_all_b2_s;
  const uint v_all_b1 = v_all_b1_s;

  // Phase 0: transform query into key code domain once per split.
  for (uint c = tid; c < D; c += kThreads) {
    if (c < k_active) {
      float acc = 0.0f;
      for (uint i = 0u; i < D; ++i) {
        acc = fma(float(k_inv8[size_t(i) * size_t(D) + size_t(c)]), q[i], acc);
      }
      const float wc = acc * k_aux[c];
      if (!isfinite(wc)) bad = 1;
      w_k[c] = wc;
    } else {
      w_k[c] = 0.0f;
    }
  }
  if (tg_any_bad(bad, warp, lane, bad_lanes)) {
    if (tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    return;
  }
  if (tid == 0u) {
    float qb = 0.0f;
    for (uint i = 0u; i < D; ++i) {
      qb = fma(q[i], k_aux[D + i], qb);
    }
    for (uint c = 0u; c < k_active; ++c) {
      qb = fma(off_k[c], w_k[c], qb);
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

  // Phase 2: merge the 8 warps and run ONE inverse V transform per split.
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

  for (uint i = tid; i < D; i += kThreads) {
    float acc = lb * v_aux[D + i];
    for (uint c = 0u; c < v_active; ++c) {
      acc = fma(shifted_v[c], float(v_inv8[size_t(c) * size_t(D) + size_t(i)]), acc);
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
