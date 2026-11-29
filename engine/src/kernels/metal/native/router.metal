// MoE router on Metal: router dot products (`router_logits`) and top-k selection
// (`router_select`) supporting both SoftmaxTopK (with optional shared-expert gate) and
// SigmoidTopK (with optional KernelRounded or HostRounded selection bias).
//
// Mirrors CUDA's resident/router.cu contracts:
// - `router_logits`: 2 SIMD groups (64 threads) per threadgroup; one SIMD group per (expert, token)
//   dot product over float4 columns. When flag bit 0 (`kLogitsHasShared`) is set, row `n_expert`
//   dots against `w_shared` into `logits[t * logit_stride + n_expert]`.
// - `router_select`: 1 SIMD group (32 threads) per token row, 16 slots per lane (up to 512
//   experts). Supports Softmax or Sigmoid, optional bias (`KernelRounded` or `HostRounded` with
//   `total_cmp` signed-zero tie-break, `floor`, `scale`), optional `shared_gate = sigmoid(lg[n_expert])`,
//   and atomic fault bit `kRouterStatusBit = 1` on non-finite inputs or invalid denominators.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kLogitsHasShared = 1u;
constant constexpr uint kSelectSigmoid = 1u;
constant constexpr uint kSelectBiased = 2u;
constant constexpr uint kSelectHostRounded = 4u;
constant constexpr uint kSelectHasSharedGate = 8u;
constant constexpr int kRouterStatusBit = 1;
constant constexpr uint kPerLane = 16u;

struct RouterLogitsParams {
  uint hidden;
  uint n_expert;
  uint logit_stride;
  uint flags;
  uint m;
};

struct RouterSelectParams {
  uint n_expert;
  uint top_k;
  uint logit_stride;
  uint flags;
  float floor;
  float scale;
};

static inline float warp_sum(float v) {
  for (ushort o = ushort(16); o > 0; o >>= 1u) {
    v += simd_shuffle_xor(v, o);
  }
  return v;
}

static inline float warp_max(float v) {
  for (ushort o = ushort(16); o > 0; o >>= 1u) {
    v = fmax(v, simd_shuffle_xor(v, o));
  }
  return v;
}

static inline bool ranks_before(float a, int ia, float b, int ib, bool host_rounded_biased) {
  if (host_rounded_biased && a == b && signbit(a) != signbit(b)) {
    return !signbit(a);
  }
  return a > b || (a == b && ia < ib);
}

kernel void router_logits(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *w_shared [[buffer(2)]],
                          device float *logits [[buffer(3)]],
                          constant RouterLogitsParams &p [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint warp = tid >> 5u;
  const uint lane = tid & 31u;
  const uint e = tg.x * 2u + warp;
  const uint t = tg.y;
  const bool has_shared = (p.flags & kLogitsHasShared) != 0u;
  if (e > p.n_expert || (e == p.n_expert && !has_shared)) {
    return;
  }
  device const float4 *wr = reinterpret_cast<device const float4 *>(
      e < p.n_expert ? (w + size_t(e) * size_t(p.hidden)) : w_shared);
  device const float4 *xr = reinterpret_cast<device const float4 *>(x + size_t(t) * size_t(p.hidden));
  const uint n4 = p.hidden / 4u;
  float4 acc = float4(0.0f);
  for (uint i = lane; i < n4; i += 32u) {
    acc = fma(wr[i], xr[i], acc);
  }
  const float s = warp_sum((acc.x + acc.y) + (acc.z + acc.w));
  if (lane == 0u) {
    logits[size_t(t) * size_t(p.logit_stride) + size_t(e)] = s;
  }
}

// Tiled FP32 simdgroup_float8x8 router logits GEMM for prefill (m >= 16, hidden % 32 == 0).
// Tile: BM = 32 tokens x BN = 32 rows (experts + optional w_shared) x BK = 32 cols, 128 threads/TG
// (4 simdgroups in 2x2 grid). Cuts router weight DRAM traffic by up to 32x vs per-token matvec.
kernel void router_logits_mma(device const float *x [[buffer(0)]],
                              device const float *w [[buffer(1)]],
                              device const float *w_shared [[buffer(2)]],
                              device float *logits [[buffer(3)]],
                              constant RouterLogitsParams &p [[buffer(4)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint2 gid [[threadgroup_position_in_grid]]) {
  const bool has_shared = (p.flags & kLogitsHasShared) != 0u;
  const uint total_rows = p.n_expert + (has_shared ? 1u : 0u);
  const uint r_base = gid.x * 32u;
  const uint t_base = gid.y * 32u;
  if (r_base >= total_rows || t_base >= p.m) return;

  threadgroup float x_tile[32u * 36u];
  threadgroup float w_tile[32u * 36u];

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
  const bool r_valid = (r_idx < total_rows);
  device const float *x_row = t_valid ? (x + size_t(t_idx) * size_t(p.hidden)) : x;
  device const float *w_row = r_valid
                                  ? (r_idx < p.n_expert ? (w + size_t(r_idx) * size_t(p.hidden))
                                                        : w_shared)
                                  : w;

  for (uint k_base = 0u; k_base < p.hidden; k_base += 32u) {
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
      const float4 w0 = float4(*(device const packed_float4 *)(w_row + k_off));
      const float4 w1 = float4(*(device const packed_float4 *)(w_row + k_off + 4u));
      wdst[0] = w0.x;
      wdst[1] = w0.y;
      wdst[2] = w0.z;
      wdst[3] = w0.w;
      wdst[4] = w1.x;
      wdst[5] = w1.y;
      wdst[6] = w1.z;
      wdst[7] = w1.w;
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

  simdgroup_store(C00, x_tile + (m0 + 0u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C01, x_tile + (m0 + 0u) * 32u + (n0 + 8u), 32u);
  simdgroup_store(C10, x_tile + (m0 + 8u) * 32u + (n0 + 0u), 32u);
  simdgroup_store(C11, x_tile + (m0 + 8u) * 32u + (n0 + 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t_valid) {
    const uint rn0 = sub * 8u;
    device float *out_row = logits + size_t(t_idx) * size_t(p.logit_stride) + size_t(r_base + rn0);
    threadgroup const float *src = x_tile + row_local * 32u + rn0;
    for (uint i = 0u; i < 8u; ++i) {
      if (r_base + rn0 + i < total_rows) {
        out_row[i] = src[i];
      }
    }
  }
}

// Fast register-resident unbiased softmax top-k selection (zero rank[] array, zero stack spill,
// exact slot count NSlots = ceil(n_expert / 32)).
template <uint NSlots>
static inline void router_select_unbiased_softmax(device const float *lg, device int *ids,
                                                  device float *weights, device float *shared_gate,
                                                  device atomic_int *status,
                                                  constant RouterSelectParams &p, uint t,
                                                  uint lane, bool has_shared_gate) {
  float probs[NSlots];
  bool bad = false;
  float mx = -INFINITY;

  for (uint k = 0u; k < NSlots; ++k) {
    const uint e = k * 32u + lane;
    const float v = (e < p.n_expert) ? lg[e] : -INFINITY;
    probs[k] = v;
    bad |= (e < p.n_expert) && !isfinite(v);
    mx = fmax(mx, v);
  }
  mx = warp_max(mx);

  float zsum = 0.0f;
  for (uint k = 0u; k < NSlots; ++k) {
    const uint e = k * 32u + lane;
    const float ev = (e < p.n_expert) ? precise::exp(probs[k] - mx) : 0.0f;
    probs[k] = ev;
    zsum += ev;
  }
  const float z = warp_sum(zsum);

  for (uint k = 0u; k < NSlots; ++k) {
    const uint e = k * 32u + lane;
    probs[k] = (e < p.n_expert) ? precise::divide(probs[k], z) : -1.0f;
  }

  float my_p = 0.0f;
  float sum = 0.0f;
  int my_i = -1;

  for (uint r = 0u; r < p.top_k; ++r) {
    float bp = -2.0f;
    int bi = 0x7fffffff;
    for (uint k = 0u; k < NSlots; ++k) {
      const uint e = k * 32u + lane;
      if (e >= p.n_expert) continue;
      const float cand = probs[k];
      if (cand > bp || (cand == bp && int(e) < bi)) {
        bp = cand;
        bi = int(e);
      }
    }
    for (ushort o = ushort(16); o > 0; o >>= 1u) {
      const float op = simd_shuffle_xor(bp, o);
      const int oi = simd_shuffle_xor(bi, o);
      if (op > bp || (op == bp && oi < bi)) {
        bp = op;
        bi = oi;
      }
    }
    for (uint k = 0u; k < NSlots; ++k) {
      if (bi == int(k * 32u + lane)) {
        probs[k] = -1.0f;
      }
    }
    sum = sum + bp;
    if (lane == r) {
      my_p = bp;
      my_i = bi;
    }
  }

  const float g = has_shared_gate ? lg[p.n_expert] : 0.0f;
  const bool fault = simd_any(bad) || !isfinite(sum) || !isfinite(g) || !isfinite(z) ||
                     z <= 0.0f || sum <= 0.0f;
  if (lane < p.top_k) {
    ids[size_t(t) * size_t(p.top_k) + size_t(lane)] = fault ? -1 : my_i;
    weights[size_t(t) * size_t(p.top_k) + size_t(lane)] =
        fault ? 0.0f : precise::divide(my_p, sum);
  }
  if (lane == 0u) {
    if (has_shared_gate) {
      shared_gate[t] = fault ? 0.0f : precise::divide(1.0f, 1.0f + precise::exp(-g));
    }
    if (fault) {
      atomic_fetch_or_explicit(status, kRouterStatusBit, memory_order_relaxed);
    }
  }
}

kernel void router_select(device const float *logits [[buffer(0)]],
                          device const float *bias [[buffer(1)]],
                          device int *ids [[buffer(2)]],
                          device float *weights [[buffer(3)]],
                          device float *shared_gate [[buffer(4)]],
                          device atomic_int *status [[buffer(5)]],
                          constant RouterSelectParams &p [[buffer(6)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  const uint t = tg;
  const bool is_sigmoid = (p.flags & kSelectSigmoid) != 0u;
  const bool is_biased = (p.flags & kSelectBiased) != 0u;
  const bool is_host_rounded = (p.flags & kSelectHostRounded) != 0u;
  const bool has_shared_gate = (p.flags & kSelectHasSharedGate) != 0u;
  const bool host_rounded_biased = is_biased && is_host_rounded;

  device const float *lg = logits + size_t(t) * size_t(p.logit_stride);

  if (!is_sigmoid && !is_biased) {
    if (p.n_expert <= 64u) {
      router_select_unbiased_softmax<2u>(lg, ids, weights, shared_gate, status, p, t, lane,
                                         has_shared_gate);
      return;
    }
    if (p.n_expert <= 128u) {
      router_select_unbiased_softmax<4u>(lg, ids, weights, shared_gate, status, p, t, lane,
                                         has_shared_gate);
      return;
    }
    if (p.n_expert <= 256u) {
      router_select_unbiased_softmax<8u>(lg, ids, weights, shared_gate, status, p, t, lane,
                                         has_shared_gate);
      return;
    }
  }

  const uint n_slots = (p.n_expert + 31u) >> 5u;
  float probs[kPerLane];
  bool bad = false;
  float mx = -INFINITY;

  for (uint k = 0u; k < n_slots; ++k) {
    const uint e = k * 32u + lane;
    const float v = (e < p.n_expert) ? lg[e] : -INFINITY;
    probs[k] = v;
    bad |= (e < p.n_expert) && !isfinite(v);
    mx = fmax(mx, v);
  }
  mx = warp_max(mx);

  float zsum = 0.0f;
  for (uint k = 0u; k < n_slots; ++k) {
    const uint e = k * 32u + lane;
    if (e >= p.n_expert) {
      probs[k] = 0.0f;
    } else if (is_sigmoid) {
      probs[k] = precise::divide(1.0f, 1.0f + precise::exp(-probs[k]));
    } else {
      probs[k] = precise::exp(probs[k] - mx);
    }
    zsum += probs[k];
  }
  const float z = warp_sum(zsum);

  for (uint k = 0u; k < n_slots; ++k) {
    const uint e = k * 32u + lane;
    probs[k] = (e < p.n_expert) ? (is_sigmoid ? probs[k] : precise::divide(probs[k], z)) : -1.0f;
  }

  float rank[kPerLane];
  if (is_biased) {
    for (uint k = 0u; k < n_slots; ++k) {
      const uint e = k * 32u + lane;
      rank[k] = (e < p.n_expert) ? (probs[k] + bias[e]) : -INFINITY;
      if (is_host_rounded) {
        bad |= (e < p.n_expert) && !isfinite(rank[k]);
      }
    }
  }

  float my_p = 0.0f;
  float sum = 0.0f;
  int my_i = -1;

  for (uint r = 0u; r < p.top_k; ++r) {
    float bp = is_biased ? -INFINITY : -2.0f;
    int bi = 0x7fffffff;
    for (uint k = 0u; k < n_slots; ++k) {
      const uint e = k * 32u + lane;
      if (e >= p.n_expert) continue;
      const float cand = is_biased ? rank[k] : probs[k];
      if (ranks_before(cand, int(e), bp, bi, host_rounded_biased)) {
        bp = cand;
        bi = int(e);
      }
    }
    for (ushort o = ushort(16); o > 0; o >>= 1u) {
      const float op = simd_shuffle_xor(bp, o);
      const int oi = simd_shuffle_xor(bi, o);
      if (ranks_before(op, oi, bp, bi, host_rounded_biased)) {
        bp = op;
        bi = oi;
      }
    }

    float selected = is_biased ? 0.0f : bp;
    for (uint k = 0u; k < n_slots; ++k) {
      if (bi == int(k * 32u + lane)) {
        if (is_biased) {
          rank[k] = -INFINITY;
          selected = probs[k];
        } else {
          probs[k] = -1.0f;
        }
      }
    }
    if (is_biased) {
      selected = simd_shuffle(selected, ushort(bi & 31));
    }
    sum = sum + selected;
    if (lane == r) {
      my_p = selected;
      my_i = bi;
    }
  }

  const float g = has_shared_gate ? lg[p.n_expert] : 0.0f;
  const bool fault = simd_any(bad) || !isfinite(sum) || !isfinite(g) ||
                     (!host_rounded_biased && (!isfinite(z) || z <= 0.0f || sum <= 0.0f));
  const float denom = is_biased ? fmax(sum, p.floor) : sum;

  if (lane < p.top_k) {
    ids[size_t(t) * size_t(p.top_k) + size_t(lane)] = fault ? -1 : my_i;
    const float weight =
        is_biased ? (p.scale * precise::divide(my_p, denom)) : precise::divide(my_p, denom);
    weights[size_t(t) * size_t(p.top_k) + size_t(lane)] = fault ? 0.0f : weight;
  }
  if (lane == 0u) {
    if (has_shared_gate) {
      shared_gate[t] = fault ? 0.0f : precise::divide(1.0f, 1.0f + precise::exp(-g));
    }
    if (fault) {
      atomic_fetch_or_explicit(status, kRouterStatusBit, memory_order_relaxed);
    }
  }
}
