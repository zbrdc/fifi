// Absorbed Multi-Head Latent Attention (MLA) kernels on Metal.
//
// Mirrors CUDA's resident/block_ops.cu ops 7-11:
//   - mla_kv_prep:   cache[pos0 + t] = [ half(rms_norm(kv[:rank], eps) * w) | half(kv[rank:]) ]
//                    (kv[rank:] is strictly NoPE: no RoPE rotation is applied).
//   - mla_q_absorb:  qeff[t][h] = [ wk_b[h] . q_nope | q_rope ]
//   - mla_attn:      split-KV partial softmax attention over half cache; keeps each simdgroup's
//                    query in registers (18 floats/lane) and caches kv[16][576] half + pbuf[8][16]
//                    float = 18,944 bytes (18.5 KiB < 32 KiB Metal threadgroup limit).
//   - mla_reduce:    combines splits preserving ms != -INFINITY || isnan(ls) and NaN propagation.
//   - mla_project:   out[t][h][r] = wv_b[h][r] . mix[t][h]

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kMlaRank = 512u;
constant constexpr uint kMlaRope = 64u;
constant constexpr uint kMlaWidth = kMlaRank + kMlaRope;
constant constexpr uint kMlaGroup = 8u;
constant constexpr uint kMlaTile = 16u;
constant constexpr uint kMlaPartStride = kMlaRank + 4u;
constant constexpr uint kMaxNope = 512u;
constant constexpr uint kMaxProjRank = 1024u;

struct MlaKvPrepParams {
  uint n;
  uint rank;
  uint rope;
  uint pos0;
  float eps;
  uint _pad0;
};

struct MlaQAbsorbParams {
  uint n;
  uint heads;
  uint nope;
  uint rope;
  uint rank;
};

struct MlaAttnParams {
  uint n;
  uint heads;
  uint pos0;
  uint splits;
  uint keys_per_split;
  float scale;
};

struct MlaReduceParams {
  uint n;
  uint heads;
  uint rank;
  uint splits;
};

struct MlaProjectParams {
  uint n;
  uint heads;
  uint rank;
  uint v;
};

// cache[pos0 + t] = [ half(rms_norm(kv[t][:rank], eps) * w) | half(kv[t][rank:]) ] (NoPE tail).
// Grid: [256, n, 1], TG: [256, 1, 1].
kernel void mla_kv_prep(device const float *kv [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device half *cache [[buffer(2)]],
                        constant MlaKvPrepParams &p [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 tg_pos [[threadgroup_position_in_grid]]) {
  const uint t = tg_pos.y;
  if (t >= p.n) return;

  const uint row_w = p.rank + p.rope;
  device const float *row = kv + size_t(t) * size_t(row_w);
  float ss = 0.0f;
  for (uint i = tid; i < p.rank; i += 256u) {
    const float val = row[i];
    ss = fma(val, val, ss);
  }
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  ss = simd_sum(ss);
  threadgroup float scratch[8];
  if (lane == 0u) {
    scratch[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    total += scratch[s];
  }
  const float inv_rms = precise::divide(1.0f, precise::sqrt(precise::divide(total, float(p.rank)) + p.eps));
  device half *dst = cache + size_t(p.pos0 + t) * size_t(row_w);
  for (uint i = tid; i < p.rank; i += 256u) {
    dst[i] = half(row[i] * inv_rms * w[i]);
  }
  for (uint i = tid; i < p.rope; i += 256u) {
    dst[p.rank + i] = half(row[p.rank + i]);
  }
}

// qeff[t][h] = [ wk_b[h] . q_nope[t][h] | q_rope[t][h] ].
// Grid: [128, n, heads], TG: [128, 1, 1].
kernel void mla_q_absorb(device const float *qb [[buffer(0)]],
                         device const float *wk_b [[buffer(1)]],
                         device float *qeff [[buffer(2)]],
                         constant MlaQAbsorbParams &p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint t = tg_pos.y;
  const uint h = tg_pos.z;
  if (t >= p.n || h >= p.heads) return;

  threadgroup float qn[kMaxNope];
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  device const float *qrow = qb + (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.nope + p.rope);
  device float *dst = qeff + (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.rank + p.rope);
  for (uint i = tid; i < p.nope; i += 128u) {
    qn[i] = qrow[i];
  }
  for (uint i = tid; i < p.rope; i += 128u) {
    dst[p.rank + i] = qrow[p.nope + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float *wh = wk_b + size_t(h) * size_t(p.rank) * size_t(p.nope);
  for (uint c = sg; c < p.rank; c += 4u) {
    float acc = 0.0f;
    device const float *wrow = wh + size_t(c) * size_t(p.nope);
    for (uint i = lane; i < p.nope; i += 32u) {
      acc = fma(wrow[i], qn[i], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      dst[c] = acc;
    }
  }
}

// Partial softmax attention for one (head group g, token t, key split sp).
// Grid: [256 * (heads / 8), n, splits], TG: [256, 1, 1].
// Threadgroup memory: kv[16][576] half (18,432 B) + pbuf[8][16] float (512 B) = 18,944 B.
kernel void mla_attn(device const float *qeff [[buffer(0)]],
                     device const half *cache [[buffer(1)]],
                     device float *part [[buffer(2)]],
                     constant MlaAttnParams &p [[buffer(3)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint g = tg_pos.x;
  const uint t = tg_pos.y;
  const uint sp = tg_pos.z;
  const uint groups = p.heads / kMlaGroup;
  if (g >= groups || t >= p.n || sp >= p.splits) return;

  threadgroup half2 kv_h2[kMlaTile][kMlaWidth / 2u];
  threadgroup float pbuf[kMlaGroup][kMlaTile];
  threadgroup half *kv = reinterpret_cast<threadgroup half *>(kv_h2);

  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  const uint visible = p.pos0 + t + 1u;
  const uint lo = sp * p.keys_per_split;
  const uint hi = min(lo + p.keys_per_split, visible);

  device const float *qsrc =
      qeff + (size_t(t) * size_t(p.heads) + size_t(g) * kMlaGroup + size_t(sg)) * kMlaWidth;
  float qh[18];
  for (uint k = 0u; k < 18u; ++k) {
    qh[k] = qsrc[lane + k * 32u];
  }

  float m = -INFINITY;
  float l = 0.0f;
  float acc[16];
  for (uint i = 0u; i < 16u; ++i) {
    acc[i] = 0.0f;
  }

  // lo, hi, and kMlaTile depend only on tg_pos and constant params, so loop trips are TG-uniform.
  for (uint base = lo; base < hi; base += kMlaTile) {
    const uint cnt = min(kMlaTile, hi - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_h2 = cnt * (kMlaWidth / 2u);
    for (uint idx = tid; idx < total_h2; idx += 256u) {
      const uint r = idx / (kMlaWidth / 2u);
      const uint w2 = idx % (kMlaWidth / 2u);
      kv_h2[r][w2] =
          reinterpret_cast<device const half2 *>(cache + size_t(base + r) * kMlaWidth)[w2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = -INFINITY;
    for (uint pp = 0u; pp < cnt; ++pp) {
      threadgroup const half *kr = kv + pp * kMlaWidth;
      float dot_part = 0.0f;
      for (uint k = 0u; k < 18u; ++k) {
        dot_part = fma(qh[k], float(kr[lane + k * 32u]), dot_part);
      }
      const float sc_pp = simd_sum(dot_part) * p.scale;
      if (lane == pp) {
        sc = sc_pp;
      }
    }

    const float mt = simd_max(sc);
    const float mnew = max(m, mt);
    const float corr = (m == -INFINITY) ? 0.0f : precise::exp(m - mnew);
    const float prob = (lane < cnt) ? precise::exp(sc - mnew) : 0.0f;
    l = l * corr + simd_sum(prob);
    m = mnew;
    if (lane < kMlaTile) {
      pbuf[sg][lane] = prob;
    }
    for (uint i = 0u; i < 16u; ++i) {
      acc[i] *= corr;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pp = 0u; pp < cnt; ++pp) {
      const float pw = pbuf[sg][pp];
      threadgroup const half *lat = kv + pp * kMlaWidth;
      for (uint i = 0u; i < 16u; ++i) {
        acc[i] = fma(pw, float(lat[lane + i * 32u]), acc[i]);
      }
    }
  }

  device float *dst =
      part + ((((size_t(t) * size_t(groups) + size_t(g)) * size_t(p.splits) + size_t(sp)) *
               kMlaGroup + size_t(sg)) *
              kMlaPartStride);
  for (uint i = 0u; i < 16u; ++i) {
    dst[lane + i * 32u] = acc[i];
  }
  if (lane == 0u) {
    dst[kMlaRank] = m;
    dst[kMlaRank + 1u] = l;
  }
}

// Combines split partials into attended latent rows mix[t][h][0..512].
// Preserves CUDA's empty-split guard (ms != -INFINITY || isnan(ls)) and propagates NaN.
// Grid: [128, n, heads], TG: [128, 1, 1].
kernel void mla_reduce(device const float *part [[buffer(0)]],
                       device float *mix [[buffer(1)]],
                       constant MlaReduceParams &p [[buffer(2)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint t = tg_pos.y;
  const uint h = tg_pos.z;
  if (t >= p.n || h >= p.heads) return;

  const uint groups = p.heads / kMlaGroup;
  const uint g = h / kMlaGroup;
  const uint hh = h % kMlaGroup;
  const size_t split_stride = size_t(kMlaGroup) * kMlaPartStride;
  device const float *base =
      part + ((size_t(t) * size_t(groups) + size_t(g)) * size_t(p.splits)) * split_stride +
      size_t(hh) * kMlaPartStride;

  float mx = -INFINITY;
  for (uint s = 0u; s < p.splits; ++s) {
    const float ms = base[size_t(s) * split_stride + kMlaRank];
    mx = (isnan(mx) || isnan(ms)) ? NAN : max(mx, ms);
  }
  float total = 0.0f;
  for (uint s = 0u; s < p.splits; ++s) {
    const float ms = base[size_t(s) * split_stride + kMlaRank];
    const float ls = base[size_t(s) * split_stride + kMlaRank + 1u];
    if (ms != -INFINITY || isnan(ls)) {
      total += ls * precise::exp(ms - mx);
    }
  }
  for (uint c = tid; c < kMlaRank; c += 128u) {
    float acc = 0.0f;
    for (uint s = 0u; s < p.splits; ++s) {
      const float ms = base[size_t(s) * split_stride + kMlaRank];
      const float ls = base[size_t(s) * split_stride + kMlaRank + 1u];
      if (ms != -INFINITY || isnan(ls)) {
        acc += base[size_t(s) * split_stride + c] * precise::exp(ms - mx);
      }
    }
    mix[(size_t(t) * size_t(p.heads) + size_t(h)) * kMlaRank + c] = precise::divide(acc, total);
  }
}

// out[t][h][r] = wv_b[h][r] . mix[t][h].
// Grid: [128, n, heads], TG: [128, 1, 1].
kernel void mla_project(device const float *mix [[buffer(0)]],
                        device const float *wv_b [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant MlaProjectParams &p [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint t = tg_pos.y;
  const uint h = tg_pos.z;
  if (t >= p.n || h >= p.heads) return;

  threadgroup float mx[kMaxProjRank];
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  device const float *m_row = mix + (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.rank);
  for (uint i = tid; i < p.rank; i += 128u) {
    mx[i] = m_row[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float *wh = wv_b + size_t(h) * size_t(p.v) * size_t(p.rank);
  device float *dst = out + (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.v);
  for (uint r = sg; r < p.v; r += 4u) {
    float acc = 0.0f;
    device const float *wrow = wh + size_t(r) * size_t(p.rank);
    for (uint c = lane; c < p.rank; c += 32u) {
      acc = fma(wrow[c], mx[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      dst[r] = acc;
    }
  }
}
