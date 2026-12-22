// Resident tail-reduction kernels for Apple Silicon Metal, matching the CUDA adapter's exact
// binary output contracts so host scoring and sampling remain shared across CUDA and Metal:
// - argmax_f32: 8-byte pair { uint best_id; uint status; } (status value 2 = bit 1 = non-finite, matching CUDA step_params.rs; 0 = OK).
// - shortlist_stage1_f32 / shortlist_stage2_f32 (parameterized by p.masked): 176-byte record { 20 * (float logit, uint id); uint bad; uint pad[3]; }.
// - shortlist_mass_f32 (parameterized by p.masked): 8 double-single (float hi, float lo) partials (64 bytes, widened to f64 on host rather than CUDA's f64[8]).
// - row_score_batch_f32: 60-byte RowScore per row matching kernels/cuda/resident/top_logits.rs.
// All reductions check is_nonfinite before applying any grammar bitmask so masked-out poison fails closed identically to the host sampler.
//
// Threadgroup memory budgets (verified via math-ledger, vs 32,768 B default limit):
// - shortlist stage 1 (128 threads, K=20): 128 * 20 * 8 + 128 * 4 = 20,992 B (11,776 B headroom).
// - shortlist stage 2 (64 threads, K=20):   64 * 20 * 8 +  64 * 4 = 10,496 B (22,272 B headroom).
// - row_score_batch (256 threads, K=5):    256 *  5 * 8 + 7 * 8 * 4 = 10,464 B (22,304 B headroom).
//
// Uses explicit IEEE bit checks for NaN/Inf and Knuth TwoSum double-single accumulation because
// Metal GPU shaders do not provide native IEEE double.

#include <metal_stdlib>
using namespace metal;

constant uint SHORTLIST_K = 20u;
constant uint SHORTLIST_GROUPS = 64u;
constant uint SHORTLIST_STAGE1_THREADS = 128u;
constant uint ARGMAX_GROUPS = 64u;
constant uint ARGMAX_THREADS = 256u;
constant uint SCORE_THREADS = 256u;
constant uint SCORE_TOP = 5u;
constant uint EMPTY_ID = 0xffffffffu;

static inline bool is_nonfinite(float v) {
  return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
}

static inline bool is_neg_inf(float v) {
  return as_type<uint>(v) == 0xff800000u;
}

static inline bool is_nan_or_pos_inf(float v) {
  return is_nonfinite(v) && !is_neg_inf(v);
}

static inline bool better_pair(float va, uint ia, float vb, uint ib) {
  if (ib == EMPTY_ID) return ia != EMPTY_ID;
  if (ia == EMPTY_ID) return false;
  return (va > vb) || (va == vb && ia < ib);
}

struct Ds {
  float hi;
  float lo;
};

static inline Ds ds_add(Ds a, Ds b) {
  float s = a.hi + b.hi;
  float bb = s - a.hi;
  float e = (a.hi - (s - bb)) + (b.hi - bb);
  float t = e + (a.lo + b.lo);
  float hi = s + t;
  float lo = t - (hi - s);
  return {hi, lo};
}

static inline Ds ds_add_f(Ds a, float b) {
  float s = a.hi + b;
  float bb = s - a.hi;
  float e = (a.hi - (s - bb)) + (b - bb);
  float t = e + a.lo;
  float hi = s + t;
  float lo = t - (hi - s);
  return {hi, lo};
}

static inline Ds ds_mul_f(Ds a, float b) {
  float p = a.hi * b;
  float err = fma(a.hi, b, -p);
  float t = fma(a.lo, b, err);
  float hi = p + t;
  float lo = t - (hi - p);
  return {hi, lo};
}

// Matches softcap.metal (cap_tanh): preserves NaN, +Inf, -Inf, +0.0f, and -0.0f.
static inline float cap_tanh_series(float t) {
  const float u = t * t;
  float p = 0.00359212804f;
  p = -0.00886323553f + u * p;
  p = 0.0218694885f + u * p;
  p = -0.0539682540f + u * p;
  p = 0.133333333f + u * p;
  p = -0.333333333f + u * p;
  return t * (1.0f + u * p);
}

static inline float apply_softcap(float v, float cap) {
  if (cap <= 0.0f || is_nonfinite(v) || v == 0.0f) return v;
  const float t = v / cap;
  const float a = fabs(t);
  float th;
  if (a >= 10.0f) {
    th = copysign(1.0f, t);
  } else if (a < 0.5f) {
    th = cap_tanh_series(t);
  } else {
    const float e = exp(2.0f * t);
    th = (e - 1.0f) / (e + 1.0f);
  }
  return cap * th;
}

// At d = -50, 248320 * 50 * exp(-50) ~= 2.39e-15 < 2^-48 ~= 3.55e-15 (double-single floor).
constant float EXP_CUTOFF = -50.0f;

static inline bool bit_allowed(const device uint *mask, uint id) {
  return (mask[id >> 5u] & (1u << (id & 31u))) != 0u;
}

// ------------------------------------------------------------------ logit_mask

struct MaskParams {
  uint n;
};

kernel void logit_mask_f32(device float *logits [[buffer(0)]],
                           const device uint *bitmask [[buffer(1)]],
                           constant MaskParams &p [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
  if (gid >= p.n) return;
  if (!bit_allowed(bitmask, gid)) {
    logits[gid] = -INFINITY;
  }
}

// ------------------------------------------------------------------ argmax (2-stage)

struct ArgmaxParams {
  uint n;
};

struct ArgmaxPart {
  float val;
  uint id;
  uint bad;
  uint pad;
};

kernel void argmax_stage1_f32(const device float *logits [[buffer(0)]],
                              device ArgmaxPart *parts [[buffer(1)]],
                              constant ArgmaxParams &p [[buffer(2)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint gid [[threadgroup_position_in_grid]]) {
  float best_v = -INFINITY;
  uint best_i = EMPTY_ID;
  uint bad = 0u;
  uint stride = ARGMAX_GROUPS * ARGMAX_THREADS;
  for (uint idx = gid * ARGMAX_THREADS + tid; idx < p.n; idx += stride) {
    float v = logits[idx];
    if (is_nonfinite(v)) {
      bad = 1u;
    } else if (better_pair(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  threadgroup float s_v[ARGMAX_THREADS];
  threadgroup uint s_i[ARGMAX_THREADS];
  threadgroup uint s_b[ARGMAX_THREADS];
  s_v[tid] = best_v;
  s_i[tid] = best_i;
  s_b[tid] = bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = ARGMAX_THREADS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      if (better_pair(s_v[tid + step], s_i[tid + step], s_v[tid], s_i[tid])) {
        s_v[tid] = s_v[tid + step];
        s_i[tid] = s_i[tid + step];
      }
      s_b[tid] |= s_b[tid + step];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    parts[gid] = {s_v[0], s_i[0], s_b[0], 0u};
  }
}

kernel void argmax_stage2_f32(const device ArgmaxPart *parts [[buffer(0)]],
                              device uint *out_pair [[buffer(1)]],
                              constant uint &pad [[buffer(2)]],
                              uint tid [[thread_position_in_threadgroup]]) {
  (void)pad;
  ArgmaxPart mine = parts[tid];
  threadgroup float s_v[ARGMAX_GROUPS];
  threadgroup uint s_i[ARGMAX_GROUPS];
  threadgroup uint s_b[ARGMAX_GROUPS];
  s_v[tid] = mine.val;
  s_i[tid] = mine.id;
  s_b[tid] = mine.bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = ARGMAX_GROUPS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      if (better_pair(s_v[tid + step], s_i[tid + step], s_v[tid], s_i[tid])) {
        s_v[tid] = s_v[tid + step];
        s_i[tid] = s_i[tid + step];
      }
      s_b[tid] |= s_b[tid + step];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_pair[0] = (s_b[0] != 0u || s_i[0] == EMPTY_ID) ? 0u : s_i[0];
    out_pair[1] = (s_b[0] != 0u || s_i[0] == EMPTY_ID) ? 2u : 0u;
  }
}

// ------------------------------------------------------------------ shortlist (2-stage, K=20)

struct ShortlistParams {
  uint n;
  uint masked;
};

struct ShortlistEntry {
  float val;
  uint id;
};

struct ShortlistRecord {
  ShortlistEntry entries[SHORTLIST_K];
  uint bad;
  uint pad0;
  uint pad1;
  uint pad2;
};

static inline void insert_topk(thread float *vals, thread uint *ids, float v, uint id, uint k) {
  if (!better_pair(v, id, vals[k - 1u], ids[k - 1u])) return;
  uint pos = k - 1u;
  while (pos > 0u && better_pair(v, id, vals[pos - 1u], ids[pos - 1u])) {
    vals[pos] = vals[pos - 1u];
    ids[pos] = ids[pos - 1u];
    pos--;
  }
  vals[pos] = v;
  ids[pos] = id;
}

template <uint K>
static inline void merge_topk(threadgroup float *dst_v,
                              threadgroup uint *dst_i,
                              const threadgroup float *src_v,
                              const threadgroup uint *src_i) {
  float ov[K];
  uint oi[K];
  uint a = 0u;
  uint b = 0u;
  for (uint m = 0u; m < K; m++) {
    bool take_a = (a < K) && (b >= K || better_pair(dst_v[a], dst_i[a], src_v[b], src_i[b]));
    if (take_a) {
      ov[m] = dst_v[a];
      oi[m] = dst_i[a];
      a++;
    } else {
      ov[m] = src_v[b];
      oi[m] = src_i[b];
      b++;
    }
  }
  for (uint m = 0u; m < K; m++) {
    dst_v[m] = ov[m];
    dst_i[m] = oi[m];
  }
}

kernel void shortlist_stage1_f32(const device float *logits [[buffer(0)]],
                                 const device uint *bitmask [[buffer(1)]],
                                 device ShortlistRecord *parts [[buffer(2)]],
                                 constant ShortlistParams &p [[buffer(3)]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint gid [[threadgroup_position_in_grid]]) {
  float vals[SHORTLIST_K];
  uint ids[SHORTLIST_K];
  for (uint k = 0u; k < SHORTLIST_K; k++) {
    vals[k] = -INFINITY;
    ids[k] = EMPTY_ID;
  }
  uint bad = 0u;
  uint stride = SHORTLIST_GROUPS * SHORTLIST_STAGE1_THREADS;
  for (uint idx = gid * SHORTLIST_STAGE1_THREADS + tid; idx < p.n; idx += stride) {
    float v = logits[idx];
    if (is_nonfinite(v)) {
      bad = 1u;
    } else if (p.masked == 0u || bit_allowed(bitmask, idx)) {
      insert_topk(vals, ids, v, idx, SHORTLIST_K);
    }
  }
  threadgroup float s_v[SHORTLIST_STAGE1_THREADS * SHORTLIST_K];
  threadgroup uint s_i[SHORTLIST_STAGE1_THREADS * SHORTLIST_K];
  threadgroup uint s_b[SHORTLIST_STAGE1_THREADS];
  uint base = tid * SHORTLIST_K;
  for (uint k = 0u; k < SHORTLIST_K; k++) {
    s_v[base + k] = vals[k];
    s_i[base + k] = ids[k];
  }
  s_b[tid] = bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = SHORTLIST_STAGE1_THREADS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      merge_topk<SHORTLIST_K>(&s_v[tid * SHORTLIST_K],
                              &s_i[tid * SHORTLIST_K],
                              &s_v[(tid + step) * SHORTLIST_K],
                              &s_i[(tid + step) * SHORTLIST_K]);
      s_b[tid] |= s_b[tid + step];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    for (uint k = 0u; k < SHORTLIST_K; k++) {
      parts[gid].entries[k] = {s_v[k], s_i[k]};
    }
    parts[gid].bad = s_b[0];
    parts[gid].pad0 = 0u;
    parts[gid].pad1 = 0u;
    parts[gid].pad2 = 0u;
  }
}

kernel void shortlist_stage2_f32(const device ShortlistRecord *parts [[buffer(0)]],
                                 device ShortlistRecord *out [[buffer(1)]],
                                 constant uint &pad [[buffer(2)]],
                                 uint tid [[thread_position_in_threadgroup]]) {
  (void)pad;
  threadgroup float s_v[SHORTLIST_GROUPS * SHORTLIST_K];
  threadgroup uint s_i[SHORTLIST_GROUPS * SHORTLIST_K];
  threadgroup uint s_b[SHORTLIST_GROUPS];
  uint base = tid * SHORTLIST_K;
  for (uint k = 0u; k < SHORTLIST_K; k++) {
    s_v[base + k] = parts[tid].entries[k].val;
    s_i[base + k] = parts[tid].entries[k].id;
  }
  s_b[tid] = parts[tid].bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = SHORTLIST_GROUPS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      merge_topk<SHORTLIST_K>(&s_v[tid * SHORTLIST_K],
                              &s_i[tid * SHORTLIST_K],
                              &s_v[(tid + step) * SHORTLIST_K],
                              &s_i[(tid + step) * SHORTLIST_K]);
      s_b[tid] |= s_b[tid + step];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    for (uint k = 0u; k < SHORTLIST_K; k++) {
      out[0].entries[k] = {s_v[k], s_i[k]};
    }
    out[0].bad = s_b[0];
    out[0].pad0 = 0u;
    out[0].pad1 = 0u;
    out[0].pad2 = 0u;
  }
}

// ------------------------------------------------------------------ shortlist_mass (8 DS partials)

struct MassParams {
  uint n;
  uint masked;
  float inv_temp;
};

kernel void shortlist_mass_f32(const device float *logits [[buffer(0)]],
                               const device uint *bitmask [[buffer(1)]],
                               const device ShortlistRecord *shortlist [[buffer(2)]],
                               device Ds *out_parts [[buffer(3)]],
                               constant MassParams &p [[buffer(4)]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint gid [[threadgroup_position_in_grid]]) {
  float max_v = shortlist[0].entries[0].val;
  uint bad = shortlist[0].bad;
  Ds acc = {0.0f, 0.0f};
  if (bad == 0u && shortlist[0].entries[0].id != EMPTY_ID) {
    uint stride = 8u * ARGMAX_THREADS;
    for (uint idx = gid * ARGMAX_THREADS + tid; idx < p.n; idx += stride) {
      float v = logits[idx];
      if (!is_nonfinite(v) && (p.masked == 0u || bit_allowed(bitmask, idx))) {
        float d = (v - max_v) * p.inv_temp;
        if (d >= EXP_CUTOFF) {
          acc = ds_add_f(acc, exp(d));
        }
      }
    }
  }
  threadgroup float s_hi[ARGMAX_THREADS];
  threadgroup float s_lo[ARGMAX_THREADS];
  s_hi[tid] = acc.hi;
  s_lo[tid] = acc.lo;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = ARGMAX_THREADS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      Ds sum = ds_add({s_hi[tid], s_lo[tid]}, {s_hi[tid + step], s_lo[tid + step]});
      s_hi[tid] = sum.hi;
      s_lo[tid] = sum.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_parts[gid] = {s_hi[0], s_lo[0]};
  }
}

// ------------------------------------------------------------------ row_score_batch (60 B / row)

struct RowScoreParams {
  uint n;
  uint ld;
  uint count;
  float softcap;
};

static inline void online_rescale(thread float &m, thread Ds &z, thread Ds &ed,
                                  thread uint &valid, float new_m) {
  if (valid == 0u) {
    m = new_m;
    z = {0.0f, 0.0f};
    ed = {0.0f, 0.0f};
    return;
  }
  float d = m - new_m;
  m = new_m;
  if (d < EXP_CUTOFF) {
    z = {0.0f, 0.0f};
    ed = {0.0f, 0.0f};
    return;
  }
  float a = exp(d);
  Ds shifted = ds_add(ed, ds_mul_f(z, d));
  z = ds_mul_f(z, a);
  ed = ds_mul_f(shifted, a);
}

static inline void online_push_valid(float v, uint idx, thread float &m, thread Ds &z,
                                     thread Ds &ed, thread uint &valid,
                                     thread float *vals, thread uint *ids) {
  insert_topk(vals, ids, v, idx, SCORE_TOP);
  if (valid == 0u) {
    m = v;
    z = {1.0f, 0.0f};
    ed = {0.0f, 0.0f};
    valid = 1u;
    return;
  }
  if (v > m) {
    online_rescale(m, z, ed, valid, v);
    z = ds_add_f(z, 1.0f);
  } else {
    float d = v - m;
    if (d >= EXP_CUTOFF) {
      float e = exp(d);
      z = ds_add_f(z, e);
      ed = ds_add_f(ed, e * d);
    }
  }
  valid++;
}

static inline void online_merge(thread float &m_a, thread Ds &z_a, thread Ds &ed_a,
                                thread uint &v_a, float m_b, Ds z_b, Ds ed_b, uint v_b) {
  if (v_b == 0u) return;
  if (v_a == 0u) {
    m_a = m_b;
    z_a = z_b;
    ed_a = ed_b;
    v_a = v_b;
    return;
  }
  if (m_b > m_a) {
    float tm = m_a; m_a = m_b; m_b = tm;
    Ds tz = z_a; z_a = z_b; z_b = tz;
    Ds te = ed_a; ed_a = ed_b; ed_b = te;
  }
  float d = m_b - m_a;
  v_a += v_b;
  if (d < EXP_CUTOFF) return;
  if (d == 0.0f) {
    z_a = ds_add(z_a, z_b);
    ed_a = ds_add(ed_a, ed_b);
    return;
  }
  float e = exp(d);
  Ds sb = ds_add(ed_b, ds_mul_f(z_b, d));
  z_a = ds_add(z_a, ds_mul_f(z_b, e));
  ed_a = ds_add(ed_a, ds_mul_f(sb, e));
}

kernel void row_score_batch_f32(const device float *rows [[buffer(0)]],
                                const device uint *selected [[buffer(1)]],
                                device uint *out_words [[buffer(2)]],
                                constant RowScoreParams &p [[buffer(3)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint r [[threadgroup_position_in_grid]]) {
  if (r >= p.count) return;
  const device float *row = rows + (size_t)r * (size_t)p.ld;
  const float cap = p.softcap;
  const bool do_cap = cap > 0.0f;
  uint sel = selected[r];
  float vals[SCORE_TOP];
  uint ids[SCORE_TOP];
  for (uint k = 0u; k < SCORE_TOP; k++) {
    vals[k] = -INFINITY;
    ids[k] = EMPTY_ID;
  }
  uint bad = 0u;
  uint valid = 0u;
  float m_loc = -INFINITY;
  Ds z = {0.0f, 0.0f};
  Ds ed = {0.0f, 0.0f};

  uint tail_start = 0u;
  if ((((ulong)row) & 15ul) == 0ul) {
    uint n4 = p.n >> 2u;
    const device float4 *row4 = (const device float4 *)row;
    for (uint i4 = tid; i4 < n4; i4 += SCORE_THREADS) {
      float4 v4 = row4[i4];
      if (do_cap) {
        v4.x = apply_softcap(v4.x, cap);
        v4.y = apply_softcap(v4.y, cap);
        v4.z = apply_softcap(v4.z, cap);
        v4.w = apply_softcap(v4.w, cap);
      }
      uint b0 = i4 << 2u;
      bool bad0 = is_nan_or_pos_inf(v4.x);
      bool bad1 = is_nan_or_pos_inf(v4.y);
      bool bad2 = is_nan_or_pos_inf(v4.z);
      bool bad3 = is_nan_or_pos_inf(v4.w);
      if (bad0 || bad1 || bad2 || bad3) {
        bad = 1u;
        continue;
      }
      bool ok0 = !is_neg_inf(v4.x);
      bool ok1 = !is_neg_inf(v4.y);
      bool ok2 = !is_neg_inf(v4.z);
      bool ok3 = !is_neg_inf(v4.w);
      if (ok0 && ok1 && ok2 && ok3) {
        float m4 = max(max(v4.x, v4.y), max(v4.z, v4.w));
        if (valid == 0u || m4 > m_loc) {
          online_rescale(m_loc, z, ed, valid, m4);
        }
        insert_topk(vals, ids, v4.x, b0, SCORE_TOP);
        insert_topk(vals, ids, v4.y, b0 + 1u, SCORE_TOP);
        insert_topk(vals, ids, v4.z, b0 + 2u, SCORE_TOP);
        insert_topk(vals, ids, v4.w, b0 + 3u, SCORE_TOP);
        float d0 = v4.x - m_loc;
        float d1 = v4.y - m_loc;
        float d2 = v4.z - m_loc;
        float d3 = v4.w - m_loc;
        if (d0 >= EXP_CUTOFF) { float e = (d0 == 0.0f) ? 1.0f : exp(d0); z = ds_add_f(z, e); ed = ds_add_f(ed, e * d0); }
        if (d1 >= EXP_CUTOFF) { float e = (d1 == 0.0f) ? 1.0f : exp(d1); z = ds_add_f(z, e); ed = ds_add_f(ed, e * d1); }
        if (d2 >= EXP_CUTOFF) { float e = (d2 == 0.0f) ? 1.0f : exp(d2); z = ds_add_f(z, e); ed = ds_add_f(ed, e * d2); }
        if (d3 >= EXP_CUTOFF) { float e = (d3 == 0.0f) ? 1.0f : exp(d3); z = ds_add_f(z, e); ed = ds_add_f(ed, e * d3); }
        valid += 4u;
      } else {
        if (ok0) online_push_valid(v4.x, b0, m_loc, z, ed, valid, vals, ids);
        if (ok1) online_push_valid(v4.y, b0 + 1u, m_loc, z, ed, valid, vals, ids);
        if (ok2) online_push_valid(v4.z, b0 + 2u, m_loc, z, ed, valid, vals, ids);
        if (ok3) online_push_valid(v4.w, b0 + 3u, m_loc, z, ed, valid, vals, ids);
      }
    }
    tail_start = n4 << 2u;
  }
  for (uint idx = tail_start + tid; idx < p.n; idx += SCORE_THREADS) {
    float v = do_cap ? apply_softcap(row[idx], cap) : row[idx];
    if (is_nan_or_pos_inf(v)) {
      bad = 1u;
    } else if (!is_neg_inf(v)) {
      online_push_valid(v, idx, m_loc, z, ed, valid, vals, ids);
    }
  }

  // First reduce (m, z, ed, bad, valid) inside each 32-lane simdgroup with zero shared traffic.
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  for (uint offset = 16u; offset > 0u; offset >>= 1u) {
    float om = simd_shuffle_down(m_loc, ushort(offset));
    float oz_hi = simd_shuffle_down(z.hi, ushort(offset));
    float oz_lo = simd_shuffle_down(z.lo, ushort(offset));
    float oed_hi = simd_shuffle_down(ed.hi, ushort(offset));
    float oed_lo = simd_shuffle_down(ed.lo, ushort(offset));
    uint ob = simd_shuffle_down(bad, ushort(offset));
    uint oc = simd_shuffle_down(valid, ushort(offset));
    if (lane < offset) {
      bad |= ob;
      online_merge(m_loc, z, ed, valid, om, {oz_hi, oz_lo}, {oed_hi, oed_lo}, oc);
    }
  }

  threadgroup float s_v[SCORE_THREADS * SCORE_TOP];
  threadgroup uint s_i[SCORE_THREADS * SCORE_TOP];
  threadgroup float sg_m[8];
  threadgroup float sg_z_hi[8];
  threadgroup float sg_z_lo[8];
  threadgroup float sg_ed_hi[8];
  threadgroup float sg_ed_lo[8];
  threadgroup uint sg_b[8];
  threadgroup uint sg_c[8];
  uint base = tid * SCORE_TOP;
  for (uint k = 0u; k < SCORE_TOP; k++) {
    s_v[base + k] = vals[k];
    s_i[base + k] = ids[k];
  }
  if (lane == 0u) {
    sg_m[sg] = m_loc;
    sg_z_hi[sg] = z.hi;
    sg_z_lo[sg] = z.lo;
    sg_ed_hi[sg] = ed.hi;
    sg_ed_lo[sg] = ed.lo;
    sg_b[sg] = bad;
    sg_c[sg] = valid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = SCORE_THREADS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      merge_topk<SCORE_TOP>(&s_v[tid * SCORE_TOP],
                            &s_i[tid * SCORE_TOP],
                            &s_v[(tid + step) * SCORE_TOP],
                            &s_i[(tid + step) * SCORE_TOP]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    uint row_bad = sg_b[0];
    uint row_valid = sg_c[0];
    float max_v = sg_m[0];
    Ds rz = {sg_z_hi[0], sg_z_lo[0]};
    Ds red = {sg_ed_hi[0], sg_ed_lo[0]};
    for (uint g = 1u; g < 8u; g++) {
      row_bad |= sg_b[g];
      online_merge(max_v, rz, red, row_valid,
                   sg_m[g], {sg_z_hi[g], sg_z_lo[g]}, {sg_ed_hi[g], sg_ed_lo[g]}, sg_c[g]);
    }
    float sel_v = (sel < p.n) ? (do_cap ? apply_softcap(row[sel], cap) : row[sel]) : -INFINITY;
    uint status = 0u;
    if (row_bad != 0u) {
      status = 1u;
    } else if (row_valid < 2u) {
      status = 2u;
    } else if (sel >= p.n) {
      status = 3u;
    } else if (is_neg_inf(sel_v)) {
      status = 4u;
    }
    device uint *dst = out_words + (size_t)r * 15u;
    if (status != 0u) {
      for (uint w = 0u; w < 14u; w++) dst[w] = 0u;
      dst[14] = status;
      return;
    }
    uint top_len = min(row_valid, min(p.n, SCORE_TOP));
    float z_sum = rz.hi;
    float log_z = log(z_sum) + (rz.lo / z_sum);
    float ed_sum = red.hi + red.lo;
    float entropy = log_z - (ed_sum / (rz.hi + rz.lo));
    if (entropy < 0.0f) entropy = 0.0f;
    float sel_lp = (sel_v - max_v) - log_z;
    for (uint k = 0u; k < SCORE_TOP; k++) {
      dst[k] = (k < top_len) ? s_i[k] : 0u;
      dst[5u + k] = (k < top_len) ? as_type<uint>((s_v[k] - max_v) - log_z) : 0u;
    }
    dst[10] = as_type<uint>(sel_lp);
    dst[11] = as_type<uint>(entropy);
    dst[12] = as_type<uint>(max_v - sel_v);
    dst[13] = top_len;
    dst[14] = 0u;
  }
}
