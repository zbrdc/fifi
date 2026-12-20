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
// - row_score_batch (256 threads, K=5):    256 *  5 * 8 + 256 * 2 * 4 = 12,288 B (20,480 B headroom).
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

static inline void merge_topk(threadgroup float *dst_v,
                              threadgroup uint *dst_i,
                              const threadgroup float *src_v,
                              const threadgroup uint *src_i,
                              uint k) {
  float ov[20];
  uint oi[20];
  uint a = 0u;
  uint b = 0u;
  for (uint m = 0u; m < k; m++) {
    bool take_a = (a < k) && (b >= k || better_pair(dst_v[a], dst_i[a], src_v[b], src_i[b]));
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
  for (uint m = 0u; m < k; m++) {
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
      merge_topk(&s_v[tid * SHORTLIST_K],
                 &s_i[tid * SHORTLIST_K],
                 &s_v[(tid + step) * SHORTLIST_K],
                 &s_i[(tid + step) * SHORTLIST_K],
                 SHORTLIST_K);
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
      merge_topk(&s_v[tid * SHORTLIST_K],
                 &s_i[tid * SHORTLIST_K],
                 &s_v[(tid + step) * SHORTLIST_K],
                 &s_i[(tid + step) * SHORTLIST_K],
                 SHORTLIST_K);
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
        acc = ds_add_f(acc, exp((v - max_v) * p.inv_temp));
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
};

kernel void row_score_batch_f32(const device float *rows [[buffer(0)]],
                                const device uint *selected [[buffer(1)]],
                                device uint *out_words [[buffer(2)]],
                                constant RowScoreParams &p [[buffer(3)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint r [[threadgroup_position_in_grid]]) {
  if (r >= p.count) return;
  const device float *row = rows + (size_t)r * (size_t)p.ld;
  uint sel = selected[r];
  float vals[SCORE_TOP];
  uint ids[SCORE_TOP];
  for (uint k = 0u; k < SCORE_TOP; k++) {
    vals[k] = -INFINITY;
    ids[k] = EMPTY_ID;
  }
  uint bad = 0u;
  uint valid = 0u;
  for (uint idx = tid; idx < p.n; idx += SCORE_THREADS) {
    float v = row[idx];
    if (is_nan_or_pos_inf(v)) {
      bad = 1u;
    } else if (!is_neg_inf(v)) {
      valid++;
      insert_topk(vals, ids, v, idx, SCORE_TOP);
    }
  }
  threadgroup float s_v[SCORE_THREADS * SCORE_TOP];
  threadgroup uint s_i[SCORE_THREADS * SCORE_TOP];
  threadgroup uint s_b[SCORE_THREADS];
  threadgroup uint s_c[SCORE_THREADS];
  uint base = tid * SCORE_TOP;
  for (uint k = 0u; k < SCORE_TOP; k++) {
    s_v[base + k] = vals[k];
    s_i[base + k] = ids[k];
  }
  s_b[tid] = bad;
  s_c[tid] = valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = SCORE_THREADS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      merge_topk(&s_v[tid * SCORE_TOP],
                 &s_i[tid * SCORE_TOP],
                 &s_v[(tid + step) * SCORE_TOP],
                 &s_i[(tid + step) * SCORE_TOP],
                 SCORE_TOP);
      s_b[tid] |= s_b[tid + step];
      s_c[tid] += s_c[tid + step];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint status = 0u;
  if (s_b[0] != 0u) {
    status = 1u;
  } else if (s_c[0] < 2u) {
    status = 2u;
  } else if (sel >= p.n) {
    status = 3u;
  } else if (is_neg_inf(row[sel])) {
    status = 4u;
  }
  device uint *dst = out_words + (size_t)r * 15u;
  if (status != 0u) {
    if (tid == 0u) {
      for (uint w = 0u; w < 14u; w++) dst[w] = 0u;
      dst[14] = status;
    }
    return;
  }
  float max_v = s_v[0];
  uint top_len = min(s_c[0], min(p.n, SCORE_TOP));
  uint top_ids[SCORE_TOP];
  float top_vals[SCORE_TOP];
  for (uint k = 0u; k < SCORE_TOP; k++) {
    top_ids[k] = s_i[k];
    top_vals[k] = s_v[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  Ds z = {0.0f, 0.0f};
  Ds ed = {0.0f, 0.0f};
  for (uint idx = tid; idx < p.n; idx += SCORE_THREADS) {
    float v = row[idx];
    if (!is_neg_inf(v)) {
      float d = v - max_v;
      float e = exp(d);
      if (e > 0.0f) {
        z = ds_add_f(z, e);
        ed = ds_add_f(ed, e * d);
      }
    }
  }
  // Reuse s_v (256 * 5 * 4 = 5,120 B) for 4 * 256 = 1,024 floats (4,096 B).
  threadgroup float *z_hi = s_v;
  threadgroup float *z_lo = s_v + SCORE_THREADS;
  threadgroup float *ed_hi = s_v + 2u * SCORE_THREADS;
  threadgroup float *ed_lo = s_v + 3u * SCORE_THREADS;
  z_hi[tid] = z.hi;
  z_lo[tid] = z.lo;
  ed_hi[tid] = ed.hi;
  ed_lo[tid] = ed.lo;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = SCORE_THREADS / 2u; step > 0u; step >>= 1u) {
    if (tid < step) {
      Ds sz = ds_add({z_hi[tid], z_lo[tid]}, {z_hi[tid + step], z_lo[tid + step]});
      Ds sed = ds_add({ed_hi[tid], ed_lo[tid]}, {ed_hi[tid + step], ed_lo[tid + step]});
      z_hi[tid] = sz.hi;
      z_lo[tid] = sz.lo;
      ed_hi[tid] = sed.hi;
      ed_lo[tid] = sed.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    float z_sum = z_hi[0];
    float log_z = log(z_sum) + (z_lo[0] / z_sum);
    float ed_sum = ed_hi[0] + ed_lo[0];
    float entropy = log_z - (ed_sum / (z_hi[0] + z_lo[0]));
    if (entropy < 0.0f) entropy = 0.0f;
    float sel_v = row[sel];
    float sel_lp = (sel_v - max_v) - log_z;
    for (uint k = 0u; k < SCORE_TOP; k++) {
      dst[k] = (k < top_len) ? top_ids[k] : 0u;
      dst[5u + k] = (k < top_len) ? as_type<uint>((top_vals[k] - max_v) - log_z) : 0u;
    }
    dst[10] = as_type<uint>(sel_lp);
    dst[11] = as_type<uint>(entropy);
    dst[12] = as_type<uint>(max_v - sel_v);
    dst[13] = top_len;
    dst[14] = 0u;
  }
}
