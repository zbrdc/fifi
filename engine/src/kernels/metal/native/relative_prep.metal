// The prep of one relative attention row, the contract of the CUDA adapter's resident relative
// prep (kernels/cuda/native/resident/relative_prep.cu, `relative_prep`), which is the row op
// behind family/step/attend/relative.rs's `prep_row`. One threadgroup of WIDTH threads a head
// and plane, 2 * (queries + kv) threadgroups, every operation rounded to nearest even and no
// two of them fused:
//   query head h, channel d:      x = q[h * 128 + d] * q_scale[h * 128 + d]
//   relative head h, channel d:   x = relative[h * dims + d] * rel_scale[h * dims + d]  (d < dims)
//   key or value head h, channel d:
//     raw  = raw_k or raw_v[h * 128 + d]
//     conv = taps[3] * raw + taps[2] * past[0] + .. + taps[4 - history] * past[history - 1]
//     x    = (conv + raw) * norm, norm = 1 / sqrt(TAPS + 1), each step rounded; the Rust caller
//            computes it and passes it in the parameters
//     the history then shifts in place: each thread owns channel d of every row and moves the
//            old samples one row older, the raw sample into row 0; it drops the oldest
//   every head:  sum = x[0]^2 + x[1]^2 + .. in that order, by thread 0
//     a query or relative head:  scale = fmin(1, limit / (sqrt(sum) + 1e-6)), limit qk_limit or
//                                rel_limit
//     a value head:               scale = 1 / sqrt(sum / 128 + eps)
//     a key head:                 scale = fmin(1, qk_limit / (sqrt(sum) + 1e-6))
//     result = x * scale; a query or relative head takes result * position_scale when the
//     parameter is not 1
//   query and relative rows are rewritten in place; key and value rows are written from the
//   raw rows. Thread 0 of threadgroup 0 stores 0 into the shared status word; thread 0 of every
//   threadgroup stores its flag into status[1 + threadgroup]: one when a gate was not finite, a
//   sink was not finite (query heads, thread 0), a sum, an x or a result was not finite.
//
// The taps are channel-major with the newest lag first, four a channel. The history rows are
// `kv * 128` floats each, all heads of one lag, the newest lag first.
//
// The position scale is the CUDA `log_query_scale`: exactly 1 at a position below the floor,
// else 1 + alpha * ln((pos + 1) / floor), the division, the product and the add each one
// rounding, the log in double and rounded once. Metal has no double on Apple's GPUs, so the
// Rust caller computes it on the host and passes it here; the CUDA kernel computes it from the
// position word on the device.
//
// The layout of PrepParams is the layout of the Rust parameter of resident/relative_prep.rs.

#pragma clang fp contract(off)

#include <metal_stdlib>
using namespace metal;

struct PrepParams {
  int queries;
  int kv;
  int dims;
  int history;
  float qk_limit;
  float rel_limit;
  float eps;
  float position_scale;
  float norm;
};

constant constexpr uint kWidth = 128u;
constant constexpr uint kTaps = 4u;

// One head and plane. Every thread of the threadgroup reaches every barrier: a thread past the
// width of a relative head carries a zero and takes part in the sums. `squares` holds a
// channel's square, `scalars` the head's scale and the position scale, `bad` a channel's flag.
static inline void prep_head(device float *q, device float *relative, const device float *raw_k,
                             const device float *raw_v, device float *k, device float *v,
                             const device float *sinks, const device float *gates,
                             const device float *q_scale, const device float *rel_scale,
                             const device float *taps_k, const device float *taps_v,
                             device float *past_k, device float *past_v, device uint *status,
                             const device float *dyn_k, const device float *dyn_v, bool is_dynamic,
                             threadgroup float *squares, threadgroup float *scalars,
                             threadgroup bool *bad, constant PrepParams &p, uint d, uint block) {
  threadgroup float &head_scale = scalars[0];
  threadgroup float &scale_by_position = scalars[1];
  const uint kv_words = uint(p.kv) * kWidth;
  int head = int(block);
  device float *output = q;
  float x = 0.0f;
  bool valid = true;
  uint width = kWidth;
  float limit = p.qk_limit;
  bool rms = false;
  if (head < p.queries) {
    const uint at = uint(head) * kWidth + d;
    output = q + at;
    x = *output * q_scale[at];
    valid = isfinite(gates[at]) && (d != 0u || isfinite(sinks[uint(head)]));
  } else if ((head -= p.queries) < p.queries) {
    width = uint(p.dims);
    limit = p.rel_limit;
    const uint at = uint(head) * width + d;
    output = relative + uint(head) * width + min(d, width - 1u);
    if (d < width) x = *output * rel_scale[at];
  } else {
    head -= p.queries;
    rms = head >= p.kv;
    const int plane = rms ? 1 : 0;
    const uint kv_head = uint(head - plane * p.kv);
    const uint at = kv_head * kWidth + d;
    output = (rms ? v : k) + at;
    const float raw = (rms ? raw_v : raw_k)[at];
    device float *past = plane ? past_v : past_k;
    float conv;
    if (is_dynamic) {
      const device float *stat = plane ? taps_v : taps_k;
      const device float *dyn = (plane ? dyn_v : dyn_k) + kv_head * kTaps;
      conv = (stat[at] + dyn[0]) * raw;
      for (int lag = 1; lag <= p.history; ++lag) {
        const float w = stat[uint(lag) * kv_words + at] + dyn[uint(lag)];
        conv = conv + w * past[uint(lag - 1) * kv_words + at];
      }
    } else {
      const device float *taps = (plane ? taps_v : taps_k) + at * kTaps;
      conv = taps[kTaps - 1u] * raw;
      for (int lag = 1; lag <= p.history; ++lag) {
        conv = conv + taps[kTaps - 1u - uint(lag)] * past[uint(lag - 1) * kv_words + at];
      }
    }
    for (int lag = min(p.history, int(kTaps) - 2); lag > 0; --lag) {
      past[uint(lag) * kv_words + at] = past[uint(lag - 1) * kv_words + at];
    }
    past[at] = raw;
    x = (conv + raw) * p.norm;
  }
  squares[d] = x * x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d == 0u) {
    float sum = 0.0f;
    for (uint i = 0u; i < width; ++i) sum = sum + squares[i];
    head_scale =
        rms ? precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(width)) + p.eps))
            : fmin(1.0f, precise::divide(limit, precise::sqrt(sum) + 1.0e-6f));
    scale_by_position = block < 2u * uint(p.queries) ? p.position_scale : 1.0f;
    valid = valid && isfinite(sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = x * head_scale;
  if (scale_by_position != 1.0f) result = result * scale_by_position;
  bad[d] = !valid || !isfinite(x) || !isfinite(result);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d < width) *output = result;
  if (d == 0u) {
    bool invalid = false;
    for (uint i = 0u; i < kWidth; ++i) invalid = invalid || bad[i];
    if (block == 0u) status[0] = 0u;
    status[1u + block] = invalid ? 1u : 0u;
  }
}

kernel void relative_prep(device float *q [[buffer(0)]], device float *relative [[buffer(1)]],
                          const device float *raw_k [[buffer(2)]],
                          const device float *raw_v [[buffer(3)]], device float *k [[buffer(4)]],
                          device float *v [[buffer(5)]], const device float *sinks [[buffer(6)]],
                          const device float *gates [[buffer(7)]],
                          const device float *q_scale [[buffer(8)]],
                          const device float *rel_scale [[buffer(9)]],
                          const device float *taps_k [[buffer(10)]],
                          const device float *taps_v [[buffer(11)]],
                          device float *past_k [[buffer(12)]], device float *past_v [[buffer(13)]],
                          device uint *status [[buffer(14)]], constant PrepParams &p [[buffer(15)]],
                          uint d [[thread_index_in_threadgroup]],
                          uint block [[threadgroup_position_in_grid]]) {
  threadgroup float squares[kWidth];
  threadgroup float scalars[2];
  threadgroup bool bad[kWidth];
  prep_head(q, relative, raw_k, raw_v, k, v, sinks, gates, q_scale, rel_scale, taps_k, taps_v,
            past_k, past_v, status, taps_k, taps_v, false, squares, scalars, bad, p, d, block);
}

kernel void relative_prep_dynamic(device float *q [[buffer(0)]],
                                  device float *relative [[buffer(1)]],
                                  const device float *raw_k [[buffer(2)]],
                                  const device float *raw_v [[buffer(3)]],
                                  device float *k [[buffer(4)]], device float *v [[buffer(5)]],
                                  const device float *sinks [[buffer(6)]],
                                  const device float *gates [[buffer(7)]],
                                  const device float *q_scale [[buffer(8)]],
                                  const device float *rel_scale [[buffer(9)]],
                                  const device float *taps_k [[buffer(10)]],
                                  const device float *taps_v [[buffer(11)]],
                                  device float *past_k [[buffer(12)]],
                                  device float *past_v [[buffer(13)]],
                                  device uint *status [[buffer(14)]],
                                  const device float *dyn_k [[buffer(15)]],
                                  const device float *dyn_v [[buffer(16)]],
                                  constant PrepParams &p [[buffer(17)]],
                                  uint d [[thread_index_in_threadgroup]],
                                  uint block [[threadgroup_position_in_grid]]) {
  threadgroup float squares[kWidth];
  threadgroup float scalars[2];
  threadgroup bool bad[kWidth];
  prep_head(q, relative, raw_k, raw_v, k, v, sinks, gates, q_scale, rel_scale, taps_k, taps_v,
            past_k, past_v, status, dyn_k, dyn_v, true, squares, scalars, bad, p, d, block);
}

struct PrepBatchParams {
  int queries;
  int kv;
  int dims;
  int initial_history;
  int n_tokens;
  int use_pos_scales;
  float qk_limit;
  float rel_limit;
  float eps;
  float norm;
};

static inline void prep_head_batch(device float *q_base, device float *rel_base,
                                   const device float *raw_k_base, const device float *raw_v_base,
                                   device float *k_base, device float *v_base,
                                   const device float *sinks_base, const device float *gates_base,
                                   const device float *q_scale, const device float *rel_scale,
                                   const device float *taps_k, const device float *taps_v,
                                   device float *past_k, device float *past_v,
                                   device uint *status, const device float *dyn_k_base,
                                   const device float *dyn_v_base,
                                   const device float *pos_scales, bool is_dynamic,
                                   threadgroup float *squares, threadgroup float *scalars,
                                   threadgroup bool *bad, constant PrepBatchParams &p, uint d,
                                   uint block) {
  threadgroup float &head_scale = scalars[0];
  threadgroup float &scale_by_position = scalars[1];
  const uint q_ch = uint(p.queries) * kWidth;
  const uint rel_ch = uint(p.queries) * uint(p.dims);
  const uint kv_words = uint(p.kv) * kWidth;

  const bool is_q = int(block) < p.queries;
  const bool is_rel = !is_q && int(block) < 2 * p.queries;
  const bool is_kv = !is_q && !is_rel;
  const int kv_idx = int(block) - 2 * p.queries;
  const bool rms = is_kv && (kv_idx >= p.kv);
  const int plane = rms ? 1 : 0;
  const uint kv_head = is_kv ? uint(kv_idx - plane * p.kv) : 0u;
  const uint q_head = is_q ? block : (is_rel ? uint(int(block) - p.queries) : 0u);
  const uint width = is_rel ? uint(p.dims) : kWidth;
  const float limit = is_rel ? p.rel_limit : p.qk_limit;
  const uint at_q = q_head * kWidth + d;
  const uint at_rel = q_head * width + min(d, width - 1u);
  const uint at_kv = kv_head * kWidth + d;

  const float qs = is_q ? q_scale[at_q] : 0.0f;
  const float rs = (is_rel && d < width) ? rel_scale[at_rel] : 0.0f;

  device float *past = plane ? past_v : past_k;
  float h0 = (is_kv && p.initial_history > 0) ? past[at_kv] : 0.0f;
  float h1 = (is_kv && p.initial_history > 1) ? past[kv_words + at_kv] : 0.0f;
  float h2 = (is_kv && p.initial_history > 2) ? past[2u * kv_words + at_kv] : 0.0f;

  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  if (is_kv) {
    if (is_dynamic) {
      const device float *stat = plane ? taps_v : taps_k;
      w0 = stat[at_kv];
      w1 = stat[kv_words + at_kv];
      w2 = stat[2u * kv_words + at_kv];
      w3 = stat[3u * kv_words + at_kv];
    } else {
      const device float *taps = (plane ? taps_v : taps_k) + at_kv * kTaps;
      w0 = taps[kTaps - 1u];
      w1 = taps[kTaps - 2u];
      w2 = taps[kTaps - 3u];
      w3 = taps[0];
    }
  }

  bool any_bad_d = false;
  for (int t = 0; t < p.n_tokens; ++t) {
    const size_t tu = size_t(t);
    device float *output;
    float x = 0.0f;
    bool valid = true;
    if (is_q) {
      output = q_base + tu * q_ch + at_q;
      x = *output * qs;
      valid = isfinite(gates_base[tu * q_ch + at_q]) &&
              (d != 0u || isfinite(sinks_base[tu * uint(p.queries) + q_head]));
    } else if (is_rel) {
      output = rel_base + tu * rel_ch + at_rel;
      if (d < width) x = *output * rs;
    } else {
      output = (rms ? v_base : k_base) + tu * kv_words + at_kv;
      const float raw = (rms ? raw_v_base : raw_k_base)[tu * kv_words + at_kv];
      const int cur_hist = min(p.initial_history + t, int(kTaps) - 1);
      float conv;
      if (is_dynamic) {
        const device float *dyn =
            (plane ? dyn_v_base : dyn_k_base) + (tu * uint(p.kv) + kv_head) * kTaps;
        conv = (w0 + dyn[0]) * raw;
        if (cur_hist >= 1) conv = conv + (w1 + dyn[1]) * h0;
        if (cur_hist >= 2) conv = conv + (w2 + dyn[2]) * h1;
        if (cur_hist >= 3) conv = conv + (w3 + dyn[3]) * h2;
      } else {
        conv = w0 * raw;
        if (cur_hist >= 1) conv = conv + w1 * h0;
        if (cur_hist >= 2) conv = conv + w2 * h1;
        if (cur_hist >= 3) conv = conv + w3 * h2;
      }
      h2 = h1;
      h1 = h0;
      h0 = raw;
      x = (conv + raw) * p.norm;
    }
    squares[d] = x * x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
      float sum = 0.0f;
      for (uint i = 0u; i < width; ++i) sum = sum + squares[i];
      head_scale =
          rms ? precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(width)) + p.eps))
              : fmin(1.0f, precise::divide(limit, precise::sqrt(sum) + 1.0e-6f));
      scale_by_position =
          (block < 2u * uint(p.queries) && p.use_pos_scales != 0) ? pos_scales[tu] : 1.0f;
      valid = valid && isfinite(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = x * head_scale;
    if (scale_by_position != 1.0f) result = result * scale_by_position;
    if (!valid || !isfinite(x) || !isfinite(result)) any_bad_d = true;
    if (d < width) *output = result;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (is_kv) {
    const int final_hist = min(p.initial_history + p.n_tokens, int(kTaps) - 1);
    if (final_hist > 0) past[at_kv] = h0;
    if (final_hist > 1) past[kv_words + at_kv] = h1;
    if (final_hist > 2) past[2u * kv_words + at_kv] = h2;
  }

  bad[d] = any_bad_d;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d == 0u) {
    bool invalid = false;
    for (uint i = 0u; i < kWidth; ++i) invalid = invalid || bad[i];
    if (block == 0u) status[0] = 0u;
    status[1u + block] = invalid ? 1u : 0u;
  }
}

kernel void relative_prep_batch(device float *q [[buffer(0)]],
                                device float *relative [[buffer(1)]],
                                const device float *raw_k [[buffer(2)]],
                                const device float *raw_v [[buffer(3)]],
                                device float *k [[buffer(4)]], device float *v [[buffer(5)]],
                                const device float *sinks [[buffer(6)]],
                                const device float *gates [[buffer(7)]],
                                const device float *q_scale [[buffer(8)]],
                                const device float *rel_scale [[buffer(9)]],
                                const device float *taps_k [[buffer(10)]],
                                const device float *taps_v [[buffer(11)]],
                                device float *past_k [[buffer(12)]],
                                device float *past_v [[buffer(13)]],
                                device uint *status [[buffer(14)]],
                                const device float *pos_scales [[buffer(15)]],
                                constant PrepBatchParams &p [[buffer(16)]],
                                uint d [[thread_index_in_threadgroup]],
                                uint block [[threadgroup_position_in_grid]]) {
  threadgroup float squares[kWidth];
  threadgroup float scalars[2];
  threadgroup bool bad[kWidth];
  prep_head_batch(q, relative, raw_k, raw_v, k, v, sinks, gates, q_scale, rel_scale, taps_k,
                  taps_v, past_k, past_v, status, taps_k, taps_v, pos_scales, false, squares,
                  scalars, bad, p, d, block);
}

kernel void relative_prep_dynamic_batch(device float *q [[buffer(0)]],
                                        device float *relative [[buffer(1)]],
                                        const device float *raw_k [[buffer(2)]],
                                        const device float *raw_v [[buffer(3)]],
                                        device float *k [[buffer(4)]],
                                        device float *v [[buffer(5)]],
                                        const device float *sinks [[buffer(6)]],
                                        const device float *gates [[buffer(7)]],
                                        const device float *q_scale [[buffer(8)]],
                                        const device float *rel_scale [[buffer(9)]],
                                        const device float *taps_k [[buffer(10)]],
                                        const device float *taps_v [[buffer(11)]],
                                        device float *past_k [[buffer(12)]],
                                        device float *past_v [[buffer(13)]],
                                        device uint *status [[buffer(14)]],
                                        const device float *dyn_k [[buffer(15)]],
                                        const device float *dyn_v [[buffer(16)]],
                                        const device float *pos_scales [[buffer(17)]],
                                        constant PrepBatchParams &p [[buffer(18)]],
                                        uint d [[thread_index_in_threadgroup]],
                                        uint block [[threadgroup_position_in_grid]]) {
  threadgroup float squares[kWidth];
  threadgroup float scalars[2];
  threadgroup bool bad[kWidth];
  prep_head_batch(q, relative, raw_k, raw_v, k, v, sinks, gates, q_scale, rel_scale, taps_k,
                  taps_v, past_k, past_v, status, dyn_k, dyn_v, pos_scales, true, squares, scalars,
                  bad, p, d, block);
}
