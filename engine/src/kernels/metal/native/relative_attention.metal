// One relative-attention decode step with F32 planes, in three dispatches of one command buffer.
//
// The contract is the CUDA adapter's relative-attention step: twelve ranges in the ABI's order,
// the first four written. The commit fills the current row's slot of both rings. The partials
// score the ring's rows a strip at a time, one SIMD group a strip of a K/V head for up to three
// of its query heads, each row's keys and values loaded once, and keep each strip's peak, sum
// and weighted value.
// The finish folds the partials against a peak that includes the sink and applies the gate. A
// position below zero or at 2^30 marks the status bit and nothing else runs.
//
// The rings hold F32, F16 or Int8 rows. The F32 entry points carry no suffix, the F16 and Int8
// ones `_f16` and `_int8`, and share their bodies. An Int8 row is 128 codes, then four half
// scales of 32 values each.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

constant constexpr int kHeadDim = 128;
constant constexpr int kTile = 16;
// The query heads one SIMD group scores for its K/V head; a wider group takes more of the grid.
constant constexpr int kSlice = 3;
// The SIMD groups of a threadgroup, one a K/V head and a strip; eight strips of a head in a row.
constant constexpr int kSimds = 8;
constant constexpr int kWordMax = (1 << 30) - 1;
constant constexpr int kStatusInvalidStepState = 4;
// The floats of one partial: the peak, the sum, then the weighted value of each column.
constant constexpr int kPartial = 2 + kHeadDim;
// The splits the finish folds an iteration, their loads in flight together.
constant constexpr int kFold = 8;
// 1 / sqrt(128): the scale of every score, as the CUDA step's shader applies it.
constant constexpr float kScale = 0.08838834764831844f;
constant constexpr float kLog2e = 1.4426950408889634f;
// An Int8 ring row: groups of 32 values, a code a value over a half scale a group.
constant constexpr int kInt8Group = 32;
constant constexpr int kInt8HeadBytes = kHeadDim + (kHeadDim / kInt8Group) * 2;

// The step's parameters, bound after the twelve ranges and the context's partials.
struct Params {
    uint query_heads;
    uint kv_heads;
    uint relative_dims;
    uint relative_extent;
    uint capacity;
    uint max_splits;
};

// The rows of the ring a step at `position` reads: the newest `capacity` positions at most.
inline int ring_rows(int position, uint capacity) {
    return min(position + 1, int(capacity));
}

// The rows of one split: whole tiles, the count spread over at most `max_splits` splits. Every
// dispatch derives the plan the same way from the device position, so no host word orders them.
inline int split_chunk(int count, uint max_splits) {
    const int spreads = (count + int(max_splits) - 1) / int(max_splits);
    return (spreads + kTile - 1) / kTile * kTile;
}

// Four columns at a lane's place, in scalars: a range may start at any multiple of four, and four
// scalar loads measure the same as a packed one.
inline float4 load4(const device float *row, uint lane) {
    const size_t i = size_t(lane) * 4;
    return float4(row[i], row[i + 1], row[i + 2], row[i + 3]);
}

// The same four columns of an F16 row, widened exactly. Four scalar loads: a row starts at any
// multiple of four bytes, which is not one of eight.
inline float4 load4(const device half *row, uint lane) {
    const device uint *p = reinterpret_cast<const device uint *>(row + size_t(lane) * 4);
    const half2 lo = as_type<half2>(p[0]);
    const half2 hi = as_type<half2>(p[1]);
    return float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y));
}

// The same four columns of an Int8 row: the lane's four codes over its group's scale, a product
// that is exact. Four scalar loads through `int8_t`: it is signed, and the signedness of a plain
// `char`, the element of `char4`, is the compiler's choice.
static_assert(int(char(-1)) == -1, "Metal plain char must be signed for as_type<char4>");

inline float4 load4_raw(const device int8_t *row, uint lane) {
    const uint w = *reinterpret_cast<const device uint *>(row + size_t(lane) * 4);
    return float4(as_type<char4>(w));
}

inline float load_scale(const device int8_t *row, uint lane) {
    const device half *scales = reinterpret_cast<const device half *>(row + kHeadDim);
    return float(scales[lane >> 3]);
}

inline float4 load4(const device int8_t *row, uint lane) {
    return load4_raw(row, lane) * load_scale(row, lane);
}

inline float4 load4_raw(const device float *row, uint lane) { return load4(row, lane); }
inline float4 load4_raw(const device half *row, uint lane) { return load4(row, lane); }
inline float load_scale(const device float *, uint) { return 1.0f; }
inline float load_scale(const device half *, uint) { return 1.0f; }

inline uint load_packed(const device int8_t *row, uint lane) {
    return *reinterpret_cast<const device uint *>(row + size_t(lane) * 4);
}
inline float4 unpack_packed(uint w, const device int8_t *) {
    return float4(as_type<char4>(w));
}
inline uint2 load_packed(const device half *row, uint lane) {
    const device uint *p = reinterpret_cast<const device uint *>(row + size_t(lane) * 4);
    return uint2(p[0], p[1]);
}
inline float4 unpack_packed(uint2 w, const device half *) {
    const half2 lo = as_type<half2>(w.x);
    const half2 hi = as_type<half2>(w.y);
    return float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y));
}
inline float4 load_packed(const device float *row, uint lane) {
    return load4(row, lane);
}
inline float4 unpack_packed(float4 w, const device float *) {
    return w;
}

// The elements a row of a ring takes: an F32 or F16 row its 128 values, an Int8 row its 136 bytes.
inline size_t ring_stride(const device float *) { return kHeadDim; }
inline size_t ring_stride(const device half *) { return kHeadDim; }
inline size_t ring_stride(const device int8_t *) { return kInt8HeadBytes; }

// The current row goes into its slot of both rings: one threadgroup a K/V head, 256 threads,
// one a value. An F32 ring takes the value as it is; an F16 ring rounds it once, as the CUDA
// step's `__float2half_rn` does.
template <typename Ring>
inline void commit_body(
    constant Params &p,
    device Ring *keys,
    device Ring *values,
    device atomic_int *status,
    const device float *k,
    const device float *v,
    const device int *pos,
    uint gid,
    uint tid) {
    const int position = *pos;
    if (position < 0 || position >= kWordMax) {
        if (gid == 0 && tid == 0) {
            atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
        }
        return;
    }
    const size_t slot = size_t(uint(position) % p.capacity);
    const bool value_plane = tid >= kHeadDim;
    const uint d = value_plane ? tid - kHeadDim : tid;
    const size_t cell = (slot * p.kv_heads + gid) * kHeadDim + d;
    const size_t src = gid * kHeadDim + d;
    if (value_plane) {
        values[cell] = Ring(v[src]);
    } else {
        keys[cell] = Ring(k[src]);
    }
}

kernel void relative_attention_commit(
    constant Params &p [[buffer(13)]],
    device float *keys [[buffer(1)]],
    device float *values [[buffer(2)]],
    device atomic_int *status [[buffer(3)]],
    const device float *k [[buffer(5)]],
    const device float *v [[buffer(6)]],
    const device int *pos [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    commit_body(p, keys, values, status, k, v, pos, gid, tid);
}

kernel void relative_attention_commit_f16(
    constant Params &p [[buffer(13)]],
    device half *keys [[buffer(1)]],
    device half *values [[buffer(2)]],
    device atomic_int *status [[buffer(3)]],
    const device float *k [[buffer(5)]],
    const device float *v [[buffer(6)]],
    const device int *pos [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    commit_body(p, keys, values, status, k, v, pos, gid, tid);
}

// The Int8 commit: the same grid, a column from the SIMD coordinates modulo the head, so that
// the 32 lanes of a SIMD group hold the 32 values of one group of one plane, and the value
// plane's four groups take the key plane's columns. A group's scale is its greatest
// magnitude over 127, NaN propagated, rounded to half and stored; a code is the value over the
// stored scale's value, rounded to the nearest even and clamped, 0 when the scale's bits are 0
// or the quotient is not a number. The library is built without fast math, so each division
// rounds once.
kernel void relative_attention_commit_int8(
    constant Params &p [[buffer(13)]],
    device int8_t *keys [[buffer(1)]],
    device int8_t *values [[buffer(2)]],
    device atomic_int *status [[buffer(3)]],
    const device float *k [[buffer(5)]],
    const device float *v [[buffer(6)]],
    const device int *pos [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const int position = *pos;
    if (position < 0 || position >= kWordMax) {
        if (gid == 0 && tid == 0) {
            atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
        }
        return;
    }
    const size_t slot = size_t(uint(position) % p.capacity);
    const uint d = simd * uint(kInt8Group) + lane;
    const bool value_plane = d >= uint(kHeadDim);
    const uint col = d % uint(kHeadDim);
    device int8_t *rings = value_plane ? values : keys;
    device int8_t *base = rings + (slot * p.kv_heads + gid) * kInt8HeadBytes;
    const float x = (value_plane ? v : k)[gid * kHeadDim + col];
    // The greatest magnitude of the group, a NaN over every value, as the CUDA step's warp max.
    float magnitude = fabs(x);
    for (int offset = kInt8Group / 2; offset > 0; offset >>= 1) {
        const float other = simd_shuffle_xor(magnitude, ushort(offset));
        magnitude = magnitude != magnitude || other != other ? NAN : max(magnitude, other);
    }
    const half stored = half(magnitude / 127.f);
    const float quotient = x / float(stored);
    int code = 0;
    if (as_type<ushort>(stored) != 0 && !isnan(quotient)) {
        code = int(clamp(rint(quotient), -127.f, 127.f));
    }
    base[col] = int8_t(code);
    if (col % uint(kInt8Group) == 0) {
        reinterpret_cast<device half *>(base + kHeadDim)[col / uint(kInt8Group)] = stored;
    }
}

// One SIMD group serves one strip of one K/V head for up to `kSlice` of its query heads; a wider
// group takes more of the grid. It loads each row's keys and values once and scores its heads
// from the same load. The grid counts threadgroups of `kSimds` SIMD groups: a K/V head's
// strips in a row, then its next slice, then the next head. The F32, F16 and Int8 entry points
// share the body.
template <bool FullSlice, typename Ring>
inline void partials_bias_free_row(
    const device Ring *keys_row,
    const device Ring *vals_row,
    int heads,
    thread const float4 *query,
    thread float *peak,
    thread float *sum,
    thread float4 *acc,
    uint lane) {
    const float4 key = load4_raw(keys_row, lane);
    const float k_sc = load_scale(keys_row, lane);
    const auto raw_v = load_packed(vals_row, lane);
    const float v_sc = load_scale(vals_row, lane);
    float scores[kSlice];
#pragma unroll
    for (int h = 0; h < kSlice; ++h) {
        if (FullSlice || h < heads) {
            scores[h] = simd_sum((query[h].x * key.x + query[h].y * key.y
                                  + query[h].z * key.z + query[h].w * key.w) * k_sc);
        }
    }
    const float4 value = unpack_packed(raw_v, vals_row);
#pragma unroll
    for (int h = 0; h < kSlice; ++h) {
        if (FullSlice || h < heads) {
            const float score = scores[h];
            float mass;
            if (score > peak[h]) {
                const float correction = exp2(peak[h] - score);
                sum[h] *= correction;
                acc[h] *= correction;
                peak[h] = score;
                mass = 1.f;
            } else {
                mass = exp2(score - peak[h]);
            }
            sum[h] += mass;
            acc[h] = fma(mass * v_sc, value, acc[h]);
        }
    }
}

template <typename Ring>
inline void partials_body(
    constant Params &p,
    const device Ring *keys,
    const device Ring *values,
    const device float *q,
    const device float *relative,
    const device float *table,
    const device int *pos,
    device float *part,
    uint gid,
    uint lane,
    uint simd) {
    const int position = *pos;
    if (position < 0 || position >= kWordMax) return;
    const int count = ring_rows(position, p.capacity);
    const int chunk = split_chunk(count, p.max_splits);
    const int strips = (count + chunk - 1) / chunk;

    const uint group = p.query_heads / p.kv_heads;
    const int slices = (int(group) + kSlice - 1) / kSlice;
    const int index = int(gid) * kSimds + int(simd);
    const int per_head = strips * slices;
    if (index >= int(p.kv_heads) * per_head) return;
    const int kv_head = index / per_head;
    const int slice = (index % per_head) / strips;
    const int strip = index % strips;
    const int first = strip * chunk;
    const int last = min(count, first + chunk);
    const int heads = min(int(group) - slice * kSlice, kSlice);
    const int head0 = kv_head * int(group) + slice * kSlice;
    const int slot = position % int(p.capacity);

    float4 query[kSlice], acc[kSlice];
    float peak[kSlice], sum[kSlice];
#pragma unroll
    for (int h = 0; h < kSlice; ++h) {
        query[h] = 0.f;
        acc[h] = 0.f;
        peak[h] = -INFINITY;
        sum[h] = 0.f;
        if (h < heads) {
            query[h] = load4(q + size_t(head0 + h) * kHeadDim, lane) * (kScale * kLog2e);
        }
    }

    const size_t stride = ring_stride(keys);
    const size_t cell_step = size_t(p.kv_heads) * stride;
    const size_t head_off = size_t(kv_head) * stride;
    int cell = (slot - first) % int(p.capacity);
    if (cell < 0) cell += int(p.capacity);
    size_t src = size_t(cell) * cell_step + head_off;

    if (first < int(p.relative_extent)) {
        float rel[kSlice];
#pragma unroll
        for (int h = 0; h < kSlice; ++h) {
            rel[h] = 0.f;
            if (h < heads && lane < p.relative_dims) {
                rel[h] = relative[size_t(head0 + h) * p.relative_dims + lane] * kLog2e;
            }
        }
        int distance = first;
        const int bias_stop = min(last, int(p.relative_extent));
        while (distance < bias_stop) {
            const int seg_end = min(bias_stop, distance + cell + 1);
            const int seg_len = seg_end - distance;
            for (; distance < seg_end; ++distance) {
                const float4 key = load4_raw(keys + src, lane);
                const float k_sc = load_scale(keys + src, lane);
                const auto raw_v = load_packed(values + src, lane);
                const float v_sc = load_scale(values + src, lane);
                const float column = lane < p.relative_dims
                    ? table[size_t(lane) * p.relative_extent + uint(distance)]
                    : 0.f;
                const float bias0 = simd_sum(rel[0] * column);
                float scores[kSlice];
#pragma unroll
                for (int h = 0; h < kSlice; ++h) {
                    if (h < heads) {
                        const float dot = simd_sum((query[h].x * key.x + query[h].y * key.y
                                                    + query[h].z * key.z + query[h].w * key.w)
                                                   * k_sc);
                        scores[h] = dot + ((h == 0) ? bias0 : simd_sum(rel[h] * column));
                    }
                }
                const float4 value = unpack_packed(raw_v, values + src);
#pragma unroll
                for (int h = 0; h < kSlice; ++h) {
                    if (h < heads) {
                        const float score = scores[h];
                        float mass;
                        if (score > peak[h]) {
                            const float correction = exp2(peak[h] - score);
                            sum[h] *= correction;
                            acc[h] *= correction;
                            peak[h] = score;
                            mass = 1.f;
                        } else {
                            mass = exp2(score - peak[h]);
                        }
                        sum[h] += mass;
                        acc[h] = fma(mass * v_sc, value, acc[h]);
                    }
                }
                src -= cell_step;
            }
            cell -= seg_len;
            if (cell < 0) {
                cell = int(p.capacity) - 1;
                src = size_t(cell) * cell_step + head_off;
            }
        }
    }

    int distance = max(first, int(p.relative_extent));
    while (distance < last) {
        const int seg_end = min(last, distance + cell + 1);
        const int seg_len = seg_end - distance;
        if (heads == kSlice) {
            for (; distance < seg_end; ++distance) {
                partials_bias_free_row<true>(keys + src, values + src, kSlice, query, peak, sum, acc, lane);
                src -= cell_step;
            }
        } else {
            for (; distance < seg_end; ++distance) {
                partials_bias_free_row<false>(keys + src, values + src, heads, query, peak, sum, acc, lane);
                src -= cell_step;
            }
        }
        cell -= seg_len;
        if (cell < 0) {
            cell = int(p.capacity) - 1;
            src = size_t(cell) * cell_step + head_off;
        }
    }

#pragma unroll
    for (int h = 0; h < kSlice; ++h) {
        if (h >= heads) continue;
        const size_t cell = (size_t(head0 + h) * p.max_splits + uint(strip)) * kPartial;
        if (lane == 0) {
            part[cell] = peak[h] * 0.6931471805599453f;
            part[cell + 1] = sum[h];
        }
        // A lane's four components are the four columns after its own.
        part[cell + 2 + lane * 4] = acc[h].x;
        part[cell + 2 + lane * 4 + 1] = acc[h].y;
        part[cell + 2 + lane * 4 + 2] = acc[h].z;
        part[cell + 2 + lane * 4 + 3] = acc[h].w;
    }
}

kernel void relative_attention_partials(
    constant Params &p [[buffer(13)]],
    const device float *keys [[buffer(1)]],
    const device float *values [[buffer(2)]],
    const device float *q [[buffer(4)]],
    const device float *relative [[buffer(7)]],
    const device float *table [[buffer(8)]],
    const device int *pos [[buffer(11)]],
    device float *part [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    partials_body(p, keys, values, q, relative, table, pos, part, gid, lane, simd);
}

kernel void relative_attention_partials_f16(
    constant Params &p [[buffer(13)]],
    const device half *keys [[buffer(1)]],
    const device half *values [[buffer(2)]],
    const device float *q [[buffer(4)]],
    const device float *relative [[buffer(7)]],
    const device float *table [[buffer(8)]],
    const device int *pos [[buffer(11)]],
    device float *part [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    partials_body(p, keys, values, q, relative, table, pos, part, gid, lane, simd);
}

kernel void relative_attention_partials_int8(
    constant Params &p [[buffer(13)]],
    const device int8_t *keys [[buffer(1)]],
    const device int8_t *values [[buffer(2)]],
    const device float *q [[buffer(4)]],
    const device float *relative [[buffer(7)]],
    const device float *table [[buffer(8)]],
    const device int *pos [[buffer(11)]],
    device float *part [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    partials_body(p, keys, values, q, relative, table, pos, part, gid, lane, simd);
}

// The head's result from its splits: each partial weighed by the exponential of its peak
// against a top that includes the sink, whose mass joins the denominator. One thread a column.
// Eight splits' words are in flight an iteration: a rolled loop waits on every load, and the
// chain of 512 waits costs more than the partials that made them.
kernel void relative_attention_finish(
    constant Params &p [[buffer(13)]],
    device float *out [[buffer(0)]],
    device atomic_int *status [[buffer(3)]],
    const device float *sinks [[buffer(9)]],
    const device float *gates [[buffer(10)]],
    const device int *pos [[buffer(11)]],
    device float *part [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])
{
    const int position = *pos;
    if (position < 0 || position >= kWordMax) return;
    const int count = ring_rows(position, p.capacity);
    const int chunk = split_chunk(count, p.max_splits);
    const int active = (count + chunk - 1) / chunk;
    const size_t head = gid;
    const size_t base = head * p.max_splits;
    const float sink = sinks[head];
    float top = sink;
    for (int s = 0; s < active; s += kFold) {
        float peak[kFold];
#pragma unroll
        for (int u = 0; u < kFold; ++u) {
            peak[u] = s + u < active ? part[(base + uint(s + u)) * kPartial] : -INFINITY;
        }
#pragma unroll
        for (int u = 0; u < kFold; ++u) top = fmax(top, peak[u]);
    }
    float sum = exp(sink - top);
    float value = 0.f;
    for (int s = 0; s < active; s += kFold) {
        float peak[kFold], sums[kFold], acc[kFold];
#pragma unroll
        for (int u = 0; u < kFold; ++u) {
            if (s + u < active) {
                const size_t cell = (base + uint(s + u)) * kPartial;
                peak[u] = part[cell];
                sums[u] = part[cell + 1];
                acc[u] = part[cell + 2 + d];
            } else {
                peak[u] = -INFINITY;
                sums[u] = 0.f;
                acc[u] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < kFold; ++u) {
            const float mass = exp(peak[u] - top);
            sum = fma(mass, sums[u], sum);
            value = fma(mass, acc[u], value);
        }
    }
    const float gate_logit = gates[head * kHeadDim + d];
    const float gate = 1.f / (1.f + exp(-gate_logit));
    const float result = (value / sum) * gate;
    // A resident gate can bypass host readback; the sigmoid alone masks infinite logits.
    if (!isfinite(result) || !isfinite(gate_logit) || (d == 0 && !isfinite(sink))) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    out[head * kHeadDim + d] = result;
}

// ============================================================================
// Q-Tiled Multi-Query Relative Attention Prefill (BQ = 8 or 16, BK = 32, GQA slice = 3).
// Commits `n_tokens` consecutive KV rows in 1 dispatch, then scores all `n_tokens` queries
// with hardware `simdgroup_half8x8 -> simdgroup_float8x8` MMA sharing each KV load across
// up to `BQ * 3` (24 or 48) `(query, head)` rows inside 11.5–14.5 KiB threadgroup SRAM,
// skipping relative-bias work on all bias-free prefix tiles (`dist >= relative_extent`).
// ============================================================================

struct BatchParams {
    uint query_heads;
    uint kv_heads;
    uint relative_dims;
    uint relative_extent;
    uint capacity;
    uint n_splits;
    uint n_tokens;
    int first_pos;
    uint read_new_from_in;
};

constant constexpr uint kPrefillBK = 32u;
constant constexpr uint kPrefillKvStride = uint(kHeadDim) + 8u;  // 136 halfs (bank-conflict-free)
constant constexpr uint kPrefillDTiles = uint(kHeadDim) / 8u;    // 16

inline half4 load_half4(const device float *row, uint d) {
    return half4(float4(*(const device packed_float4 *)(row + d)));
}

inline half4 load_half4(const device half *row, uint d) {
    return half4(row[d], row[d + 1u], row[d + 2u], row[d + 3u]);
}

inline half4 load_half4(const device int8_t *row, uint d) {
    const uint w = *reinterpret_cast<const device uint *>(row + d);
    const device half *scales = reinterpret_cast<const device half *>(row + kHeadDim);
    const float scale = float(scales[d >> 5]);
    return half4(float4(
        float(int8_t(w & 0xffu)),
        float(int8_t((w >> 8) & 0xffu)),
        float(int8_t((w >> 16) & 0xffu)),
        float(int8_t(w >> 24))
    ) * scale);
}

template <typename Ring>
inline void commit_batch_body(
    constant BatchParams &p,
    device Ring *keys,
    device Ring *values,
    device atomic_int *status,
    const device float *k,
    const device float *v,
    uint2 gid,
    uint tid) {
    const int last_pos = p.first_pos + int(p.n_tokens) - 1;
    if (p.first_pos < 0 || last_pos >= kWordMax) {
        if (gid.x == 0u && gid.y == 0u && tid == 0u) {
            atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
        }
        return;
    }
    const uint kv_head = gid.x;
    const uint t = gid.y;
    if (kv_head >= p.kv_heads || t >= p.n_tokens) return;
    const size_t slot = size_t(uint(p.first_pos + int(t)) % p.capacity);
    const bool value_plane = tid >= uint(kHeadDim);
    const uint d = value_plane ? (tid - uint(kHeadDim)) : tid;
    const size_t cell = (slot * size_t(p.kv_heads) + size_t(kv_head)) * size_t(kHeadDim) + size_t(d);
    const size_t src = (size_t(t) * size_t(p.kv_heads) + size_t(kv_head)) * size_t(kHeadDim) + size_t(d);
    if (value_plane) {
        values[cell] = Ring(v[src]);
    } else {
        keys[cell] = Ring(k[src]);
    }
}

kernel void relative_attention_commit_batch(
    constant BatchParams &p [[buffer(5)]],
    device float *keys [[buffer(0)]],
    device float *values [[buffer(1)]],
    device atomic_int *status [[buffer(2)]],
    const device float *k [[buffer(3)]],
    const device float *v [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    commit_batch_body(p, keys, values, status, k, v, gid, tid);
}

kernel void relative_attention_commit_batch_f16(
    constant BatchParams &p [[buffer(5)]],
    device half *keys [[buffer(0)]],
    device half *values [[buffer(1)]],
    device atomic_int *status [[buffer(2)]],
    const device float *k [[buffer(3)]],
    const device float *v [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    commit_batch_body(p, keys, values, status, k, v, gid, tid);
}

kernel void relative_attention_commit_batch_int8(
    constant BatchParams &p [[buffer(5)]],
    device int8_t *keys [[buffer(0)]],
    device int8_t *values [[buffer(1)]],
    device atomic_int *status [[buffer(2)]],
    const device float *k [[buffer(3)]],
    const device float *v [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const int last_pos = p.first_pos + int(p.n_tokens) - 1;
    if (p.first_pos < 0 || last_pos >= kWordMax) {
        if (gid.x == 0u && gid.y == 0u && tid == 0u) {
            atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
        }
        return;
    }
    const uint kv_head = gid.x;
    const uint t = gid.y;
    if (kv_head >= p.kv_heads || t >= p.n_tokens) return;
    const size_t slot = size_t(uint(p.first_pos + int(t)) % p.capacity);
    const uint d = simd * uint(kInt8Group) + lane;
    const bool value_plane = d >= uint(kHeadDim);
    const uint col = d % uint(kHeadDim);
    device int8_t *rings = value_plane ? values : keys;
    device int8_t *base = rings + (slot * size_t(p.kv_heads) + size_t(kv_head)) * size_t(kInt8HeadBytes);
    const size_t src = (size_t(t) * size_t(p.kv_heads) + size_t(kv_head)) * size_t(kHeadDim) + size_t(col);
    const float x = (value_plane ? v : k)[src];
    float magnitude = fabs(x);
    for (int offset = kInt8Group / 2; offset > 0; offset >>= 1) {
        const float other = simd_shuffle_xor(magnitude, ushort(offset));
        magnitude = magnitude != magnitude || other != other ? NAN : max(magnitude, other);
    }
    const half stored = half(magnitude / 127.f);
    const float quotient = x / float(stored);
    int code = 0;
    if (as_type<ushort>(stored) != 0 && !isnan(quotient)) {
        code = int(clamp(rint(quotient), -127.f, 127.f));
    }
    base[col] = int8_t(code);
    if (col % uint(kInt8Group) == 0u) {
        reinterpret_cast<device half *>(base + kHeadDim)[col / uint(kInt8Group)] = stored;
    }
}

template <typename Ring, uint N_Q>
inline void prefill_batch_body(
    constant BatchParams &p,
    device float *out,
    const device Ring *keys,
    const device Ring *values,
    device atomic_int *status,
    const device float *q,
    const device float *relative,
    const device float *table,
    const device float *sinks,
    const device float *gates,
    device float *part,
    const device float *k_in,
    const device float *v_in,
    threadgroup half *tg_kv,
    threadgroup float *tg_s,
    uint tid,
    uint3 gid) {
    constexpr uint kBQ = N_Q * 8u;
    constexpr uint kSGs = uint(kSlice) * N_Q;
    constexpr uint kThreads = kSGs * 32u;

    const int last_pos = p.first_pos + int(p.n_tokens) - 1;
    if (p.first_pos < 0 || last_pos >= kWordMax) return;

    const uint group = p.query_heads / p.kv_heads;
    const uint n_slices = (group + uint(kSlice) - 1u) / uint(kSlice);
    const uint kh = gid.x / n_slices;
    const uint h_slice = gid.x % n_slices;
    const uint q0 = gid.y * kBQ;
    const uint split = gid.z;
    if (kh >= p.kv_heads || q0 >= p.n_tokens || split >= p.n_splits) return;

    const uint heads = min(group - h_slice * uint(kSlice), uint(kSlice));
    const uint head0 = kh * group + h_slice * uint(kSlice);

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint sg_h = sg / N_Q;
    const uint sg_q = sg % N_Q;
    const uint head = head0 + sg_h;
    const uint q_sg_base = q0 + sg_q * 8u;
    const bool sg_active = (sg_h < heads) && (q_sg_base < p.n_tokens);

    threadgroup float *my_s = tg_s + sg * (8u * kPrefillBK);
    // Portable one-time lane->row probe for simdgroup_float8x8::thread_elements().
    {
        const uint r_el = lane >> 2u;
        const uint c_el = (lane & 3u) * 2u;
        my_s[r_el * 8u + c_el + 0u] = float(r_el);
        my_s[r_el * 8u + c_el + 1u] = float(r_el);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 row_probe;
    simdgroup_load(row_probe, my_s, 8u, ulong2(0, 0), false);
    const uint my_r0 = uint(row_probe.thread_elements()[0]);
    const uint my_r1 = uint(row_probe.thread_elements()[1]);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Stage each active SG's [8, 128] Q slice through my_s (2 x 64-col halves = 1 KiB).
    simdgroup_half8x8 q_reg[kPrefillDTiles];
    simdgroup_float8x8 o_acc[kPrefillDTiles];
    threadgroup half *my_q = (threadgroup half *)my_s;
    for (uint d_half = 0u; d_half < 2u; ++d_half) {
        const uint d_off = d_half * 64u;
        if (sg_active) {
            for (uint idx = lane; idx < 8u * 16u; idx += 32u) {
                const uint r = idx >> 4u;
                const uint c4 = (idx & 15u) << 2u;
                const uint t = q_sg_base + r;
                if (t < p.n_tokens) {
                    const device float *q_row =
                        q + (size_t(t) * size_t(p.query_heads) + size_t(head)) * size_t(kHeadDim);
                    *(threadgroup half4 *)(my_q + r * 64u + c4) =
                        half4(float4(*(const device packed_float4 *)(q_row + d_off + c4)));
                } else {
                    *(threadgroup half4 *)(my_q + r * 64u + c4) = half4(0.0h);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0u; dt < 8u; ++dt) {
            const uint d_idx = d_half * 8u + dt;
            if (sg_active) {
                simdgroup_load(q_reg[d_idx], my_q + dt * 8u, 64u, ulong2(0, 0), false);
            }
            o_acc[d_idx] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_max[8];
    float l_sum[8];
    int q_starts[8];
    int q_ends[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_max[r] = -INFINITY;
        l_sum[r] = 0.0f;
        const uint t = q_sg_base + r;
        if (t < p.n_tokens) {
            const int qp = p.first_pos + int(t);
            q_ends[r] = qp;
            q_starts[r] = max(0, qp + 1 - int(p.capacity));
        } else {
            q_ends[r] = -1;
            q_starts[r] = 0;
        }
    }

    const uint q_count = min(kBQ, p.n_tokens - q0);
    const int tile_k_start = max(0, p.first_pos + int(q0) + 1 - int(p.capacity));
    const int tile_k_end = p.first_pos + int(q0 + q_count);
    const int tile_k_len = max(0, tile_k_end - tile_k_start);
    const int raw_split = (tile_k_len + int(p.n_splits) - 1) / int(p.n_splits);
    const int split_k = ((raw_split + int(kPrefillBK) - 1) / int(kPrefillBK)) * int(kPrefillBK);
    const int s_start = tile_k_start + int(split) * split_k;
    const int s_end = min(tile_k_end, s_start + split_k);

    const size_t rstride = ring_stride(keys);
    threadgroup half *my_p = (threadgroup half *)my_s;
    bool has_o = false;

    for (int k0 = s_start; k0 < s_end; k0 += int(kPrefillBK)) {
        // 1. Cooperative load of K[k0..k0+31, kh, 0..127] into tg_kv.
        for (uint idx = tid; idx < kPrefillBK * (uint(kHeadDim) / 4u); idx += kThreads) {
            const uint r = idx >> 5u;
            const uint d = (idx & 31u) << 2u;
            const int k_pos = k0 + int(r);
            if (k_pos < s_end) {
                if (p.read_new_from_in != 0u && k_pos >= p.first_pos) {
                    const size_t t_new = size_t(k_pos - p.first_pos);
                    const size_t src =
                        (t_new * size_t(p.kv_heads) + size_t(kh)) * size_t(kHeadDim);
                    *(threadgroup half4 *)(tg_kv + r * kPrefillKvStride + d) =
                        load_half4(k_in + src, d);
                } else {
                    const size_t cell = size_t(uint(k_pos) % p.capacity);
                    const size_t src = (cell * size_t(p.kv_heads) + size_t(kh)) * rstride;
                    *(threadgroup half4 *)(tg_kv + r * kPrefillKvStride + d) =
                        load_half4(keys + src, d);
                }
            } else {
                *(threadgroup half4 *)(tg_kv + r * kPrefillKvStride + d) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8, 32] = Q_reg[8, 128] @ K[32, 128]^T via hardware MMA.
        if (sg_active) {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0u; d < kPrefillDTiles; ++d) {
                simdgroup_half8x8 k_0, k_1, k_2, k_3;
                simdgroup_load(k_0, tg_kv + 0u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), true);
                simdgroup_load(k_1, tg_kv + 8u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), true);
                simdgroup_load(k_2, tg_kv + 16u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), true);
                simdgroup_load(k_3, tg_kv + 24u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, q_reg[d], k_0, s0);
                simdgroup_multiply_accumulate(s1, q_reg[d], k_1, s1);
                simdgroup_multiply_accumulate(s2, q_reg[d], k_2, s2);
                simdgroup_multiply_accumulate(s3, q_reg[d], k_3, s3);
            }
            simdgroup_store(s0, my_s + 0u, kPrefillBK);
            simdgroup_store(s1, my_s + 8u, kPrefillBK);
            simdgroup_store(s2, my_s + 16u, kPrefillBK);
            simdgroup_store(s3, my_s + 24u, kPrefillBK);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Online FP32 softmax + learned relative bias (bias-free Phase-1 fast path).
            const int k_pos = k0 + int(lane);
            const int min_dist_tile = (p.first_pos + int(q_sg_base)) - (k0 + int(kPrefillBK) - 1);
            const bool need_bias = (min_dist_tile < int(p.relative_extent)) && (p.relative_dims > 0u);
            float row_alpha[8];
            bool any_rescaled = false;

            if (!need_bias) {
                for (uint r = 0u; r < 8u; ++r) {
                    const bool valid =
                        (k_pos >= q_starts[r]) && (k_pos <= q_ends[r]) && (k_pos < s_end);
                    const float sv = valid ? (my_s[r * kPrefillBK + lane] * kScale) : -INFINITY;
                    const float bmax = simd_max(sv);
                    const float old_m = m_max[r];
                    const float new_m = max(old_m, bmax);
                    const float alpha = (old_m == -INFINITY)
                                            ? 0.0f
                                            : ((new_m == old_m) ? 1.0f : precise::exp(old_m - new_m));
                    const float pv = (valid && new_m > -INFINITY) ? precise::exp(sv - new_m) : 0.0f;
                    const float rsum = simd_sum(pv);
                    my_p[r * kPrefillBK + lane] = half(pv);
                    m_max[r] = new_m;
                    l_sum[r] = fma(l_sum[r], alpha, rsum);
                    row_alpha[r] = alpha;
                    if (has_o && alpha != 1.0f) any_rescaled = true;
                }
            } else {
                for (uint r = 0u; r < 8u; ++r) {
                    const int dist = q_ends[r] - k_pos;
                    const bool valid =
                        (q_ends[r] >= 0) && (dist >= 0) && (dist < int(p.capacity)) && (k_pos < s_end);
                    float bias = 0.0f;
                    if (valid && dist < int(p.relative_extent)) {
                        const device float *rel_row =
                            relative +
                            (size_t(q_sg_base + r) * size_t(p.query_heads) + size_t(head)) *
                                size_t(p.relative_dims);
                        for (uint rd = 0u; rd < p.relative_dims; ++rd) {
                            bias = fma(rel_row[rd],
                                       table[size_t(rd) * size_t(p.relative_extent) + uint(dist)],
                                       bias);
                        }
                    }
                    const float sv = valid ? fma(my_s[r * kPrefillBK + lane], kScale, bias) : -INFINITY;
                    const float bmax = simd_max(sv);
                    const float old_m = m_max[r];
                    const float new_m = max(old_m, bmax);
                    const float alpha = (old_m == -INFINITY)
                                            ? 0.0f
                                            : ((new_m == old_m) ? 1.0f : precise::exp(old_m - new_m));
                    const float pv = (valid && new_m > -INFINITY) ? precise::exp(sv - new_m) : 0.0f;
                    const float rsum = simd_sum(pv);
                    my_p[r * kPrefillBK + lane] = half(pv);
                    m_max[r] = new_m;
                    l_sum[r] = fma(l_sum[r], alpha, rsum);
                    row_alpha[r] = alpha;
                    if (has_o && alpha != 1.0f) any_rescaled = true;
                }
            }

            // 4. Direct register-level O_acc rescaling (zero threadgroup roundtrip).
            if (any_rescaled) {
                const float a0 = row_alpha[my_r0];
                const float a1 = row_alpha[my_r1];
                for (uint d = 0u; d < kPrefillDTiles; ++d) {
                    o_acc[d].thread_elements()[0] *= a0;
                    o_acc[d].thread_elements()[1] *= a1;
                }
            }
            has_o = true;
        }

        // Wait for all SGs to finish reading K from tg_kv before loading V.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Cooperative load of V[k0..k0+31, kh, 0..127] into tg_kv.
        for (uint idx = tid; idx < kPrefillBK * (uint(kHeadDim) / 4u); idx += kThreads) {
            const uint r = idx >> 5u;
            const uint d = (idx & 31u) << 2u;
            const int k_pos = k0 + int(r);
            if (k_pos < s_end) {
                if (p.read_new_from_in != 0u && k_pos >= p.first_pos) {
                    const size_t t_new = size_t(k_pos - p.first_pos);
                    const size_t src =
                        (t_new * size_t(p.kv_heads) + size_t(kh)) * size_t(kHeadDim);
                    *(threadgroup half4 *)(tg_kv + r * kPrefillKvStride + d) =
                        load_half4(v_in + src, d);
                } else {
                    const size_t cell = size_t(uint(k_pos) % p.capacity);
                    const size_t src = (cell * size_t(p.kv_heads) + size_t(kh)) * rstride;
                    *(threadgroup half4 *)(tg_kv + r * kPrefillKvStride + d) =
                        load_half4(values + src, d);
                }
            } else {
                *(threadgroup half4 *)(tg_kv + r * kPrefillKvStride + d) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. O_acc += P[8, 32] @ V[32, 128] via hardware MMA.
        if (sg_active) {
            simdgroup_half8x8 p0, p1, p2, p3;
            simdgroup_load(p0, my_p + 0u, kPrefillBK, ulong2(0, 0), false);
            simdgroup_load(p1, my_p + 8u, kPrefillBK, ulong2(0, 0), false);
            simdgroup_load(p2, my_p + 16u, kPrefillBK, ulong2(0, 0), false);
            simdgroup_load(p3, my_p + 24u, kPrefillBK, ulong2(0, 0), false);
            for (uint d = 0u; d < kPrefillDTiles; ++d) {
                simdgroup_half8x8 v_0, v_1, v_2, v_3;
                simdgroup_load(v_0, tg_kv + 0u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), false);
                simdgroup_load(v_1, tg_kv + 8u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), false);
                simdgroup_load(v_2, tg_kv + 16u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), false);
                simdgroup_load(v_3, tg_kv + 24u * kPrefillKvStride + d * 8u, kPrefillKvStride, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[d], p0, v_0, o_acc[d]);
                simdgroup_multiply_accumulate(o_acc[d], p1, v_1, o_acc[d]);
                simdgroup_multiply_accumulate(o_acc[d], p2, v_2, o_acc[d]);
                simdgroup_multiply_accumulate(o_acc[d], p3, v_3, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;

    const uint r_el = lane >> 2u;
    const uint c_el = (lane & 3u) * 2u;
    const uint t_row = q_sg_base + r_el;
    const bool row_valid = (t_row < p.n_tokens);

    if (p.n_splits == 1u) {
        // Single-split fused epilogue: fold sink, apply sigmoid gate, check finiteness, write out.
        float scale_o = 0.0f;
        bool sink_bad = false;
        if (row_valid) {
            const float sink = sinks[size_t(t_row) * size_t(p.query_heads) + size_t(head)];
            sink_bad = !isfinite(sink);
            const float top = fmax(m_max[r_el], sink);
            const float alpha = (m_max[r_el] == -INFINITY) ? 0.0f : precise::exp(m_max[r_el] - top);
            const float denom = fma(alpha, l_sum[r_el], precise::exp(sink - top));
            scale_o = precise::divide(alpha, denom);
        }
        const size_t row_off =
            (size_t(t_row) * size_t(p.query_heads) + size_t(head)) * size_t(kHeadDim);
        bool any_bad = sink_bad;
        for (uint d = 0u; d < kPrefillDTiles; ++d) {
            simdgroup_store(o_acc[d], my_s, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                for (uint k = 0u; k < 2u; ++k) {
                    const uint col = d * 8u + c_el + k;
                    const float gate_logit = gates[row_off + size_t(col)];
                    const float gate = precise::divide(1.0f, 1.0f + precise::exp(-gate_logit));
                    const float result = my_s[r_el * 8u + c_el + k] * scale_o * gate;
                    if (!isfinite(result) || !isfinite(gate_logit)) any_bad = true;
                    out[row_off + size_t(col)] = result;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (any_bad) {
            atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
        }
    } else {
        // Multi-split epilogue: write (peak, sum, acc[0..127]) to partials for finish_batch.
        if (lane == 0u) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint t = q_sg_base + r;
                if (t < p.n_tokens) {
                    const size_t cell =
                        ((size_t(t) * size_t(p.query_heads) + size_t(head)) * size_t(p.n_splits) +
                         size_t(split)) *
                        size_t(kPartial);
                    part[cell] = m_max[r];
                    part[cell + 1u] = l_sum[r];
                }
            }
        }
        const size_t my_cell =
            ((size_t(t_row) * size_t(p.query_heads) + size_t(head)) * size_t(p.n_splits) +
             size_t(split)) *
            size_t(kPartial);
        for (uint d = 0u; d < kPrefillDTiles; ++d) {
            simdgroup_store(o_acc[d], my_s, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                const uint col = d * 8u + c_el;
                part[my_cell + 2u + size_t(col)] = my_s[r_el * 8u + c_el];
                part[my_cell + 2u + size_t(col + 1u)] = my_s[r_el * 8u + c_el + 1u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_REL_PREFILL_KERNEL(SUFFIX, RING, NQ, BQ)                                            \
kernel void relative_attention_prefill_q##BQ##SUFFIX(                                              \
    constant BatchParams &p [[buffer(12)]],                                                        \
    device float *out [[buffer(0)]],                                                               \
    const device RING *keys [[buffer(1)]],                                                         \
    const device RING *values [[buffer(2)]],                                                       \
    device atomic_int *status [[buffer(3)]],                                                       \
    const device float *q [[buffer(4)]],                                                           \
    const device float *relative [[buffer(5)]],                                                    \
    const device float *table [[buffer(6)]],                                                       \
    const device float *sinks [[buffer(7)]],                                                       \
    const device float *gates [[buffer(8)]],                                                       \
    device float *part [[buffer(9)]],                                                              \
    const device float *k_in [[buffer(10)]],                                                       \
    const device float *v_in [[buffer(11)]],                                                       \
    uint tid [[thread_index_in_threadgroup]],                                                      \
    uint3 gid [[threadgroup_position_in_grid]]) {                                                  \
    threadgroup half tg_kv[kPrefillBK * kPrefillKvStride];                                         \
    threadgroup float tg_s[uint(kSlice) * (NQ) * 8u * kPrefillBK];                                 \
    prefill_batch_body<RING, (NQ)>(                                                                \
        p, out, keys, values, status, q, relative, table, sinks, gates, part, k_in, v_in, tg_kv,   \
        tg_s, tid, gid);                                                                           \
}

DEFINE_REL_PREFILL_KERNEL(, float, 1u, 8)
DEFINE_REL_PREFILL_KERNEL(, float, 2u, 16)
DEFINE_REL_PREFILL_KERNEL(_f16, half, 1u, 8)
DEFINE_REL_PREFILL_KERNEL(_f16, half, 2u, 16)
DEFINE_REL_PREFILL_KERNEL(_int8, int8_t, 1u, 8)
DEFINE_REL_PREFILL_KERNEL(_int8, int8_t, 2u, 16)

// Folds `p.n_splits` (<= 16) partials per `(tok, head)` against `sink`, applies sigmoid gate,
// checks finiteness, and writes `out[(tok * query_heads + head) * 128 + d]`.
// Grid = (query_heads * 128, n_tokens, 1), TG = (128, 1, 1).
kernel void relative_attention_finish_batch(
    constant BatchParams &p [[buffer(12)]],
    device float *out [[buffer(0)]],
    device atomic_int *status [[buffer(3)]],
    const device float *sinks [[buffer(7)]],
    const device float *gates [[buffer(8)]],
    device float *part [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
    const int last_pos = p.first_pos + int(p.n_tokens) - 1;
    if (p.first_pos < 0 || last_pos >= kWordMax) return;
    const uint head = gid.x;
    const uint tok = gid.y;
    if (head >= p.query_heads || tok >= p.n_tokens) return;

    const size_t th = size_t(tok) * size_t(p.query_heads) + size_t(head);
    const size_t base = th * size_t(p.n_splits);
    const float sink = sinks[th];
    float top = sink;
    for (uint s = 0u; s < p.n_splits; ++s) {
        top = fmax(top, part[(base + size_t(s)) * size_t(kPartial)]);
    }
    float sum = precise::exp(sink - top);
    float value = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        const size_t cell = (base + size_t(s)) * size_t(kPartial);
        const float pk = part[cell];
        const float mass = (pk == -INFINITY) ? 0.0f : precise::exp(pk - top);
        sum = fma(mass, part[cell + 1u], sum);
        value = fma(mass, part[cell + 2u + size_t(d)], value);
    }
    const size_t out_off = th * size_t(kHeadDim) + size_t(d);
    const float gate_logit = gates[out_off];
    const float gate = precise::divide(1.0f, 1.0f + precise::exp(-gate_logit));
    const float result = (value / sum) * gate;
    if (!isfinite(result) || !isfinite(gate_logit) || (d == 0u && !isfinite(sink))) {
        atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    out[out_off] = result;
}
