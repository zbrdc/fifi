// Routed expert half-precision matvec against a dense expert stack: for each active slot s in
// [0, n_used), reads id = ids[s] on the device and writes
//   y[s * y_slot_stride + r] = sum over c of w_stack[id][r][c] * x_row[c]
// where x_row is x[0..cols] when x_per_slot == 0 (shared gate/up view) or x[s * cols ..] when
// x_per_slot != 0 (per-slot down view).
//
// Ids contract: an id outside [0, n_expert) writes the quiet NaN 0x7fc00000 to that slot's rows
// and reads no weight, matching CUDA's matvec_expert guard. A weight that is not finite sets the
// frame's nonfinite flag and leaves its row unwritten.
//
// One SIMD group (32 lanes) reads one weight row; a threadgroup of eight groups covers eight rows
// of one slot, so the grid is (ceil(rows / 8), n_used).
//
// The layout of ExpertParams matches Rust ExpertParams in resident/matvec_expert.rs.

#include <metal_stdlib>
using namespace metal;

struct ExpertParams {
  uint rows;
  uint cols;
  uint n_expert;
  uint n_used;
  uint y_slot_stride;
  uint x_per_slot;
  uint vector;
  uint _pad;
};

constant constexpr uint kLanes = 32;
constant constexpr uint kGroups = 8;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;

static inline float widen(ushort code) { return as_type<float>(uint(code) << 16); }

static inline float widen(half code) { return float(code); }

static inline void widen8(ushort /* tag */, uint4 packed, thread float *out) {
  const uint codes[4] = {packed.x, packed.y, packed.z, packed.w};
  for (uint i = 0; i < 4; ++i) {
    out[2 * i] = as_type<float>(codes[i] << 16);
    out[2 * i + 1] = as_type<float>(codes[i] & 0xffff0000u);
  }
}

static inline void widen8(half /* tag */, uint4 packed, thread float *out) {
  const float4 lo = float4(as_type<half4>(uint2(packed.x, packed.y)));
  const float4 hi = float4(as_type<half4>(uint2(packed.z, packed.w)));
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = lo.z;
  out[3] = lo.w;
  out[4] = hi.x;
  out[5] = hi.y;
  out[6] = hi.z;
  out[7] = hi.w;
}

template <typename Code>
static void matvec_expert_body(device const Code *w_stack, device const int *ids,
                               device const float *x, device float *y,
                               device atomic_uint *nonfinite, constant ExpertParams &p, uint lane,
                               uint group, uint2 gid) {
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

  const size_t expert_rows = size_t(uint(id)) * size_t(p.rows) + size_t(row);
  device const Code *wrow = w_stack + expert_rows * size_t(p.cols);
  device const float *xrow =
      (p.x_per_slot != 0u) ? (x + size_t(slot) * size_t(p.cols)) : x;

  float acc = 0.0f;
  bool bad = false;
  uint wide = 0u;
  if (p.vector != 0u) {
    wide = p.cols / (kLanes * 8u) * (kLanes * 8u);
    device const uint4 *wv = reinterpret_cast<device const uint4 *>(wrow);
    for (uint base = 0; base < wide; base += kLanes * 8u) {
      const uint c = base + lane * 8u;
      float values[8];
      widen8(Code(0), wv[c / 8u], values);
      const float4 x0 = *reinterpret_cast<device const float4 *>(xrow + c);
      const float4 x1 = *reinterpret_cast<device const float4 *>(xrow + c + 4u);
      const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      for (uint i = 0; i < 8; ++i) {
        bad |= !isfinite(values[i]);
        acc = fma(values[i], xv[i], acc);
      }
    }
  }
  for (uint c = wide + lane; c < p.cols; c += kLanes) {
    const float value = widen(wrow[c]);
    bad |= !isfinite(value);
    acc = fma(value, xrow[c], acc);
  }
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

kernel void matvec_expert_f16(device const half *w_stack [[buffer(0)]],
                              device const int *ids [[buffer(1)]],
                              device const float *x [[buffer(2)]],
                              device float *y [[buffer(3)]],
                              device atomic_uint *nonfinite [[buffer(4)]],
                              constant ExpertParams &p [[buffer(5)]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint group [[simdgroup_index_in_threadgroup]],
                              uint2 gid [[threadgroup_position_in_grid]]) {
  matvec_expert_body(w_stack, ids, x, y, nonfinite, p, lane, group, gid);
}

kernel void matvec_expert_bf16(device const ushort *w_stack [[buffer(0)]],
                               device const int *ids [[buffer(1)]],
                               device const float *x [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               device atomic_uint *nonfinite [[buffer(4)]],
                               constant ExpertParams &p [[buffer(5)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint group [[simdgroup_index_in_threadgroup]],
                               uint2 gid [[threadgroup_position_in_grid]]) {
  matvec_expert_body(w_stack, ids, x, y, nonfinite, p, lane, group, gid);
}
