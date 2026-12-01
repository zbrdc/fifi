// Resident NVFP4 (ModelOpt E2M1 + per-16 E4M3FN scale + f32 outer) and MXFP8 (E4M3FN +
// per-32 E8M0 scale) matrix-vector product on Metal.
//
// One simdgroup (32 threads) computes one output row y[row] = outer * dot(W[row, :], x[:]).
// Supports byte offsets into the codes and scales buffers so an expert slice inside a mapped
// safetensors stack can be read zero-copy regardless of sub-word alignment.

#include <metal_stdlib>
using namespace metal;

struct FpQuantParams {
  uint rows;
  uint cols;
  uint mode;       // 0 = NVFP4 (group 16), 1 = MXFP8 (group 32)
  uint codes_off;  // byte offset inside codes buffer
  uint scales_off; // byte offset inside scales buffer
  float outer;     // f32 per-matrix outer multiplier
  uint _pad0;
  uint _pad1;
};

struct InklingActParams {
  uint n_pairs;
  float gate_cap;
  float up_cap;
  uint _pad;
};

struct WeightedAddParams {
  uint len;
  float scale;
  uint _pad0;
  uint _pad1;
};

constant constexpr uint kFpGroups = 8u;
constant constexpr uint kMaxMoeExperts = 32u;

struct FpQuantMoeEntry {
  uint expert_id;
  float w13_outer;
  float w2_outer;
  float route_weight;
};

struct FpQuantMoeParams {
  uint n_pairs;
  uint hidden;
  uint n_used;
  uint mode;
  uint codes_off;
  uint scales_off;
  uint expert_code_stride;
  uint expert_scale_stride;
  float gate_cap;
  float up_cap;
  uint _pad0;
  uint _pad1;
  FpQuantMoeEntry entries[kMaxMoeExperts];
};

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float decode_e4m3(uchar code) {
  const uint exp = (uint(code) >> 3u) & 15u;
  const uint frac = uint(code) & 7u;
  float mag;
  if (exp == 0u) {
    mag = float(frac) * (1.0f / 512.0f);
  } else if (exp == 15u && frac == 7u) {
    mag = as_type<float>(0x7fc00000u);
  } else {
    mag = as_type<float>(((exp + 120u) << 23u) | (frac << 20u));
  }
  return ((code & 128u) != 0u) ? -mag : mag;
}

static inline float decode_e8m0(uchar code) {
  if (code == 255u) {
    return as_type<float>(0x7fc00000u);
  }
  const uint bits = (code == 0u) ? (1u << 22u) : (uint(code) << 23u);
  return as_type<float>(bits);
}

kernel void fp_quant_matvec(device const uchar *codes_base [[buffer(0)]],
                            device const uchar *scales_base [[buffer(1)]],
                            device const float *x [[buffer(2)]],
                            device float *y [[buffer(3)]],
                            constant FpQuantParams &p [[buffer(4)]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]],
                            uint gid [[threadgroup_position_in_grid]]) {
  const uint row = gid * kFpGroups + group;
  if (row >= p.rows) return;
  device const uchar *codes = codes_base + size_t(p.codes_off);
  device const uchar *scales = scales_base + size_t(p.scales_off);
  float acc = 0.0f;

  if (p.mode == 0u) {
    // NVFP4: group size 16, 8 packed bytes + 1 E4M3FN scale per group.
    const uint n_groups = p.cols >> 4u;
    const size_t row_code_off = size_t(row) * size_t(p.cols >> 1u);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + c_off));
      const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + c_off + 4u));
      device const float *xp = x + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                               kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
      const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                               kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
      const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                               kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
      const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                               kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
      const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                         (metal::dot(w2, x2) + metal::dot(w3, x3));
      acc = fma(sc, gdot, acc);
    }
  } else {
    // MXFP8: group size 32, 32 E4M3FN bytes + 1 E8M0 scale per group.
    const uint n_groups = p.cols >> 5u;
    const size_t row_code_off = size_t(row) * size_t(p.cols);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 32u;
      const uint x_off = g << 5u;
      float gdot = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        gdot = fma(decode_e4m3(codes[c_off + size_t(i)]), x[x_off + i], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  }

  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y[row] = sum * p.outer;
  }
}

static inline float inkling_softcap(float x, float cap) {
  return cap * precise::tanh(precise::divide(x, cap));
}

kernel void fp_quant_softcap_swiglu(device const float *pairs [[buffer(0)]],
                                    device float *out [[buffer(1)]],
                                    constant InklingActParams &p [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.n_pairs) return;
  const float gate = pairs[2u * tid];
  const float up = pairs[2u * tid + 1u];
  const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
  out[tid] = inkling_softcap(gate, p.gate_cap) * sig * inkling_softcap(up, p.up_cap);
}

kernel void fp_quant_weighted_add(device float *dst [[buffer(0)]],
                                  device const float *src [[buffer(1)]],
                                  constant WeightedAddParams &p [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
  if (tid >= p.len) return;
  dst[tid] = fma(p.scale, src[tid], dst[tid]);
}

// Fused parallel multi-expert w13 + softcap SwiGLU: grid = (ceil(n_pairs/8)*256, n_used, 1).
// Each simdgroup computes one (gate = 2*pair, up = 2*pair+1) row pair in a single pass over x.
kernel void fp_quant_moe_w13_swiglu(device const uchar *codes_base [[buffer(0)]],
                                    device const uchar *scales_base [[buffer(1)]],
                                    device const float *x [[buffer(2)]],
                                    device float *mid [[buffer(3)]],
                                    constant FpQuantMoeParams &p [[buffer(4)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint group [[simdgroup_index_in_threadgroup]],
                                    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint pair = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (pair >= p.n_pairs || slot >= p.n_used) return;
  const FpQuantMoeEntry e = p.entries[slot];
  if (e.w13_outer == 0.0f || e.w2_outer == 0.0f || e.route_weight == 0.0f) {
    if (lane == 0u) {
      mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] = 0.0f;
    }
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(e.expert_id) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(e.expert_id) * size_t(p.expert_scale_stride);
  const uint row_g = 2u * pair;
  const uint row_u = row_g + 1u;
  float acc_g = 0.0f;
  float acc_u = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.hidden >> 4u;
    const size_t row_cbytes = size_t(p.hidden >> 1u);
    const size_t rg_c = size_t(row_g) * row_cbytes;
    const size_t ru_c = size_t(row_u) * row_cbytes;
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      device const float *xp = x + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const size_t goff = size_t(g) * 8u;

      {
        const float sc = decode_e4m3(scales[rg_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                           (metal::dot(w2, x2) + metal::dot(w3, x3));
        acc_g = fma(sc, gdot, acc_g);
      }
      {
        const float sc = decode_e4m3(scales[ru_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                           (metal::dot(w2, x2) + metal::dot(w3, x3));
        acc_u = fma(sc, gdot, acc_u);
      }
    }
  } else {
    const uint n_groups = p.hidden >> 5u;
    const size_t rg_c = size_t(row_g) * size_t(p.hidden);
    const size_t ru_c = size_t(row_u) * size_t(p.hidden);
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc_g = decode_e8m0(scales[rg_s + size_t(g)]);
      const float sc_u = decode_e8m0(scales[ru_s + size_t(g)]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float dg = 0.0f;
      float du = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        const float xv = x[x_off + i];
        dg = fma(decode_e4m3(codes[rg_c + goff + size_t(i)]), xv, dg);
        du = fma(decode_e4m3(codes[ru_c + goff + size_t(i)]), xv, du);
      }
      acc_g = fma(sc_g, dg, acc_g);
      acc_u = fma(sc_u, du, acc_u);
    }
  }

  const float gate = simd_sum(acc_g) * e.w13_outer;
  const float up = simd_sum(acc_u) * e.w13_outer;
  if (lane == 0u) {
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
    mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] =
        inkling_softcap(gate, p.gate_cap) * sig * inkling_softcap(up, p.up_cap);
  }
}

// Parallel multi-expert w2: grid = (ceil(hidden/8)*256, n_used, 1).
kernel void fp_quant_moe_w2(device const uchar *codes_base [[buffer(0)]],
                            device const uchar *scales_base [[buffer(1)]],
                            device const float *mid [[buffer(2)]],
                            device float *y_slots [[buffer(3)]],
                            constant FpQuantMoeParams &p [[buffer(4)]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]],
                            uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (row >= p.hidden || slot >= p.n_used) return;
  const FpQuantMoeEntry e = p.entries[slot];
  if (e.w13_outer == 0.0f || e.w2_outer == 0.0f || e.route_weight == 0.0f) {
    if (lane == 0u) {
      y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = 0.0f;
    }
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(e.expert_id) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(e.expert_id) * size_t(p.expert_scale_stride);
  device const float *xs = mid + size_t(slot) * size_t(p.n_pairs);
  float acc = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.n_pairs >> 4u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs >> 1u);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + c_off));
      const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + c_off + 4u));
      device const float *xp = xs + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                               kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
      const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                               kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
      const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                               kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
      const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                               kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
      const float gdot = (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                         (metal::dot(w2, x2) + metal::dot(w3, x3));
      acc = fma(sc, gdot, acc);
    }
  } else {
    const uint n_groups = p.n_pairs >> 5u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 32u;
      const uint x_off = g << 5u;
      float gdot = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        gdot = fma(decode_e4m3(codes[c_off + size_t(i)]), xs[x_off + i], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  }

  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = sum * e.w2_outer;
  }
}

// Deterministic slot-ordered weighted reduction across active experts.
kernel void fp_quant_moe_reduce(device const float *y_slots [[buffer(0)]],
                                device float *out [[buffer(1)]],
                                constant FpQuantMoeParams &p [[buffer(2)]],
                                uint tid [[thread_position_in_grid]]) {
  if (tid >= p.hidden) return;
  float acc = 0.0f;
  for (uint s = 0u; s < p.n_used; ++s) {
    const FpQuantMoeEntry e = p.entries[s];
    if (e.w13_outer == 0.0f || e.w2_outer == 0.0f || e.route_weight == 0.0f) continue;
    acc = fma(e.route_weight, y_slots[size_t(s) * size_t(p.hidden) + size_t(tid)], acc);
  }
  out[tid] = acc;
}

struct FpQuantMoeRoutedParams {
  uint n_pairs;
  uint hidden;
  uint n_used;
  uint mode;
  uint codes_off;
  uint scales_off;
  uint expert_code_stride;
  uint expert_scale_stride;
  float gate_cap;
  float up_cap;
  uint n_experts;
  uint _pad1;
};

// Device-routed w13 + softcap SwiGLU consuming router_sigmoid ids/weights + outer tables directly.
kernel void fp_quant_moe_w13_swiglu_routed(device const uchar *codes_base [[buffer(0)]],
                                           device const uchar *scales_base [[buffer(1)]],
                                           device const float *x [[buffer(2)]],
                                           device float *mid [[buffer(3)]],
                                           device const int *ids [[buffer(4)]],
                                           device const float *weights [[buffer(5)]],
                                           device const float *w13_outer_tbl [[buffer(6)]],
                                           device const float *w2_outer_tbl [[buffer(7)]],
                                           constant FpQuantMoeRoutedParams &p [[buffer(8)]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint group [[simdgroup_index_in_threadgroup]],
                                           uint2 gid [[threadgroup_position_in_grid]]) {
  const uint pair = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (pair >= p.n_pairs || slot >= p.n_used) return;
  const int raw_id = ids[slot];
  if (raw_id < 0 || uint(raw_id) >= p.n_experts) {
    if (lane == 0u) mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] = 0.0f;
    return;
  }
  const uint eid = uint(raw_id);
  const float w13_outer = w13_outer_tbl[eid];
  const float w2_outer = w2_outer_tbl[eid];
  const float rw = weights[slot];
  if (w13_outer == 0.0f || w2_outer == 0.0f || rw == 0.0f) {
    if (lane == 0u) mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] = 0.0f;
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(eid) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(eid) * size_t(p.expert_scale_stride);
  const uint row_g = 2u * pair;
  const uint row_u = row_g + 1u;
  float acc_g = 0.0f;
  float acc_u = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.hidden >> 4u;
    const size_t row_cbytes = size_t(p.hidden >> 1u);
    const size_t rg_c = size_t(row_g) * row_cbytes;
    const size_t ru_c = size_t(row_u) * row_cbytes;
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      device const float *xp = x + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const size_t goff = size_t(g) * 8u;
      {
        const float sc = decode_e4m3(scales[rg_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + rg_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        acc_g = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                        (metal::dot(w2, x2) + metal::dot(w3, x3)), acc_g);
      }
      {
        const float sc = decode_e4m3(scales[ru_s + size_t(g)]);
        const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff));
        const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + ru_c + goff + 4u));
        const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                                 kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
        const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                                 kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
        const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                                 kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
        const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                                 kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
        acc_u = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                        (metal::dot(w2, x2) + metal::dot(w3, x3)), acc_u);
      }
    }
  } else {
    const uint n_groups = p.hidden >> 5u;
    const size_t rg_c = size_t(row_g) * size_t(p.hidden);
    const size_t ru_c = size_t(row_u) * size_t(p.hidden);
    const size_t rg_s = size_t(row_g) * size_t(n_groups);
    const size_t ru_s = size_t(row_u) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc_g = decode_e8m0(scales[rg_s + size_t(g)]);
      const float sc_u = decode_e8m0(scales[ru_s + size_t(g)]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float dg = 0.0f;
      float du = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        const float xv = x[x_off + i];
        dg = fma(decode_e4m3(codes[rg_c + goff + size_t(i)]), xv, dg);
        du = fma(decode_e4m3(codes[ru_c + goff + size_t(i)]), xv, du);
      }
      acc_g = fma(sc_g, dg, acc_g);
      acc_u = fma(sc_u, du, acc_u);
    }
  }
  const float gate = simd_sum(acc_g) * w13_outer;
  const float up = simd_sum(acc_u) * w13_outer;
  if (lane == 0u) {
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
    mid[size_t(slot) * size_t(p.n_pairs) + size_t(pair)] =
        inkling_softcap(gate, p.gate_cap) * sig * inkling_softcap(up, p.up_cap);
  }
}

kernel void fp_quant_moe_w2_routed(device const uchar *codes_base [[buffer(0)]],
                                   device const uchar *scales_base [[buffer(1)]],
                                   device const float *mid [[buffer(2)]],
                                   device float *y_slots [[buffer(3)]],
                                   device const int *ids [[buffer(4)]],
                                   device const float *weights [[buffer(5)]],
                                   device const float *w13_outer_tbl [[buffer(6)]],
                                   device const float *w2_outer_tbl [[buffer(7)]],
                                   constant FpQuantMoeRoutedParams &p [[buffer(8)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint group [[simdgroup_index_in_threadgroup]],
                                   uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.x * kFpGroups + group;
  const uint slot = gid.y;
  if (row >= p.hidden || slot >= p.n_used) return;
  const int raw_id = ids[slot];
  if (raw_id < 0 || uint(raw_id) >= p.n_experts) {
    if (lane == 0u) y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = 0.0f;
    return;
  }
  const uint eid = uint(raw_id);
  const float w13_outer = w13_outer_tbl[eid];
  const float w2_outer = w2_outer_tbl[eid];
  const float rw = weights[slot];
  if (w13_outer == 0.0f || w2_outer == 0.0f || rw == 0.0f) {
    if (lane == 0u) y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = 0.0f;
    return;
  }
  device const uchar *codes =
      codes_base + size_t(p.codes_off) + size_t(eid) * size_t(p.expert_code_stride);
  device const uchar *scales =
      scales_base + size_t(p.scales_off) + size_t(eid) * size_t(p.expert_scale_stride);
  device const float *xs = mid + size_t(slot) * size_t(p.n_pairs);
  float acc = 0.0f;

  if (p.mode == 0u) {
    const uint n_groups = p.n_pairs >> 4u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs >> 1u);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 8u;
      const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(codes + c_off));
      const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(codes + c_off + 4u));
      device const float *xp = xs + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const float4 w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
                               kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
      const float4 w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
                               kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
      const float4 w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
                               kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
      const float4 w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
                               kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
      acc = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                    (metal::dot(w2, x2) + metal::dot(w3, x3)), acc);
    }
  } else {
    const uint n_groups = p.n_pairs >> 5u;
    const size_t row_code_off = size_t(row) * size_t(p.n_pairs);
    const size_t row_scale_off = size_t(row) * size_t(n_groups);
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[row_scale_off + size_t(g)]);
      const size_t c_off = row_code_off + size_t(g) * 32u;
      const uint x_off = g << 5u;
      float gdot = 0.0f;
      for (uint i = 0u; i < 32u; ++i) {
        gdot = fma(decode_e4m3(codes[c_off + size_t(i)]), xs[x_off + i], gdot);
      }
      acc = fma(sc, gdot, acc);
    }
  }
  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y_slots[size_t(slot) * size_t(p.hidden) + size_t(row)] = sum * w2_outer;
  }
}

kernel void fp_quant_moe_reduce_routed(device const float *y_slots [[buffer(0)]],
                                       device float *out [[buffer(1)]],
                                       device const int *ids [[buffer(2)]],
                                       device const float *weights [[buffer(3)]],
                                       device const float *w13_outer_tbl [[buffer(4)]],
                                       device const float *w2_outer_tbl [[buffer(5)]],
                                       constant FpQuantMoeRoutedParams &p [[buffer(6)]],
                                       uint tid [[thread_position_in_grid]]) {
  if (tid >= p.hidden) return;
  float acc = 0.0f;
  for (uint s = 0u; s < p.n_used; ++s) {
    const int raw_id = ids[s];
    if (raw_id < 0 || uint(raw_id) >= p.n_experts) continue;
    const uint eid = uint(raw_id);
    const float rw = weights[s];
    if (w13_outer_tbl[eid] == 0.0f || w2_outer_tbl[eid] == 0.0f || rw == 0.0f) continue;
    acc = fma(rw, y_slots[size_t(s) * size_t(p.hidden) + size_t(tid)], acc);
  }
  out[tid] = acc;
}

// ============================================================================
// Expert-grouped multi-row MoE prefill (up to kMoeGroupTileM = 8 tokens per expert tile).
// Loads each expert's quantized weight row ONCE per tile and accumulates the exact same
// per-token FP32 dot product + simd_sum + softcap SwiGLU as fp_quant_moe_w13_swiglu / w2,
// then reduces per token in the exact original routing slot order.
// ============================================================================
constant constexpr uint kMoeGroupTileM = 8u;
constant constexpr uint kMoeInactivePair = 0xffffffffu;

struct FpQuantMoeGroup {
  uint expert_id;
  uint count;     // 1..=kMoeGroupTileM
  uint pair_base; // contiguous base index into mid / y_slots (pair_base..pair_base+count)
  uint _pad0;
  float w13_outer;
  float w2_outer;
  uint _pad1;
  uint _pad2;
  uint tok_idx[kMoeGroupTileM];
};

struct FpQuantMoeTokenSlot {
  uint pair_idx; // index into y_slots, or kMoeInactivePair if inactive
  float route_weight;
};

struct FpQuantMoeGroupedParams {
  uint n_pairs;
  uint hidden;
  uint n_groups;
  uint mode;
  uint codes_off;
  uint scales_off;
  uint expert_code_stride;
  uint expert_scale_stride;
  float gate_cap;
  float up_cap;
  uint n_tokens;
  uint max_used;
};

static inline void nvfp4_load16(device const uchar *cp,
                                thread float4 &w0, thread float4 &w1,
                                thread float4 &w2, thread float4 &w3) {
  const uchar4 c0 = uchar4(*(device const packed_uchar4 *)(cp));
  const uchar4 c1 = uchar4(*(device const packed_uchar4 *)(cp + 4u));
  w0 = float4(kE2M1[c0.x & 0x0fu], kE2M1[c0.x >> 4u],
              kE2M1[c0.y & 0x0fu], kE2M1[c0.y >> 4u]);
  w1 = float4(kE2M1[c0.z & 0x0fu], kE2M1[c0.z >> 4u],
              kE2M1[c0.w & 0x0fu], kE2M1[c0.w >> 4u]);
  w2 = float4(kE2M1[c1.x & 0x0fu], kE2M1[c1.x >> 4u],
              kE2M1[c1.y & 0x0fu], kE2M1[c1.y >> 4u]);
  w3 = float4(kE2M1[c1.z & 0x0fu], kE2M1[c1.z >> 4u],
              kE2M1[c1.w & 0x0fu], kE2M1[c1.w >> 4u]);
}

static inline float nvfp4_dot16_tg(float4 w0, float4 w1, float4 w2, float4 w3,
                                   threadgroup const float4 *xp) {
  return (metal::dot(w0, xp[0]) + metal::dot(w1, xp[1])) +
         (metal::dot(w2, xp[2]) + metal::dot(w3, xp[3]));
}

static inline float mxfp8_acc4_tg(float d, float w0, float w1, float w2, float w3,
                                  float4 xv) {
  d = fma(w0, xv.x, d);
  d = fma(w1, xv.y, d);
  d = fma(w2, xv.z, d);
  d = fma(w3, xv.w, d);
  return d;
}

static inline void finish_w13_slot(float acc_g, float acc_u,
                                   float w13_outer, float gate_cap, float up_cap,
                                   device float *mid, uint pair_idx, uint n_pairs,
                                   uint pair, uint lane) {
  const float gate = simd_sum(acc_g) * w13_outer;
  const float up = simd_sum(acc_u) * w13_outer;
  if (lane == 0u) {
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
    mid[size_t(pair_idx) * size_t(n_pairs) + size_t(pair)] =
        inkling_softcap(gate, gate_cap) * sig * inkling_softcap(up, up_cap);
  }
}

static inline void finish_w2_slot(float acc, float w2_outer,
                                  device float *y_slots, uint pair_idx,
                                  uint hidden, uint row, uint lane) {
  const float sum = simd_sum(acc);
  if (lane == 0u) {
    y_slots[size_t(pair_idx) * size_t(hidden) + size_t(row)] = sum * w2_outer;
  }
}

// Grid = (ceil(n_pairs / 8) * 256, n_groups, 1), TG = (256, 1, 1).
// Threadgroup-staged NVFP4 grouped w13 + softcap SwiGLU:
// Cooperatively stages 32 NVFP4 groups (512 floats) per token into 16 KB threadgroup SRAM
// once per threadgroup (shared across 8 simdgroups x gate+up = 16 rows), eliminating redundant
// L1/L2 activation reads while keeping exact scalar-register accumulation and contiguous mid writes.
kernel void fp_quant_moe_w13_swiglu_grouped_nvfp4(device const uchar *codes_base [[buffer(0)]],
                                                  device const uchar *scales_base [[buffer(1)]],
                                                  device const float *x [[buffer(2)]],
                                                  device float *mid [[buffer(3)]],
                                                  device const FpQuantMoeGroup *groups [[buffer(4)]],
                                                  constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint group [[simdgroup_index_in_threadgroup]],
                                                  uint2 gid [[threadgroup_position_in_grid]]) {
  const uint gidx = gid.y;
  if (gidx >= p.n_groups) return;
  device const FpQuantMoeGroup &grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint pair = gid.x * kFpGroups + group;
  const bool valid_row = (pair < p.n_pairs);
  const uint tid = group * 32u + lane;
  const uint half_tok = tid >> 7u;
  const uint v4 = tid & 127u;
  const uint lb = lane << 2u;

  const uint n_groups = p.hidden >> 4u;
  const size_t row_cbytes = size_t(p.hidden >> 1u);
  const uint row_g = 2u * pair;
  const uint eid = grp.expert_id;
  device const uchar *codes_g = codes_base + size_t(p.codes_off) +
                                size_t(eid) * size_t(p.expert_code_stride) +
                                size_t(row_g) * row_cbytes;
  device const uchar *scales_g = scales_base + size_t(p.scales_off) +
                                 size_t(eid) * size_t(p.expert_scale_stride) +
                                 size_t(row_g) * size_t(n_groups);

  threadgroup float4 sx[kMoeGroupTileM][128];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

  for (uint g_base = 0u; g_base < n_groups; g_base += 32u) {
    const uint valid_v4 = min(32u, n_groups - g_base) << 2u;
    const uint x_base_f = g_base << 4u;
    for (uint k = 0u; k < count; k += 2u) {
      const uint kk = k + half_tok;
      if (kk < count && v4 < valid_v4) {
        device const float *src =
            x + size_t(grp.tok_idx[kk]) * size_t(p.hidden) + size_t(x_base_f + (v4 << 2u));
        sx[kk][v4] = float4(*(device const packed_float4 *)(src));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g = g_base + lane;
    if (valid_row && g < n_groups) {
      const size_t goff = size_t(g) * 8u;
      float4 w0, w1, w2, w3;
      if (count == 1u) {
        const float4 x0 = sx[0][lb + 0u];
        const float4 x1 = sx[0][lb + 1u];
        const float4 x2 = sx[0][lb + 2u];
        const float4 x3 = sx[0][lb + 3u];
        {
          const float sc = decode_e4m3(scales_g[g]);
          nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
          g0 = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                       (metal::dot(w2, x2) + metal::dot(w3, x3)), g0);
        }
        {
          const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
          nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
          u0 = fma(sc, (metal::dot(w0, x0) + metal::dot(w1, x1)) +
                       (metal::dot(w2, x2) + metal::dot(w3, x3)), u0);
        }
      } else if (count == 2u) {
        {
          const float sc = decode_e4m3(scales_g[g]);
          nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
          g0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), g0);
          g1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), g1);
        }
        {
          const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
          nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
          u0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), u0);
          u1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), u1);
        }
      } else if (count <= 4u) {
        {
          const float sc = decode_e4m3(scales_g[g]);
          nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
          g0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), g0);
          g1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), g1);
          g2 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[2][lb]), g2);
          if (count > 3u) g3 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[3][lb]), g3);
        }
        {
          const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
          nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
          u0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), u0);
          u1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), u1);
          u2 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[2][lb]), u2);
          if (count > 3u) u3 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[3][lb]), u3);
        }
      } else {
        {
          const float sc = decode_e4m3(scales_g[g]);
          nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
          g0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), g0);
          g1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), g1);
          g2 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[2][lb]), g2);
          g3 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[3][lb]), g3);
          g4 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[4][lb]), g4);
          if (count > 5u) g5 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[5][lb]), g5);
          if (count > 6u) g6 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[6][lb]), g6);
          if (count > 7u) g7 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[7][lb]), g7);
        }
        {
          const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
          nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
          u0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), u0);
          u1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), u1);
          u2 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[2][lb]), u2);
          u3 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[3][lb]), u3);
          u4 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[4][lb]), u4);
          if (count > 5u) u5 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[5][lb]), u5);
          if (count > 6u) u6 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[6][lb]), u6);
          if (count > 7u) u7 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[7][lb]), u7);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!valid_row) return;
  const uint pb = grp.pair_base;
  const float w13_outer = grp.w13_outer;
  finish_w13_slot(g0, u0, w13_outer, p.gate_cap, p.up_cap, mid, pb + 0u, p.n_pairs, pair, lane);
  if (count > 1u) finish_w13_slot(g1, u1, w13_outer, p.gate_cap, p.up_cap, mid, pb + 1u, p.n_pairs, pair, lane);
  if (count > 2u) finish_w13_slot(g2, u2, w13_outer, p.gate_cap, p.up_cap, mid, pb + 2u, p.n_pairs, pair, lane);
  if (count > 3u) finish_w13_slot(g3, u3, w13_outer, p.gate_cap, p.up_cap, mid, pb + 3u, p.n_pairs, pair, lane);
  if (count > 4u) finish_w13_slot(g4, u4, w13_outer, p.gate_cap, p.up_cap, mid, pb + 4u, p.n_pairs, pair, lane);
  if (count > 5u) finish_w13_slot(g5, u5, w13_outer, p.gate_cap, p.up_cap, mid, pb + 5u, p.n_pairs, pair, lane);
  if (count > 6u) finish_w13_slot(g6, u6, w13_outer, p.gate_cap, p.up_cap, mid, pb + 6u, p.n_pairs, pair, lane);
  if (count > 7u) finish_w13_slot(g7, u7, w13_outer, p.gate_cap, p.up_cap, mid, pb + 7u, p.n_pairs, pair, lane);
}

// Grid = (ceil(n_pairs / 8) * 256, n_groups, 1), TG = (256, 1, 1).
// Threadgroup-staged MXFP8 grouped w13 + softcap SwiGLU (two 16-float halves per 32-float group).
kernel void fp_quant_moe_w13_swiglu_grouped_mxfp8(device const uchar *codes_base [[buffer(0)]],
                                                  device const uchar *scales_base [[buffer(1)]],
                                                  device const float *x [[buffer(2)]],
                                                  device float *mid [[buffer(3)]],
                                                  device const FpQuantMoeGroup *groups [[buffer(4)]],
                                                  constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint group [[simdgroup_index_in_threadgroup]],
                                                  uint2 gid [[threadgroup_position_in_grid]]) {
  const uint gidx = gid.y;
  if (gidx >= p.n_groups) return;
  device const FpQuantMoeGroup &grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint pair = gid.x * kFpGroups + group;
  const bool valid_row = (pair < p.n_pairs);
  const uint tid = group * 32u + lane;
  const uint half_tok = tid >> 7u;
  const uint v4 = tid & 127u;
  const uint v4_grp = v4 >> 2u;   // 0..31 group within tile
  const uint v4_sub = v4 & 3u;    // 0..3 float4 within 16-float half
  const uint lb = lane << 2u;

  const uint n_groups = p.hidden >> 5u;
  const size_t row_cbytes = size_t(p.hidden);
  const uint row_g = 2u * pair;
  const uint eid = grp.expert_id;
  device const uchar *codes_g = codes_base + size_t(p.codes_off) +
                                size_t(eid) * size_t(p.expert_code_stride) +
                                size_t(row_g) * row_cbytes;
  device const uchar *scales_g = scales_base + size_t(p.scales_off) +
                                 size_t(eid) * size_t(p.expert_scale_stride) +
                                 size_t(row_g) * size_t(n_groups);

  threadgroup float4 sx[kMoeGroupTileM][128];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

  for (uint g_base = 0u; g_base < n_groups; g_base += 32u) {
    const uint valid_grps = min(32u, n_groups - g_base);
    const uint g = g_base + lane;
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float dg4 = 0.0f, dg5 = 0.0f, dg6 = 0.0f, dg7 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    float du4 = 0.0f, du5 = 0.0f, du6 = 0.0f, du7 = 0.0f;

    for (uint h_idx = 0u; h_idx < 2u; ++h_idx) {
      const uint half_off_f = h_idx << 4u;
      for (uint k = 0u; k < count; k += 2u) {
        const uint kk = k + half_tok;
        if (kk < count && v4_grp < valid_grps) {
          const uint x_f = ((g_base + v4_grp) << 5u) + half_off_f + (v4_sub << 2u);
          device const float *src = x + size_t(grp.tok_idx[kk]) * size_t(p.hidden) + size_t(x_f);
          sx[kk][v4] = float4(*(device const packed_float4 *)(src));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (valid_row && g < n_groups) {
        const size_t goff = size_t(g) * 32u + size_t(half_off_f);
        for (uint step = 0u; step < 4u; ++step) {
          const uint i = step << 2u;
          const uchar4 cg = uchar4(*(device const packed_uchar4 *)(codes_g + goff + i));
          const float wg0 = decode_e4m3(cg.x), wg1 = decode_e4m3(cg.y);
          const float wg2 = decode_e4m3(cg.z), wg3 = decode_e4m3(cg.w);
          const uchar4 cu = uchar4(*(device const packed_uchar4 *)(codes_g + row_cbytes + goff + i));
          const float wu0 = decode_e4m3(cu.x), wu1 = decode_e4m3(cu.y);
          const float wu2 = decode_e4m3(cu.z), wu3 = decode_e4m3(cu.w);
          const uint sidx = lb + step;
          {
            const float4 xv = sx[0][sidx];
            dg0 = mxfp8_acc4_tg(dg0, wg0, wg1, wg2, wg3, xv);
            du0 = mxfp8_acc4_tg(du0, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 1u) {
            const float4 xv = sx[1][sidx];
            dg1 = mxfp8_acc4_tg(dg1, wg0, wg1, wg2, wg3, xv);
            du1 = mxfp8_acc4_tg(du1, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 2u) {
            const float4 xv = sx[2][sidx];
            dg2 = mxfp8_acc4_tg(dg2, wg0, wg1, wg2, wg3, xv);
            du2 = mxfp8_acc4_tg(du2, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 3u) {
            const float4 xv = sx[3][sidx];
            dg3 = mxfp8_acc4_tg(dg3, wg0, wg1, wg2, wg3, xv);
            du3 = mxfp8_acc4_tg(du3, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 4u) {
            const float4 xv = sx[4][sidx];
            dg4 = mxfp8_acc4_tg(dg4, wg0, wg1, wg2, wg3, xv);
            du4 = mxfp8_acc4_tg(du4, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 5u) {
            const float4 xv = sx[5][sidx];
            dg5 = mxfp8_acc4_tg(dg5, wg0, wg1, wg2, wg3, xv);
            du5 = mxfp8_acc4_tg(du5, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 6u) {
            const float4 xv = sx[6][sidx];
            dg6 = mxfp8_acc4_tg(dg6, wg0, wg1, wg2, wg3, xv);
            du6 = mxfp8_acc4_tg(du6, wu0, wu1, wu2, wu3, xv);
          }
          if (count > 7u) {
            const float4 xv = sx[7][sidx];
            dg7 = mxfp8_acc4_tg(dg7, wg0, wg1, wg2, wg3, xv);
            du7 = mxfp8_acc4_tg(du7, wu0, wu1, wu2, wu3, xv);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row && g < n_groups) {
      const float sc_g = decode_e8m0(scales_g[g]);
      const float sc_u = decode_e8m0(scales_g[size_t(n_groups) + size_t(g)]);
      g0 = fma(sc_g, dg0, g0); u0 = fma(sc_u, du0, u0);
      if (count > 1u) { g1 = fma(sc_g, dg1, g1); u1 = fma(sc_u, du1, u1); }
      if (count > 2u) { g2 = fma(sc_g, dg2, g2); u2 = fma(sc_u, du2, u2); }
      if (count > 3u) { g3 = fma(sc_g, dg3, g3); u3 = fma(sc_u, du3, u3); }
      if (count > 4u) { g4 = fma(sc_g, dg4, g4); u4 = fma(sc_u, du4, u4); }
      if (count > 5u) { g5 = fma(sc_g, dg5, g5); u5 = fma(sc_u, du5, u5); }
      if (count > 6u) { g6 = fma(sc_g, dg6, g6); u6 = fma(sc_u, du6, u6); }
      if (count > 7u) { g7 = fma(sc_g, dg7, g7); u7 = fma(sc_u, du7, u7); }
    }
  }

  if (!valid_row) return;
  const uint pb = grp.pair_base;
  const float w13_outer = grp.w13_outer;
  finish_w13_slot(g0, u0, w13_outer, p.gate_cap, p.up_cap, mid, pb + 0u, p.n_pairs, pair, lane);
  if (count > 1u) finish_w13_slot(g1, u1, w13_outer, p.gate_cap, p.up_cap, mid, pb + 1u, p.n_pairs, pair, lane);
  if (count > 2u) finish_w13_slot(g2, u2, w13_outer, p.gate_cap, p.up_cap, mid, pb + 2u, p.n_pairs, pair, lane);
  if (count > 3u) finish_w13_slot(g3, u3, w13_outer, p.gate_cap, p.up_cap, mid, pb + 3u, p.n_pairs, pair, lane);
  if (count > 4u) finish_w13_slot(g4, u4, w13_outer, p.gate_cap, p.up_cap, mid, pb + 4u, p.n_pairs, pair, lane);
  if (count > 5u) finish_w13_slot(g5, u5, w13_outer, p.gate_cap, p.up_cap, mid, pb + 5u, p.n_pairs, pair, lane);
  if (count > 6u) finish_w13_slot(g6, u6, w13_outer, p.gate_cap, p.up_cap, mid, pb + 6u, p.n_pairs, pair, lane);
  if (count > 7u) finish_w13_slot(g7, u7, w13_outer, p.gate_cap, p.up_cap, mid, pb + 7u, p.n_pairs, pair, lane);
}

// Grid = (ceil(hidden / 16) * 256, n_groups, 1), TG = (256, 1, 1).
// Threadgroup-staged 2-row-per-simdgroup (16 rows/TG) NVFP4 grouped w2:
// Reads contiguous mid[pair_base..pair_base+count] once per 16 output rows into 16 KB TG SRAM,
// cutting L1/L2 activation reads 16x and eliminating scattered mid/y_slots indexing.
kernel void fp_quant_moe_w2_grouped_nvfp4(device const uchar *codes_base [[buffer(0)]],
                                          device const uchar *scales_base [[buffer(1)]],
                                          device const float *mid [[buffer(2)]],
                                          device float *y_slots [[buffer(3)]],
                                          device const FpQuantMoeGroup *groups [[buffer(4)]],
                                          constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint group [[simdgroup_index_in_threadgroup]],
                                          uint2 gid [[threadgroup_position_in_grid]]) {
  const uint gidx = gid.y;
  if (gidx >= p.n_groups) return;
  device const FpQuantMoeGroup &grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint row0 = (gid.x * kFpGroups + group) * 2u;
  const uint row1 = row0 + 1u;
  const bool valid0 = (row0 < p.hidden);
  const bool valid1 = (row1 < p.hidden);
  const uint tid = group * 32u + lane;
  const uint half_tok = tid >> 7u;
  const uint v4 = tid & 127u;
  const uint lb = lane << 2u;

  const uint n_groups = p.n_pairs >> 4u;
  const size_t row_cbytes = size_t(p.n_pairs >> 1u);
  const uint eid = grp.expert_id;
  const uint pb = grp.pair_base;
  device const uchar *codes0 = codes_base + size_t(p.codes_off) +
                               size_t(eid) * size_t(p.expert_code_stride) +
                               size_t(row0) * row_cbytes;
  device const uchar *scales0 = scales_base + size_t(p.scales_off) +
                                size_t(eid) * size_t(p.expert_scale_stride) +
                                size_t(row0) * size_t(n_groups);

  threadgroup float4 sx[kMoeGroupTileM][128];

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

  for (uint g_base = 0u; g_base < n_groups; g_base += 32u) {
    const uint valid_v4 = min(32u, n_groups - g_base) << 2u;
    const uint m_base_f = g_base << 4u;
    for (uint k = 0u; k < count; k += 2u) {
      const uint kk = k + half_tok;
      if (kk < count && v4 < valid_v4) {
        device const float *src =
            mid + size_t(pb + kk) * size_t(p.n_pairs) + size_t(m_base_f + (v4 << 2u));
        sx[kk][v4] = float4(*(device const packed_float4 *)(src));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g = g_base + lane;
    if (g < n_groups) {
      const size_t goff = size_t(g) * 8u;
      float4 w0, w1, w2, w3;
      if (valid0) {
        const float sc = decode_e4m3(scales0[g]);
        nvfp4_load16(codes0 + goff, w0, w1, w2, w3);
        a0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), a0);
        if (count > 1u) a1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), a1);
        if (count > 2u) a2 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[2][lb]), a2);
        if (count > 3u) a3 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[3][lb]), a3);
        if (count > 4u) a4 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[4][lb]), a4);
        if (count > 5u) a5 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[5][lb]), a5);
        if (count > 6u) a6 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[6][lb]), a6);
        if (count > 7u) a7 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[7][lb]), a7);
      }
      if (valid1) {
        const float sc = decode_e4m3(scales0[size_t(n_groups) + size_t(g)]);
        nvfp4_load16(codes0 + row_cbytes + goff, w0, w1, w2, w3);
        b0 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[0][lb]), b0);
        if (count > 1u) b1 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[1][lb]), b1);
        if (count > 2u) b2 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[2][lb]), b2);
        if (count > 3u) b3 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[3][lb]), b3);
        if (count > 4u) b4 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[4][lb]), b4);
        if (count > 5u) b5 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[5][lb]), b5);
        if (count > 6u) b6 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[6][lb]), b6);
        if (count > 7u) b7 = fma(sc, nvfp4_dot16_tg(w0, w1, w2, w3, &sx[7][lb]), b7);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float w2_outer = grp.w2_outer;
  if (valid0) {
    finish_w2_slot(a0, w2_outer, y_slots, pb + 0u, p.hidden, row0, lane);
    if (count > 1u) finish_w2_slot(a1, w2_outer, y_slots, pb + 1u, p.hidden, row0, lane);
    if (count > 2u) finish_w2_slot(a2, w2_outer, y_slots, pb + 2u, p.hidden, row0, lane);
    if (count > 3u) finish_w2_slot(a3, w2_outer, y_slots, pb + 3u, p.hidden, row0, lane);
    if (count > 4u) finish_w2_slot(a4, w2_outer, y_slots, pb + 4u, p.hidden, row0, lane);
    if (count > 5u) finish_w2_slot(a5, w2_outer, y_slots, pb + 5u, p.hidden, row0, lane);
    if (count > 6u) finish_w2_slot(a6, w2_outer, y_slots, pb + 6u, p.hidden, row0, lane);
    if (count > 7u) finish_w2_slot(a7, w2_outer, y_slots, pb + 7u, p.hidden, row0, lane);
  }
  if (valid1) {
    finish_w2_slot(b0, w2_outer, y_slots, pb + 0u, p.hidden, row1, lane);
    if (count > 1u) finish_w2_slot(b1, w2_outer, y_slots, pb + 1u, p.hidden, row1, lane);
    if (count > 2u) finish_w2_slot(b2, w2_outer, y_slots, pb + 2u, p.hidden, row1, lane);
    if (count > 3u) finish_w2_slot(b3, w2_outer, y_slots, pb + 3u, p.hidden, row1, lane);
    if (count > 4u) finish_w2_slot(b4, w2_outer, y_slots, pb + 4u, p.hidden, row1, lane);
    if (count > 5u) finish_w2_slot(b5, w2_outer, y_slots, pb + 5u, p.hidden, row1, lane);
    if (count > 6u) finish_w2_slot(b6, w2_outer, y_slots, pb + 6u, p.hidden, row1, lane);
    if (count > 7u) finish_w2_slot(b7, w2_outer, y_slots, pb + 7u, p.hidden, row1, lane);
  }
}

// Grid = (ceil(hidden / 16) * 256, n_groups, 1), TG = (256, 1, 1).
// Threadgroup-staged 2-row-per-simdgroup (16 rows/TG) MXFP8 grouped w2.
kernel void fp_quant_moe_w2_grouped_mxfp8(device const uchar *codes_base [[buffer(0)]],
                                          device const uchar *scales_base [[buffer(1)]],
                                          device const float *mid [[buffer(2)]],
                                          device float *y_slots [[buffer(3)]],
                                          device const FpQuantMoeGroup *groups [[buffer(4)]],
                                          constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint group [[simdgroup_index_in_threadgroup]],
                                          uint2 gid [[threadgroup_position_in_grid]]) {
  const uint gidx = gid.y;
  if (gidx >= p.n_groups) return;
  device const FpQuantMoeGroup &grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint row0 = (gid.x * kFpGroups + group) * 2u;
  const uint row1 = row0 + 1u;
  const bool valid0 = (row0 < p.hidden);
  const bool valid1 = (row1 < p.hidden);
  const uint tid = group * 32u + lane;
  const uint half_tok = tid >> 7u;
  const uint v4 = tid & 127u;
  const uint v4_grp = v4 >> 2u;
  const uint v4_sub = v4 & 3u;
  const uint lb = lane << 2u;

  const uint n_groups = p.n_pairs >> 5u;
  const size_t row_cbytes = size_t(p.n_pairs);
  const uint eid = grp.expert_id;
  const uint pb = grp.pair_base;
  device const uchar *codes0 = codes_base + size_t(p.codes_off) +
                               size_t(eid) * size_t(p.expert_code_stride) +
                               size_t(row0) * row_cbytes;
  device const uchar *scales0 = scales_base + size_t(p.scales_off) +
                                size_t(eid) * size_t(p.expert_scale_stride) +
                                size_t(row0) * size_t(n_groups);

  threadgroup float4 sx[kMoeGroupTileM][128];

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

  for (uint g_base = 0u; g_base < n_groups; g_base += 32u) {
    const uint valid_grps = min(32u, n_groups - g_base);
    const uint g = g_base + lane;
    float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
    float da4 = 0.0f, da5 = 0.0f, da6 = 0.0f, da7 = 0.0f;
    float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
    float db4 = 0.0f, db5 = 0.0f, db6 = 0.0f, db7 = 0.0f;

    for (uint h_idx = 0u; h_idx < 2u; ++h_idx) {
      const uint half_off_f = h_idx << 4u;
      for (uint k = 0u; k < count; k += 2u) {
        const uint kk = k + half_tok;
        if (kk < count && v4_grp < valid_grps) {
          const uint m_f = ((g_base + v4_grp) << 5u) + half_off_f + (v4_sub << 2u);
          device const float *src = mid + size_t(pb + kk) * size_t(p.n_pairs) + size_t(m_f);
          sx[kk][v4] = float4(*(device const packed_float4 *)(src));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (g < n_groups) {
        const size_t goff = size_t(g) * 32u + size_t(half_off_f);
        if (valid0) {
          for (uint step = 0u; step < 4u; ++step) {
            const uint i = step << 2u;
            const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes0 + goff + i));
            const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
            const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
            const uint sidx = lb + step;
            da0 = mxfp8_acc4_tg(da0, w0, w1, w2, w3, sx[0][sidx]);
            if (count > 1u) da1 = mxfp8_acc4_tg(da1, w0, w1, w2, w3, sx[1][sidx]);
            if (count > 2u) da2 = mxfp8_acc4_tg(da2, w0, w1, w2, w3, sx[2][sidx]);
            if (count > 3u) da3 = mxfp8_acc4_tg(da3, w0, w1, w2, w3, sx[3][sidx]);
            if (count > 4u) da4 = mxfp8_acc4_tg(da4, w0, w1, w2, w3, sx[4][sidx]);
            if (count > 5u) da5 = mxfp8_acc4_tg(da5, w0, w1, w2, w3, sx[5][sidx]);
            if (count > 6u) da6 = mxfp8_acc4_tg(da6, w0, w1, w2, w3, sx[6][sidx]);
            if (count > 7u) da7 = mxfp8_acc4_tg(da7, w0, w1, w2, w3, sx[7][sidx]);
          }
        }
        if (valid1) {
          for (uint step = 0u; step < 4u; ++step) {
            const uint i = step << 2u;
            const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes0 + row_cbytes + goff + i));
            const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
            const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
            const uint sidx = lb + step;
            db0 = mxfp8_acc4_tg(db0, w0, w1, w2, w3, sx[0][sidx]);
            if (count > 1u) db1 = mxfp8_acc4_tg(db1, w0, w1, w2, w3, sx[1][sidx]);
            if (count > 2u) db2 = mxfp8_acc4_tg(db2, w0, w1, w2, w3, sx[2][sidx]);
            if (count > 3u) db3 = mxfp8_acc4_tg(db3, w0, w1, w2, w3, sx[3][sidx]);
            if (count > 4u) db4 = mxfp8_acc4_tg(db4, w0, w1, w2, w3, sx[4][sidx]);
            if (count > 5u) db5 = mxfp8_acc4_tg(db5, w0, w1, w2, w3, sx[5][sidx]);
            if (count > 6u) db6 = mxfp8_acc4_tg(db6, w0, w1, w2, w3, sx[6][sidx]);
            if (count > 7u) db7 = mxfp8_acc4_tg(db7, w0, w1, w2, w3, sx[7][sidx]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (g < n_groups) {
      if (valid0) {
        const float sc = decode_e8m0(scales0[g]);
        a0 = fma(sc, da0, a0);
        if (count > 1u) a1 = fma(sc, da1, a1);
        if (count > 2u) a2 = fma(sc, da2, a2);
        if (count > 3u) a3 = fma(sc, da3, a3);
        if (count > 4u) a4 = fma(sc, da4, a4);
        if (count > 5u) a5 = fma(sc, da5, a5);
        if (count > 6u) a6 = fma(sc, da6, a6);
        if (count > 7u) a7 = fma(sc, da7, a7);
      }
      if (valid1) {
        const float sc = decode_e8m0(scales0[size_t(n_groups) + size_t(g)]);
        b0 = fma(sc, db0, b0);
        if (count > 1u) b1 = fma(sc, db1, b1);
        if (count > 2u) b2 = fma(sc, db2, b2);
        if (count > 3u) b3 = fma(sc, db3, b3);
        if (count > 4u) b4 = fma(sc, db4, b4);
        if (count > 5u) b5 = fma(sc, db5, b5);
        if (count > 6u) b6 = fma(sc, db6, b6);
        if (count > 7u) b7 = fma(sc, db7, b7);
      }
    }
  }

  const float w2_outer = grp.w2_outer;
  if (valid0) {
    finish_w2_slot(a0, w2_outer, y_slots, pb + 0u, p.hidden, row0, lane);
    if (count > 1u) finish_w2_slot(a1, w2_outer, y_slots, pb + 1u, p.hidden, row0, lane);
    if (count > 2u) finish_w2_slot(a2, w2_outer, y_slots, pb + 2u, p.hidden, row0, lane);
    if (count > 3u) finish_w2_slot(a3, w2_outer, y_slots, pb + 3u, p.hidden, row0, lane);
    if (count > 4u) finish_w2_slot(a4, w2_outer, y_slots, pb + 4u, p.hidden, row0, lane);
    if (count > 5u) finish_w2_slot(a5, w2_outer, y_slots, pb + 5u, p.hidden, row0, lane);
    if (count > 6u) finish_w2_slot(a6, w2_outer, y_slots, pb + 6u, p.hidden, row0, lane);
    if (count > 7u) finish_w2_slot(a7, w2_outer, y_slots, pb + 7u, p.hidden, row0, lane);
  }
  if (valid1) {
    finish_w2_slot(b0, w2_outer, y_slots, pb + 0u, p.hidden, row1, lane);
    if (count > 1u) finish_w2_slot(b1, w2_outer, y_slots, pb + 1u, p.hidden, row1, lane);
    if (count > 2u) finish_w2_slot(b2, w2_outer, y_slots, pb + 2u, p.hidden, row1, lane);
    if (count > 3u) finish_w2_slot(b3, w2_outer, y_slots, pb + 3u, p.hidden, row1, lane);
    if (count > 4u) finish_w2_slot(b4, w2_outer, y_slots, pb + 4u, p.hidden, row1, lane);
    if (count > 5u) finish_w2_slot(b5, w2_outer, y_slots, pb + 5u, p.hidden, row1, lane);
    if (count > 6u) finish_w2_slot(b6, w2_outer, y_slots, pb + 6u, p.hidden, row1, lane);
    if (count > 7u) finish_w2_slot(b7, w2_outer, y_slots, pb + 7u, p.hidden, row1, lane);
  }
}

// Deterministic slot-ordered weighted reduction across all `n_tokens` in a single dispatch.
// Grid = (ceil(hidden / 256) * 256, n_tokens, 1), TG = (256, 1, 1).
kernel void fp_quant_moe_reduce_grouped(device const float *y_slots [[buffer(0)]],
                                        device float *out [[buffer(1)]],
                                        device const FpQuantMoeTokenSlot *token_slots [[buffer(2)]],
                                        constant FpQuantMoeGroupedParams &p [[buffer(3)]],
                                        uint2 tid [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint tok = tid.y;
  if (col >= p.hidden || tok >= p.n_tokens) return;
  float acc = 0.0f;
  const size_t base = size_t(tok) * size_t(p.max_used);
  for (uint s = 0u; s < p.max_used; ++s) {
    const FpQuantMoeTokenSlot ts = token_slots[base + size_t(s)];
    if (ts.pair_idx == kMoeInactivePair || ts.route_weight == 0.0f) continue;
    acc = fma(ts.route_weight, y_slots[size_t(ts.pair_idx) * size_t(p.hidden) + size_t(col)], acc);
  }
  out[size_t(tok) * size_t(p.hidden) + size_t(col)] = acc;
}
