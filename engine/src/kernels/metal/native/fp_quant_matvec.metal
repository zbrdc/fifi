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
  uint count; // 1..=kMoeGroupTileM
  float w13_outer;
  float w2_outer;
  uint tok_idx[kMoeGroupTileM];
  uint pair_idx[kMoeGroupTileM];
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

static inline float nvfp4_dot16(float4 w0, float4 w1, float4 w2, float4 w3,
                                device const float *xp) {
  const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
  const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
  const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
  const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
  return (metal::dot(w0, x0) + metal::dot(w1, x1)) +
         (metal::dot(w2, x2) + metal::dot(w3, x3));
}

static inline float mxfp8_acc4(float d, float w0, float w1, float w2, float w3,
                               device const float *xp) {
  const float4 xv = float4(*(device const packed_float4 *)(xp));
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
// Register-resident NVFP4 grouped w13 + softcap SwiGLU (zero thread-local arrays/spills).
kernel void fp_quant_moe_w13_swiglu_grouped_nvfp4(device const uchar *codes_base [[buffer(0)]],
                                                  device const uchar *scales_base [[buffer(1)]],
                                                  device const float *x [[buffer(2)]],
                                                  device float *mid [[buffer(3)]],
                                                  device const FpQuantMoeGroup *groups [[buffer(4)]],
                                                  constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint group [[simdgroup_index_in_threadgroup]],
                                                  uint2 gid [[threadgroup_position_in_grid]]) {
  const uint pair = gid.x * kFpGroups + group;
  const uint gidx = gid.y;
  if (pair >= p.n_pairs || gidx >= p.n_groups) return;
  const FpQuantMoeGroup grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint n_groups = p.hidden >> 4u;
  const size_t row_cbytes = size_t(p.hidden >> 1u);
  const uint row_g = 2u * pair;
  device const uchar *codes_g = codes_base + size_t(p.codes_off) +
                                size_t(grp.expert_id) * size_t(p.expert_code_stride) +
                                size_t(row_g) * row_cbytes;
  device const uchar *scales_g = scales_base + size_t(p.scales_off) +
                                 size_t(grp.expert_id) * size_t(p.expert_scale_stride) +
                                 size_t(row_g) * size_t(n_groups);

  const uint h = p.hidden;
  const uint o0 = grp.tok_idx[0] * h;
  const uint o1 = (count > 1u) ? grp.tok_idx[1] * h : o0;
  const uint o2 = (count > 2u) ? grp.tok_idx[2] * h : o0;
  const uint o3 = (count > 3u) ? grp.tok_idx[3] * h : o0;
  const uint o4 = (count > 4u) ? grp.tok_idx[4] * h : o0;
  const uint o5 = (count > 5u) ? grp.tok_idx[5] * h : o0;
  const uint o6 = (count > 6u) ? grp.tok_idx[6] * h : o0;
  const uint o7 = (count > 7u) ? grp.tok_idx[7] * h : o0;

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

  if (count == 1u) {
    device const float *x_tok = x + o0;
    for (uint g = lane; g < n_groups; g += 32u) {
      device const float *xp = x_tok + (g << 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
      const float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
      const float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
      const float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
      const size_t goff = size_t(g) * 8u;
      float4 w0, w1, w2, w3;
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
    }
  } else if (count == 2u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const size_t goff = size_t(g) * 8u;
      const uint xb = g << 4u;
      float4 w0, w1, w2, w3;
      {
        const float sc = decode_e4m3(scales_g[g]);
        nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
        g0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o0 + xb), g0);
        g1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o1 + xb), g1);
      }
      {
        const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
        nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
        u0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o0 + xb), u0);
        u1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o1 + xb), u1);
      }
    }
  } else if (count <= 4u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const size_t goff = size_t(g) * 8u;
      const uint xb = g << 4u;
      float4 w0, w1, w2, w3;
      {
        const float sc = decode_e4m3(scales_g[g]);
        nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
        g0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o0 + xb), g0);
        g1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o1 + xb), g1);
        g2 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o2 + xb), g2);
        g3 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o3 + xb), g3);
      }
      {
        const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
        nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
        u0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o0 + xb), u0);
        u1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o1 + xb), u1);
        u2 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o2 + xb), u2);
        u3 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o3 + xb), u3);
      }
    }
  } else {
    for (uint g = lane; g < n_groups; g += 32u) {
      const size_t goff = size_t(g) * 8u;
      const uint xb = g << 4u;
      float4 w0, w1, w2, w3;
      {
        const float sc = decode_e4m3(scales_g[g]);
        nvfp4_load16(codes_g + goff, w0, w1, w2, w3);
        g0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o0 + xb), g0);
        g1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o1 + xb), g1);
        g2 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o2 + xb), g2);
        g3 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o3 + xb), g3);
        g4 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o4 + xb), g4);
        g5 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o5 + xb), g5);
        g6 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o6 + xb), g6);
        g7 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o7 + xb), g7);
      }
      {
        const float sc = decode_e4m3(scales_g[size_t(n_groups) + size_t(g)]);
        nvfp4_load16(codes_g + row_cbytes + goff, w0, w1, w2, w3);
        u0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o0 + xb), u0);
        u1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o1 + xb), u1);
        u2 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o2 + xb), u2);
        u3 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o3 + xb), u3);
        u4 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o4 + xb), u4);
        u5 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o5 + xb), u5);
        u6 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o6 + xb), u6);
        u7 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, x + o7 + xb), u7);
      }
    }
  }

  finish_w13_slot(g0, u0, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[0], p.n_pairs, pair, lane);
  if (count > 1u) finish_w13_slot(g1, u1, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[1], p.n_pairs, pair, lane);
  if (count > 2u) finish_w13_slot(g2, u2, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[2], p.n_pairs, pair, lane);
  if (count > 3u) finish_w13_slot(g3, u3, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[3], p.n_pairs, pair, lane);
  if (count > 4u) finish_w13_slot(g4, u4, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[4], p.n_pairs, pair, lane);
  if (count > 5u) finish_w13_slot(g5, u5, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[5], p.n_pairs, pair, lane);
  if (count > 6u) finish_w13_slot(g6, u6, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[6], p.n_pairs, pair, lane);
  if (count > 7u) finish_w13_slot(g7, u7, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[7], p.n_pairs, pair, lane);
}

// Grid = (ceil(n_pairs / 8) * 256, n_groups, 1), TG = (256, 1, 1).
// Register-resident MXFP8 grouped w13 + softcap SwiGLU (zero thread-local arrays/spills).
kernel void fp_quant_moe_w13_swiglu_grouped_mxfp8(device const uchar *codes_base [[buffer(0)]],
                                                  device const uchar *scales_base [[buffer(1)]],
                                                  device const float *x [[buffer(2)]],
                                                  device float *mid [[buffer(3)]],
                                                  device const FpQuantMoeGroup *groups [[buffer(4)]],
                                                  constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint group [[simdgroup_index_in_threadgroup]],
                                                  uint2 gid [[threadgroup_position_in_grid]]) {
  const uint pair = gid.x * kFpGroups + group;
  const uint gidx = gid.y;
  if (pair >= p.n_pairs || gidx >= p.n_groups) return;
  const FpQuantMoeGroup grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint n_groups = p.hidden >> 5u;
  const size_t row_cbytes = size_t(p.hidden);
  const uint row_g = 2u * pair;
  device const uchar *codes_g = codes_base + size_t(p.codes_off) +
                                size_t(grp.expert_id) * size_t(p.expert_code_stride) +
                                size_t(row_g) * row_cbytes;
  device const uchar *scales_g = scales_base + size_t(p.scales_off) +
                                 size_t(grp.expert_id) * size_t(p.expert_scale_stride) +
                                 size_t(row_g) * size_t(n_groups);

  const uint h = p.hidden;
  const uint o0 = grp.tok_idx[0] * h;
  const uint o1 = (count > 1u) ? grp.tok_idx[1] * h : o0;
  const uint o2 = (count > 2u) ? grp.tok_idx[2] * h : o0;
  const uint o3 = (count > 3u) ? grp.tok_idx[3] * h : o0;
  const uint o4 = (count > 4u) ? grp.tok_idx[4] * h : o0;
  const uint o5 = (count > 5u) ? grp.tok_idx[5] * h : o0;
  const uint o6 = (count > 6u) ? grp.tok_idx[6] * h : o0;
  const uint o7 = (count > 7u) ? grp.tok_idx[7] * h : o0;

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

  if (count == 1u) {
    device const float *x_tok = x + o0;
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc_g = decode_e8m0(scales_g[g]);
      const float sc_u = decode_e8m0(scales_g[size_t(n_groups) + size_t(g)]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float dg = 0.0f;
      float du = 0.0f;
      for (uint i = 0u; i < 32u; i += 4u) {
        const uchar4 cg = uchar4(*(device const packed_uchar4 *)(codes_g + goff + i));
        const uchar4 cu = uchar4(*(device const packed_uchar4 *)(codes_g + row_cbytes + goff + i));
        const float4 xv = float4(*(device const packed_float4 *)(x_tok + x_off + i));
        dg = fma(decode_e4m3(cg.x), xv.x, dg);
        dg = fma(decode_e4m3(cg.y), xv.y, dg);
        dg = fma(decode_e4m3(cg.z), xv.z, dg);
        dg = fma(decode_e4m3(cg.w), xv.w, dg);
        du = fma(decode_e4m3(cu.x), xv.x, du);
        du = fma(decode_e4m3(cu.y), xv.y, du);
        du = fma(decode_e4m3(cu.z), xv.z, du);
        du = fma(decode_e4m3(cu.w), xv.w, du);
      }
      g0 = fma(sc_g, dg, g0);
      u0 = fma(sc_u, du, u0);
    }
  } else if (count == 2u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      {
        const float sc = decode_e8m0(scales_g[g]);
        float d0 = 0.0f, d1 = 0.0f;
        for (uint i = 0u; i < 32u; i += 4u) {
          const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes_g + goff + i));
          const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
          const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
          const uint xi = x_off + i;
          d0 = mxfp8_acc4(d0, w0, w1, w2, w3, x + o0 + xi);
          d1 = mxfp8_acc4(d1, w0, w1, w2, w3, x + o1 + xi);
        }
        g0 = fma(sc, d0, g0);
        g1 = fma(sc, d1, g1);
      }
      {
        const float sc = decode_e8m0(scales_g[size_t(n_groups) + size_t(g)]);
        float d0 = 0.0f, d1 = 0.0f;
        for (uint i = 0u; i < 32u; i += 4u) {
          const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes_g + row_cbytes + goff + i));
          const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
          const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
          const uint xi = x_off + i;
          d0 = mxfp8_acc4(d0, w0, w1, w2, w3, x + o0 + xi);
          d1 = mxfp8_acc4(d1, w0, w1, w2, w3, x + o1 + xi);
        }
        u0 = fma(sc, d0, u0);
        u1 = fma(sc, d1, u1);
      }
    }
  } else if (count <= 4u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      {
        const float sc = decode_e8m0(scales_g[g]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint i = 0u; i < 32u; i += 4u) {
          const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes_g + goff + i));
          const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
          const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
          const uint xi = x_off + i;
          d0 = mxfp8_acc4(d0, w0, w1, w2, w3, x + o0 + xi);
          d1 = mxfp8_acc4(d1, w0, w1, w2, w3, x + o1 + xi);
          d2 = mxfp8_acc4(d2, w0, w1, w2, w3, x + o2 + xi);
          d3 = mxfp8_acc4(d3, w0, w1, w2, w3, x + o3 + xi);
        }
        g0 = fma(sc, d0, g0);
        g1 = fma(sc, d1, g1);
        g2 = fma(sc, d2, g2);
        g3 = fma(sc, d3, g3);
      }
      {
        const float sc = decode_e8m0(scales_g[size_t(n_groups) + size_t(g)]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint i = 0u; i < 32u; i += 4u) {
          const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes_g + row_cbytes + goff + i));
          const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
          const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
          const uint xi = x_off + i;
          d0 = mxfp8_acc4(d0, w0, w1, w2, w3, x + o0 + xi);
          d1 = mxfp8_acc4(d1, w0, w1, w2, w3, x + o1 + xi);
          d2 = mxfp8_acc4(d2, w0, w1, w2, w3, x + o2 + xi);
          d3 = mxfp8_acc4(d3, w0, w1, w2, w3, x + o3 + xi);
        }
        u0 = fma(sc, d0, u0);
        u1 = fma(sc, d1, u1);
        u2 = fma(sc, d2, u2);
        u3 = fma(sc, d3, u3);
      }
    }
  } else {
    for (uint g = lane; g < n_groups; g += 32u) {
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      {
        const float sc = decode_e8m0(scales_g[g]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
        for (uint i = 0u; i < 32u; i += 4u) {
          const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes_g + goff + i));
          const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
          const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
          const uint xi = x_off + i;
          d0 = mxfp8_acc4(d0, w0, w1, w2, w3, x + o0 + xi);
          d1 = mxfp8_acc4(d1, w0, w1, w2, w3, x + o1 + xi);
          d2 = mxfp8_acc4(d2, w0, w1, w2, w3, x + o2 + xi);
          d3 = mxfp8_acc4(d3, w0, w1, w2, w3, x + o3 + xi);
          d4 = mxfp8_acc4(d4, w0, w1, w2, w3, x + o4 + xi);
          d5 = mxfp8_acc4(d5, w0, w1, w2, w3, x + o5 + xi);
          d6 = mxfp8_acc4(d6, w0, w1, w2, w3, x + o6 + xi);
          d7 = mxfp8_acc4(d7, w0, w1, w2, w3, x + o7 + xi);
        }
        g0 = fma(sc, d0, g0); g1 = fma(sc, d1, g1);
        g2 = fma(sc, d2, g2); g3 = fma(sc, d3, g3);
        g4 = fma(sc, d4, g4); g5 = fma(sc, d5, g5);
        g6 = fma(sc, d6, g6); g7 = fma(sc, d7, g7);
      }
      {
        const float sc = decode_e8m0(scales_g[size_t(n_groups) + size_t(g)]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
        for (uint i = 0u; i < 32u; i += 4u) {
          const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes_g + row_cbytes + goff + i));
          const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
          const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
          const uint xi = x_off + i;
          d0 = mxfp8_acc4(d0, w0, w1, w2, w3, x + o0 + xi);
          d1 = mxfp8_acc4(d1, w0, w1, w2, w3, x + o1 + xi);
          d2 = mxfp8_acc4(d2, w0, w1, w2, w3, x + o2 + xi);
          d3 = mxfp8_acc4(d3, w0, w1, w2, w3, x + o3 + xi);
          d4 = mxfp8_acc4(d4, w0, w1, w2, w3, x + o4 + xi);
          d5 = mxfp8_acc4(d5, w0, w1, w2, w3, x + o5 + xi);
          d6 = mxfp8_acc4(d6, w0, w1, w2, w3, x + o6 + xi);
          d7 = mxfp8_acc4(d7, w0, w1, w2, w3, x + o7 + xi);
        }
        u0 = fma(sc, d0, u0); u1 = fma(sc, d1, u1);
        u2 = fma(sc, d2, u2); u3 = fma(sc, d3, u3);
        u4 = fma(sc, d4, u4); u5 = fma(sc, d5, u5);
        u6 = fma(sc, d6, u6); u7 = fma(sc, d7, u7);
      }
    }
  }

  finish_w13_slot(g0, u0, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[0], p.n_pairs, pair, lane);
  if (count > 1u) finish_w13_slot(g1, u1, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[1], p.n_pairs, pair, lane);
  if (count > 2u) finish_w13_slot(g2, u2, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[2], p.n_pairs, pair, lane);
  if (count > 3u) finish_w13_slot(g3, u3, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[3], p.n_pairs, pair, lane);
  if (count > 4u) finish_w13_slot(g4, u4, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[4], p.n_pairs, pair, lane);
  if (count > 5u) finish_w13_slot(g5, u5, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[5], p.n_pairs, pair, lane);
  if (count > 6u) finish_w13_slot(g6, u6, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[6], p.n_pairs, pair, lane);
  if (count > 7u) finish_w13_slot(g7, u7, grp.w13_outer, p.gate_cap, p.up_cap, mid, grp.pair_idx[7], p.n_pairs, pair, lane);
}

// Grid = (ceil(hidden / 8) * 256, n_groups, 1), TG = (256, 1, 1).
// Register-resident NVFP4 grouped w2 (zero thread-local arrays/spills).
kernel void fp_quant_moe_w2_grouped_nvfp4(device const uchar *codes_base [[buffer(0)]],
                                          device const uchar *scales_base [[buffer(1)]],
                                          device const float *mid [[buffer(2)]],
                                          device float *y_slots [[buffer(3)]],
                                          device const FpQuantMoeGroup *groups [[buffer(4)]],
                                          constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint group [[simdgroup_index_in_threadgroup]],
                                          uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.x * kFpGroups + group;
  const uint gidx = gid.y;
  if (row >= p.hidden || gidx >= p.n_groups) return;
  const FpQuantMoeGroup grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint n_groups = p.n_pairs >> 4u;
  device const uchar *codes = codes_base + size_t(p.codes_off) +
                              size_t(grp.expert_id) * size_t(p.expert_code_stride) +
                              size_t(row) * size_t(p.n_pairs >> 1u);
  device const uchar *scales = scales_base + size_t(p.scales_off) +
                               size_t(grp.expert_id) * size_t(p.expert_scale_stride) +
                               size_t(row) * size_t(n_groups);

  const uint np = p.n_pairs;
  const uint o0 = grp.pair_idx[0] * np;
  const uint o1 = (count > 1u) ? grp.pair_idx[1] * np : o0;
  const uint o2 = (count > 2u) ? grp.pair_idx[2] * np : o0;
  const uint o3 = (count > 3u) ? grp.pair_idx[3] * np : o0;
  const uint o4 = (count > 4u) ? grp.pair_idx[4] * np : o0;
  const uint o5 = (count > 5u) ? grp.pair_idx[5] * np : o0;
  const uint o6 = (count > 6u) ? grp.pair_idx[6] * np : o0;
  const uint o7 = (count > 7u) ? grp.pair_idx[7] * np : o0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  if (count == 1u) {
    device const float *m_tok = mid + o0;
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[g]);
      float4 w0, w1, w2, w3;
      nvfp4_load16(codes + size_t(g) * 8u, w0, w1, w2, w3);
      a0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, m_tok + (g << 4u)), a0);
    }
  } else if (count == 2u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[g]);
      float4 w0, w1, w2, w3;
      nvfp4_load16(codes + size_t(g) * 8u, w0, w1, w2, w3);
      const uint mb = g << 4u;
      a0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o0 + mb), a0);
      a1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o1 + mb), a1);
    }
  } else if (count <= 4u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[g]);
      float4 w0, w1, w2, w3;
      nvfp4_load16(codes + size_t(g) * 8u, w0, w1, w2, w3);
      const uint mb = g << 4u;
      a0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o0 + mb), a0);
      a1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o1 + mb), a1);
      a2 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o2 + mb), a2);
      a3 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o3 + mb), a3);
    }
  } else {
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e4m3(scales[g]);
      float4 w0, w1, w2, w3;
      nvfp4_load16(codes + size_t(g) * 8u, w0, w1, w2, w3);
      const uint mb = g << 4u;
      a0 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o0 + mb), a0);
      a1 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o1 + mb), a1);
      a2 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o2 + mb), a2);
      a3 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o3 + mb), a3);
      a4 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o4 + mb), a4);
      a5 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o5 + mb), a5);
      a6 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o6 + mb), a6);
      a7 = fma(sc, nvfp4_dot16(w0, w1, w2, w3, mid + o7 + mb), a7);
    }
  }

  finish_w2_slot(a0, grp.w2_outer, y_slots, grp.pair_idx[0], p.hidden, row, lane);
  if (count > 1u) finish_w2_slot(a1, grp.w2_outer, y_slots, grp.pair_idx[1], p.hidden, row, lane);
  if (count > 2u) finish_w2_slot(a2, grp.w2_outer, y_slots, grp.pair_idx[2], p.hidden, row, lane);
  if (count > 3u) finish_w2_slot(a3, grp.w2_outer, y_slots, grp.pair_idx[3], p.hidden, row, lane);
  if (count > 4u) finish_w2_slot(a4, grp.w2_outer, y_slots, grp.pair_idx[4], p.hidden, row, lane);
  if (count > 5u) finish_w2_slot(a5, grp.w2_outer, y_slots, grp.pair_idx[5], p.hidden, row, lane);
  if (count > 6u) finish_w2_slot(a6, grp.w2_outer, y_slots, grp.pair_idx[6], p.hidden, row, lane);
  if (count > 7u) finish_w2_slot(a7, grp.w2_outer, y_slots, grp.pair_idx[7], p.hidden, row, lane);
}

// Grid = (ceil(hidden / 8) * 256, n_groups, 1), TG = (256, 1, 1).
// Register-resident MXFP8 grouped w2 (zero thread-local arrays/spills).
kernel void fp_quant_moe_w2_grouped_mxfp8(device const uchar *codes_base [[buffer(0)]],
                                          device const uchar *scales_base [[buffer(1)]],
                                          device const float *mid [[buffer(2)]],
                                          device float *y_slots [[buffer(3)]],
                                          device const FpQuantMoeGroup *groups [[buffer(4)]],
                                          constant FpQuantMoeGroupedParams &p [[buffer(5)]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint group [[simdgroup_index_in_threadgroup]],
                                          uint2 gid [[threadgroup_position_in_grid]]) {
  const uint row = gid.x * kFpGroups + group;
  const uint gidx = gid.y;
  if (row >= p.hidden || gidx >= p.n_groups) return;
  const FpQuantMoeGroup grp = groups[gidx];
  const uint count = min(grp.count, kMoeGroupTileM);
  if (count == 0u) return;

  const uint n_groups = p.n_pairs >> 5u;
  device const uchar *codes = codes_base + size_t(p.codes_off) +
                              size_t(grp.expert_id) * size_t(p.expert_code_stride) +
                              size_t(row) * size_t(p.n_pairs);
  device const uchar *scales = scales_base + size_t(p.scales_off) +
                               size_t(grp.expert_id) * size_t(p.expert_scale_stride) +
                               size_t(row) * size_t(n_groups);

  const uint np = p.n_pairs;
  const uint o0 = grp.pair_idx[0] * np;
  const uint o1 = (count > 1u) ? grp.pair_idx[1] * np : o0;
  const uint o2 = (count > 2u) ? grp.pair_idx[2] * np : o0;
  const uint o3 = (count > 3u) ? grp.pair_idx[3] * np : o0;
  const uint o4 = (count > 4u) ? grp.pair_idx[4] * np : o0;
  const uint o5 = (count > 5u) ? grp.pair_idx[5] * np : o0;
  const uint o6 = (count > 6u) ? grp.pair_idx[6] * np : o0;
  const uint o7 = (count > 7u) ? grp.pair_idx[7] * np : o0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  if (count == 1u) {
    device const float *m_tok = mid + o0;
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[g]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float d0 = 0.0f;
      for (uint i = 0u; i < 32u; i += 4u) {
        const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes + goff + i));
        d0 = mxfp8_acc4(d0, decode_e4m3(c.x), decode_e4m3(c.y),
                        decode_e4m3(c.z), decode_e4m3(c.w), m_tok + x_off + i);
      }
      a0 = fma(sc, d0, a0);
    }
  } else if (count == 2u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[g]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float d0 = 0.0f, d1 = 0.0f;
      for (uint i = 0u; i < 32u; i += 4u) {
        const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes + goff + i));
        const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
        const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
        const uint xi = x_off + i;
        d0 = mxfp8_acc4(d0, w0, w1, w2, w3, mid + o0 + xi);
        d1 = mxfp8_acc4(d1, w0, w1, w2, w3, mid + o1 + xi);
      }
      a0 = fma(sc, d0, a0);
      a1 = fma(sc, d1, a1);
    }
  } else if (count <= 4u) {
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[g]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (uint i = 0u; i < 32u; i += 4u) {
        const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes + goff + i));
        const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
        const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
        const uint xi = x_off + i;
        d0 = mxfp8_acc4(d0, w0, w1, w2, w3, mid + o0 + xi);
        d1 = mxfp8_acc4(d1, w0, w1, w2, w3, mid + o1 + xi);
        d2 = mxfp8_acc4(d2, w0, w1, w2, w3, mid + o2 + xi);
        d3 = mxfp8_acc4(d3, w0, w1, w2, w3, mid + o3 + xi);
      }
      a0 = fma(sc, d0, a0);
      a1 = fma(sc, d1, a1);
      a2 = fma(sc, d2, a2);
      a3 = fma(sc, d3, a3);
    }
  } else {
    for (uint g = lane; g < n_groups; g += 32u) {
      const float sc = decode_e8m0(scales[g]);
      const size_t goff = size_t(g) * 32u;
      const uint x_off = g << 5u;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
      for (uint i = 0u; i < 32u; i += 4u) {
        const uchar4 c = uchar4(*(device const packed_uchar4 *)(codes + goff + i));
        const float w0 = decode_e4m3(c.x), w1 = decode_e4m3(c.y);
        const float w2 = decode_e4m3(c.z), w3 = decode_e4m3(c.w);
        const uint xi = x_off + i;
        d0 = mxfp8_acc4(d0, w0, w1, w2, w3, mid + o0 + xi);
        d1 = mxfp8_acc4(d1, w0, w1, w2, w3, mid + o1 + xi);
        d2 = mxfp8_acc4(d2, w0, w1, w2, w3, mid + o2 + xi);
        d3 = mxfp8_acc4(d3, w0, w1, w2, w3, mid + o3 + xi);
        d4 = mxfp8_acc4(d4, w0, w1, w2, w3, mid + o4 + xi);
        d5 = mxfp8_acc4(d5, w0, w1, w2, w3, mid + o5 + xi);
        d6 = mxfp8_acc4(d6, w0, w1, w2, w3, mid + o6 + xi);
        d7 = mxfp8_acc4(d7, w0, w1, w2, w3, mid + o7 + xi);
      }
      a0 = fma(sc, d0, a0); a1 = fma(sc, d1, a1);
      a2 = fma(sc, d2, a2); a3 = fma(sc, d3, a3);
      a4 = fma(sc, d4, a4); a5 = fma(sc, d5, a5);
      a6 = fma(sc, d6, a6); a7 = fma(sc, d7, a7);
    }
  }

  finish_w2_slot(a0, grp.w2_outer, y_slots, grp.pair_idx[0], p.hidden, row, lane);
  if (count > 1u) finish_w2_slot(a1, grp.w2_outer, y_slots, grp.pair_idx[1], p.hidden, row, lane);
  if (count > 2u) finish_w2_slot(a2, grp.w2_outer, y_slots, grp.pair_idx[2], p.hidden, row, lane);
  if (count > 3u) finish_w2_slot(a3, grp.w2_outer, y_slots, grp.pair_idx[3], p.hidden, row, lane);
  if (count > 4u) finish_w2_slot(a4, grp.w2_outer, y_slots, grp.pair_idx[4], p.hidden, row, lane);
  if (count > 5u) finish_w2_slot(a5, grp.w2_outer, y_slots, grp.pair_idx[5], p.hidden, row, lane);
  if (count > 6u) finish_w2_slot(a6, grp.w2_outer, y_slots, grp.pair_idx[6], p.hidden, row, lane);
  if (count > 7u) finish_w2_slot(a7, grp.w2_outer, y_slots, grp.pair_idx[7], p.hidden, row, lane);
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
