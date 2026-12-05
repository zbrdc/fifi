// MIT License, Copyright (c) 2026 Dan Campos (see ../LICENSE).
// Restored from xavier-qwen 2f9183c src/kernels.cu (RD-4V); provenance.json lists the line
// ranges taken unchanged and the patches applied since.

#include "kernels.h"
#include "ops.h"

#include "frag_layout.cuh"

namespace kern {
namespace {

__device__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Sum of v over the block, returned to every thread.
__device__ float block_sum(float v) {
  __shared__ float red[32];
  v = warp_sum(v);
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();  // earlier callers may still be reading red
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < (int)blockDim.x / 32 ? red[lane] : 0.f;
  return warp_sum(v);
}

__device__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ float softplus(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

__global__ void add_rmsnorm_pack_k(float* h, const float* delta, const float* w, int n,
                                   float eps, bool rowmajor, uint4* xf, float* norm_out) {
  // MEMSET-TRIM: the padding-token lanes of mma884 load_x all read the one shared zero entry
  // xf[kXfEntries], which write_xf never touches (its top index is kXfEntries - 1). One store
  // here re-establishes that tail every call, so the wrapper needs no per-call memset of the
  // whole 1 MiB buffer, and an arena slot whose bytes another tensor reused stays correct.
  if (!rowmajor && blockIdx.x == 0 && threadIdx.x == 0)
    xf[mma884::kXfEntries] = make_uint4(0, 0, 0, 0);
  int tok = blockIdx.x;
  float* row = h + (size_t)tok * n;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = row[i];
    if (delta) {
      v += delta[(size_t)tok * n + i];
      row[i] = v;
    }
    ss += v * v;
  }
  float rstd = rsqrtf(block_sum(ss) / n + eps);
  // write_xf calls f once per element, so norm_out holds the f32 value that xf rounds to fp16.
  write_xf(xf, n, tok, rowmajor, [&](int i) {
    float v = row[i] * rstd * w[i];
    if (norm_out) norm_out[(size_t)tok * n + i] = v;
    return v;
  });
}

__global__ void swiglu_pack_k(const float* gu, int n_ff, bool rowmajor, uint4* xf) {
  // MEMSET-TRIM: as in add_rmsnorm_pack_k, one store keeps the shared zero tail entry that the
  // padding-token lanes of mma884 load_x read, so the wrapper drops the whole-buffer memset.
  if (!rowmajor && blockIdx.x == 0 && threadIdx.x == 0)
    xf[mma884::kXfEntries] = make_uint4(0, 0, 0, 0);
  const float* g = gu + (size_t)blockIdx.x * 2 * n_ff;
  write_xf(xf, n_ff, blockIdx.x, rowmajor, [&](int i) { return silu(g[i]) * g[n_ff + i]; });
}

__global__ void rmsnorm_k(const float* x, const float* w, int n, float eps, float* out) {
  const float* row = x + (size_t)blockIdx.x * n;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += row[i] * row[i];
  float rstd = rsqrtf(block_sum(ss) / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    out[(size_t)blockIdx.x * n + i] = row[i] * rstd * w[i];
}

// kSnap (GDN-snap-stride) selects how the per-token state snapshots are stored. kSnap = false is
// the original kernel unchanged: snapshots, when asked for, are contiguous [m - 1][3][channels].
// kSnap = true stores the snapshot of token t at `snap + t * snap_stride` bytes, so a K-row window
// can write each row's state straight into its rollback slot. Both only add stores; the loads,
// the arithmetic and the order of both are the same.
template <bool kSnap>
__global__ void conv_silu_k(ConvArgs a) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, n = a.channels;
  if (c >= n) return;
  float s0 = a.state[c], s1 = a.state[n + c], s2 = a.state[2 * n + c];
  float4 wc = reinterpret_cast<const float4*>(a.w)[c];
  for (int t = 0; t < a.m; ++t) {
    float x = a.proj[(size_t)t * a.ld + c];
    float v = s0 * wc.x + s1 * wc.y + s2 * wc.z + x * wc.w;
    a.out[(size_t)t * n + c] = silu(v);
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (kSnap) {
      if (a.snap && t < a.m - 1) {
        float* sn = reinterpret_cast<float*>(reinterpret_cast<char*>(a.snap) + (size_t)t * a.snap_stride);
        sn[c] = s0;
        sn[n + c] = s1;
        sn[2 * n + c] = s2;
      }
    } else if (a.snap && t < a.m - 1) {
      float* sn = a.snap + (size_t)t * 3 * n;
      sn[c] = s0;
      sn[n + c] = s1;
      sn[2 * n + c] = s2;
    }
  }
  a.state[c] = s0;
  a.state[n + c] = s1;
  a.state[2 * n + c] = s2;
}

// One block per v head; thread j owns column j of the head's 128x128 state
// S[i][j] (i over keys), kept in registers across the m tokens. kSnap as in conv_silu_k: false is
// the original kernel (contiguous [m - 1][state] snapshots), true stores token t's snapshot at
// `snap + t * snap_stride` bytes.
template <bool kSnap>
__global__ void __launch_bounds__(kStateDim) gated_delta_k(DeltaArgs a) {
  constexpr int D = kStateDim;
  __shared__ float qs[D], ks[D];
  int h = blockIdx.x, j = threadIdx.x, kh = h % a.n_k_heads;
  float* st = a.state + (size_t)h * D * D;
  float s[D];
#pragma unroll
  for (int i = 0; i < D; ++i) s[i] = st[i * D + j];

  for (int t = 0; t < a.m; ++t) {
    const float* c = a.conv + (size_t)t * a.conv_ld;
    const float* p = a.proj + (size_t)t * a.ld;
    float qv = c[kh * D + j], kv = c[(a.n_k_heads + kh) * D + j];
    float vv = c[2 * a.n_k_heads * D + h * D + j];
    // L2 norms, and q's 1/sqrt(D) attention scale.
    float qn = rsqrtf(block_sum(qv * qv) + a.eps) * rsqrtf((float)D);
    float kn = rsqrtf(block_sum(kv * kv) + a.eps);
    qs[j] = qv * qn;
    ks[j] = kv * kn;
    __syncthreads();
    float decay = __expf(softplus(p[a.alpha_off + h] + a.dt_bias[h]) * a.a[h]);
    float beta = sigmoid(p[a.beta_off + h]);
    float sk = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
      s[i] *= decay;
      sk += s[i] * ks[i];
    }
    float d = (vv - sk) * beta, o = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
      s[i] += ks[i] * d;
      o += s[i] * qs[i];
    }
    float rstd = rsqrtf(block_sum(o * o) / D + a.eps);
    float z = p[a.z_off + h * D + j];
    a.out[(size_t)t * a.n_v_heads * D + h * D + j] = o * rstd * a.norm_w[j] * silu(z);
    if (kSnap) {
      if (a.snap && t < a.m - 1) {
        float* sn = reinterpret_cast<float*>(reinterpret_cast<char*>(a.snap) + (size_t)t * a.snap_stride) +
                    (size_t)h * D * D;
#pragma unroll
        for (int i = 0; i < D; ++i) sn[i * D + j] = s[i];
      }
    } else if (a.snap && t < a.m - 1) {
      float* sn = a.snap + ((size_t)t * a.n_v_heads + h) * D * D;
#pragma unroll
      for (int i = 0; i < D; ++i) sn[i * D + j] = s[i];
    }
  }
#pragma unroll
  for (int i = 0; i < D; ++i) st[i * D + j] = s[i];
}

// Block (head, token), thread per dim: RMSNorm, NEOX rope over the first n_rot
// dims. Heads are the n_head queries, then n_kv_head keys, then values.
// kRows (KV8-B B1) is the f32 rows instance: the same math stores k (after norm and rope) and v
// at [t][n_kv_head][D] of k_rows/v_rows, indexed by the token t instead of the position, and
// writes no cache byte. The kRows = false instance is the original kernel unchanged.
// ATTN-PREP-HEAD-DIM: D is the head size (128 or 256). The D = 256 instance is the kernel above
// unchanged.
// ATTN-PREP-NO-HEAD-NORM: kNorm = false is the same kernel for a layer whose query and key heads
// are not normalized: the rope turns the projection as it is. The kNorm = true instance is the
// kernel above unchanged.
template <bool kRows, int D, bool kNorm>
__global__ void attn_prep_k(AttnArgs a) {
  __shared__ float x[D];
  int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  // Poison guard (RD-8a): the position word is read from the device and may hold the -1 of a
  // saturated step. Test it, in 64 bits, against the cache rows before any memory access. The
  // answer is the same for every block of the launch (while no other stream writes the word), so
  // the early return below is block uniform and happens before the first barrier. A refused launch
  // writes no KV row, ORs status_bits into status_dev (one thread, integer atomic) and sets q to
  // NaN so that the attention that reads it cannot yield a plausible value.
  long long first = a.pos_dev ? *a.pos_dev : a.pos0;
  if (first < 0 || first + a.m > a.rows) {
    if (a.status_dev && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
      atomicOr(a.status_dev, a.status_bits);
    if (head < a.n_head) a.q[((size_t)t * a.n_head + head) * D + d] = __int_as_float(0x7fc00000);
    return;
  }
  int pos = (int)first + t;
  const float* p = a.proj + (size_t)t * a.ld;
  int kv_base = a.n_head * 2 * D;
  if (head >= a.n_head + a.n_kv_head) {
    int vh = head - a.n_head - a.n_kv_head;
    float v = p[kv_base + (a.n_kv_head + vh) * D + d];
    if (kRows)
      a.v_rows[((size_t)t * a.n_kv_head + vh) * D + d] = v;
    else
      a.v_cache[((size_t)pos * a.n_kv_head + vh) * D + d] = __float2half(v);
    return;
  }
  bool is_q = head < a.n_head;
  float v = is_q ? p[head * 2 * D + d] : p[kv_base + (head - a.n_head) * D + d];
  if (kNorm) {
    float rstd = rsqrtf(block_sum(v * v) / D + a.eps);
    x[d] = v * rstd * (is_q ? a.q_norm : a.k_norm)[d];
  } else {
    x[d] = v;
  }
  __syncthreads();
  float out = x[d];
  int half = a.n_rot / 2;
  if (d < a.n_rot) {
    int i = d % half;
    double freq = a.inv_freq ? (double)a.inv_freq[i] : pow((double)a.rope_base, -2.0 * i / a.n_rot);
    double theta = (double)pos * freq, sn_d, cs_d;
    sincos(theta, &sn_d, &cs_d);
    float sn = (float)sn_d, cs = (float)cs_d;
    out = d < half ? x[d] * cs - x[d + half] * sn : x[d - half] * sn + x[d] * cs;
  }
  if (is_q)
    a.q[((size_t)t * a.n_head + head) * D + d] = out;
  else if (kRows)
    a.k_rows[((size_t)t * a.n_kv_head + head - a.n_head) * D + d] = out;
  else
    a.k_cache[((size_t)pos * a.n_kv_head + head - a.n_head) * D + d] = __float2half(out);
}

// ATTN-PREP-NO-HEAD-NORM: a null q_norm and k_norm pair selects the instance without the
// per-head RMS norm. The branch is on the host, so each instance is compiled as the kernel it is.
template <bool kRows, int D>
void attn_prep_launch(const AttnArgs& a, dim3 grid, cudaStream_t stream) {
  if (a.q_norm && a.k_norm)
    attn_prep_k<kRows, D, true><<<grid, D, 0, stream>>>(a);
  else
    attn_prep_k<kRows, D, false><<<grid, D, 0, stream>>>(a);
}

}  // namespace

cudaError_t add_rmsnorm_pack(float* h, const float* delta, const float* w, int m, int n,
                             float eps, uint4* xf, float* norm_out, cudaStream_t stream) {
  add_rmsnorm_pack_k<<<m, 256, 0, stream>>>(h, delta, w, n, eps, m > kMaxTokens, xf, norm_out);
  return cudaGetLastError();
}

cudaError_t rmsnorm(const float* x, const float* w, int m, int n, float eps, float* out,
                    cudaStream_t stream) {
  rmsnorm_k<<<m, 256, 0, stream>>>(x, w, n, eps, out);
  return cudaGetLastError();
}

cudaError_t swiglu_pack(const float* gu, int m, int n_ff, uint4* xf, cudaStream_t stream) {
  swiglu_pack_k<<<m, 256, 0, stream>>>(gu, n_ff, m > kMaxTokens, xf);
  return cudaGetLastError();
}

// The kSnap = true instantiation runs only for a non-null snap with a non-zero snap_stride; every
// other call, the default path included, runs the original kernel.
cudaError_t conv_silu(const ConvArgs& a, cudaStream_t stream) {
  if (a.snap && a.snap_stride)
    conv_silu_k<true><<<(a.channels + 255) / 256, 256, 0, stream>>>(a);
  else
    conv_silu_k<false><<<(a.channels + 255) / 256, 256, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t gated_delta(const DeltaArgs& a, cudaStream_t stream) {
  if (a.snap && a.snap_stride)
    gated_delta_k<true><<<a.n_v_heads, kStateDim, 0, stream>>>(a);
  else
    gated_delta_k<false><<<a.n_v_heads, kStateDim, 0, stream>>>(a);
  return cudaGetLastError();
}

// The attn_prep_k launch of upstream attention() (2f9183c kernels.cu:845) as an entry of its own.
// A non-null k_rows (with v_rows, KV8-B B1) selects the f32 rows instance; the branch is on the
// host, so each instance is compiled as the kernel it is.
// ATTN-PREP-HEAD-DIM: the head size selects the instance; anything but 128 or 256 is refused.
cudaError_t attn_prep(const AttnArgs& a, cudaStream_t stream) {
  dim3 grid(a.n_head + 2 * a.n_kv_head, a.m);
  if (a.head_dim == 128) {
    if (a.k_rows)
      attn_prep_launch<true, 128>(a, grid, stream);
    else
      attn_prep_launch<false, 128>(a, grid, stream);
  } else if (a.head_dim == kHeadDim) {
    if (a.k_rows)
      attn_prep_launch<true, kHeadDim>(a, grid, stream);
    else
      attn_prep_launch<false, kHeadDim>(a, grid, stream);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}


}  // namespace kern
