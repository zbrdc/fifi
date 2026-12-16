/* The head_dim 256, GQA 8 part kernel of attn_prefill for Q8 affine KV planes (sm_80+). Included
 * by attn_prefill.cu inside its anonymous namespace, after attn_prefill_d512.cuh and the shared
 * helpers it builds on (Args, Block, sees, cache_row, swz, load_q_frags, d512_dequant8, ldmatrix,
 * mma_16816, bar_row_group); it writes the exact same partial cells as attn_prefill_part_dsplit_k
 * and shares the split plan and combine kernel.
 *
 * Shape. One block owns a query tile of 8 tokens x 8 query heads = 64 rows of one kv head and one
 * split's keys over 16 warps (4 row groups x 4 head_dim quarters, 512 threads). Keys arrive in
 * tiles of 32: each thread loads 2 keys (j0 = tid >> 5, j1 = j0 + 16) x 8 dims (lane = tid & 31,
 * 32-value scale group lane >> 2) of raw int8 codes and scales for tile n + 1 into registers
 * before tile n's MMAs run, then dequantizes them to fp16 into the other of two 32 KB XOR-swizzled
 * smem stages (16 KB K plane + 16 KB V plane). Total shared memory is 2 x 32 KB stages + 32 KB
 * exchange = 96 KB (kSmemBytes), identical to attn_prefill_part_dsplit_k<256, 8>.
 *
 * FastSignedF16=true specializes the production Int8G32 path (signed int8 codes, f16 scales):
 * load_raw keeps the loaded __half scales untouched (no F2F stall before the MMAs), and
 * store_stage uses branch-free PRMT + HADD2 + HMUL2 (the IEEE-754 0x6400 fp16 exponent trick)
 * which is bit-for-bit identical to __float2half_rn(float(code) * __half2float(scale)). */

struct Q8D256RawGen {
    uint2 k[2], v[2];
    float ks[2], vs[2];
};

struct Q8D256RawF16 {
    uint2 k[2], v[2];
    unsigned short ks[2], vs[2];
};

__device__ inline int q8_d256_paged_row(const Args &a, int pos, int *invalid_flag) {
    const int lb = pos >> 7;
    if (lb < 0 || lb >= a.max_blocks) {
        if ((threadIdx.x & 31) == 0) atomicOr(invalid_flag, 1);
        return -1;
    }
    const unsigned int phys = a.block_table[lb];
    if (phys == 0u ||
        ((unsigned long long)phys + 1ULL) * 128ULL > (unsigned long long)a.cache_rows) {
        if ((threadIdx.x & 31) == 0) atomicOr(invalid_flag, 1);
        return -1;
    }
    return (int)((phys << 7) | (unsigned int)(pos & 127));
}

template <bool Paged = false>
__device__ inline void q8_d256_load_raw_gen(const Args &a, const Block &b,
                                            const inference_cuda_attn_kv_pair &views, int kvh,
                                            int base, Q8D256RawGen &r, int *invalid_flag) {
    const int j0 = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2;
    const unsigned char *kp = (const unsigned char *)views.k.payload +
                              (size_t)kvh * views.k.payload_head_stride_bytes + 8 * lane;
    const unsigned char *vp = (const unsigned char *)views.v.payload +
                              (size_t)kvh * views.v.payload_head_stride_bytes + 8 * lane;
    const size_t ks_base = (size_t)kvh * views.k.scale_head_stride_bytes +
                           (size_t)group * views.k.scale_group_stride_bytes;
    const size_t vs_base = (size_t)kvh * views.v.scale_head_stride_bytes +
                           (size_t)group * views.v.scale_group_stride_bytes;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int key = base + j0 + 16 * t;
        if (key >= b.k_end || b.first + key > b.max_p) {
            r.k[t] = make_uint2(0, 0);
            r.v[t] = make_uint2(0, 0);
            r.ks[t] = 0.f;
            r.vs[t] = 0.f;
            continue;
        }
        int row;
        if constexpr (Paged) {
            row = q8_d256_paged_row(a, b.first + key, invalid_flag);
            if (row < 0) {
                r.k[t] = make_uint2(0, 0);
                r.v[t] = make_uint2(0, 0);
                r.ks[t] = 0.f;
                r.vs[t] = 0.f;
                continue;
            }
        } else {
            (void)invalid_flag;
            row = cache_row(a, b.first, key);
        }
        r.k[t] = *reinterpret_cast<const uint2 *>(kp + (size_t)row * views.k.payload_time_stride_bytes);
        r.v[t] = *reinterpret_cast<const uint2 *>(vp + (size_t)row * views.v.payload_time_stride_bytes);
        r.ks[t] = affine_scalar(views.k.scales, views.k.scale_dtype,
                                (size_t)row * views.k.scale_time_stride_bytes + ks_base);
        r.vs[t] = affine_scalar(views.v.scales, views.v.scale_dtype,
                                (size_t)row * views.v.scale_time_stride_bytes + vs_base);
    }
}

/* Raw non-blocking loads for signed Int8 + F16 scales: no type conversion on load, so all eight
 * LDGs stay in flight across the tile's MMAs. Interior linear tiles skip per-key bounds and ring
 * modulo completely; interior aligned paged tiles do one block-table lookup for all 32 keys. */
template <bool Paged = false>
__device__ inline void q8_d256_load_raw_f16(const Args &a, const Block &b,
                                            const inference_cuda_attn_kv_pair &views, int kvh,
                                            int base, Q8D256RawF16 &r, int *invalid_flag) {
    const int j0 = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2;
    const unsigned char *kp = (const unsigned char *)views.k.payload +
                              (size_t)kvh * views.k.payload_head_stride_bytes + 8 * lane;
    const unsigned char *vp = (const unsigned char *)views.v.payload +
                              (size_t)kvh * views.v.payload_head_stride_bytes + 8 * lane;
    const unsigned char *ksp = (const unsigned char *)views.k.scales +
                               (size_t)kvh * views.k.scale_head_stride_bytes +
                               (size_t)group * views.k.scale_group_stride_bytes;
    const unsigned char *vsp = (const unsigned char *)views.v.scales +
                               (size_t)kvh * views.v.scale_head_stride_bytes +
                               (size_t)group * views.v.scale_group_stride_bytes;
    if constexpr (!Paged) {
        (void)invalid_flag;
        if (a.mode == 0 && a.ring == 0 && base + kTile <= b.k_end &&
            b.first + base + kTile - 1 <= b.max_p) {
            const size_t row0 = (size_t)(b.first + base + j0);
            const size_t row1 = row0 + 16;
            r.k[0] = *reinterpret_cast<const uint2 *>(kp + row0 * views.k.payload_time_stride_bytes);
            r.k[1] = *reinterpret_cast<const uint2 *>(kp + row1 * views.k.payload_time_stride_bytes);
            r.v[0] = *reinterpret_cast<const uint2 *>(vp + row0 * views.v.payload_time_stride_bytes);
            r.v[1] = *reinterpret_cast<const uint2 *>(vp + row1 * views.v.payload_time_stride_bytes);
            r.ks[0] = *reinterpret_cast<const unsigned short *>(ksp + row0 * views.k.scale_time_stride_bytes);
            r.ks[1] = *reinterpret_cast<const unsigned short *>(ksp + row1 * views.k.scale_time_stride_bytes);
            r.vs[0] = *reinterpret_cast<const unsigned short *>(vsp + row0 * views.v.scale_time_stride_bytes);
            r.vs[1] = *reinterpret_cast<const unsigned short *>(vsp + row1 * views.v.scale_time_stride_bytes);
            return;
        }
    } else if (base + kTile <= b.k_end && b.first + base + kTile - 1 <= b.max_p &&
               ((b.first + base) & 31) == 0) {
        const int pos0 = b.first + base;
        const int base_row = q8_d256_paged_row(a, pos0, invalid_flag);
        if (base_row < 0) {
            r.k[0] = make_uint2(0, 0);
            r.k[1] = make_uint2(0, 0);
            r.v[0] = make_uint2(0, 0);
            r.v[1] = make_uint2(0, 0);
            r.ks[0] = 0;
            r.ks[1] = 0;
            r.vs[0] = 0;
            r.vs[1] = 0;
            return;
        }
        const size_t row0 = (size_t)(base_row + j0);
        const size_t row1 = row0 + 16;
        r.k[0] = *reinterpret_cast<const uint2 *>(kp + row0 * views.k.payload_time_stride_bytes);
        r.k[1] = *reinterpret_cast<const uint2 *>(kp + row1 * views.k.payload_time_stride_bytes);
        r.v[0] = *reinterpret_cast<const uint2 *>(vp + row0 * views.v.payload_time_stride_bytes);
        r.v[1] = *reinterpret_cast<const uint2 *>(vp + row1 * views.v.payload_time_stride_bytes);
        r.ks[0] = *reinterpret_cast<const unsigned short *>(ksp + row0 * views.k.scale_time_stride_bytes);
        r.ks[1] = *reinterpret_cast<const unsigned short *>(ksp + row1 * views.k.scale_time_stride_bytes);
        r.vs[0] = *reinterpret_cast<const unsigned short *>(vsp + row0 * views.v.scale_time_stride_bytes);
        r.vs[1] = *reinterpret_cast<const unsigned short *>(vsp + row1 * views.v.scale_time_stride_bytes);
        return;
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int key = base + j0 + 16 * t;
        if (key >= b.k_end || b.first + key > b.max_p) {
            r.k[t] = make_uint2(0, 0);
            r.v[t] = make_uint2(0, 0);
            r.ks[t] = 0;
            r.vs[t] = 0;
            continue;
        }
        int row_i;
        if constexpr (Paged) {
            row_i = q8_d256_paged_row(a, b.first + key, invalid_flag);
            if (row_i < 0) {
                r.k[t] = make_uint2(0, 0);
                r.v[t] = make_uint2(0, 0);
                r.ks[t] = 0;
                r.vs[t] = 0;
                continue;
            }
        } else {
            row_i = cache_row(a, b.first, key);
        }
        const size_t row = (size_t)row_i;
        r.k[t] = *reinterpret_cast<const uint2 *>(kp + row * views.k.payload_time_stride_bytes);
        r.v[t] = *reinterpret_cast<const uint2 *>(vp + row * views.v.payload_time_stride_bytes);
        r.ks[t] = *reinterpret_cast<const unsigned short *>(ksp + row * views.k.scale_time_stride_bytes);
        r.vs[t] = *reinterpret_cast<const unsigned short *>(vsp + row * views.v.scale_time_stride_bytes);
    }
}

#if __CUDA_ARCH__ >= 800
/* Eight signed int8 codes times one IEEE f16 scale, packed as eight fp16 values in a uint4.
 * Flipping bit 7 maps signed c in [-128, 127] to u = c + 128 in [0, 255]; inserting high byte
 * 0x64 forms the exact fp16 value 1024 + u = 1152 + c; subtracting 1152 (0x6480) recovers exact
 * fp16 c; __hmul2 performs single-rounded IEEE fp16 multiply (bit-identical to f32 scale * c
 * rounded once to fp16 because 11 + 7 = 18 <= 24 significand bits). */
__device__ inline uint4 q8_dequant8_signed_f16(uint2 codes, unsigned short scale_bits) {
    const unsigned magic = 0x64006400u;
    const unsigned bias_bits = 0x64806480u;
    const __half2 bias2 = *reinterpret_cast<const __half2 *>(&bias_bits);
    const unsigned s2_bits = (unsigned)scale_bits | ((unsigned)scale_bits << 16);
    const __half2 scale2 = *reinterpret_cast<const __half2 *>(&s2_bits);

    const unsigned w0 = codes.x ^ 0x80808080u;
    const unsigned w1 = codes.y ^ 0x80808080u;
    const unsigned p0 = __byte_perm(w0, magic, 0x5150);
    const unsigned p1 = __byte_perm(w0, magic, 0x5352);
    const unsigned p2 = __byte_perm(w1, magic, 0x5150);
    const unsigned p3 = __byte_perm(w1, magic, 0x5352);

    const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias2), scale2);
    const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p1), bias2), scale2);
    const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p2), bias2), scale2);
    const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p3), bias2), scale2);
    return make_uint4(*reinterpret_cast<const unsigned *>(&h0),
                      *reinterpret_cast<const unsigned *>(&h1),
                      *reinterpret_cast<const unsigned *>(&h2),
                      *reinterpret_cast<const unsigned *>(&h3));
}

__device__ inline void q8_d256_store_stage_gen(const Q8D256RawGen &r, bool k_signed, bool v_signed,
                                               unsigned char *stage) {
    const int j0 = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const unsigned off = swz<kHeadDim>(j0 + 16 * t, lane);
        *reinterpret_cast<uint4 *>(stage + off) = d512_dequant8(r.k[t], r.ks[t], k_signed);
        *reinterpret_cast<uint4 *>(stage + kPlaneBytes + off) =
            d512_dequant8(r.v[t], r.vs[t], v_signed);
    }
}

__device__ inline void q8_d256_store_stage_f16(const Q8D256RawF16 &r, unsigned char *stage) {
    const int j0 = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const unsigned off = swz<kHeadDim>(j0 + 16 * t, lane);
        *reinterpret_cast<uint4 *>(stage + off) = q8_dequant8_signed_f16(r.k[t], r.ks[t]);
        *reinterpret_cast<uint4 *>(stage + kPlaneBytes + off) =
            q8_dequant8_signed_f16(r.v[t], r.vs[t]);
    }
}
#endif

template <bool FastSignedF16, int kG = kGroup, bool Paged = false>
__global__ void __launch_bounds__(kThreadsD, 1)
    attn_prefill_part_q8_dsplit_k(Args a, inference_cuda_attn_kv_pair views) {
#if __CUDA_ARCH__ >= 800
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;  // no partial
    }
    extern __shared__ __align__(16) unsigned char dsmem[];
    __shared__ int paged_invalid;
    if constexpr (Paged) {
        if (threadIdx.x == 0) paged_invalid = 0;
    }
    int *const invalid_flag = Paged ? &paged_invalid : nullptr;
    const int q_tiles = (a.m + kQTile - 1) / kQTile;
    const int tile = q_tiles - 1 - (int)blockIdx.x, kvh = blockIdx.y, s = blockIdx.z;
    Block b;
    if (!block_of<kHeadDim, kG>(a, s, kvh, tile, b)) return;
    const bool k_signed = views.k.q8_signed != 0, v_signed = views.v.q8_signed != 0;
    const unsigned stages = smem_addr(dsmem);
    float4 *const xch = reinterpret_cast<float4 *>(dsmem + 2 * kStageBytes);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rg = warp >> 2, dq = warp & 3;
    const int g = lane >> 2, c = (lane & 3) * 2;
    unsigned qf[4][4];
    load_q_frags<kHeadDim, kG>(a, b, kvh, rg, dq, qf);
    const int p_row0 = a.p0 + b.t0 + 2 * rg, p_row1 = p_row0 + 1;
    const float score_scale = a.scale;
    const int mi = lane >> 3, rr = lane & 7;
    const int k_key = 8 * (mi >> 1) + rr, k_chunk = (kHeadDim / 32) * dq + (mi & 1);
    const int v_key = 8 * (mi & 1) + rr, v_chunk = (kHeadDim / 32) * dq + (mi >> 1);

    float o[kHeadDim / 32][4];
#pragma unroll
    for (int j = 0; j < kHeadDim / 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[j][e] = 0.f;
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};

    Q8D256RawF16 raw_f16;
    Q8D256RawGen raw_gen;
    const bool has_tile = b.k_begin < b.k_end && b.first + b.k_begin <= b.max_p;
    if constexpr (Paged) {
        __syncthreads();  // ensure paged_invalid == 0 before any tile load atomicOr
    }
    if (has_tile) {
        if constexpr (FastSignedF16) {
            q8_d256_load_raw_f16<Paged>(a, b, views, kvh, b.k_begin, raw_f16, invalid_flag);
            q8_d256_store_stage_f16(raw_f16, dsmem);
        } else {
            q8_d256_load_raw_gen<Paged>(a, b, views, kvh, b.k_begin, raw_gen, invalid_flag);
            q8_d256_store_stage_gen(raw_gen, k_signed, v_signed, dsmem);
        }
    }
    __syncthreads();

    int n = 0;
    for (int base = b.k_begin; base < b.k_end && b.first + base <= b.max_p; base += kTile, ++n) {
        const int next = base + kTile;
        const bool more = next < b.k_end && b.first + next <= b.max_p;
        if (more) {
            if constexpr (FastSignedF16)
                q8_d256_load_raw_f16<Paged>(a, b, views, kvh, next, raw_f16, invalid_flag);
            else
                q8_d256_load_raw_gen<Paged>(a, b, views, kvh, next, raw_gen, invalid_flag);
        }
        const unsigned kst = stages + (n & 1) * kStageBytes;
        const unsigned vst = kst + kPlaneBytes;

        /* This quarter's S: 4 k16 steps x 4 n8 key blocks. */
        float sq[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb)
#pragma unroll
            for (int e = 0; e < 4; ++e) sq[nb][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < kHeadDim / 64; ++ks)
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned kb[4];
                ldsm_x4(kst + swz<kHeadDim>(16 * np + k_key, k_chunk + 2 * ks), kb);
                mma_16816(sq[2 * np], qf[ks], kb[0], kb[1]);
                mma_16816(sq[2 * np + 1], qf[ks], kb[2], kb[3]);
            }

        float4 own = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const float4 v = make_float4(sq[nb][0], sq[nb][1], sq[nb][2], sq[nb][3]);
            if (nb == dq)
                own = v;
            else
                xch[(warp * 4 + nb) * 32 + lane] = v;
        }
        float *const xmax = reinterpret_cast<float *>(xch + (16 * rg) * 32);
        float *const xsum = reinterpret_cast<float *>(xch + (16 * rg + 5) * 32);
        unsigned char *const xp = reinterpret_cast<unsigned char *>(xch + (16 * rg + 8) * 32);
        bar_row_group(rg);  // X1: the S partials are in place
        float4 sum4 = dq == 0 ? own : xch[((4 * rg) * 4 + dq) * 32 + lane];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
            const float4 v = q == dq ? own : xch[((4 * rg + q) * 4 + dq) * 32 + lane];
            sum4.x += v.x;
            sum4.y += v.y;
            sum4.z += v.z;
            sum4.w += v.w;
        }
        const bool full = b.first + base + kTile - 1 <= a.p0 + b.t0 &&
                          (a.window == 0 || b.first + base > b.max_p - a.window) &&
                          base + kTile <= b.k_end;
        const int key0 = base + dq * 8 + c;
        const int pos = b.first + key0;
        const bool visible[4] = {
            full || (key0 < b.k_end && sees(a, pos, p_row0)),
            full || (key0 + 1 < b.k_end && sees(a, pos + 1, p_row0)),
            full || (key0 < b.k_end && sees(a, pos, p_row1)),
            full || (key0 + 1 < b.k_end && sees(a, pos + 1, p_row1)),
        };
        float s2[4];
        if (full) {
            s2[0] = __fmul_rn(sum4.x, score_scale);
            s2[1] = __fmul_rn(sum4.y, score_scale);
            s2[2] = __fmul_rn(sum4.z, score_scale);
            s2[3] = __fmul_rn(sum4.w, score_scale);
        } else {
            s2[0] = visible[0] ? __fmul_rn(sum4.x, score_scale) : -INFINITY;
            s2[1] = visible[1] ? __fmul_rn(sum4.y, score_scale) : -INFINITY;
            s2[2] = visible[2] ? __fmul_rn(sum4.z, score_scale) : -INFINITY;
            s2[3] = visible[3] ? __fmul_rn(sum4.w, score_scale) : -INFINITY;
        }
        float bm[2] = {fmaxf(s2[0], s2[1]), fmaxf(s2[2], s2[3])};
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            bm[0] = fmaxf(bm[0], __shfl_xor_sync(0xffffffffu, bm[0], o2));
            bm[1] = fmaxf(bm[1], __shfl_xor_sync(0xffffffffu, bm[1], o2));
        }
        if (c == 0) {
            xmax[g * 4 + dq] = bm[0];
            xmax[(g + 8) * 4 + dq] = bm[1];
        }
        bar_row_group(rg);  // X2: the block maxima are in place
        const float4 mq0 = *reinterpret_cast<const float4 *>(xmax + g * 4);
        const float4 mq1 = *reinterpret_cast<const float4 *>(xmax + (g + 8) * 4);
        const float mx[2] = {fmaxf(fmaxf(mq0.x, mq0.y), fmaxf(mq0.z, mq0.w)),
                             fmaxf(fmaxf(mq1.x, mq1.y), fmaxf(mq1.z, mq1.w))};
        const float m_new[2] = {fmaxf(m_run[0], mx[0]), fmaxf(m_run[1], mx[1])};
        const float m_ref[2] = {m_new[0] == -INFINITY ? 0.f : m_new[0],
                                m_new[1] == -INFINITY ? 0.f : m_new[1]};
        const float p[4] = {exp_score_delta(s2[0] - m_ref[0]), exp_score_delta(s2[1] - m_ref[0]),
                            exp_score_delta(s2[2] - m_ref[1]), exp_score_delta(s2[3] - m_ref[1])};
        float ps[2] = {
            normalizer_weight(visible[0], s2[0], p[0]) + normalizer_weight(visible[1], s2[1], p[1]),
            normalizer_weight(visible[2], s2[2], p[2]) + normalizer_weight(visible[3], s2[3], p[3]),
        };
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            ps[0] += __shfl_xor_sync(0xffffffffu, ps[0], o2);
            ps[1] += __shfl_xor_sync(0xffffffffu, ps[1], o2);
        }
        if (c == 0) {
            xsum[g * 4 + dq] = ps[0];
            xsum[(g + 8) * 4 + dq] = ps[1];
        }
        *reinterpret_cast<__half2 *>(xp + g * 80 + 16 * dq + 2 * c) = __floats2half2_rn(p[0], p[1]);
        *reinterpret_cast<__half2 *>(xp + (g + 8) * 80 + 16 * dq + 2 * c) =
            __floats2half2_rn(p[2], p[3]);
        const float corr[2] = {exp_score_delta(m_run[0] - m_ref[0]),
                               exp_score_delta(m_run[1] - m_ref[1])};
        bar_row_group(rg);  // X3: the sum partials and P̂ are in place
        const float4 sq0 = *reinterpret_cast<const float4 *>(xsum + g * 4);
        const float4 sq1 = *reinterpret_cast<const float4 *>(xsum + (g + 8) * 4);
        l_run[0] = l_run[0] * corr[0] + (((sq0.x + sq0.y) + sq0.z) + sq0.w);
        l_run[1] = l_run[1] * corr[1] + (((sq1.x + sq1.y) + sq1.z) + sq1.w);
        m_run[0] = m_new[0];
        m_run[1] = m_new[1];

#pragma unroll
        for (int j = 0; j < kHeadDim / 32; ++j) {
            o[j][0] *= corr[0];
            o[j][1] *= corr[0];
            o[j][2] *= corr[1];
            o[j][3] *= corr[1];
        }
        const unsigned p_lane = smem_addr(xp) + (rr + 8 * (mi & 1)) * 80 + 16 * (mi >> 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned pa[4];
            ldsm_x4(p_lane + 32 * ks, pa);
#pragma unroll
            for (int jp = 0; jp < kHeadDim / 64; ++jp) {
                unsigned vb[4];
                ldsm_x4_trans(vst + swz<kHeadDim>(16 * ks + v_key, v_chunk + 2 * jp), vb);
                mma_16816(o[2 * jp], pa, vb[0], vb[1]);
                mma_16816(o[2 * jp + 1], pa, vb[2], vb[3]);
            }
        }

        if (more) {
            unsigned char *const next_stage = dsmem + ((n + 1) & 1) * kStageBytes;
            if constexpr (FastSignedF16)
                q8_d256_store_stage_f16(raw_f16, next_stage);
            else
                q8_d256_store_stage_gen(raw_gen, k_signed, v_signed, next_stage);
            __syncthreads();  // tile n + 1 visible; this stage and the exchange free
        }
    }

    if constexpr (Paged) {
        __syncthreads();
        if (paged_invalid != 0) {
            if (threadIdx.x == 0 && a.status != NULL) {
                atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
            }
            m_run[0] = NAN;
            m_run[1] = NAN;
            l_run[0] = NAN;
            l_run[1] = NAN;
#pragma unroll
            for (int j = 0; j < kHeadDim / 32; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[j][e] = NAN;
        }
    }

    if constexpr (kG < kGroup) {
        if (g >= kG) return;
    }
    const int r0 = 2 * rg * kG + g, r1 = r0 + kG;
    // Recompute epilogue partial pointers locally so b.stats/b.accs stay dead across the main loop.
    float *ep_stats = nullptr, *ep_accs = nullptr;
    const int ep_tile = ((a.m + kQTile - 1) / kQTile) - 1 - (int)blockIdx.x;
    block_part_ptrs<kHeadDim, kG>(a, (int)blockIdx.z, (int)blockIdx.y, ep_tile, ep_stats, ep_accs);
    if (dq == 0 && (lane & 3) == 0) {
        ep_stats[r0 * 2] = m_run[0];
        ep_stats[r0 * 2 + 1] = l_run[0];
        ep_stats[r1 * 2] = m_run[1];
        ep_stats[r1 * 2 + 1] = l_run[1];
    }
#pragma unroll
    for (int j = 0; j < kHeadDim / 32; ++j) {
        const int dim = (kHeadDim / 4) * dq + 8 * j + c;
        *reinterpret_cast<float2 *>(ep_accs + (size_t)r0 * kHeadDim + dim) =
            make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2 *>(ep_accs + (size_t)r1 * kHeadDim + dim) =
            make_float2(o[j][2], o[j][3]);
    }
#else
    (void)a;
    (void)views;
    __trap();
#endif
}

/* FlashAttention-2 warp-row-partitioned Q8 part kernel for head_dim 256, GQA 8 (sm_80+, opt-in via
 * FIFI_CUDA_ATTN_PREFILL_Q8_FA2=1). Eliminates the head_dim quarter split: 8 warps (256 threads)
 * own 16 query tokens x 8 heads = 128 rows (two consecutive kQTile=8 partial cells, writing the
 * exact same partial layout as attn_prefill_part_q8_dsplit_k so combine_k and launch_plan are
 * unchanged). Each warp owns 16 rows x all 256 head dims, so S, online softmax, and P stay 100%
 * in registers with zero bar_row_group barriers and zero exchange smem traffic.
 *
 * Shared memory layout (96 KB = kSmemBytes, identical opt-in cap):
 *   [0 .. 64 KB):  Q tile (128 rows x 256 fp16, XOR-swizzled)
 *   [64 .. 80 KB): K stage (32 keys x 256 fp16, XOR-swizzled)
 *   [80 .. 96 KB): V stage (32 keys x 256 fp16, XOR-swizzled)
 * Disjoint K and V stages let V(tile n) load and dequantize during Q*K^T(tile n), and K(tile n+1)
 * load and dequantize during P*V(tile n), overlapping both global loads and Q8 dequant ALU with
 * 64-MMA Tensor Core bursts while cutting K/V global bandwidth and Q8 dequant work in half. */
constexpr int kFa2Threads = 256;
constexpr int kFa2QBytes = 2 * kRows * kHeadDim * 2;  // 128 x 256 fp16 = 64 KB
static_assert(kFa2QBytes + 2 * kPlaneBytes == kSmemBytes, "FA2 Q8 shared memory");

struct Q8Fa2RawPlane {
    uint2 codes[4];
    unsigned short scales[4];
};

template <bool Paged = false>
__device__ inline void q8_fa2_load_plane(const Args &a, const inference_cuda_attn_kv_view &view,
                                         int kvh, int base, int loop_end, int loop_max_p,
                                         Q8Fa2RawPlane &r, int *invalid_flag) {
    const int j0 = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2;
    const unsigned char *p = (const unsigned char *)view.payload +
                             (size_t)kvh * view.payload_head_stride_bytes + 8 * lane;
    const unsigned char *sp = (const unsigned char *)view.scales +
                              (size_t)kvh * view.scale_head_stride_bytes +
                              (size_t)group * view.scale_group_stride_bytes;
    if constexpr (!Paged) {
        (void)a;
        (void)invalid_flag;
        if (base + kTile <= loop_end && base + kTile - 1 <= loop_max_p) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const size_t row = (size_t)(base + j0 + 8 * t);
                r.codes[t] = *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
                r.scales[t] = *reinterpret_cast<const unsigned short *>(
                    sp + row * view.scale_time_stride_bytes);
            }
            return;
        }
    } else if (base + kTile <= loop_end && base + kTile - 1 <= loop_max_p && (base & 31) == 0) {
        const int base_row = q8_d256_paged_row(a, base, invalid_flag);
        if (base_row < 0) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                r.codes[t] = make_uint2(0, 0);
                r.scales[t] = 0;
            }
            return;
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const size_t row = (size_t)(base_row + j0 + 8 * t);
            r.codes[t] = *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
            r.scales[t] = *reinterpret_cast<const unsigned short *>(
                sp + row * view.scale_time_stride_bytes);
        }
        return;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int key = base + j0 + 8 * t;
        if (key >= loop_end || key > loop_max_p) {
            r.codes[t] = make_uint2(0, 0);
            r.scales[t] = 0;
            continue;
        }
        int row_i;
        if constexpr (Paged) {
            row_i = q8_d256_paged_row(a, key, invalid_flag);
            if (row_i < 0) {
                r.codes[t] = make_uint2(0, 0);
                r.scales[t] = 0;
                continue;
            }
        } else {
            row_i = key;
        }
        const size_t row = (size_t)row_i;
        r.codes[t] = *reinterpret_cast<const uint2 *>(p + row * view.payload_time_stride_bytes);
        r.scales[t] =
            *reinterpret_cast<const unsigned short *>(sp + row * view.scale_time_stride_bytes);
    }
}

#if __CUDA_ARCH__ >= 800
__device__ inline void q8_fa2_store_plane_step(const Q8Fa2RawPlane &r, unsigned char *plane_smem,
                                               int t) {
    const int j0 = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned off = swz<kHeadDim>(j0 + 8 * t, lane);
    *reinterpret_cast<uint4 *>(plane_smem + off) = q8_dequant8_signed_f16(r.codes[t], r.scales[t]);
}

__device__ inline void q8_fa2_load_q_smem(const Args &a, int t0_base, int kvh,
                                          unsigned char *q_smem) {
    const int chunk = threadIdx.x & 31;
    const int r0 = threadIdx.x >> 5;
#pragma unroll
    for (int step = 0; step < 16; ++step) {
        const int r = r0 + 8 * step;
        const int t = t0_base + (r >> 3);
        const int hg = r & 7;
        uint4 packed = make_uint4(0, 0, 0, 0);
        if (t < a.m) {
            const float *qp =
                a.q + ((size_t)t * a.n_head + kvh * kGroup + hg) * kHeadDim + 8 * chunk;
            const float4 v0 = *reinterpret_cast<const float4 *>(qp);
            const float4 v1 = *reinterpret_cast<const float4 *>(qp + 4);
            const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
            const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
            const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
            const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
            packed = make_uint4(*reinterpret_cast<const unsigned *>(&h0),
                                *reinterpret_cast<const unsigned *>(&h1),
                                *reinterpret_cast<const unsigned *>(&h2),
                                *reinterpret_cast<const unsigned *>(&h3));
        }
        *reinterpret_cast<uint4 *>(q_smem + swz<kHeadDim>(r, chunk)) = packed;
    }
}
#endif

template <bool Paged = false>
__global__ void __launch_bounds__(kFa2Threads, 1)
    attn_prefill_part_q8_fa2_k(Args a, inference_cuda_attn_kv_pair views) {
#if __CUDA_ARCH__ >= 800
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    extern __shared__ __align__(16) unsigned char dsmem[];
    __shared__ int paged_invalid;
    if constexpr (Paged) {
        if (threadIdx.x == 0) paged_invalid = 0;
    }
    int *const invalid_flag = Paged ? &paged_invalid : nullptr;
    const int q_tiles = (a.m + kQTile - 1) / kQTile;
    const int q_pairs = (q_tiles + 1) / 2;
    const int pair = q_pairs - 1 - (int)blockIdx.x;
    const int tile0 = 2 * pair, tile1 = tile0 + 1;
    const int kvh = blockIdx.y, s = blockIdx.z;

    Block b0 = {}, b1 = {};
    const bool act0 = block_of<kHeadDim, kGroup>(a, s, kvh, tile0, b0);
    const bool act1 = (tile1 < q_tiles) && block_of<kHeadDim, kGroup>(a, s, kvh, tile1, b1);
    if (!act0 && !act1) return;

    const int loop_begin = act0 && act1 ? min(b0.k_begin, b1.k_begin)
                                        : (act0 ? b0.k_begin : b1.k_begin);
    const int loop_end = act0 && act1 ? max(b0.k_end, b1.k_end) : (act0 ? b0.k_end : b1.k_end);
    const int loop_max_p = act1 ? b1.max_p : b0.max_p;

    unsigned char *const q_smem = dsmem;
    unsigned char *const k_smem = dsmem + kFa2QBytes;
    unsigned char *const v_smem = k_smem + kPlaneBytes;
    const unsigned q_smem_addr = smem_addr(q_smem);
    const unsigned k_smem_addr = smem_addr(k_smem);
    const unsigned v_smem_addr = smem_addr(v_smem);

    q8_fa2_load_q_smem(a, tile0 * kQTile, kvh, q_smem);
    if constexpr (Paged) {
        __syncthreads();  // ensure paged_invalid == 0 before first load
    }

    Q8Fa2RawPlane raw_plane;
    const bool has_tile = loop_begin < loop_end && loop_begin <= loop_max_p;
    if (has_tile) {
        q8_fa2_load_plane<Paged>(a, views.k, kvh, loop_begin, loop_end, loop_max_p, raw_plane,
                                 invalid_flag);
#pragma unroll
        for (int t = 0; t < 4; ++t) q8_fa2_store_plane_step(raw_plane, k_smem, t);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half_blk = warp >> 2, rg = warp & 3;
    const bool my_act = half_blk == 0 ? act0 : act1;
    const int mb_t0 = half_blk == 0 ? b0.t0 : b1.t0;
    const int mb_k_begin = half_blk == 0 ? b0.k_begin : b1.k_begin;
    const int mb_k_end = half_blk == 0 ? b0.k_end : b1.k_end;
    float *const mb_stats = half_blk == 0 ? b0.stats : b1.stats;
    float *const mb_accs = half_blk == 0 ? b0.accs : b1.accs;
    const int p_row0 = a.p0 + mb_t0 + 2 * rg, p_row1 = p_row0 + 1;
    const float score_scale = a.scale;

    const int g = lane >> 2, c = (lane & 3) * 2;
    const int mi = lane >> 3, rr = lane & 7;
    const int q_row = 16 * warp + 8 * (mi & 1) + rr;
    const int q_c_off = mi >> 1;
    const int k_key = 8 * (mi >> 1) + rr, k_c_off = mi & 1;
    const int v_key = 8 * (mi & 1) + rr, v_c_off = mi >> 1;

    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        o[j][0] = 0.f;
        o[j][1] = 0.f;
        o[j][2] = 0.f;
        o[j][3] = 0.f;
    }
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};

    for (int base = loop_begin; base < loop_end && base <= loop_max_p; base += kTile) {
        /* Issue V(base) loads before Q*K^T; V_smem is free until the barrier below. */
        q8_fa2_load_plane<Paged>(a, views.v, kvh, base, loop_end, loop_max_p, raw_plane,
                                 invalid_flag);

        float sq[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            sq[nb][0] = 0.f;
            sq[nb][1] = 0.f;
            sq[nb][2] = 0.f;
            sq[nb][3] = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            unsigned qf[4];
            ldsm_x4(q_smem_addr + swz<kHeadDim>(q_row, 2 * ks + q_c_off), qf);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned kb[4];
                ldsm_x4(k_smem_addr + swz<kHeadDim>(16 * np + k_key, 2 * ks + k_c_off), kb);
                mma_16816(sq[2 * np], qf, kb[0], kb[1]);
                mma_16816(sq[2 * np + 1], qf, kb[2], kb[3]);
            }
            if (ks >= 8 && (ks & 1) == 0) {
                q8_fa2_store_plane_step(raw_plane, v_smem, (ks - 8) >> 1);
            }
        }

        const bool full = my_act && base >= mb_k_begin && base + kTile <= mb_k_end &&
                          base + kTile - 1 <= a.p0 + mb_t0;
        unsigned vis_mask = 0u;
        float bm0 = -INFINITY, bm1 = -INFINITY;
        if (full) {
            vis_mask = 0xffffu;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                sq[nb][0] = __fmul_rn(sq[nb][0], score_scale);
                sq[nb][1] = __fmul_rn(sq[nb][1], score_scale);
                sq[nb][2] = __fmul_rn(sq[nb][2], score_scale);
                sq[nb][3] = __fmul_rn(sq[nb][3], score_scale);
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int key0 = base + 8 * nb + c;
                const int key1 = key0 + 1;
                const bool in0 = my_act && key0 >= mb_k_begin && key0 < mb_k_end;
                const bool in1 = my_act && key1 >= mb_k_begin && key1 < mb_k_end;
                const bool v0 = in0 && key0 <= p_row0;
                const bool v1 = in1 && key1 <= p_row0;
                const bool v2 = in0 && key0 <= p_row1;
                const bool v3 = in1 && key1 <= p_row1;
                vis_mask |= ((unsigned)v0 << (4 * nb)) | ((unsigned)v1 << (4 * nb + 1)) |
                            ((unsigned)v2 << (4 * nb + 2)) | ((unsigned)v3 << (4 * nb + 3));
                sq[nb][0] = v0 ? __fmul_rn(sq[nb][0], score_scale) : -INFINITY;
                sq[nb][1] = v1 ? __fmul_rn(sq[nb][1], score_scale) : -INFINITY;
                sq[nb][2] = v2 ? __fmul_rn(sq[nb][2], score_scale) : -INFINITY;
                sq[nb][3] = v3 ? __fmul_rn(sq[nb][3], score_scale) : -INFINITY;
                bm0 = fmaxf(bm0, fmaxf(sq[nb][0], sq[nb][1]));
                bm1 = fmaxf(bm1, fmaxf(sq[nb][2], sq[nb][3]));
            }
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, o2));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, o2));
        }

        const float m_new0 = fmaxf(m_run[0], bm0);
        const float m_new1 = fmaxf(m_run[1], bm1);
        const float m_ref0 = m_new0 == -INFINITY ? 0.f : m_new0;
        const float m_ref1 = m_new1 == -INFINITY ? 0.f : m_new1;

        float ps0 = 0.f, ps1 = 0.f;
        unsigned pa[2][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const float p0 = exp_score_delta(sq[nb][0] - m_ref0);
            const float p1 = exp_score_delta(sq[nb][1] - m_ref0);
            const float p2 = exp_score_delta(sq[nb][2] - m_ref1);
            const float p3 = exp_score_delta(sq[nb][3] - m_ref1);
            if (full) {
                ps0 += normalizer_weight(true, sq[nb][0], p0) +
                       normalizer_weight(true, sq[nb][1], p1);
                ps1 += normalizer_weight(true, sq[nb][2], p2) +
                       normalizer_weight(true, sq[nb][3], p3);
            } else {
                ps0 += normalizer_weight((vis_mask >> (4 * nb)) & 1u, sq[nb][0], p0) +
                       normalizer_weight((vis_mask >> (4 * nb + 1)) & 1u, sq[nb][1], p1);
                ps1 += normalizer_weight((vis_mask >> (4 * nb + 2)) & 1u, sq[nb][2], p2) +
                       normalizer_weight((vis_mask >> (4 * nb + 3)) & 1u, sq[nb][3], p3);
            }
            const __half2 h01 = __floats2half2_rn(p0, p1);
            const __half2 h23 = __floats2half2_rn(p2, p3);
            const int ks_p = nb >> 1;
            const int hi_p = (nb & 1) << 1;
            pa[ks_p][hi_p] = *reinterpret_cast<const unsigned *>(&h01);
            pa[ks_p][hi_p + 1] = *reinterpret_cast<const unsigned *>(&h23);
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, o2);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, o2);
        }

        const bool keep0 = (m_run[0] == m_new0) && (m_new0 != INFINITY);
        const bool keep1 = (m_run[1] == m_new1) && (m_new1 != INFINITY);
        const float corr0 = keep0 ? 1.f : exp_score_delta(m_run[0] - m_ref0);
        const float corr1 = keep1 ? 1.f : exp_score_delta(m_run[1] - m_ref1);
        l_run[0] = l_run[0] * corr0 + ps0;
        l_run[1] = l_run[1] * corr1 + ps1;
        m_run[0] = m_new0;
        m_run[1] = m_new1;

        if (__any_sync(0xffffffffu, !keep0)) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o[j][0] *= corr0;
                o[j][1] *= corr0;
            }
        }
        if (__any_sync(0xffffffffu, !keep1)) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o[j][2] *= corr1;
                o[j][3] *= corr1;
            }
        }

        /* V_smem(base) visible to all warps; K_smem(base) free for K(base + kTile). */
        __syncthreads();

        const int next = base + kTile;
        const bool more = next < loop_end && next <= loop_max_p;
        if (more) {
            q8_fa2_load_plane<Paged>(a, views.k, kvh, next, loop_end, loop_max_p, raw_plane,
                                     invalid_flag);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int jp = 0; jp < 16; ++jp) {
                unsigned vb[4];
                ldsm_x4_trans(v_smem_addr + swz<kHeadDim>(16 * ks + v_key, 2 * jp + v_c_off), vb);
                mma_16816(o[2 * jp], pa[ks], vb[0], vb[1]);
                mma_16816(o[2 * jp + 1], pa[ks], vb[2], vb[3]);
                if (more && ks == 1 && (jp & 3) == 0) {
                    q8_fa2_store_plane_step(raw_plane, k_smem, jp >> 2);
                }
            }
        }

        if (more) {
            /* K_smem(next) visible to all warps; V_smem(base) free for V(next). */
            __syncthreads();
        }
    }

    if constexpr (Paged) {
        __syncthreads();
        if (paged_invalid != 0) {
            if (threadIdx.x == 0 && a.status != NULL) {
                atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
            }
            m_run[0] = NAN;
            m_run[1] = NAN;
            l_run[0] = NAN;
            l_run[1] = NAN;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o[j][0] = NAN;
                o[j][1] = NAN;
                o[j][2] = NAN;
                o[j][3] = NAN;
            }
        }
    }

    if (!my_act) return;
    const int r0 = 2 * rg * kGroup + g, r1 = r0 + kGroup;
    if ((lane & 3) == 0) {
        mb_stats[r0 * 2] = m_run[0];
        mb_stats[r0 * 2 + 1] = l_run[0];
        mb_stats[r1 * 2] = m_run[1];
        mb_stats[r1 * 2 + 1] = l_run[1];
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int dim = 8 * j + c;
        *reinterpret_cast<float2 *>(mb_accs + (size_t)r0 * kHeadDim + dim) =
            make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2 *>(mb_accs + (size_t)r1 * kHeadDim + dim) =
            make_float2(o[j][2], o[j][3]);
    }
#else
    (void)a;
    (void)views;
    __trap();
#endif
}
