// Golden driver for the fifi port of the KVQ codec. Runs the external CPU reference
// (JetBrains-Hardware/llama.cpp, src/llama-kvq-codec.cpp, src/llama-kvq-pack.cpp,
// tests/kvq-ref.h) single-threaded and prints every output as an FNV-1a digest of its
// raw little-endian bytes. Inputs come from a 64-bit LCG specified in this file and in
// the Rust test, so no input data is shipped.
//
// Build (see the fixture manifest): g++ -O2 -std=c++17 -ffp-contract=off -mavx2 -mf16c
#include "llama-kvq-codec.h"
#include "llama-kvq-pack.h"
#include "kvq-ref.h"

#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#include <immintrin.h>

// the reference pulls these from ggml and llama; the driver needs no library
void llama_log_internal(ggml_log_level, const char *, ...) {}

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "%s:%d: ggml_abort\n", file, line);
    (void) fmt;
    abort();
}

ggml_fp16_t ggml_fp32_to_fp16(float x) {
    return (ggml_fp16_t) _cvtss_sh(x, 0);
}

static uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

template <typename T>
static void dump(const char * name, const std::vector<T> & v) {
    printf("%s fnv1a64 %016" PRIx64 " n %zu head", name, fnv(v.data(), v.size()*sizeof(T)), v.size());
    for (int i = 0; i < 4 && i < (int) v.size(); i++) {
        if constexpr (std::is_floating_point<T>::value) {
            uint32_t u;
            memcpy(&u, &v[i], 4);
            printf(" %08x", u);
        } else {
            printf(" %d", (int) v[i]);
        }
    }
    printf("\n");
}

static uint64_t next_u24(uint64_t & s) {
    s = s*6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 40;
}

static double u01(uint64_t & s) {
    return (double) next_u24(s) / 16777216.0;
}

static double upm1(uint64_t & s) {
    return 2.0*u01(s) - 1.0;
}

// T x n rows: a non-zero mean, a lower-triangular mixing whose rows decay as 1/(1+i)
static std::vector<float> make_rows(int64_t T, int n, uint64_t seed) {
    uint64_t s = seed;
    std::vector<double> mu0(n);
    for (int i = 0; i < n; i++) {
        mu0[i] = upm1(s);
    }
    std::vector<double> l((size_t) n*n, 0.0);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            l[(size_t) i*n + j] = upm1(s)/(1.0 + i);
        }
    }
    std::vector<float> x((size_t) T*n);
    std::vector<double> z(n);
    for (int64_t r = 0; r < T; r++) {
        for (int c = 0; c < n; c++) {
            z[c] = upm1(s);
        }
        for (int i = 0; i < n; i++) {
            double acc = mu0[i];
            for (int j = 0; j <= i; j++) {
                acc += l[(size_t) i*n + j]*z[j];
            }
            x[(size_t) r*n + i] = (float) acc;
        }
    }
    return x;
}

static std::vector<double> metric_identity(int n) {
    std::vector<double> m((size_t) n*n, 0.0);
    for (int i = 0; i < n; i++) {
        m[(size_t) i*n + i] = 1.0/n;
    }
    return m;
}

// B^T B / n with B[i][j] = u/(n): a random full-rank metric, exercises the Cholesky
static std::vector<double> metric_spd(int n, uint64_t seed) {
    uint64_t s = seed;
    std::vector<double> b((size_t) n*n);
    for (int i = 0; i < n*n; i++) {
        b[i] = upm1(s)/n;
    }
    std::vector<double> m((size_t) n*n, 0.0);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double acc = 0.0;
            for (int k = 0; k < n; k++) {
                acc += b[(size_t) k*n + i]*b[(size_t) k*n + j];
            }
            m[(size_t) i*n + j] = acc/n;
        }
    }
    return m;
}

static void case_alloc(const char * name, const std::vector<double> & var, float avg_bits, int max_bits) {
    printf("case %s n %zu avg_bits %08x max_bits %d\n", name, var.size(), *(uint32_t *) &avg_bits, max_bits);
    dump("var", var);
    std::vector<uint8_t> bits = llama_kvq_alloc_bits(var, avg_bits, max_bits);
    std::vector<int32_t> b(bits.begin(), bits.end());
    dump("bits", b);
}

static void case_fit(const char * name, int n, int64_t T, bool is_v, float avg_bits, uint64_t seed, const std::vector<double> & metric) {
    printf("case %s n %d n_tok %" PRId64 " is_v %d avg_bits %08x seed %" PRIu64 "\n", name, n, T, (int) is_v, *(uint32_t *) &avg_bits, seed);
    dump("metric", metric);
    std::vector<float> x = make_rows(T, n, seed);
    dump("x", x);

    llama_kvq_table t;
    std::vector<int8_t> codes((size_t) T*n, 0);
    std::vector<float> gain(is_v ? (size_t) T : 0, 0.0f);
    if (!kvq_ref_fit_encode(t, x.data(), T, n, metric.data(), avg_bits, is_v, codes.data(), is_v ? gain.data() : nullptr, 1)) {
        fprintf(stderr, "%s: fit failed\n", name);
        exit(1);
    }
    uint32_t gd; memcpy(&gd, &t.gain_den, 4);
    printf("gain_den %08x\n", gd);
    dump("mu", t.mu);
    dump("fwd", t.fwd);
    dump("inv", t.inv);
    dump("sigma", t.sigma);
    std::vector<int32_t> bits(t.bits.begin(), t.bits.end());
    dump("bits", bits);
    dump("step", t.step);
    dump("codes", codes);
    if (is_v) {
        dump("gain", gain);
    }

    const int32_t n_words = llama_kvq_pack_words(t);
    const int32_t n_row   = n_words + (is_v ? 1 : 0);
    std::vector<int32_t> rows((size_t) T*n_row, 0);
    kvq_ref_pack_rows(t, n_words, codes.data(), is_v ? gain.data() : nullptr, T, rows.data());
    dump("perm", llama_kvq_pack_perm(t));
    printf("n_words %d\n", n_words);
    dump("rows", rows);

    std::vector<int8_t> inv8((size_t) n*n, 0);
    std::vector<float> aux(3*(size_t) n, 0.0f);
    llama_kvq_pack_table(t, inv8.data(), aux.data());
    dump("inv8", inv8);
    dump("aux", aux);

    std::vector<float> xh((size_t) T*n, 0.0f);
    kvq_ref_decode(t, codes.data(), is_v ? gain.data() : nullptr, T, xh.data(), 1);
    dump("xhat", xh);
    double se = 0.0, se0 = 0.0;
    for (int64_t r = 0; r < T; r++) {
        for (int i = 0; i < n; i++) {
            const double d  = (double) xh[(size_t) r*n + i] - x[(size_t) r*n + i];
            const double d0 = (double) x[(size_t) r*n + i] - t.mu[i];
            se  += d*d;
            se0 += d0*d0;
        }
    }
    uint64_t nm; memcpy(&nm, &se, 8);
    uint64_t nv; memcpy(&nv, &se0, 8);
    printf("sq_err %016" PRIx64 " sq_dev %" PRIx64 "\n", nm, nv);
}

int main() {
    printf("# kvq codec goldens: JetBrains-Hardware/llama.cpp inkling2-mini-500k 77ca8d53, CPU reference, n_threads 1\n");
    {
        std::vector<double> var(8, 1.0);
        case_alloc("alloc_flat", var, 3.0f, 8);
        case_alloc("alloc_flat_lo", var, 0.0f, 8);
        case_alloc("alloc_flat_hi", var, 8.0f, 8);
    }
    {
        std::vector<double> var(128);
        for (int c = 0; c < 128; c++) {
            var[c] = std::exp(-c/16.0);
        }
        case_alloc("alloc_decay", var, 2.0f, 8);
        case_alloc("alloc_decay_4", var, 4.0f, 4);
    }
    case_fit("fit_k", 128, 300, false, 2.0f, 7, metric_identity(128));
    case_fit("fit_v", 128, 300, true, 2.0f, 11, metric_spd(128, 3));
    case_fit("fit_k_small", 16, 64, false, 1.5f, 5, metric_identity(16));
    case_fit("fit_v_small", 16, 64, true, 3.0f, 13, metric_spd(16, 3));
    return 0;
}
