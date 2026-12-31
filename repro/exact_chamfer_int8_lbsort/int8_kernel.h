// int8_kernel.h: shared VNNI dot-product + conservative bound kernels for the int8 IVF-PQ arm.
//
// Representation: x = s_x * x_s8, x_s8 in [-127,127], stored as u8 = x_s8 + 128 in
//   x[block][chunk g=0..31][lane r=0..15][4 bytes]
// Per-row metadata: scale s_x, xn2 = ||x||^2, Erow >= ||v - x||.
// Query: q_hat = s_q * q_s8, q_s8 in [-127,127], e_q = ||q - q_hat|| (safe upper bound).
//
// Bound derivations (all quantities double-checked in REPORT.md):
//   D = q_hat . x = s_q * s_x * (dot_u8s8 - 128 * sum(q_s8))
//   Plain:    ||q-v|| >= ||q_hat - x|| - e_q - ||v-x||
//   Norm-aware: q.v = D + q_hat.e + dq.v, with
//       e = v - x, q_hat.e = c_proj * (<q_hat,x>/||x||) + <q_hat,e_perp>,
//       c_proj = (<x,e>/||x||) = (||v||^2 - ||x||^2 - ||e||^2) / (2||x||)
//     pinned by ||v||^2 and [Elo,Ehi], then upper-bound q.v and use
//       ||q-v||^2 = ||q||^2 + ||v||^2 - 2 q.v.
//   LB = max(plain, norm-aware), key = LB^2.
#pragma once
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INT8_PACKED_ROWS
#define INT8_PACKED_ROWS 0
#endif

namespace int8ivf {

constexpr int kD = 128;
constexpr int kQ = 32;
constexpr int kLanes = 16;
constexpr int kChunks = 32;  // 4 dims per chunk
constexpr int kBlockBytes = kLanes * kD;  // 2048

struct Index {
    long long n = 0, blocks = 0;
    uint8_t* x = nullptr;
    float* scale = nullptr, *xn2 = nullptr, *erow = nullptr;
    float* row_const = nullptr, *sqrtx2hi = nullptr;  // optional precomputed mode-3 row constants
};

inline void* alloc64(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, std::max<size_t>(bytes, 64))) throw std::runtime_error("alloc failed");
    return p;
}

inline void parallel_pread(const std::string& path, size_t offset, size_t bytes, void* dst) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    const size_t piece = 64ull << 20;
    const long long pieces = static_cast<long long>((bytes + piece - 1) / piece);
#pragma omp parallel for schedule(static)
    for (long long p = 0; p < pieces; ++p) {
        size_t begin = static_cast<size_t>(p) * piece, len = std::min(piece, bytes - begin);
        char* target = static_cast<char*>(dst) + begin;
        size_t done = 0;
        while (done < len) {
            ssize_t got = pread(fd, target + done, len - done, offset + begin + done);
            if (got <= 0) throw std::runtime_error("short pread " + path);
            done += got;
        }
    }
    close(fd);
}

inline void load_index(const std::string& dir, long long n, Index& idx) {
    idx.n = n;
    idx.blocks = (n + kLanes - 1) / kLanes;
    const size_t padded = static_cast<size_t>(idx.blocks) * kLanes;
    const size_t xb = static_cast<size_t>(idx.blocks) * kBlockBytes;
    const size_t mb = static_cast<size_t>(n) * 3 * sizeof(float);
    idx.x = static_cast<uint8_t*>(alloc64(xb));
    idx.scale = static_cast<float*>(alloc64(padded * sizeof(float)));
    idx.xn2 = static_cast<float*>(alloc64(padded * sizeof(float)));
    idx.erow = static_cast<float*>(alloc64(padded * sizeof(float)));
    std::memset(idx.scale, 0, padded * sizeof(float));
    std::memset(idx.xn2, 0, padded * sizeof(float));
    std::memset(idx.erow, 0, padded * sizeof(float));
    parallel_pread(dir + "/int8_x_u8.bin", 0, xb, idx.x);
    std::vector<float> meta(static_cast<size_t>(n) * 3);
    parallel_pread(dir + "/int8_meta.f32", 0, mb, meta.data());
    const long long nthreads = 8;
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (long long r = 0; r < n; r += 1024) {
        long long end = std::min(n, r + 1024);
        for (long long i = r; i < end; ++i) {
            idx.scale[i] = meta[static_cast<size_t>(i) * 3 + 0];
            idx.xn2[i] = meta[static_cast<size_t>(i) * 3 + 1];
            idx.erow[i] = meta[static_cast<size_t>(i) * 3 + 2];
        }
    }
}

inline void free_index(Index& idx) {
    std::free(idx.x); std::free(idx.scale); std::free(idx.xn2); std::free(idx.erow);
    std::free(idx.row_const); std::free(idx.sqrtx2hi);
    idx = Index{};
}

// Precompute mode-3 row constants once at index load. v2 must be the padded base squared-norm array.
inline void prepare_packed_rows(Index& idx, const float* v2) {
    const size_t padded = static_cast<size_t>(idx.blocks) * kLanes;
    idx.row_const = static_cast<float*>(alloc64(padded * sizeof(float)));
    idx.sqrtx2hi = static_cast<float*>(alloc64(padded * sizeof(float)));
#pragma omp parallel for schedule(static)
    for (long long r = 0; r < static_cast<long long>(padded); ++r) {
        const double x2 = idx.xn2[r];
        const double v2d = v2[r];
        const double v2lo = std::max(0.0, v2d * (1.0 - 2e-5) - 2e-5);
        const double x2hi = x2 * (1.0 + 2e-5) + 2e-5;
        const double sq = std::sqrt(std::max(0.0, x2hi));
        float sqf = static_cast<float>(sq);
        if (static_cast<double>(sqf) < sq) sqf = std::nextafterf(sqf, std::numeric_limits<float>::infinity());
        idx.sqrtx2hi[r] = sqf;
        const double val = v2lo - 4e-6 * x2 - (4.44e-4 + 2e-5);
        float f = static_cast<float>(val);
        if (static_cast<double>(f) > val) f = std::nextafterf(f, -std::numeric_limits<float>::infinity());
        idx.row_const[r] = f;
    }
}

struct Query {
    alignas(64) int8_t s8[kQ][kD];
    alignas(64) int32_t words[kChunks * kQ];  // chunk-major
    alignas(64) float s_q[kQ];
    alignas(64) float qn2_lo[kQ], qn2_hi[kQ];
    alignas(64) float eq[kQ];
    alignas(64) float cq[kQ];  // -128 * sum(q_s8), exact in float
    alignas(64) float qnorm_hi[kQ];
    alignas(64) float qnorm_plus_eq[kQ];  // qnorm_hi + eq (safe upper bound)
    // Precomputed per-query constants for the mode-3 FMA bound rewrite.
    alignas(64) float cq_scaled[kQ];  // cq * s_q, rounded conservatively upward for D
    alignas(64) float qn_lo_adj[kQ];  // qn2_lo - 4e-6*qn2_hi, rounded conservatively downward
    alignas(64) float two_eq[kQ];     // 2*eq (exact)
    alignas(64) float two_qpe[kQ];    // 2*qnorm_plus_eq (exact)
};

// Conservative query quantization. q32 is [32][128] fp32 for one query id.
inline void quantize_query(const float* q32, Query& out, double* diag_eq = nullptr, double* diag_qn2 = nullptr) {
    for (int j = 0; j < kQ; ++j) {
        const float* q = q32 + static_cast<size_t>(j) * kD;
        double maxabs = 0;
        for (int d = 0; d < kD; ++d) maxabs = std::max(maxabs, std::fabs(static_cast<double>(q[d])));
        const float sq = static_cast<float>(maxabs / 127.0);
        int32_t sum = 0;
        double eq2 = 0, qn2 = 0;
        for (int d = 0; d < kD; ++d) {
            int code = 0;
            if (sq > 0.0f) {
                code = static_cast<int>(std::llround(static_cast<double>(q[d]) / static_cast<double>(sq)));
                if (code > 127) code = 127;
                if (code < -127) code = -127;
            }
            out.s8[j][d] = static_cast<int8_t>(code);
            sum += code;
            const double qh = static_cast<double>(sq) * code;
            const double de = static_cast<double>(q[d]) - qh;
            eq2 += de * de;
            qn2 += qh * qh;
        }
        const double eq = std::sqrt(eq2);
        // conservative margins: query computed on the fly in double, stored as float
        const double eq_safe = eq * (1.0 + 4e-5) + 4e-6;
        const double qn2_lo = qn2 * (1.0 - 2e-5) - 2e-5;
        const double qn2_hi = qn2 * (1.0 + 2e-5) + 2e-5;
        out.s_q[j] = sq;
        out.eq[j] = static_cast<float>(eq_safe);
        out.qn2_lo[j] = static_cast<float>(std::max(0.0, qn2_lo));
        out.qn2_hi[j] = static_cast<float>(qn2_hi);
        out.qnorm_hi[j] = static_cast<float>(std::sqrt(std::max(0.0, qn2_hi)));
        out.qnorm_plus_eq[j] = static_cast<float>(std::sqrt(std::max(0.0, qn2_hi)) + eq_safe);
        out.cq[j] = static_cast<float>(-128.0 * static_cast<double>(sum));
        {
            const double cv = static_cast<double>(out.cq[j]) * static_cast<double>(sq);
            float cf = static_cast<float>(cv);
            if (static_cast<double>(cf) < cv) cf = std::nextafterf(cf, std::numeric_limits<float>::infinity());
            out.cq_scaled[j] = cf;
        }
        {
            const double qla = static_cast<double>(out.qn2_lo[j]) - 4e-6 * static_cast<double>(out.qn2_hi[j]);
            float qlaf = static_cast<float>(qla);
            if (static_cast<double>(qlaf) > qla) qlaf = std::nextafterf(qlaf, -std::numeric_limits<float>::infinity());
            out.qn_lo_adj[j] = qlaf;
        }
        out.two_eq[j] = 2.0f * out.eq[j];
        out.two_qpe[j] = 2.0f * out.qnorm_plus_eq[j];
        if (diag_eq) diag_eq[j] = eq;
        if (diag_qn2) diag_qn2[j] = qn2;
    }
    for (int g = 0; g < kChunks; ++g)
        for (int j = 0; j < kQ; ++j) {
            int32_t w;
            std::memcpy(&w, &out.s8[j][4 * g], 4);
            out.words[g * kQ + j] = w;
        }
}

inline __m512 min4(__m512 a, __m512 b, __m512 c, __m512 d) {
    return _mm512_min_ps(_mm512_min_ps(a, b), _mm512_min_ps(c, d));
}
inline __m512 max4(__m512 a, __m512 b, __m512 c, __m512 d) {
    return _mm512_max_ps(_mm512_max_ps(a, b), _mm512_max_ps(c, d));
}

// MODE: 0 = plain, 1 = max(plain, norm-aware), 2 = norm-aware only,
//       3 = Cauchy only (key = LB^2 directly, no sqrt), 4 = max(Cauchy, plain).
// emit(j, key_zmm) is called for every query stream j (lanes = 16 rows of block).
template <int MODE, typename Emit>
inline void for_block_keys(const Index& idx, const Query& q, long long block, const float* v2, Emit&& emit) {
    const long long row0 = block * kLanes;
    const uint8_t* xb = idx.x + static_cast<size_t>(block) * kBlockBytes;
    const __m512 zero = _mm512_setzero_ps();
    const __m512 sx = _mm512_loadu_ps(idx.scale + row0);
    const __m512 er = _mm512_loadu_ps(idx.erow + row0);

    if constexpr (MODE == 3) {
        // Conservative FMA rewrite of the Cauchy-only bound. Preserves the original margins:
        //   row_const = V2_lo - 4e-6*x2 - 4.44e-4, qn_lo_adj = qn2_lo - 4e-6*qn2_hi
        // where 4.44e-4 accounts for 2*2e-4 + 2*1e-5 + 2e-5 + 4e-6 exactly; an additional
        // 2e-5 absolute slack covers the reassociation/rounding of the new expression.
#if INT8_PACKED_ROWS
        const __m512 sqrtx2hi = _mm512_loadu_ps(idx.sqrtx2hi + row0);
        const __m512 row_const = _mm512_loadu_ps(idx.row_const + row0);
#else
        const __m512 x2 = _mm512_loadu_ps(idx.xn2 + row0);
        const __m512 v2v = _mm512_loadu_ps(v2 + row0);
        const __m512 V2lo = _mm512_max_ps(zero, _mm512_sub_ps(_mm512_mul_ps(v2v, _mm512_set1_ps(1.0f - 2e-5f)), _mm512_set1_ps(2e-5f)));
        const __m512 x2hi = _mm512_add_ps(_mm512_mul_ps(x2, _mm512_set1_ps(1.0f + 2e-5f)), _mm512_set1_ps(2e-5f));
        const __m512 sqrtx2hi = _mm512_sqrt_ps(x2hi);
        const __m512 row_const = _mm512_sub_ps(
            _mm512_sub_ps(V2lo, _mm512_mul_ps(_mm512_set1_ps(4e-6f), x2)), _mm512_set1_ps(4.44e-4f + 2e-5f));
#endif
        const __m512 two = _mm512_set1_ps(2.0f);
        for (int half = 0; half < 2; ++half) {
            __m512i acc[16];
            // VNNI dot loop: EVEX {1to16} memory-broadcast operands and in-place accumulators.
            {
                __m512i xv;
                const uint8_t* xp = xb;
                const int32_t* qp = q.words + half * 16;
                int cnt = kChunks;
                asm volatile(
                    "vpxord %[a0], %[a0], %[a0]\n\t" "vpxord %[a1], %[a1], %[a1]\n\t"
                    "vpxord %[a2], %[a2], %[a2]\n\t" "vpxord %[a3], %[a3], %[a3]\n\t"
                    "vpxord %[a4], %[a4], %[a4]\n\t" "vpxord %[a5], %[a5], %[a5]\n\t"
                    "vpxord %[a6], %[a6], %[a6]\n\t" "vpxord %[a7], %[a7], %[a7]\n\t"
                    "vpxord %[a8], %[a8], %[a8]\n\t" "vpxord %[a9], %[a9], %[a9]\n\t"
                    "vpxord %[a10], %[a10], %[a10]\n\t" "vpxord %[a11], %[a11], %[a11]\n\t"
                    "vpxord %[a12], %[a12], %[a12]\n\t" "vpxord %[a13], %[a13], %[a13]\n\t"
                    "vpxord %[a14], %[a14], %[a14]\n\t" "vpxord %[a15], %[a15], %[a15]\n\t"
                    "1:\n\t"
                    "vmovdqa32 (%[xp]), %[xv]\n\t"
                    "vpdpbusd 0(%[qp])%{1to16%}, %[xv], %[a0]\n\t"
                    "vpdpbusd 4(%[qp])%{1to16%}, %[xv], %[a1]\n\t"
                    "vpdpbusd 8(%[qp])%{1to16%}, %[xv], %[a2]\n\t"
                    "vpdpbusd 12(%[qp])%{1to16%}, %[xv], %[a3]\n\t"
                    "vpdpbusd 16(%[qp])%{1to16%}, %[xv], %[a4]\n\t"
                    "vpdpbusd 20(%[qp])%{1to16%}, %[xv], %[a5]\n\t"
                    "vpdpbusd 24(%[qp])%{1to16%}, %[xv], %[a6]\n\t"
                    "vpdpbusd 28(%[qp])%{1to16%}, %[xv], %[a7]\n\t"
                    "vpdpbusd 32(%[qp])%{1to16%}, %[xv], %[a8]\n\t"
                    "vpdpbusd 36(%[qp])%{1to16%}, %[xv], %[a9]\n\t"
                    "vpdpbusd 40(%[qp])%{1to16%}, %[xv], %[a10]\n\t"
                    "vpdpbusd 44(%[qp])%{1to16%}, %[xv], %[a11]\n\t"
                    "vpdpbusd 48(%[qp])%{1to16%}, %[xv], %[a12]\n\t"
                    "vpdpbusd 52(%[qp])%{1to16%}, %[xv], %[a13]\n\t"
                    "vpdpbusd 56(%[qp])%{1to16%}, %[xv], %[a14]\n\t"
                    "vpdpbusd 60(%[qp])%{1to16%}, %[xv], %[a15]\n\t"
                    "add $64, %[xp]\n\t"
                    "add $128, %[qp]\n\t"
                    "dec %[cnt]\n\t"
                    "jnz 1b\n\t"
                    : [a0] "=&v"(acc[0]), [a1] "=&v"(acc[1]), [a2] "=&v"(acc[2]), [a3] "=&v"(acc[3]),
                      [a4] "=&v"(acc[4]), [a5] "=&v"(acc[5]), [a6] "=&v"(acc[6]), [a7] "=&v"(acc[7]),
                      [a8] "=&v"(acc[8]), [a9] "=&v"(acc[9]), [a10] "=&v"(acc[10]), [a11] "=&v"(acc[11]),
                      [a12] "=&v"(acc[12]), [a13] "=&v"(acc[13]), [a14] "=&v"(acc[14]), [a15] "=&v"(acc[15]),
                      [xv] "=&v"(xv), [xp] "+r"(xp), [qp] "+r"(qp), [cnt] "+r"(cnt)
                    : : "memory", "cc");
            }
#pragma GCC unroll 16
            for (int u = 0; u < 16; ++u) {
                const int j = half * 16 + u;
                const __m512 sq = _mm512_set1_ps(q.s_q[j]);
                const __m512 dotf = _mm512_cvtepi32_ps(acc[u]);
                const __m512 D = _mm512_mul_ps(sx, _mm512_fmadd_ps(dotf, sq, _mm512_set1_ps(q.cq_scaled[j])));
                const __m512 base = _mm512_add_ps(_mm512_set1_ps(q.qn_lo_adj[j]), row_const);
                const __m512 d2 = _mm512_mul_ps(two, D);
                const __m512 qsum = _mm512_fmadd_ps(_mm512_set1_ps(q.two_qpe[j]), er,
                                                   _mm512_fmadd_ps(_mm512_set1_ps(q.two_eq[j]), sqrtx2hi, d2));
                const __m512 lb2 = _mm512_sub_ps(base, qsum);
                emit(j, _mm512_max_ps(zero, lb2));
            }
        }
        return;
    } else {
    const __m512 x2 = _mm512_loadu_ps(idx.xn2 + row0);
    const __m512 one = _mm512_set1_ps(1.0f), two = _mm512_set1_ps(2.0f);
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 x2lo = _mm512_max_ps(zero, _mm512_sub_ps(_mm512_mul_ps(x2, _mm512_set1_ps(1.0f - 2e-5f)), _mm512_set1_ps(2e-5f)));

    // Precompute row-only bound quantities once per block.
    __m512 V2lo = zero, V2hi = zero, sqrtV2hi = zero, x2hi = zero, sqrtx2hi = zero, tlo = one, thi = one;
    __m512 invtlo = one, invthi = one, Elo = zero, Ehi = er, num_lo = zero, num_hi = zero;
    __m512 cmin = zero, cmax = zero, eperp_hi = zero, fallback_base = zero;
    __mmask16 tiny_t = 0;
    const __m512 v2v = (MODE == 0) ? zero : _mm512_loadu_ps(v2 + row0);
    if (MODE != 0) {
        V2lo = _mm512_max_ps(zero, _mm512_sub_ps(_mm512_mul_ps(v2v, _mm512_set1_ps(1.0f - 2e-5f)), _mm512_set1_ps(2e-5f)));
        x2hi = _mm512_add_ps(_mm512_mul_ps(x2, _mm512_set1_ps(1.0f + 2e-5f)), _mm512_set1_ps(2e-5f));
        if (MODE >= 3) sqrtx2hi = _mm512_sqrt_ps(x2hi);
    }
    if (MODE == 1 || MODE == 2) {
        V2hi = _mm512_add_ps(_mm512_mul_ps(v2v, _mm512_set1_ps(1.0f + 2e-5f)), _mm512_set1_ps(2e-5f));
        sqrtV2hi = _mm512_sqrt_ps(V2hi);
        tlo = _mm512_sqrt_ps(x2lo);
        thi = _mm512_sqrt_ps(x2hi);
        tiny_t = _mm512_cmp_ps_mask(tlo, _mm512_set1_ps(1e-3f), _CMP_LT_OQ);
        invtlo = _mm512_div_ps(one, _mm512_max_ps(tlo, _mm512_set1_ps(1e-6f)));
        invthi = _mm512_div_ps(one, thi);
        Elo = _mm512_max_ps(zero, _mm512_sub_ps(_mm512_mul_ps(er, _mm512_set1_ps(1.0f - 3e-5f)), _mm512_set1_ps(2e-6f)));
        const __m512 Ehi2 = _mm512_mul_ps(er, er);
        const __m512 Elo2 = _mm512_mul_ps(Elo, Elo);
        num_lo = _mm512_sub_ps(_mm512_sub_ps(V2lo, x2hi), Ehi2);
        num_hi = _mm512_sub_ps(_mm512_sub_ps(V2hi, x2lo), Elo2);
        cmin = min4(_mm512_mul_ps(num_lo, invtlo), _mm512_mul_ps(num_lo, invthi),
                    _mm512_mul_ps(num_hi, invtlo), _mm512_mul_ps(num_hi, invthi));
        cmax = max4(_mm512_mul_ps(num_lo, invtlo), _mm512_mul_ps(num_lo, invthi),
                    _mm512_mul_ps(num_hi, invtlo), _mm512_mul_ps(num_hi, invthi));
        cmin = _mm512_mul_ps(cmin, half);
        cmax = _mm512_mul_ps(cmax, half);
        const __mmask16 cross = _mm512_cmp_ps_mask(cmin, zero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(cmax, zero, _CMP_GE_OQ);
        __m512 min_c_abs = _mm512_min_ps(_mm512_abs_ps(cmin), _mm512_abs_ps(cmax));
        min_c_abs = _mm512_mask_mov_ps(min_c_abs, cross, zero);
        eperp_hi = _mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_sub_ps(Ehi2, _mm512_mul_ps(min_c_abs, min_c_abs))));
        fallback_base = _mm512_add_ps(thi, er);
    }
    const __m512 slope_d = _mm512_set1_ps(2e-6f);

    for (int half = 0; half < 2; ++half) {
        __m512i acc[16];
#pragma GCC unroll 16
        for (int u = 0; u < 16; ++u) acc[u] = _mm512_setzero_si512();
        for (int g = 0; g < kChunks; ++g) {
            const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb + g * 64));
#pragma GCC unroll 16
            for (int u = 0; u < 16; ++u) {
                const __m512i qb = _mm512_set1_epi32(q.words[g * kQ + half * 16 + u]);
                acc[u] = _mm512_dpbusd_epi32(acc[u], xv, qb);
            }
        }
#pragma GCC unroll 16
        for (int u = 0; u < 16; ++u) {
            const int j = half * 16 + u;
            const __m512 sq = _mm512_set1_ps(q.s_q[j]);
            const __m512 dotf = _mm512_cvtepi32_ps(acc[u]);
            const __m512 dotc = _mm512_add_ps(dotf, _mm512_set1_ps(q.cq[j]));
            const __m512 D = _mm512_mul_ps(_mm512_mul_ps(sx, dotc), sq);
            const __m512 qn2lo = _mm512_set1_ps(q.qn2_lo[j]);
            const __m512 qn2hi = _mm512_set1_ps(q.qn2_hi[j]);
            const __m512 eq = _mm512_set1_ps(q.eq[j]);
            const __m512 slD = _mm512_add_ps(_mm512_mul_ps(slope_d, _mm512_add_ps(_mm512_add_ps(qn2hi, x2), one)), _mm512_set1_ps(1e-5f));
            // plain bound
            __m512 lb = zero;
            if (MODE != 3) {
                const __m512 d2 = _mm512_sub_ps(_mm512_sub_ps(_mm512_add_ps(qn2lo, x2lo), _mm512_mul_ps(two, _mm512_add_ps(D, slD))), _mm512_set1_ps(1e-5f));
                const __m512 root = _mm512_sqrt_ps(_mm512_max_ps(zero, d2));
                const __m512 etotal = _mm512_add_ps(_mm512_mul_ps(_mm512_add_ps(eq, er), _mm512_set1_ps(1.0f + 1e-5f)), _mm512_set1_ps(1e-5f));
                lb = _mm512_max_ps(zero, _mm512_sub_ps(root, etotal));
            }
            if (MODE == 1 || MODE == 2) {
                // norm-aware bound
                const __m512 Dlo = _mm512_sub_ps(D, slD), Dhi = _mm512_add_ps(D, slD);
                const __m512 qp_lo = min4(_mm512_mul_ps(Dlo, invtlo), _mm512_mul_ps(Dlo, invthi),
                                          _mm512_mul_ps(Dhi, invtlo), _mm512_mul_ps(Dhi, invthi));
                const __m512 qp_hi = max4(_mm512_mul_ps(Dlo, invtlo), _mm512_mul_ps(Dlo, invthi),
                                          _mm512_mul_ps(Dhi, invtlo), _mm512_mul_ps(Dhi, invthi));
                const __m512 min_qp2 = _mm512_min_ps(_mm512_mul_ps(qp_lo, qp_lo), _mm512_mul_ps(qp_hi, qp_hi));
                const __mmask16 qcross = _mm512_cmp_ps_mask(qp_lo, zero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(qp_hi, zero, _CMP_GE_OQ);
                const __m512 qp2_cross = _mm512_mask_mov_ps(min_qp2, qcross, zero);
                const __m512 qperp = _mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_sub_ps(qn2hi, qp2_cross)));
                const __m512 ceq = max4(_mm512_mul_ps(cmin, qp_lo), _mm512_mul_ps(cmin, qp_hi),
                                        _mm512_mul_ps(cmax, qp_lo), _mm512_mul_ps(cmax, qp_hi));
                __m512 Qhi = _mm512_add_ps(_mm512_add_ps(Dhi, ceq), _mm512_mul_ps(qperp, eperp_hi));
                Qhi = _mm512_add_ps(Qhi, _mm512_mul_ps(eq, sqrtV2hi));
                Qhi = _mm512_add_ps(Qhi, _mm512_set1_ps(2e-4f));
                const __m512 fb = _mm512_add_ps(_mm512_mul_ps(_mm512_set1_ps(q.qnorm_hi[j]), fallback_base),
                                                _mm512_mul_ps(eq, sqrtV2hi));
                const __m512 fb2 = _mm512_add_ps(fb, _mm512_set1_ps(2e-4f));
                Qhi = _mm512_mask_max_ps(Qhi, tiny_t, Qhi, fb2);
                const __m512 lb2 = _mm512_sub_ps(
                    _mm512_sub_ps(_mm512_add_ps(qn2lo, V2lo), _mm512_mul_ps(two, Qhi)), _mm512_set1_ps(2e-5f));
                const __m512 lb_na = _mm512_sqrt_ps(_mm512_max_ps(zero, lb2));
                if (MODE == 1)
                    lb = _mm512_max_ps(lb, lb_na);
                else
                    lb = lb_na;
            }
            __m512 key;
            if (MODE == 3 || MODE == 4) {
                // Cauchy upper bound on q.v:
                // q.v <= D + eq*||x|| + (||q_hat|| + eq)*E
                __m512 Qhi = _mm512_add_ps(D, slD);
                Qhi = _mm512_add_ps(Qhi, _mm512_mul_ps(eq, sqrtx2hi));
                Qhi = _mm512_add_ps(Qhi, _mm512_mul_ps(_mm512_set1_ps(q.qnorm_plus_eq[j]), er));
                Qhi = _mm512_add_ps(Qhi, _mm512_set1_ps(2e-4f));
                const __m512 lb2 = _mm512_sub_ps(
                    _mm512_sub_ps(_mm512_add_ps(qn2lo, V2lo), _mm512_mul_ps(two, Qhi)), _mm512_set1_ps(2e-5f));
                const __m512 key_c = _mm512_max_ps(zero, lb2);
                if (MODE == 3)
                    key = key_c;
                else
                    key = _mm512_max_ps(key_c, _mm512_mul_ps(lb, lb));
            } else {
                key = _mm512_mul_ps(lb, lb);
            }
            emit(j, key);
        }
    }
    }
}

// EVEX-broadcast VNNI dot helpers for the active-stream extension kernel: process 1, 4, or 8
// query streams in one pass over a block's 32 chunks (one load of xb per chunk, no separate
// vpbroadcastd instructions, in-place 32-bit accumulators). Pointers pN advance by 128 bytes per
// chunk through chunk-major q.words; padded duplicate pointers simply recompute an unused lane.
inline void dot1_active_k3(const uint8_t* xb, const int32_t* q0, __m512i& a0) {
    __m512i xv;
    const uint8_t* xp = xb;
    const int32_t* p0 = q0;
    int cnt = kChunks;
    asm volatile(
        "vpxord %[a0], %[a0], %[a0]\n\t"
        "11:\n\t"
        "vmovdqa32 (%[xp]), %[xv]\n\t"
        "vpdpbusd 0(%[p0])%{1to16%}, %[xv], %[a0]\n\t"
        "add $64, %[xp]\n\t"
        "add $128, %[p0]\n\t"
        "dec %[cnt]\n\t"
        "jnz 11b\n\t"
        : [a0] "=&v"(a0), [xv] "=&v"(xv), [xp] "+r"(xp), [p0] "+r"(p0), [cnt] "+r"(cnt)
        : : "memory", "cc");
}

inline void dot4_active_k3(const uint8_t* xb, const int32_t* q0, const int32_t* q1, const int32_t* q2,
                           const int32_t* q3, __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3) {
    __m512i xv;
    const uint8_t* xp = xb;
    const int32_t* p0 = q0;
    const int32_t* p1 = q1;
    const int32_t* p2 = q2;
    const int32_t* p3 = q3;
    int cnt = kChunks;
    asm volatile(
        "vpxord %[a0], %[a0], %[a0]\n\t" "vpxord %[a1], %[a1], %[a1]\n\t"
        "vpxord %[a2], %[a2], %[a2]\n\t" "vpxord %[a3], %[a3], %[a3]\n\t"
        "12:\n\t"
        "vmovdqa32 (%[xp]), %[xv]\n\t"
        "vpdpbusd 0(%[p0])%{1to16%}, %[xv], %[a0]\n\t"
        "vpdpbusd 0(%[p1])%{1to16%}, %[xv], %[a1]\n\t"
        "vpdpbusd 0(%[p2])%{1to16%}, %[xv], %[a2]\n\t"
        "vpdpbusd 0(%[p3])%{1to16%}, %[xv], %[a3]\n\t"
        "add $64, %[xp]\n\t"
        "add $128, %[p0]\n\t" "add $128, %[p1]\n\t" "add $128, %[p2]\n\t" "add $128, %[p3]\n\t"
        "dec %[cnt]\n\t"
        "jnz 12b\n\t"
        : [a0] "=&v"(a0), [a1] "=&v"(a1), [a2] "=&v"(a2), [a3] "=&v"(a3), [xv] "=&v"(xv),
          [xp] "+r"(xp), [p0] "+r"(p0), [p1] "+r"(p1), [p2] "+r"(p2), [p3] "+r"(p3), [cnt] "+r"(cnt)
        : : "memory", "cc");
}

inline void dot8_active_k3(const uint8_t* xb, const int32_t* q0, const int32_t* q1, const int32_t* q2,
                           const int32_t* q3, const int32_t* q4, const int32_t* q5, const int32_t* q6,
                           const int32_t* q7, __m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
                           __m512i& a4, __m512i& a5, __m512i& a6, __m512i& a7) {
    __m512i xv;
    const uint8_t* xp = xb;
    const int32_t* p0 = q0;
    const int32_t* p1 = q1;
    const int32_t* p2 = q2;
    const int32_t* p3 = q3;
    const int32_t* p4 = q4;
    const int32_t* p5 = q5;
    const int32_t* p6 = q6;
    const int32_t* p7 = q7;
    int cnt = kChunks;
    asm volatile(
        "vpxord %[a0], %[a0], %[a0]\n\t" "vpxord %[a1], %[a1], %[a1]\n\t"
        "vpxord %[a2], %[a2], %[a2]\n\t" "vpxord %[a3], %[a3], %[a3]\n\t"
        "vpxord %[a4], %[a4], %[a4]\n\t" "vpxord %[a5], %[a5], %[a5]\n\t"
        "vpxord %[a6], %[a6], %[a6]\n\t" "vpxord %[a7], %[a7], %[a7]\n\t"
        "13:\n\t"
        "vmovdqa32 (%[xp]), %[xv]\n\t"
        "vpdpbusd 0(%[p0])%{1to16%}, %[xv], %[a0]\n\t"
        "vpdpbusd 0(%[p1])%{1to16%}, %[xv], %[a1]\n\t"
        "vpdpbusd 0(%[p2])%{1to16%}, %[xv], %[a2]\n\t"
        "vpdpbusd 0(%[p3])%{1to16%}, %[xv], %[a3]\n\t"
        "vpdpbusd 0(%[p4])%{1to16%}, %[xv], %[a4]\n\t"
        "vpdpbusd 0(%[p5])%{1to16%}, %[xv], %[a5]\n\t"
        "vpdpbusd 0(%[p6])%{1to16%}, %[xv], %[a6]\n\t"
        "vpdpbusd 0(%[p7])%{1to16%}, %[xv], %[a7]\n\t"
        "add $64, %[xp]\n\t"
        "add $128, %[p0]\n\t" "add $128, %[p1]\n\t" "add $128, %[p2]\n\t" "add $128, %[p3]\n\t"
        "add $128, %[p4]\n\t" "add $128, %[p5]\n\t" "add $128, %[p6]\n\t" "add $128, %[p7]\n\t"
        "dec %[cnt]\n\t"
        "jnz 13b\n\t"
        : [a0] "=&v"(a0), [a1] "=&v"(a1), [a2] "=&v"(a2), [a3] "=&v"(a3),
          [a4] "=&v"(a4), [a5] "=&v"(a5), [a6] "=&v"(a6), [a7] "=&v"(a7), [xv] "=&v"(xv),
          [xp] "+r"(xp), [p0] "+r"(p0), [p1] "+r"(p1), [p2] "+r"(p2), [p3] "+r"(p3),
          [p4] "+r"(p4), [p5] "+r"(p5), [p6] "+r"(p6), [p7] "+r"(p7), [cnt] "+r"(cnt)
        : : "memory", "cc");
}

// Active-stream variant of the optimized Cauchy-only kernel: computes only streams whose bit is
// set in active_mask, using the same FMA bound expressions as for_block_keys<3>. Active streams
// are grouped (1, 4, or 8 at a time) and computed with the EVEX memory-broadcast VNNI loop, so
// extension passes no longer pay the compiler's broadcast/copy overhead for the active subset.
template <typename Emit>
inline void for_block_keys_active_k3(const Index& idx, const Query& q, long long block, const float* v2,
                                     uint32_t active_mask, Emit&& emit) {
    const long long row0 = block * kLanes;
    const uint8_t* xb = idx.x + static_cast<size_t>(block) * kBlockBytes;
    const __m512 zero = _mm512_setzero_ps();
    const __m512 sx = _mm512_loadu_ps(idx.scale + row0);
    const __m512 er = _mm512_loadu_ps(idx.erow + row0);
    const __m512 two = _mm512_set1_ps(2.0f);
    // The EVEX grouped kernel is a large win when the extension pass is compute-bound (8t/32t)
    // but doubles block-code reads for >8 active streams; at 64-96 threads the pass is
    // memory-bandwidth bound, where the single-pass compiler loop is as fast or faster.
    const bool use_asm = omp_get_max_threads() <= 32;
#if INT8_PACKED_ROWS
    const __m512 sqrtx2hi = _mm512_loadu_ps(idx.sqrtx2hi + row0);
    const __m512 row_const = _mm512_loadu_ps(idx.row_const + row0);
#else
    const __m512 x2 = _mm512_loadu_ps(idx.xn2 + row0);
    const __m512 v2v = _mm512_loadu_ps(v2 + row0);
    const __m512 V2lo = _mm512_max_ps(zero, _mm512_sub_ps(_mm512_mul_ps(v2v, _mm512_set1_ps(1.0f - 2e-5f)), _mm512_set1_ps(2e-5f)));
    const __m512 x2hi = _mm512_add_ps(_mm512_mul_ps(x2, _mm512_set1_ps(1.0f + 2e-5f)), _mm512_set1_ps(2e-5f));
    const __m512 sqrtx2hi = _mm512_sqrt_ps(x2hi);
    const __m512 row_const = _mm512_sub_ps(
        _mm512_sub_ps(V2lo, _mm512_mul_ps(_mm512_set1_ps(4e-6f), x2)), _mm512_set1_ps(4.44e-4f + 2e-5f));
#endif
    auto emit_bound = [&](int j, const __m512i& acc) {
        const __m512 sq = _mm512_set1_ps(q.s_q[j]);
        const __m512 dotf = _mm512_cvtepi32_ps(acc);
        const __m512 D = _mm512_mul_ps(sx, _mm512_fmadd_ps(dotf, sq, _mm512_set1_ps(q.cq_scaled[j])));
        const __m512 base = _mm512_add_ps(_mm512_set1_ps(q.qn_lo_adj[j]), row_const);
        const __m512 d2 = _mm512_mul_ps(two, D);
        const __m512 qsum = _mm512_fmadd_ps(_mm512_set1_ps(q.two_qpe[j]), er,
                                           _mm512_fmadd_ps(_mm512_set1_ps(q.two_eq[j]), sqrtx2hi, d2));
        const __m512 lb2 = _mm512_sub_ps(base, qsum);
        emit(j, _mm512_max_ps(zero, lb2));
    };
    for (int half = 0; half < 2; ++half) {
        const unsigned hm = (active_mask >> (half * 16)) & 0xFFFFu;
        if (!hm) continue;
        int uidx[16];
        int count = 0;
        for (int u = 0; u < 16; ++u)
            if ((hm >> u) & 1u) uidx[count++] = u;
        if (!use_asm) {
            __m512i acc[16];
            for (int a = 0; a < count; ++a) acc[a] = _mm512_setzero_si512();
            for (int g = 0; g < kChunks; ++g) {
                const __m512i xv = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb + g * 64));
                for (int a = 0; a < count; ++a) {
                    const __m512i qb = _mm512_set1_epi32(q.words[g * kQ + half * 16 + uidx[a]]);
                    acc[a] = _mm512_dpbusd_epi32(acc[a], xv, qb);
                }
            }
            for (int a = 0; a < count; ++a) emit_bound(half * 16 + uidx[a], acc[a]);
            continue;
        }
        int pos = 0;
        while (pos < count) {
            const int remaining = count - pos;
            if (remaining == 1) {
                const int u = uidx[pos];
                __m512i a0;
                dot1_active_k3(xb, q.words + half * 16 + u, a0);
                emit_bound(half * 16 + u, a0);
                pos += 1;
            } else if (remaining <= 4) {
                __m512i a0, a1, a2, a3;
                const int u0 = uidx[pos], u1 = uidx[pos + (remaining > 1 ? 1 : 0)],
                          u2 = uidx[pos + (remaining > 2 ? 2 : 0)], u3 = uidx[pos + (remaining > 3 ? 3 : 0)];
                const int32_t* base = q.words + half * 16;
                dot4_active_k3(xb, base + u0, base + u1, base + u2, base + u3, a0, a1, a2, a3);
                emit_bound(half * 16 + u0, a0);
                if (remaining > 1) emit_bound(half * 16 + u1, a1);
                if (remaining > 2) emit_bound(half * 16 + u2, a2);
                if (remaining > 3) emit_bound(half * 16 + u3, a3);
                pos += remaining;
            } else {
                const int actual = remaining < 8 ? remaining : 8;
                const int us[8] = {uidx[pos], uidx[pos + (actual > 1 ? 1 : 0)], uidx[pos + (actual > 2 ? 2 : 0)],
                                   uidx[pos + (actual > 3 ? 3 : 0)], uidx[pos + (actual > 4 ? 4 : 0)],
                                   uidx[pos + (actual > 5 ? 5 : 0)], uidx[pos + (actual > 6 ? 6 : 0)],
                                   uidx[pos + (actual > 7 ? 7 : 0)]};
                __m512i a0, a1, a2, a3, a4, a5, a6, a7;
                const int32_t* base = q.words + half * 16;
                dot8_active_k3(xb, base + us[0], base + us[1], base + us[2], base + us[3], base + us[4],
                               base + us[5], base + us[6], base + us[7], a0, a1, a2, a3, a4, a5, a6, a7);
                emit_bound(half * 16 + us[0], a0);
                if (actual > 1) emit_bound(half * 16 + us[1], a1);
                if (actual > 2) emit_bound(half * 16 + us[2], a2);
                if (actual > 3) emit_bound(half * 16 + us[3], a3);
                if (actual > 4) emit_bound(half * 16 + us[4], a4);
                if (actual > 5) emit_bound(half * 16 + us[5], a5);
                if (actual > 6) emit_bound(half * 16 + us[6], a6);
                if (actual > 7) emit_bound(half * 16 + us[7], a7);
                pos += actual;
            }
        }
    }
}

}  // namespace int8ivf
