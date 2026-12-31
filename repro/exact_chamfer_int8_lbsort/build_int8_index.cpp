// build_int8_index.cpp: offline build of the int8-decoded IVF-PQ vector representation.
//
// For every base vector v (row r), reconstruct v_hat = c[cid[r]] + r_hat (32 B residual PQ),
// quantize v_hat symmetrically per row to signed int8:
//   s_x = max_d |v_hat_d| / 127, x_s8_d = clamp(round(v_hat_d / s_x), -127, 127)
// store u8 = x_s8 + 128 in a 16-row VNNI-friendly blocked layout:
//   [block][chunk g=0..31 (4 dims)][lane=0..15][4 bytes]
// Metadata per row (3 floats): scale s_x, xn2 = ||s_x * x_s8||^2, Erow = conservative ||v - x||.
// Erow is computed from the actual fp32 base vector and rounded up with margin, so Erow >= ||v-x||.
//
// Usage: build_int8_index <base.fbin> <ivf_raw_dir> <out_dir>
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kD = 128;
constexpr int kLanes = 16;
constexpr int kPqSubspaces = 32;
constexpr int kPqCentroids = 256;
constexpr int kPqSubspaceDimensions = 4;

static void* alloc64(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, std::max<size_t>(bytes, 64))) throw std::runtime_error("alloc failed");
    return p;
}
static size_t fsize(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    size_t s = std::ftell(f);
    std::fclose(f);
    return s;
}
static std::vector<float> read_raw_f32(const std::string& path) {
    size_t bytes = fsize(path);
    std::vector<float> v(bytes / sizeof(float));
    FILE* f = std::fopen(path.c_str(), "rb");
    if (std::fread(v.data(), 1, bytes, f) != bytes) throw std::runtime_error("short read " + path);
    std::fclose(f);
    return v;
}
template <typename T>
static std::vector<T> read_raw(const std::string& path) {
    size_t bytes = fsize(path);
    std::vector<T> v(bytes / sizeof(T));
    FILE* f = std::fopen(path.c_str(), "rb");
    if (std::fread(v.data(), 1, bytes, f) != bytes) throw std::runtime_error("short read " + path);
    std::fclose(f);
    return v;
}
// Parallel pread; each thread touches disjoint output pages.
static void parallel_pread(const std::string& path, size_t offset, size_t bytes, void* dst) {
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

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <base.fbin> <ivf_raw_dir> <out_dir>\n", argv[0]);
        return 1;
    }
    const std::string base_path = argv[1], dir = argv[2], out = argv[3];
    auto t0 = Clock::now();
    std::vector<float> centers = read_raw_f32(dir + "/coarse16_cent.f32");
    std::vector<int32_t> cid = read_raw<int32_t>(dir + "/coarse16_cid.i32");
    std::vector<float> cb = read_raw_f32(dir + "/res16_32_cb.f32");
    std::vector<uint8_t> codes = read_raw<uint8_t>(dir + "/res16_32_codes.u8");
    std::vector<float> err = read_raw_f32(dir + "/res16_32_err.f32");
    std::vector<float> T = read_raw_f32(dir + "/res16_32_T.f32");
    const long long n = static_cast<long long>(cid.size());
    if (static_cast<long long>(codes.size()) != n * 32 || static_cast<long long>(err.size()) != n ||
        static_cast<long long>(T.size()) != n || centers.size() != 65536u * 128)
        throw std::runtime_error("ivf_raw size mismatch");
    std::printf("read ivf_raw: %lld vectors (%.1f s)\n", n, ms_since(t0) / 1000.0);
    std::fflush(stdout);

    // load base fbin (header + matrix)
    auto tload = Clock::now();
    FILE* fbase = std::fopen(base_path.c_str(), "rb");
    if (!fbase) throw std::runtime_error("cannot open base");
    int32_t header[2];
    if (std::fread(header, sizeof(int32_t), 2, fbase) != 2) throw std::runtime_error("bad fbin header");
    std::fclose(fbase);
    if (header[0] != n || header[1] != kD) throw std::runtime_error("base shape mismatch");
    const size_t base_bytes = static_cast<size_t>(n) * kD * sizeof(float);
    float* base = static_cast<float*>(alloc64(base_bytes));
    parallel_pread(base_path, 8, base_bytes, base);
    std::printf("loaded base (%.2f GB) in %.1f s\n", base_bytes / 1e9, ms_since(tload) / 1000.0);
    std::fflush(stdout);

    const long long blocks = (n + kLanes - 1) / kLanes;
    const size_t x_bytes = static_cast<size_t>(blocks) * kLanes * kD;
    const size_t meta_count = static_cast<size_t>(n) * 3;
    uint8_t* xbuf = static_cast<uint8_t*>(alloc64(x_bytes));
    float* meta = static_cast<float*>(alloc64(meta_count * sizeof(float)));
    struct Stats {
        double sum_eb = 0, max_eb = 0, sum_eqx = 0, max_eqx = 0, sum_E = 0;
        double sum_v2 = 0, sum_xn2 = 0, sum_ratio_err = 0, max_ratio_err = 0;
        double sum_scale = 0, max_scale = 0, max_eb_actual = 0;
        long long bad_eb = 0, bad_T = 0, n = 0;
    };
    const int threads = omp_get_max_threads();
    std::vector<Stats> tstats(threads);
    auto tbuild = Clock::now();
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        Stats st;
        alignas(64) double vh[kD];
#pragma omp for schedule(static)
        for (long long b = 0; b < blocks; ++b) {
            const long long row0 = b * kLanes;
            const long long rows_here = std::min<long long>(kLanes, n - row0);
            for (long long lane = 0; lane < rows_here; ++lane) {
                const long long r = row0 + lane;
                const int c = cid[r];
                const float* center = centers.data() + static_cast<size_t>(c) * kD;
                const uint8_t* code = codes.data() + static_cast<size_t>(r) * kPqSubspaces;
                double maxabs = 0;
                for (int s = 0; s < kPqSubspaces; ++s) {
                    const float* cbv = cb.data() + (static_cast<size_t>(s) * kPqCentroids + code[s]) * kPqSubspaceDimensions;
                    for (int k = 0; k < kPqSubspaceDimensions; ++k) {
                        const int d = s * kPqSubspaceDimensions + k;
                        vh[d] = static_cast<double>(center[d]) + static_cast<double>(cbv[k]);
                        const double a = std::fabs(vh[d]);
                        if (a > maxabs) maxabs = a;
                    }
                }
                const float sx = static_cast<float>(maxabs / 127.0);
                const float* v = base + static_cast<size_t>(r) * kD;
                double eqx2 = 0, ex2 = 0, xn2 = 0, v2 = 0, eb2 = 0;
                uint8_t* xrow = xbuf + static_cast<size_t>(b) * (kLanes * kD);
                for (int d = 0; d < kD; ++d) {
                    int q = 0;
                    if (sx > 0.0f) {
                        const double t = vh[d] / static_cast<double>(sx);
                        q = static_cast<int>(std::llround(t));
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                    }
                    const double xd = static_cast<double>(sx) * q;
                    const double dq = vh[d] - xd;
                    eqx2 += dq * dq;
                    const double dv = static_cast<double>(v[d]) - xd;
                    ex2 += dv * dv;
                    const double db = static_cast<double>(v[d]) - vh[d];
                    eb2 += db * db;
                    xn2 += xd * xd;
                    v2 += static_cast<double>(v[d]) * v[d];
                    const int g = d >> 2, k = d & 3;
                    xrow[(static_cast<size_t>(g) * kLanes + lane) * 4 + k] = static_cast<uint8_t>(q + 128);
                }
                const double e_b = static_cast<double>(err[r]);
                const double eb_actual = std::sqrt(eb2);
                const double eqx = std::sqrt(eqx2);
                const double E = std::sqrt(ex2);
                // conservative upward rounding of E; Elo in the kernel is Erow*(1-3e-5)-2e-6
                float Erow = static_cast<float>(E * (1.0 + 2e-5) + 2e-6);
                double Elo = static_cast<double>(Erow) * (1.0 - 3e-5) - 2e-6;
                if (Elo > E) {
                    Erow = static_cast<float>((E + 2e-6) / (1.0 - 3e-5));
                    Elo = static_cast<double>(Erow) * (1.0 - 3e-5) - 2e-6;
                }
                float* m = meta + static_cast<size_t>(r) * 3;
                m[0] = sx;
                m[1] = static_cast<float>(xn2);
                m[2] = Erow;
                st.sum_eb += e_b;
                st.max_eb = std::max(st.max_eb, e_b);
                st.sum_eqx += eqx;
                st.max_eqx = std::max(st.max_eqx, eqx);
                st.sum_E += E;
                st.sum_v2 += v2;
                st.sum_xn2 += xn2;
                st.sum_scale += sx;
                st.max_scale = std::max(st.max_scale, static_cast<double>(sx));
                st.max_eb_actual = std::max(st.max_eb_actual, eb_actual);
                if (e_b > 0) {
                    const double ratio = eb_actual / e_b;
                    st.sum_ratio_err += ratio;
                    st.max_ratio_err = std::max(st.max_ratio_err, ratio);
                    if (eb_actual > e_b * (1.0 + 1e-5)) ++st.bad_eb;
                }
                // verify T = ||v_hat||^2 - ||c||^2 on a sparse sample
                if ((r & 1023) == 0) {
                    double c2 = 0, vh2 = 0;
                    for (int d = 0; d < kD; ++d) {
                        c2 += static_cast<double>(center[d]) * center[d];
                        vh2 += vh[d] * vh[d];
                    }
                    if (std::fabs((vh2 - c2) - static_cast<double>(T[r])) > 1e-3 * (1.0 + std::fabs(static_cast<double>(T[r]))))
                        ++st.bad_T;
                }
                ++st.n;
            }
        }
        tstats[tid] = st;
    }
    Stats total;
    for (auto& s : tstats) {
        total.sum_eb += s.sum_eb; total.max_eb = std::max(total.max_eb, s.max_eb);
        total.sum_eqx += s.sum_eqx; total.max_eqx = std::max(total.max_eqx, s.max_eqx);
        total.sum_E += s.sum_E; total.sum_v2 += s.sum_v2; total.sum_xn2 += s.sum_xn2;
        total.sum_ratio_err += s.sum_ratio_err; total.max_ratio_err = std::max(total.max_ratio_err, s.max_ratio_err);
        total.sum_scale += s.sum_scale; total.max_scale = std::max(total.max_scale, s.max_scale);
        total.max_eb_actual = std::max(total.max_eb_actual, s.max_eb_actual);
        total.bad_eb += s.bad_eb; total.bad_T += s.bad_T; total.n += s.n;
    }
    const double dn = static_cast<double>(total.n);
    std::printf("built %lld rows in %.1f s (threads %d)\n", n, ms_since(tbuild) / 1000.0, threads);
    std::printf("stats: mean e_b(stored)=%.6f max=%.6f max_actual=%.6f max ratio actual/stored=%.8f bad_eb=%lld\n",
                total.sum_eb / dn, total.max_eb, total.max_eb_actual, total.max_ratio_err, total.bad_eb);
    std::printf("stats: mean e_qx=%.6f max=%.6f | mean ||v-x||=%.6f | mean scale=%.6f max=%.6f\n",
                total.sum_eqx / dn, total.max_eqx, total.sum_E / dn, total.sum_scale / dn, total.max_scale);
    std::printf("stats: mean ||v||^2=%.6f mean ||x||^2=%.6f | bad_T=%lld\n", total.sum_v2 / dn, total.sum_xn2 / dn, total.bad_T);
    std::fflush(stdout);

    auto twrite = Clock::now();
    const std::string xpath = out + "/int8_x_u8.bin", mpath = out + "/int8_meta.f32";
    {
        FILE* f = std::fopen(xpath.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + xpath);
        if (std::fwrite(xbuf, 1, x_bytes, f) != x_bytes) throw std::runtime_error("short write x");
        std::fclose(f);
    }
    {
        FILE* f = std::fopen(mpath.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + mpath);
        if (std::fwrite(meta, sizeof(float), meta_count, f) != meta_count) throw std::runtime_error("short write meta");
        std::fclose(f);
    }
    std::printf("wrote %s (%.3f GB) and %s (%.3f GB) in %.1f s; total %.1f s\n", xpath.c_str(), x_bytes / 1e9, mpath.c_str(),
                meta_count * sizeof(float) / 1e9, ms_since(twrite) / 1000.0, ms_since(t0) / 1000.0);
    return 0;
}
