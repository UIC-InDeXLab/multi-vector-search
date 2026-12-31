// chamfer_bench.cpp: exact Chamfer top-K passage retrieval on LoTTE (ColBERTv2 vectors), x86 + OpenMP.
//
// Score (paper's formulation): chamfer(Q, D) = mean_j min_{v in D} ||q_j - v|| (unsquared L2), smaller is better.
// Work unit (paper Sec. 6.3): one 128-dim distance; a linear scan is 32 * n units (100%).
//
// Methods (all share the same passage scoring kernel, so equal passages get bit-identical scores):
//   flat_scan                 exact: score every passage.
//   hnsw_ta                   paper Sec. 6.1 (approximate): per-query-vector HNSW lists (ef = list length l, l starts
//                             at --initial-list and doubles until the threshold algorithm (TA) stops), TA over them.
//   hnsw_ta_pca64_cascade_m0  exact: hnsw_ta (step 1), then a certificate pass that finds, for every query vector q_j,
//                             every base vector v with ||q_j - v|| < t_j (t_j = TA radius, shifted up if TA did not
//                             stop) and scores its passage. Unscored passages then have chamfer >= mean_j t_j >= K-th
//                             best, so the top-K is exact. The pass runs all 32 query vectors in parallel over k-means
//                             clusters: cluster bound ||q-c|| - r_c, then per vector the ring bound | ||q-c|| - ||v-c|| |
//                             and PCA prefix bounds ||P_L(q-v)||^2 + (beta_L(q) - beta_L(v))^2 for L = 16, 32, 48, 64,
//                             then the exact distance.
//   hnsw_ta_pca128_int8_cascade_m0  same, with int8 codes of all 128 PCA coordinates (8 levels of 16).
//   ta_pca128_int8_certificate_m<m>  exact, no HNSW: TA whose 32 columns are the SIFT pca64_certificate_m<m>
//                             rank-contract emission streams (int8 cascade bounds); see ta_certificate_streams.
//   ta_pca128_int8_lbsort_m<m>  exact, no HNSW, no clusters, no list-length rounds: TA over 32 incremental rank-contract
//                             streams; stream j orders ALL base vectors by an int8 PCA lower bound (computed in one pass
//                             over the int8 block data) and emits lowest-first; see ta_lbsort_streams.
//   ta_pca128_int8_lbsort_m0_doc  as m0, but each stream emits one row per passage: the closest node of the passage.
//                             Once a passage has been emitted, its other nodes are dropped without an exact distance
//                             and never occupy a TA row. Exactness for m=0: the first popped node is the closest node
//                             of its passage, and unemitted passages have a closest node below no emitted threshold.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/resource.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "int8_kernel.h"

using Clock = std::chrono::steady_clock;
static double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Constants for vectorized (float_bits(key) << 32) | row packing via vpermt2d.
alignas(64) static const int32_t kPairIdxLo[16] = {0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23};
alignas(64) static const int32_t kPairIdxHi[16] = {8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};
alignas(64) static const int32_t kLaneRows[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

constexpr int kDimension = 128;
constexpr int kQueryVectors = 32;
constexpr int kLanes = 16;
constexpr int kLevelDimensions = 16;
constexpr int kLevels = 4;  // PCA prefixes 16, 32, 48, 64
constexpr int kProjectedDimensions = kLevels * kLevelDimensions;
constexpr int kInt8Levels = kDimension / kLevelDimensions;  // 8 levels of 16 int8 PCA coordinates
constexpr float kPaddingBeyond = 1e15f;  // padded lanes: beta far from any query, never survive
constexpr int kPqSubspaces = 32;
constexpr int kPqSubspaceDimensions = kDimension / kPqSubspaces;  // 4
constexpr int kPqCentroids = 256;

// ---------------------------------------------------------------- hnswlib space that counts distance computations
thread_local long long thread_hnsw_distance_count = 0;
static hnswlib::DISTFUNC<float> inner_l2_function = nullptr;
static float counting_l2(const void* a, const void* b, const void* parameter) {
    ++thread_hnsw_distance_count;
    return inner_l2_function(a, b, parameter);
}
class CountingL2Space : public hnswlib::SpaceInterface<float> {
    hnswlib::L2Space inner_;

   public:
    explicit CountingL2Space(size_t dimension) : inner_(dimension) { inner_l2_function = inner_.get_dist_func(); }
    size_t get_data_size() override { return inner_.get_data_size(); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return counting_l2; }
    void* get_dist_func_param() override { return inner_.get_dist_func_param(); }
};

// ---------------------------------------------------------------- file helpers
static void* allocate_aligned(size_t bytes) {
    void* pointer = nullptr;
    if (posix_memalign(&pointer, 64, std::max<size_t>(bytes, 64))) throw std::runtime_error("allocation failed");
    return pointer;
}
static size_t file_size(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    std::fseek(file, 0, SEEK_END);
    size_t size = std::ftell(file);
    std::fclose(file);
    return size;
}
// Parallel pread so each thread first-touches the pages it reads (spreads pages over NUMA nodes).
static void parallel_read(const std::string& path, size_t offset, size_t bytes, void* destination) {
    int descriptor = open(path.c_str(), O_RDONLY);
    if (descriptor < 0) throw std::runtime_error("cannot open " + path);
    const size_t piece = 64ull << 20;
    const long long pieces = static_cast<long long>((bytes + piece - 1) / piece);
    std::atomic<bool> failed{false};
#pragma omp parallel for schedule(static)
    for (long long p = 0; p < pieces; ++p) {
        size_t begin = static_cast<size_t>(p) * piece, length = std::min(piece, bytes - begin);
        char* target = static_cast<char*>(destination) + begin;
        size_t done = 0;
        while (done < length) {
            ssize_t got = pread(descriptor, target + done, length - done, offset + begin + done);
            if (got <= 0) { failed = true; break; }
            done += got;
        }
    }
    close(descriptor);
    if (failed) throw std::runtime_error("read failed " + path);
}
template <typename T>
static std::vector<T> read_raw(const std::string& path) {
    size_t bytes = file_size(path);
    std::vector<T> values(bytes / sizeof(T));
    FILE* file = std::fopen(path.c_str(), "rb");
    if (std::fread(values.data(), 1, bytes, file) != bytes) throw std::runtime_error("short read " + path);
    std::fclose(file);
    return values;
}
struct FloatMatrix {
    long long rows = 0;
    int columns = 0;
    float* data = nullptr;
    const float* row(long long r) const { return data + static_cast<size_t>(r) * columns; }
};
static FloatMatrix load_fbin(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    int32_t header[2];
    if (std::fread(header, sizeof(int32_t), 2, file) != 2) throw std::runtime_error("bad header " + path);
    std::fclose(file);
    FloatMatrix matrix;
    matrix.rows = header[0];
    matrix.columns = header[1];
    size_t bytes = static_cast<size_t>(matrix.rows) * matrix.columns * sizeof(float);
    matrix.data = static_cast<float*>(allocate_aligned(bytes));
    parallel_read(path, 8, bytes, matrix.data);
    return matrix;
}

// ---------------------------------------------------------------- scoring kernels
// Chamfer distance of one passage: for each base vector, 32 squared distances via ||q||^2 + ||x||^2 - 2 q.x
// (query transposed to [dimension][32] so the inner loop is two 16-lane FMAs), min over vectors, sqrt, mean over j.
struct PreparedQuery {
    alignas(64) float transposed[kDimension][kQueryVectors];
    alignas(64) float squared_norm[kQueryVectors];
    alignas(64) float vectors[kQueryVectors][kDimension];
    alignas(64) float projected[kQueryVectors][kProjectedDimensions];
    alignas(64) float beyond[kQueryVectors][kLevels];
    alignas(64) float projected_full[kQueryVectors][kDimension];  // int8 variant: all 128 PCA coordinates
    alignas(64) float beyond_full[kQueryVectors][kInt8Levels];
};

static float chamfer_score(const PreparedQuery& query, const FloatMatrix& base, const float* base_squared_norms,
                           long long first_row, long long end_row) {
    alignas(64) float minimum[kQueryVectors];
    for (int j = 0; j < kQueryVectors; ++j) minimum[j] = std::numeric_limits<float>::infinity();
    long long row = first_row;
    for (; row + 4 <= end_row; row += 4) {
        alignas(64) float accumulator[4][kQueryVectors] = {};
        const float* x0 = base.row(row);
        const float* x1 = x0 + kDimension;
        const float* x2 = x1 + kDimension;
        const float* x3 = x2 + kDimension;
        for (int d = 0; d < kDimension; ++d) {
            const float* q = query.transposed[d];
            const float a0 = x0[d], a1 = x1[d], a2 = x2[d], a3 = x3[d];
#pragma omp simd
            for (int j = 0; j < kQueryVectors; ++j) {
                accumulator[0][j] += a0 * q[j];
                accumulator[1][j] += a1 * q[j];
                accumulator[2][j] += a2 * q[j];
                accumulator[3][j] += a3 * q[j];
            }
        }
        for (int u = 0; u < 4; ++u) {
            const float x_squared = base_squared_norms[row + u];
#pragma omp simd
            for (int j = 0; j < kQueryVectors; ++j)
                minimum[j] = std::min(minimum[j], query.squared_norm[j] + x_squared - 2.0f * accumulator[u][j]);
        }
    }
    for (; row < end_row; ++row) {
        alignas(64) float accumulator[kQueryVectors] = {};
        const float* x = base.row(row);
        for (int d = 0; d < kDimension; ++d) {
#pragma omp simd
            for (int j = 0; j < kQueryVectors; ++j) accumulator[j] += x[d] * query.transposed[d][j];
        }
#pragma omp simd
        for (int j = 0; j < kQueryVectors; ++j)
            minimum[j] = std::min(minimum[j], query.squared_norm[j] + base_squared_norms[row] - 2.0f * accumulator[j]);
    }
    double sum = 0;
    for (int j = 0; j < kQueryVectors; ++j) sum += std::sqrt(std::max(0.0f, minimum[j]));
    return static_cast<float>(sum / kQueryVectors);
}

static float squared_distance(const float* a, const float* b) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int d = 0; d < kDimension; ++d) {
        float difference = a[d] - b[d];
        sum += difference * difference;
    }
    return sum;
}

// Angle lower bound used by the paper's coarse/group prefilter:
//   cosq = <unit direction, q> / (||direction|| ||q||),
//   LB^2 = 2 ||q|| nmin (1 - cos(max(0, acos(cosq) - theta))),
// which is <= ||q - v||^2 for every vector v whose angle to the direction is <= theta
// and whose norm is >= nmin.
static inline float angle_bound_squared(float inner, float direction_norm, float theta, float query_norm, float nmin) {
    if (!(direction_norm > 0.0f) || !(query_norm > 0.0f)) return 0.0f;
    float cosq = inner / (direction_norm * query_norm);
    cosq = std::max(-1.0f, std::min(1.0f, cosq));
    float angle = std::acos(cosq) - theta;
    if (!(angle > 0.0f)) return 0.0f;
    float value = 2.0f * query_norm * nmin * (1.0f - std::cos(angle));
    return value > 0.0f ? value : 0.0f;
}

// ---------------------------------------------------------------- data set
struct Dataset {
    FloatMatrix base;
    std::vector<float> base_squared_norms;
    std::vector<long long> passage_offsets;  // passage p owns rows [offsets[p], offsets[p+1])
    std::vector<int> row_to_passage;
    FloatMatrix queries;  // query_count * 32 rows
    int passage_count = 0, query_count = 0;
};

// PCA (re-orthonormalized in double) + k-means layout in 16-lane blocks; each cluster padded to whole blocks.
struct CertificateIndex {
    std::vector<double> mean;                 // [128]
    std::vector<double> components;           // [128 dims][64] orthonormal columns
    int cluster_count = 0;
    std::vector<float> centroids;             // [clusters][128]
    std::vector<float> cluster_radius;        // max ||v - c|| rounded up
    std::vector<long long> cluster_first_block;  // [clusters + 1]
    long long block_count = 0;
    float* level_coordinates[kLevels] = {};   // [blocks][16 dims][16 lanes]
    float* level_beyond[kLevels] = {};        // [blocks][16 lanes]
    float* ring_radius = nullptr;             // ||v - c|| per lane
    int* lane_row = nullptr;                  // base row per lane (-1 = padding)
    int* lane_passage = nullptr;
};

static void build_certificate_index(const Dataset& data, const std::string& pca_mean_path,
                                    const std::string& pca_components_path, const std::string& centroids_path,
                                    const std::string& assignment_path, CertificateIndex& index) {
    auto start = Clock::now();
    std::vector<float> mean_float = read_raw<float>(pca_mean_path);
    std::vector<float> components_float = read_raw<float>(pca_components_path);  // [128 dims][128 components]
    if (mean_float.size() != kDimension || components_float.size() != kDimension * kDimension)
        throw std::runtime_error("bad PCA files");
    index.mean.assign(mean_float.begin(), mean_float.end());
    // Modified Gram-Schmidt on the first 64 columns, in double.
    std::vector<double> columns(static_cast<size_t>(kProjectedDimensions) * kDimension);  // [component][dim]
    for (int c = 0; c < kProjectedDimensions; ++c) {
        double* column = columns.data() + static_cast<size_t>(c) * kDimension;
        for (int d = 0; d < kDimension; ++d) column[d] = components_float[static_cast<size_t>(d) * kDimension + c];
        for (int previous = 0; previous < c; ++previous) {
            const double* other = columns.data() + static_cast<size_t>(previous) * kDimension;
            double dot = 0;
            for (int d = 0; d < kDimension; ++d) dot += column[d] * other[d];
            for (int d = 0; d < kDimension; ++d) column[d] -= dot * other[d];
        }
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) norm += column[d] * column[d];
        norm = std::sqrt(norm);
        for (int d = 0; d < kDimension; ++d) column[d] /= norm;
    }
    index.components.resize(static_cast<size_t>(kDimension) * kProjectedDimensions);
    for (int c = 0; c < kProjectedDimensions; ++c)
        for (int d = 0; d < kDimension; ++d)
            index.components[static_cast<size_t>(d) * kProjectedDimensions + c] = columns[static_cast<size_t>(c) * kDimension + d];

    index.centroids = read_raw<float>(centroids_path);
    index.cluster_count = static_cast<int>(index.centroids.size() / kDimension);
    std::vector<int32_t> assignment = read_raw<int32_t>(assignment_path);
    const long long n = data.base.rows;
    if (static_cast<long long>(assignment.size()) != n) throw std::runtime_error("assignment size mismatch");
    const int clusters = index.cluster_count;
    std::vector<long long> cluster_size(clusters, 0);
    for (long long r = 0; r < n; ++r) ++cluster_size[assignment[r]];
    index.cluster_first_block.assign(clusters + 1, 0);
    for (int c = 0; c < clusters; ++c)
        index.cluster_first_block[c + 1] = index.cluster_first_block[c] + (cluster_size[c] + kLanes - 1) / kLanes;
    index.block_count = index.cluster_first_block[clusters];
    const long long lanes = index.block_count * kLanes;
    std::vector<long long> cursor(clusters);
    for (int c = 0; c < clusters; ++c) cursor[c] = index.cluster_first_block[c] * kLanes;
    std::vector<int> lane_of_row_order(lanes, -1);
    for (long long r = 0; r < n; ++r) lane_of_row_order[cursor[assignment[r]]++] = static_cast<int>(r);

    for (int level = 0; level < kLevels; ++level) {
        index.level_coordinates[level] = static_cast<float*>(allocate_aligned(lanes * kLevelDimensions * sizeof(float)));
        index.level_beyond[level] = static_cast<float*>(allocate_aligned(lanes * sizeof(float)));
    }
    index.ring_radius = static_cast<float*>(allocate_aligned(lanes * sizeof(float)));
    index.lane_row = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    index.lane_passage = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    std::vector<double> cluster_radius_double(clusters, 0.0);

#pragma omp parallel for schedule(dynamic, 64)
        for (int c = 0; c < clusters; ++c) {
            const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
            for (long long block = index.cluster_first_block[c]; block < index.cluster_first_block[c + 1]; ++block) {
                for (int lane = 0; lane < kLanes; ++lane) {
                    const long long slot = block * kLanes + lane;
                    const int row = lane_of_row_order[slot];
                    index.lane_row[slot] = row;
                    if (row < 0) {
                        index.lane_passage[slot] = -1;
                        index.ring_radius[slot] = kPaddingBeyond;
                        for (int level = 0; level < kLevels; ++level) {
                            index.level_beyond[level][slot] = kPaddingBeyond;
                            for (int d = 0; d < kLevelDimensions; ++d)
                                index.level_coordinates[level][(block * kLevelDimensions + d) * kLanes + lane] = 0.0f;
                        }
                        continue;
                    }
                    index.lane_passage[slot] = data.row_to_passage[row];
                    const float* x = data.base.row(row);
                    double centered[kDimension], centered_squared = 0, ring_squared = 0;
                    for (int d = 0; d < kDimension; ++d) {
                        centered[d] = static_cast<double>(x[d]) - index.mean[d];
                        centered_squared += centered[d] * centered[d];
                        double difference = static_cast<double>(x[d]) - centroid[d];
                        ring_squared += difference * difference;
                    }
                    double ring = std::sqrt(ring_squared);
                    index.ring_radius[slot] = static_cast<float>(ring);
                    cluster_radius_double[c] = std::max(cluster_radius_double[c], ring);
                    double projected[kProjectedDimensions] = {};
                    for (int d = 0; d < kDimension; ++d) {
                        const double* component_row = index.components.data() + static_cast<size_t>(d) * kProjectedDimensions;
                        for (int p = 0; p < kProjectedDimensions; ++p) projected[p] += centered[d] * component_row[p];
                    }
                    double prefix_squared = 0;
                    for (int level = 0; level < kLevels; ++level) {
                        for (int d = 0; d < kLevelDimensions; ++d) {
                            double value = projected[level * kLevelDimensions + d];
                            prefix_squared += value * value;
                            index.level_coordinates[level][(block * kLevelDimensions + d) * kLanes + lane] = static_cast<float>(value);
                        }
                        index.level_beyond[level][slot] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
                    }
                }
            }
        }
    index.cluster_radius.resize(clusters);
    for (int c = 0; c < clusters; ++c)
        index.cluster_radius[c] = std::nextafter(static_cast<float>(cluster_radius_double[c]) * (1.0f + 1e-6f), INFINITY);
    std::printf("certificate index: %d clusters, %lld blocks (%.2f%% padding), built in %.1f s\n", clusters,
                index.block_count, 100.0 * (lanes - n) / n, milliseconds_since(start) / 1000.0);
}

static void prepare_query(const Dataset& data, const CertificateIndex* certificate, int query_index, PreparedQuery& query) {
    for (int j = 0; j < kQueryVectors; ++j) {
        const float* q = data.queries.row(static_cast<long long>(query_index) * kQueryVectors + j);
        std::memcpy(query.vectors[j], q, sizeof(float) * kDimension);
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) {
            query.transposed[d][j] = q[d];
            norm += static_cast<double>(q[d]) * q[d];
        }
        query.squared_norm[j] = static_cast<float>(norm);
        if (!certificate) continue;
        double centered[kDimension], centered_squared = 0, projected[kProjectedDimensions] = {};
        for (int d = 0; d < kDimension; ++d) {
            centered[d] = static_cast<double>(q[d]) - certificate->mean[d];
            centered_squared += centered[d] * centered[d];
        }
        for (int d = 0; d < kDimension; ++d) {
            const double* component_row = certificate->components.data() + static_cast<size_t>(d) * kProjectedDimensions;
            for (int p = 0; p < kProjectedDimensions; ++p) projected[p] += centered[d] * component_row[p];
        }
        double prefix_squared = 0;
        for (int level = 0; level < kLevels; ++level) {
            for (int d = 0; d < kLevelDimensions; ++d) {
                double value = projected[level * kLevelDimensions + d];
                prefix_squared += value * value;
                query.projected[j][level * kLevelDimensions + d] = static_cast<float>(value);
            }
            query.beyond[j][level] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
        }
    }
}

// ---------------------------------------------------------------- int8 variant (all 128 PCA coordinates)
// Per vector: code_d = round(p_d / step_d) clipped to [-127, 127], decoded p~_d = code_d * step_d (float).
// error_l = || prefix_{16(l+1)}(p - p~) || (exact, rounded up), beyond_l = || p beyond the first 16(l+1) coordinates ||.
// Bound at level l: a = max(0, ||prefix(q) - prefix(p~)|| - error_l);  LB^2 = a^2 + (beyond_l(q) - beyond_l(x))^2.
struct Int8CertificateIndex {
    std::vector<double> mean, basis;  // basis [128 dims][128 components], orthonormal in double
    alignas(64) float step[kDimension];
    int cluster_count = 0;
    std::vector<float> centroids, cluster_radius;
    std::vector<long long> cluster_first_block;
    long long block_count = 0;
    int8_t* codes = nullptr;    // [blocks][8 levels][16 dims][16 lanes]
    float* beyond = nullptr;    // [blocks][8 levels][16 lanes]
    float* error = nullptr;     // [blocks][8 levels][16 lanes]
    float* ring_radius = nullptr;
    int* lane_row = nullptr;
    int* lane_passage = nullptr;
};

static std::vector<double> orthonormal_pca_basis(const std::vector<float>& components_float, int component_count) {
    std::vector<double> columns(static_cast<size_t>(component_count) * kDimension);  // [component][dim]
    for (int c = 0; c < component_count; ++c) {
        double* column = columns.data() + static_cast<size_t>(c) * kDimension;
        for (int d = 0; d < kDimension; ++d) column[d] = components_float[static_cast<size_t>(d) * kDimension + c];
        for (int pass = 0; pass < 2; ++pass)  // re-orthogonalize twice
            for (int previous = 0; previous < c; ++previous) {
                const double* other = columns.data() + static_cast<size_t>(previous) * kDimension;
                double dot = 0;
                for (int d = 0; d < kDimension; ++d) dot += column[d] * other[d];
                for (int d = 0; d < kDimension; ++d) column[d] -= dot * other[d];
            }
        double norm = 0;
        for (int d = 0; d < kDimension; ++d) norm += column[d] * column[d];
        norm = std::sqrt(norm);
        for (int d = 0; d < kDimension; ++d) column[d] /= norm;
    }
    std::vector<double> basis(static_cast<size_t>(kDimension) * component_count);  // [dim][component]
    for (int c = 0; c < component_count; ++c)
        for (int d = 0; d < kDimension; ++d) basis[static_cast<size_t>(d) * component_count + c] = columns[static_cast<size_t>(c) * kDimension + d];
    return basis;
}

static void project_full(const Int8CertificateIndex& index, const float* x, double* projected, double& centered_squared) {
    double centered[kDimension];
    centered_squared = 0;
    for (int d = 0; d < kDimension; ++d) {
        centered[d] = static_cast<double>(x[d]) - index.mean[d];
        centered_squared += centered[d] * centered[d];
        projected[d] = 0;
    }
    for (int d = 0; d < kDimension; ++d) {
        const double* row = index.basis.data() + static_cast<size_t>(d) * kDimension;
        for (int c = 0; c < kDimension; ++c) projected[c] += centered[d] * row[c];
    }
}

static void build_int8_certificate_index(const Dataset& data, const std::string& pca_mean_path,
                                         const std::string& pca_components_path, const std::string& centroids_path,
                                         const std::string& assignment_path, double clip_deviations, Int8CertificateIndex& index) {
    auto start = Clock::now();
    std::vector<float> mean_float = read_raw<float>(pca_mean_path);
    index.mean.assign(mean_float.begin(), mean_float.end());
    index.basis = orthonormal_pca_basis(read_raw<float>(pca_components_path), kDimension);
    const long long n = data.base.rows;
    // Per-coordinate standard deviation from every 37th vector; step = clip_deviations * std / 127.
    std::vector<double> variance(kDimension, 0.0);
    long long sampled = 0;
#pragma omp parallel
    {
        std::vector<double> local(kDimension, 0.0);
        long long local_count = 0;
        double projected[kDimension], centered_squared;
#pragma omp for schedule(static)
        for (long long r = 0; r < n; r += 37) {
            project_full(index, data.base.row(r), projected, centered_squared);
            for (int c = 0; c < kDimension; ++c) local[c] += projected[c] * projected[c];
            ++local_count;
        }
#pragma omp critical
        {
            for (int c = 0; c < kDimension; ++c) variance[c] += local[c];
            sampled += local_count;
        }
    }
    for (int c = 0; c < kDimension; ++c)
        index.step[c] = static_cast<float>(clip_deviations * std::sqrt(variance[c] / sampled) / 127.0);

    index.centroids = read_raw<float>(centroids_path);
    index.cluster_count = static_cast<int>(index.centroids.size() / kDimension);
    std::vector<int32_t> assignment = read_raw<int32_t>(assignment_path);
    if (static_cast<long long>(assignment.size()) != n) throw std::runtime_error("assignment size mismatch");
    const int clusters = index.cluster_count;
    std::vector<long long> cluster_size(clusters, 0);
    for (long long r = 0; r < n; ++r) ++cluster_size[assignment[r]];
    index.cluster_first_block.assign(clusters + 1, 0);
    for (int c = 0; c < clusters; ++c)
        index.cluster_first_block[c + 1] = index.cluster_first_block[c] + (cluster_size[c] + kLanes - 1) / kLanes;
    index.block_count = index.cluster_first_block[clusters];
    const long long lanes = index.block_count * kLanes;
    std::vector<long long> cursor(clusters);
    for (int c = 0; c < clusters; ++c) cursor[c] = index.cluster_first_block[c] * kLanes;
    std::vector<int> row_of_slot(lanes, -1);
    for (long long r = 0; r < n; ++r) row_of_slot[cursor[assignment[r]]++] = static_cast<int>(r);

    index.codes = static_cast<int8_t*>(allocate_aligned(lanes * kDimension));
    index.beyond = static_cast<float*>(allocate_aligned(lanes * kInt8Levels * sizeof(float)));
    index.error = static_cast<float*>(allocate_aligned(lanes * kInt8Levels * sizeof(float)));
    index.ring_radius = static_cast<float*>(allocate_aligned(lanes * sizeof(float)));
    index.lane_row = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    index.lane_passage = static_cast<int*>(allocate_aligned(lanes * sizeof(int)));
    std::vector<double> cluster_radius_double(clusters, 0.0);
    double clipped_fraction_sum = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : clipped_fraction_sum)
    for (int c = 0; c < clusters; ++c) {
        const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
        for (long long block = index.cluster_first_block[c]; block < index.cluster_first_block[c + 1]; ++block) {
            int8_t* block_codes = index.codes + block * kDimension * kLanes;
            float* block_beyond = index.beyond + block * kInt8Levels * kLanes;
            float* block_error = index.error + block * kInt8Levels * kLanes;
            for (int lane = 0; lane < kLanes; ++lane) {
                const long long slot = block * kLanes + lane;
                const int row = row_of_slot[slot];
                index.lane_row[slot] = row;
                if (row < 0) {  // padding: beyond far from any query, never survives
                    index.lane_passage[slot] = -1;
                    index.ring_radius[slot] = 0;
                    for (int level = 0; level < kInt8Levels; ++level) {
                        block_beyond[level * kLanes + lane] = kPaddingBeyond;
                        block_error[level * kLanes + lane] = 0;
                    }
                    for (int d = 0; d < kDimension; ++d) block_codes[d * kLanes + lane] = 0;
                    continue;
                }
                index.lane_passage[slot] = data.row_to_passage[row];
                const float* x = data.base.row(row);
                double ring_squared = 0;
                for (int d = 0; d < kDimension; ++d) {
                    double difference = static_cast<double>(x[d]) - centroid[d];
                    ring_squared += difference * difference;
                }
                double ring = std::sqrt(ring_squared);
                index.ring_radius[slot] = static_cast<float>(ring);
                cluster_radius_double[c] = std::max(cluster_radius_double[c], ring);
                double projected[kDimension], centered_squared;
                project_full(index, x, projected, centered_squared);
                double prefix_squared = 0, error_squared = 0;
                int clipped = 0;
                for (int level = 0; level < kInt8Levels; ++level) {
                    for (int dd = 0; dd < kLevelDimensions; ++dd) {
                        const int d = level * kLevelDimensions + dd;
                        double scaled = std::nearbyint(projected[d] / index.step[d]);
                        if (std::fabs(scaled) > 127) ++clipped;
                        const int code = static_cast<int>(std::max(-127.0, std::min(127.0, scaled)));
                        block_codes[d * kLanes + lane] = static_cast<int8_t>(code);
                        const float decoded = static_cast<float>(code) * index.step[d];  // same float op as the kernel
                        const double residual = projected[d] - decoded;
                        error_squared += residual * residual;
                        prefix_squared += projected[d] * projected[d];
                    }
                    block_beyond[level * kLanes + lane] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
                    block_error[level * kLanes + lane] =
                        std::nextafter(static_cast<float>(std::sqrt(error_squared) * (1.0 + 1e-6)), INFINITY);
                }
                clipped_fraction_sum += static_cast<double>(clipped) / kDimension;
            }
        }
    }
    index.cluster_radius.resize(clusters);
    for (int c = 0; c < clusters; ++c)
        index.cluster_radius[c] = std::nextafter(static_cast<float>(cluster_radius_double[c]) * (1.0f + 1e-6f), INFINITY);
    std::printf("int8 certificate index: %d clusters, %lld blocks, clip %.1f std (clipped coordinates %.4f%%), built in %.1f s\n",
                clusters, index.block_count, clip_deviations, 100.0 * clipped_fraction_sum / n, milliseconds_since(start) / 1000.0);
}

static void prepare_query_int8(const Int8CertificateIndex& index, PreparedQuery& query) {
    for (int j = 0; j < kQueryVectors; ++j) {
        double projected[kDimension], centered_squared, prefix_squared = 0;
        project_full(index, query.vectors[j], projected, centered_squared);
        for (int level = 0; level < kInt8Levels; ++level) {
            for (int dd = 0; dd < kLevelDimensions; ++dd) {
                const int d = level * kLevelDimensions + dd;
                prefix_squared += projected[d] * projected[d];
                query.projected_full[j][d] = static_cast<float>(projected[d]);
            }
            query.beyond_full[j][level] = static_cast<float>(std::sqrt(std::max(0.0, centered_squared - prefix_squared)));
        }
    }
}

// ---------------------------------------------------------------- PQ32 (paper's exact lower-bound codebook)
// 32 subspaces x 4 dims, 256 centroids per subspace. Per vector: code[32] (uint8) and
// e_v = ||v - v_hat||. Lower bound for every query vector: | ||q - v_hat|| - e_v |, where
// ||q - v_hat||^2 is a sum of 32 precomputed query-to-PQ-centroid distances.
struct Pq32Index {
    std::vector<float> codebook_soa;  // [32][4][256]
    long long vector_count = 0;
    uint8_t* codes = nullptr;         // [n][32]
    float* reconstruction_error = nullptr;  // [n]
};

static inline int pq_nearest_centroid(const float* codebook_soa_subspace, const float* point) {
    const __m512 p0 = _mm512_set1_ps(point[0]), p1 = _mm512_set1_ps(point[1]), p2 = _mm512_set1_ps(point[2]),
                 p3 = _mm512_set1_ps(point[3]);
    __m512 best_distance = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512i best_index = _mm512_setzero_si512();
    __m512i centroid_index = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i sixteen = _mm512_set1_epi32(16);
    for (int block = 0; block < kPqCentroids / kLanes; ++block) {
        const float* base = codebook_soa_subspace + block * kLanes;
        __m512 difference = _mm512_sub_ps(_mm512_loadu_ps(base), p0);
        __m512 distance = _mm512_mul_ps(difference, difference);
        difference = _mm512_sub_ps(_mm512_loadu_ps(base + kPqCentroids), p1);
        distance = _mm512_fmadd_ps(difference, difference, distance);
        difference = _mm512_sub_ps(_mm512_loadu_ps(base + 2 * kPqCentroids), p2);
        distance = _mm512_fmadd_ps(difference, difference, distance);
        difference = _mm512_sub_ps(_mm512_loadu_ps(base + 3 * kPqCentroids), p3);
        distance = _mm512_fmadd_ps(difference, difference, distance);
        const __mmask16 better = _mm512_cmp_ps_mask(distance, best_distance, _CMP_LT_OQ);
        best_distance = _mm512_mask_mov_ps(best_distance, better, distance);
        best_index = _mm512_mask_mov_epi32(best_index, better, centroid_index);
        centroid_index = _mm512_add_epi32(centroid_index, sixteen);
    }
    const float minimum = _mm512_reduce_min_ps(best_distance);
    const __mmask16 at_minimum = _mm512_cmp_ps_mask(best_distance, _mm512_set1_ps(minimum), _CMP_EQ_OQ);
    alignas(64) int indices[kLanes];
    _mm512_store_si512(indices, best_index);
    return indices[__builtin_ctz(static_cast<unsigned>(at_minimum))];
}

static void build_pq32_index(const Dataset& data, int training_sample_size, int iterations, Pq32Index& index) {
    auto start = Clock::now();
    const long long n = data.base.rows;
    index.vector_count = n;
    std::vector<long long> sample_rows(std::min<long long>(training_sample_size, n));
    {
        uint64_t state = 0x9E3779B97F4A7C15ull ^ 2;
        for (auto& row : sample_rows) {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            row = static_cast<long long>(state % static_cast<uint64_t>(n));
        }
    }
    const long long sample_count = static_cast<long long>(sample_rows.size());
    index.codebook_soa.assign(static_cast<size_t>(kPqSubspaces) * kPqSubspaceDimensions * kPqCentroids, 0.f);
    for (int s = 0; s < kPqSubspaces; ++s)
        for (int c = 0; c < kPqCentroids; ++c) {
            const float* x = data.base.row(sample_rows[(static_cast<long long>(c) * 7919 + s * 104729) % sample_count]);
            for (int d = 0; d < kPqSubspaceDimensions; ++d)
                index.codebook_soa[(static_cast<size_t>(s) * kPqSubspaceDimensions + d) * kPqCentroids + c] = x[s * kPqSubspaceDimensions + d];
        }
    const int threads = omp_get_max_threads();
    const size_t accumulator_size = static_cast<size_t>(kPqSubspaces) * kPqCentroids * (kPqSubspaceDimensions + 1);
    std::vector<std::vector<double>> thread_accumulators(threads, std::vector<double>(accumulator_size));
    for (int iteration = 0; iteration < iterations; ++iteration) {
#pragma omp parallel
        {
            std::vector<double>& accumulator = thread_accumulators[omp_get_thread_num()];
            std::fill(accumulator.begin(), accumulator.end(), 0.0);
#pragma omp for schedule(static)
            for (long long i = 0; i < sample_count; ++i) {
                const float* x = data.base.row(sample_rows[i]);
                for (int s = 0; s < kPqSubspaces; ++s) {
                    const float* point = x + s * kPqSubspaceDimensions;
                    const int c = pq_nearest_centroid(index.codebook_soa.data() + static_cast<size_t>(s) * kPqSubspaceDimensions * kPqCentroids, point);
                    double* slot = accumulator.data() + (static_cast<size_t>(s) * kPqCentroids + c) * (kPqSubspaceDimensions + 1);
                    for (int d = 0; d < kPqSubspaceDimensions; ++d) slot[d] += point[d];
                    slot[kPqSubspaceDimensions] += 1.0;
                }
            }
        }
#pragma omp parallel for schedule(static)
        for (int sc = 0; sc < kPqSubspaces * kPqCentroids; ++sc) {
            double sum[kPqSubspaceDimensions + 1] = {};
            for (int t = 0; t < threads; ++t)
                for (int d = 0; d <= kPqSubspaceDimensions; ++d)
                    sum[d] += thread_accumulators[t][static_cast<size_t>(sc) * (kPqSubspaceDimensions + 1) + d];
            if (sum[kPqSubspaceDimensions] == 0) continue;
            const int s = sc / kPqCentroids, c = sc % kPqCentroids;
            for (int d = 0; d < kPqSubspaceDimensions; ++d)
                index.codebook_soa[(static_cast<size_t>(s) * kPqSubspaceDimensions + d) * kPqCentroids + c] =
                    static_cast<float>(sum[d] / sum[kPqSubspaceDimensions]);
        }
    }
    const double training_seconds = milliseconds_since(start) / 1000.0;
    index.codes = static_cast<uint8_t*>(allocate_aligned(static_cast<size_t>(n) * kPqSubspaces));
    index.reconstruction_error = static_cast<float*>(allocate_aligned(static_cast<size_t>(n) * sizeof(float)));
    double error_sum = 0;
#pragma omp parallel for schedule(static) reduction(+ : error_sum)
    for (long long r = 0; r < n; ++r) {
        const float* x = data.base.row(r);
        uint8_t* code = index.codes + static_cast<size_t>(r) * kPqSubspaces;
        double error_squared = 0;
        for (int s = 0; s < kPqSubspaces; ++s) {
            const float* soa = index.codebook_soa.data() + static_cast<size_t>(s) * kPqSubspaceDimensions * kPqCentroids;
            const int c = pq_nearest_centroid(soa, x + s * kPqSubspaceDimensions);
            code[s] = static_cast<uint8_t>(c);
            for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                const double residual = static_cast<double>(x[s * kPqSubspaceDimensions + d]) - soa[d * kPqCentroids + c];
                error_squared += residual * residual;
            }
        }
        const double error = std::sqrt(error_squared);
        index.reconstruction_error[r] = static_cast<float>(error);
        error_sum += error;
    }
    std::printf("PQ32 index: trained on %lld vectors x %d iterations in %.1f s, encoded %lld vectors in %.1f s, mean e_v %.4f\n",
                sample_count, iterations, training_seconds, n, milliseconds_since(start) / 1000.0 - training_seconds, error_sum / n);
}

// ---------------------------------------------------------------- IVF residual PQ (paper-style bound)
// 2^16 coarse centres, 32 B residual codes per vector, per-vector reconstruction error and T = ||r_hat||^2 + 2<c,r_hat>.
// For query vector j: ||q_j - (c + r_hat)||^2 = ||q_j - c||^2 + T - 2 <q_j, r_hat>.
// The lower bound used here is max(0, sqrt(||q_j-(c+r_hat)||^2) - error), with conservative fp16/fp32 slack.
struct IvfPqIndex {
    long long vector_count = 0;
    int nlist = 65536;
    std::vector<float> centers;   // [nlist][128]
    std::vector<int32_t> cid;     // [n]
    std::vector<float> codebook;  // [32][256][4]
    std::vector<uint8_t> codes;   // [n][32]
    std::vector<float> error;     // [n]
    std::vector<float> T;         // [n]
    // best-first arm extras (coarse/group angle bounds + norm-aware bound)
    bool has_groups = false;
    float nmin = 1.0f;
    std::vector<float> coarse_norm2, coarse_norm, coarse_theta;  // [nlist]
    int group_count = 0;
    std::vector<uint8_t> group_codes;            // [G][32]
    std::vector<float> group_codebook;           // [32][256][4]
    std::vector<float> group_unorm, group_theta; // [G]
    std::vector<int32_t> group_vptr, group_vorder;       // group -> member rows CSR
    std::vector<int32_t> cluster_gptr, cluster_gorder;   // coarse cluster -> groups CSR
    std::vector<int32_t> group_cluster;                  // [G] coarse cluster of each group
};

static void load_ivfpq_index(const std::string& directory, IvfPqIndex& index, bool load_groups) {
    auto start = Clock::now();
    index.centers = read_raw<float>(directory + "/coarse16_cent.f32");
    index.cid = read_raw<int32_t>(directory + "/coarse16_cid.i32");
    index.codebook = read_raw<float>(directory + "/res16_32_cb.f32");
    index.codes = read_raw<uint8_t>(directory + "/res16_32_codes.u8");
    index.error = read_raw<float>(directory + "/res16_32_err.f32");
    index.T = read_raw<float>(directory + "/res16_32_T.f32");
    index.vector_count = static_cast<long long>(index.cid.size());
    if (index.centers.size() != static_cast<size_t>(index.nlist) * kDimension ||
        index.codebook.size() != static_cast<size_t>(kPqSubspaces) * kPqCentroids * kPqSubspaceDimensions ||
        index.codes.size() != static_cast<size_t>(index.vector_count) * kPqSubspaces ||
        index.error.size() != static_cast<size_t>(index.vector_count) ||
        index.T.size() != static_cast<size_t>(index.vector_count))
        throw std::runtime_error("IVF-PQ raw artifacts have inconsistent sizes");
    index.coarse_norm2.resize(index.nlist);
    index.coarse_norm.resize(index.nlist);
    for (int c = 0; c < index.nlist; ++c) {
        double norm2 = 0;
        const float* center = index.centers.data() + static_cast<size_t>(c) * kDimension;
        for (int d = 0; d < kDimension; ++d) norm2 += static_cast<double>(center[d]) * center[d];
        index.coarse_norm2[c] = static_cast<float>(norm2);
        index.coarse_norm[c] = static_cast<float>(std::sqrt(norm2));
    }
    if (load_groups) {
        index.group_codes = read_raw<uint8_t>(directory + "/grp8_codes.u8");
        index.group_codebook = read_raw<float>(directory + "/grp8_cb.f32");
        index.group_unorm = read_raw<float>(directory + "/grp8_unorm.f32");
        index.group_theta = read_raw<float>(directory + "/grp8_theta.f32");
        index.group_vptr = read_raw<int32_t>(directory + "/grp8_vptr.i32");
        index.group_vorder = read_raw<int32_t>(directory + "/grp8_vorder.i32");
        index.cluster_gptr = read_raw<int32_t>(directory + "/grp8_gptr.i32");
        index.cluster_gorder = read_raw<int32_t>(directory + "/grp8_gorder.i32");
        index.coarse_theta = read_raw<float>(directory + "/coarse16_theta.f32");
        std::vector<float> nmin_values = read_raw<float>(directory + "/nmin.f32");
        if (nmin_values.size() != 1) throw std::runtime_error("bad nmin.f32");
        index.nmin = nmin_values[0];
        index.group_count = static_cast<int>(index.group_unorm.size());
        const long long n = index.vector_count;
        const int G = index.group_count;
        if (G <= 0 || index.group_codes.size() != static_cast<size_t>(G) * kPqSubspaces ||
            index.group_codebook.size() != static_cast<size_t>(kPqSubspaces) * kPqCentroids * kPqSubspaceDimensions ||
            index.group_theta.size() != static_cast<size_t>(G) || index.group_vptr.size() != static_cast<size_t>(G) + 1 ||
            index.group_vorder.size() != static_cast<size_t>(n) || index.cluster_gptr.size() != static_cast<size_t>(index.nlist) + 1 ||
            index.cluster_gorder.size() != static_cast<size_t>(G) || index.coarse_theta.size() != static_cast<size_t>(index.nlist))
            throw std::runtime_error("IVF-PQ group artifacts have inconsistent sizes");
        index.group_cluster.resize(G);
        for (int c = 0; c < index.nlist; ++c)
            for (int gi = index.cluster_gptr[c]; gi < index.cluster_gptr[c + 1]; ++gi)
                index.group_cluster[index.cluster_gorder[gi]] = c;
        index.has_groups = true;
    }
    std::printf("loaded IVF-PQ index: %lld vectors, %d coarse centres, 32 B residual codes in %.1f s\n",
                index.vector_count, index.nlist, milliseconds_since(start) / 1000.0);
    if (index.has_groups)
        std::printf("loaded IVF-PQ groups: %d groups, coarse theta + group angle metadata (extra ~%.1f MB retained)\n",
                    index.group_count, (static_cast<double>(index.group_codes.size()) + index.group_codebook.size() * sizeof(float) +
                                        (index.group_unorm.size() + index.group_theta.size() + index.coarse_theta.size()) * sizeof(float) +
                                        (index.group_vptr.size() + index.group_vorder.size() + index.cluster_gptr.size() +
                                         index.cluster_gorder.size() + index.group_cluster.size()) * sizeof(int32_t)) / 1e6);
}

// ---------------------------------------------------------------- per-query state and results
struct WorkUnits {  // in 128-dim distance units
    double hnsw = 0, scoring = 0, cluster_bounds = 0, level[kInt8Levels] = {}, exact = 0;
    double total() const {
        double sum = hnsw + scoring + cluster_bounds + exact;
        for (double value : level) sum += value;
        return sum;
    }
};
struct LbsortStatistics {  // ta_pca128_int8_lbsort_m<m> only
    double lb_pass_ms = 0, sample_ms = 0, bucketing_ms = 0, emission_ms = 0, lazy_sort_cpu_ms = 0, extension_ms = 0;
    int extension_streams = 0, extension_passes = 0, emitted_rows = 0;
    double materialized_mean = 0, materialized_max = 0, popped_mean = 0, popped_max = 0, peak_megabytes = 0;
};
struct QueryResult {
    std::vector<std::pair<float, int>> top;  // (score, passage) ascending
    double total_ms = 0, search_ms = 0, ta_scoring_ms = 0, certificate_ms = 0, missed_scoring_ms = 0;
    int final_list_length = 0, stop_row = -1, passages_scored = 0, missed_passages = 0, searches = 0;
    bool ta_stopped = false;
    double radius_shift = 0;
    long long certificate_survivors = 0;
    double certificate_bytes = 0;  // int8 pass: bytes of block data read (level 0 always, deeper levels once per block)
    double clusters_skipped_fraction = 0;
    WorkUnits work;
    LbsortStatistics lbsort;
};

class TopKHeap {  // max-heap of the K smallest scores
    std::priority_queue<std::pair<float, int>> heap_;
    int k_;

   public:
    explicit TopKHeap(int k) : k_(k) {}
    void push(float score, int passage) {
        if (static_cast<int>(heap_.size()) < k_) heap_.push({score, passage});
        else if (score < heap_.top().first) { heap_.pop(); heap_.push({score, passage}); }
    }
    bool full() const { return static_cast<int>(heap_.size()) == k_; }
    float kth() const { return full() ? heap_.top().first : std::numeric_limits<float>::infinity(); }
    std::vector<std::pair<float, int>> sorted() const {
        auto copy = heap_;
        std::vector<std::pair<float, int>> out;
        while (!copy.empty()) { out.push_back(copy.top()); copy.pop(); }
        std::reverse(out.begin(), out.end());
        return out;
    }
};

struct SearchOptions {
    int initial_list = 1024, max_list = 1 << 20, ta_row_batch = 64;
    // ta_pca128_int8_lbsort_m<m>
    int lbsort_cascade_levels = 7;           // LB = max of int8 joint bounds of levels 0..this (0 = level-0 bound only)
    long long lbsort_target = 32768;         // per stream: materialize about this many lowest-LB vectors in the first pass
    int lbsort_sample_stride = 512;          // sample pass reads every this-th block to pick the materialization threshold
    double lbsort_extension_factor = 4.0;    // an extension pass targets this many times the current materialized count
    bool ivfpq_tight_bound = false;          // old IVF pass: reverse triangle term + norm-aware bound
};

class ChamferSearcher {
   public:
    ChamferSearcher(const Dataset& data, hnswlib::HierarchicalNSW<float>* hnsw, const CertificateIndex* certificate,
                    const Int8CertificateIndex* int8_certificate, const Pq32Index* pq32_index,
                    const IvfPqIndex* ivf_index)
        : data_(data), hnsw_(hnsw), certificate_(certificate), int8_certificate_(int8_certificate), pq32_index_(pq32_index),
          ivf_index_(ivf_index),
          scored_stamp_(data.passage_count, 0),
          missed_stamp_(data.passage_count, 0), first_seen_row_(data.passage_count, 0), passage_score_(data.passage_count, 0.f) {}

    void set_int8_index(const int8ivf::Index* index) { int8_index_ = index; }

    QueryResult flat_scan(int query_index, int k) {
        QueryResult result;
        auto start = Clock::now();
        prepare_query(data_, nullptr, query_index, query_);
        std::vector<float>& scores = passage_score_;
#pragma omp parallel for schedule(dynamic, 256)
        for (int p = 0; p < data_.passage_count; ++p)
            scores[p] = chamfer_score(query_, data_.base, data_.base_squared_norms.data(), data_.passage_offsets[p],
                                      data_.passage_offsets[p + 1]);
        TopKHeap heap(k);
        for (int p = 0; p < data_.passage_count; ++p) heap.push(scores[p], p);
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);
        result.passages_scored = data_.passage_count;
        result.work.scoring = static_cast<double>(kQueryVectors) * data_.base.rows;
        return result;
    }

    // Step 1 (hnsw_ta). With certify = true, then step 2 (hnsw_ta_pca64_cascade_m0).
    // certificate_kind: 0 = none (hnsw_ta), 1 = hnsw_ta_pca64_cascade_m0, 2 = hnsw_ta_pca128_int8_cascade_m0.
    QueryResult hnsw_ta(int query_index, int k, const SearchOptions& options, int certificate_kind) {
        const bool certify = certificate_kind != 0;
        QueryResult result;
        auto start = Clock::now();
        ++epoch_;
        prepare_query(data_, certificate_kind == 1 ? certificate_ : nullptr, query_index, query_);
        if (certificate_kind == 2) prepare_query_int8(*int8_certificate_, query_);
        TopKHeap heap(k);
        std::vector<std::vector<std::pair<float, int>>> columns(kQueryVectors);  // (distance, row) ascending
        std::vector<float> radii(kQueryVectors, 0.f);
        int list_length = options.initial_list;
        std::vector<int> batch_passages;
        std::vector<long long> distance_counts(omp_get_max_threads(), 0);
        while (true) {
            auto search_start = Clock::now();
            hnsw_->setEf(list_length);
            ++result.searches;
#pragma omp parallel
            {
                thread_hnsw_distance_count = 0;
#pragma omp for schedule(dynamic, 1)
                for (int j = 0; j < kQueryVectors; ++j) {
                    auto found = hnsw_->searchKnn(query_.vectors[j], list_length);
                    auto& column = columns[j];
                    column.resize(found.size());
                    for (int position = static_cast<int>(found.size()) - 1; position >= 0; --position) {
                        column[position] = {std::sqrt(found.top().first), static_cast<int>(found.top().second)};
                        found.pop();
                    }
                }
                distance_counts[omp_get_thread_num()] = thread_hnsw_distance_count;
            }
            for (auto& count : distance_counts) { result.work.hnsw += count; count = 0; }
            result.search_ms += milliseconds_since(search_start);
            auto scoring_start = Clock::now();
            int rows = list_length;
            for (auto& column : columns) rows = std::min(rows, static_cast<int>(column.size()));
            bool stopped = false;
            for (int row_start = 0; row_start < rows && !stopped; row_start += options.ta_row_batch) {
                const int row_end = std::min(rows, row_start + options.ta_row_batch);
                batch_passages.clear();
                for (int row = row_start; row < row_end; ++row)
                    for (int j = 0; j < kQueryVectors; ++j) {
                        int passage = data_.row_to_passage[columns[j][row].second];
                        if (scored_stamp_[passage] != epoch_) {
                            scored_stamp_[passage] = epoch_;
                            first_seen_row_[passage] = row;
                            batch_passages.push_back(passage);
                        }
                    }
                score_passages(batch_passages, result);
                // Sequential TA over the batch's rows: passages enter the heap at the row they were first seen.
                size_t cursor = 0;
                for (int row = row_start; row < row_end; ++row) {
                    while (cursor < batch_passages.size() && first_seen_row_[batch_passages[cursor]] == row) {
                        heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                        ++cursor;
                    }
                    double threshold = 0;
                    for (int j = 0; j < kQueryVectors; ++j) threshold += columns[j][row].first;
                    threshold /= kQueryVectors;
                    if (heap.full() && heap.kth() <= threshold) {
                        stopped = true;
                        result.stop_row = row;
                        for (int j = 0; j < kQueryVectors; ++j) radii[j] = columns[j][row].first;
                        // Passages scored beyond the stop row (rest of the batch) stay scored and in the heap.
                        for (; cursor < batch_passages.size(); ++cursor)
                            heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                        break;
                    }
                }
            }
            result.ta_scoring_ms += milliseconds_since(scoring_start);
            result.final_list_length = list_length;
            if (stopped) { result.ta_stopped = true; break; }
            if (list_length >= options.max_list || list_length >= data_.base.rows) {
                for (int j = 0; j < kQueryVectors; ++j) radii[j] = columns[j][rows - 1].first;
                result.stop_row = rows - 1;
                break;
            }
            list_length *= 2;
        }
        if (certify) {
            // Radii must satisfy mean_j t_j >= K-th best; if TA did not stop, shift them all up by the deficit.
            double mean_radius = 0;
            for (float r : radii) mean_radius += r;
            mean_radius /= kQueryVectors;
            if (heap.kth() > mean_radius) {
                result.radius_shift = heap.kth() - mean_radius;
                for (float& r : radii) r = std::nextafter(static_cast<float>(r + result.radius_shift), INFINITY);
            }
            auto certificate_start = Clock::now();
            std::vector<int> missed = certificate_kind == 1 ? certificate_pass(radii, result) : int8_certificate_pass(radii, result);
            result.certificate_ms = milliseconds_since(certificate_start);
            auto missed_start = Clock::now();
            for (int passage : missed) scored_stamp_[passage] = epoch_;
            score_passages(missed, result);
            for (int passage : missed) heap.push(passage_score_[passage], passage);
            result.missed_passages = static_cast<int>(missed.size());
            result.missed_scoring_ms = milliseconds_since(missed_start);
        }
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);
        return result;
    }

    // ta_pca128_int8_certificate_m<m>: the SIFT pca64_certificate_m<m> rank-contract emission transplanted as the 32
    // columns of TA (no HNSW, no step 2). Column j emits `list_length` base vectors for q_j such that output i has
    // true rank within m of i and every true rank <= i - m has been emitted. Hence after row r (r + 1 outputs) every
    // unemitted vector has distance >= the (r + 1 - m)-th smallest emitted distance =: t_j(r), and TA stops exactly
    // when K-th best <= mean_j t_j(r). If TA does not stop, list_length doubles and the streams are re-run.
    // Per round and stream (port of PCARankCertificate::emit with use_cutoff + exact cutoff):
    //   U_j = (l + m)-th smallest exact distance among the vectors of q_j's nearest clusters (>= 2 (l + m) vectors),
    //   an upper bound on the true (l + m)-th distance; the int8 cascade pass (all 32 q_j jointly, parallel over
    //   clusters) lists every vector with LB < U_j; emission scores that list lazily in LB order.
    QueryResult ta_certificate_streams(int query_index, int k, const SearchOptions& options, int order_budget_m,
                                       bool exclude_documents = false) {
        const Int8CertificateIndex& index = *int8_certificate_;
        const int clusters = index.cluster_count;
        const long long n = data_.base.rows;
        if (exclude_documents)
            throw std::runtime_error("certificate-node exclusion was built in the mstream binary, not this lbsort binary");
        QueryResult result;
        auto start = Clock::now();
        ++epoch_;
        prepare_query(data_, nullptr, query_index, query_);
        prepare_query_int8(index, query_);
        if (cluster_vector_count_.empty()) {
            cluster_vector_count_.assign(clusters, 0);
            for (int c = 0; c < clusters; ++c)
                for (long long slot = index.cluster_first_block[c] * kLanes; slot < index.cluster_first_block[c + 1] * kLanes; ++slot)
                    if (index.lane_row[slot] >= 0) ++cluster_vector_count_[c];
        }
        // Centroid distances, once per query (reused by every round's prescoring and bound pass).
        auto stream_start = Clock::now();
        cluster_distance_.resize(static_cast<size_t>(clusters) * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int c = 0; c < clusters; ++c) {
            const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
            for (int j = 0; j < kQueryVectors; ++j)
                cluster_distance_[static_cast<size_t>(c) * kQueryVectors + j] = std::sqrt(squared_distance(query_.vectors[j], centroid));
        }
        result.work.cluster_bounds = static_cast<double>(clusters) * kQueryVectors;
        result.search_ms += milliseconds_since(stream_start);

        TopKHeap heap(k);
        std::vector<std::vector<std::pair<float, int>>> columns(kQueryVectors);  // (distance, row) in emission order
        std::vector<std::vector<float>> row_threshold(kQueryVectors);           // t_j(r)
        int list_length = options.initial_list;
        std::vector<int> batch_passages;
        while (true) {
            stream_start = Clock::now();
            ++result.searches;
            const long long needed = std::min<long long>(static_cast<long long>(list_length) + order_budget_m, n);
            // ---- U_j from exact distances of q_j's nearest clusters.
            std::vector<float> cutoff_squared(kQueryVectors);
            double prescored_vectors = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : prescored_vectors)
            for (int j = 0; j < kQueryVectors; ++j) {
                std::vector<std::pair<float, int>> cluster_order(clusters);
                for (int c = 0; c < clusters; ++c) cluster_order[c] = {cluster_distance_[static_cast<size_t>(c) * kQueryVectors + j], c};
                const long long prescore_target = std::min(n, 2 * needed);
                int sorted_clusters = std::min(clusters, static_cast<int>(4 * prescore_target * clusters / n) + 64);
                int taken = 0;
                long long covered = 0;
                while (true) {
                    std::partial_sort(cluster_order.begin() + taken, cluster_order.begin() + sorted_clusters, cluster_order.end());
                    while (taken < sorted_clusters && covered < prescore_target) covered += cluster_vector_count_[cluster_order[taken++].second];
                    if (covered >= prescore_target || sorted_clusters == clusters) break;
                    sorted_clusters = std::min(clusters, sorted_clusters * 4);
                }
                std::vector<float> distances;
                distances.reserve(covered);
                for (int t = 0; t < taken; ++t) {
                    const int c = cluster_order[t].second;
                    for (long long slot = index.cluster_first_block[c] * kLanes; slot < index.cluster_first_block[c + 1] * kLanes; ++slot)
                        if (index.lane_row[slot] >= 0)
                            distances.push_back(squared_distance(query_.vectors[j], data_.base.row(index.lane_row[slot])));
                }
                std::nth_element(distances.begin(), distances.begin() + (needed - 1), distances.end());
                cutoff_squared[j] = distances[needed - 1];
                prescored_vectors += static_cast<double>(distances.size());
            }
            result.work.exact += prescored_vectors;
            // ---- bound pass: every vector with LB < U_j, per stream.
            auto pass_start = Clock::now();
            std::vector<std::vector<std::pair<float, int>>> candidates = int8_stream_bound_pass(cutoff_squared, result);
            result.certificate_ms += milliseconds_since(pass_start);
            // ---- emission, one stream per thread.
            double emission_exact = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : emission_exact)
            for (int j = 0; j < kQueryVectors; ++j)
                emission_exact += emit_stream(j, candidates[j], cutoff_squared[j], order_budget_m,
                                              static_cast<int>(std::min<long long>(list_length, n)), columns[j], row_threshold[j]);
            result.work.exact += emission_exact;
            result.search_ms += milliseconds_since(stream_start);

            // ---- TA over the emitted rows (same as hnsw_ta, threshold t_j(r) instead of the row distance).
            auto scoring_start = Clock::now();
            int rows = list_length;
            for (auto& column : columns) rows = std::min(rows, static_cast<int>(column.size()));
            bool stopped = false;
            for (int row_start = 0; row_start < rows && !stopped; row_start += options.ta_row_batch) {
                const int row_end = std::min(rows, row_start + options.ta_row_batch);
                batch_passages.clear();
                for (int row = row_start; row < row_end; ++row)
                    for (int j = 0; j < kQueryVectors; ++j) {
                        int passage = data_.row_to_passage[columns[j][row].second];
                        if (scored_stamp_[passage] != epoch_) {
                            scored_stamp_[passage] = epoch_;
                            first_seen_row_[passage] = row;
                            batch_passages.push_back(passage);
                        }
                    }
                score_passages(batch_passages, result);
                size_t cursor = 0;
                for (int row = row_start; row < row_end; ++row) {
                    while (cursor < batch_passages.size() && first_seen_row_[batch_passages[cursor]] == row) {
                        heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                        ++cursor;
                    }
                    double threshold = 0;
                    for (int j = 0; j < kQueryVectors; ++j) threshold += row_threshold[j][row];
                    threshold /= kQueryVectors;
                    if (heap.full() && heap.kth() <= threshold) {
                        stopped = true;
                        result.stop_row = row;
                        for (; cursor < batch_passages.size(); ++cursor)
                            heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                        break;
                    }
                }
            }
            result.ta_scoring_ms += milliseconds_since(scoring_start);
            result.final_list_length = list_length;
            if (stopped) { result.ta_stopped = true; break; }
            if (list_length >= n) break;  // every vector emitted: every passage scored, top-K exact
            list_length *= 2;
        }
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);
        return result;
    }

    // Builds the query-to-PQ-centroid distance table for all 32 query vectors. Each entry is
    // ||q_j_subspace - centroid||^2; the per-vector reconstruction distance is a sum of 32 such entries.
    void pq_lookup_table_build() {
        const Pq32Index& index = *pq32_index_;
        pq_lookup_table_.resize(static_cast<size_t>(kPqSubspaces) * kPqCentroids * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int s = 0; s < kPqSubspaces; ++s) {
            const float* soa = index.codebook_soa.data() + static_cast<size_t>(s) * kPqSubspaceDimensions * kPqCentroids;
            for (int c = 0; c < kPqCentroids; ++c) {
                float* entry = pq_lookup_table_.data() + (static_cast<size_t>(s) * kPqCentroids + c) * kQueryVectors;
#pragma omp simd
                for (int j = 0; j < kQueryVectors; ++j) entry[j] = 0.f;
                for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                    const float centroid_coordinate = soa[d * kPqCentroids + c];
                    const float* q = query_.transposed[s * kPqSubspaceDimensions + d];
#pragma omp simd
                    for (int j = 0; j < kQueryVectors; ++j) {
                        const float difference = q[j] - centroid_coordinate;
                        entry[j] += difference * difference;
                    }
                }
            }
        }
    }

    // PQ lower-bound key pass: for each vector v and all 32 query vectors,
    // key_j(v)^2 = (max(0, (| ||q_j - v_hat_v|| - e_v |) * (1-1e-5) - 1e-6))^2.
    // The slack keeps the key a valid lower bound despite float rounding. Sampling writes the keys of every
    // sample_stride-th 16-row block into sample_keys_; otherwise keys in [lower, upper) are materialized per stream.
    void pq_lbsort_bound_pass(const std::vector<int>& streams, const float* upper_squared, const float* lower_squared,
                              long long sample_stride, QueryResult& result) {
        const Pq32Index& index = *pq32_index_;
        const long long n = data_.base.rows;
        const long long row_blocks = (n + kLanes - 1) / kLanes;
        const bool sampling = sample_stride > 0;
        const long long blocks = sampling ? row_blocks / sample_stride : row_blocks;
        const int threads = omp_get_max_threads();
        if (static_cast<int>(thread_materialized_.size()) < threads) thread_materialized_.resize(threads);
        std::vector<long long> thread_vectors(threads, 0);
        const float* lookup_table = pq_lookup_table_.data();
        const __m512 relative_slack = _mm512_set1_ps(1.0f - 1e-5f), absolute_slack = _mm512_set1_ps(1e-6f), zero = _mm512_setzero_ps();
#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
            long long vectors_here = 0;
            auto& materialized = thread_materialized_[thread];
            if (!sampling) {
                materialized.resize(kQueryVectors);
                for (int j : streams) materialized[j].clear();
            }
#pragma omp for schedule(dynamic, sampling ? 8 : 256)
            for (long long b = 0; b < blocks; ++b) {
                const long long block = sampling ? b * sample_stride + sample_stride / 2 : b;
                const long long row_start = block * kLanes;
                if (row_start >= n) continue;
                const long long rows_here = std::min<long long>(kLanes, n - row_start);
                for (long long lane = 0; lane < rows_here; ++lane) {
                    const long long row = row_start + lane;
                    const uint8_t* code = index.codes + static_cast<size_t>(row) * kPqSubspaces;
                    __m512 low[4], high[4];
                    for (int u = 0; u < 4; ++u) {
                        const float* entry = lookup_table + (static_cast<size_t>(u) * kPqCentroids + code[u]) * kQueryVectors;
                        low[u] = _mm512_loadu_ps(entry);
                        high[u] = _mm512_loadu_ps(entry + 16);
                    }
                    for (int s = 4; s < kPqSubspaces; s += 4)
                        for (int u = 0; u < 4; ++u) {
                            const float* entry =
                                lookup_table + (static_cast<size_t>(s + u) * kPqCentroids + code[s + u]) * kQueryVectors;
                            low[u] = _mm512_add_ps(low[u], _mm512_loadu_ps(entry));
                            high[u] = _mm512_add_ps(high[u], _mm512_loadu_ps(entry + 16));
                        }
                    const __m512 sum_low = _mm512_add_ps(_mm512_add_ps(low[0], low[1]), _mm512_add_ps(low[2], low[3]));
                    const __m512 sum_high = _mm512_add_ps(_mm512_add_ps(high[0], high[1]), _mm512_add_ps(high[2], high[3]));
                    const __m512 error = _mm512_set1_ps(index.reconstruction_error[row]);
                    __m512 bound_low = _mm512_abs_ps(_mm512_sub_ps(_mm512_sqrt_ps(sum_low), error));
                    __m512 bound_high = _mm512_abs_ps(_mm512_sub_ps(_mm512_sqrt_ps(sum_high), error));
                    bound_low = _mm512_max_ps(zero, _mm512_fmsub_ps(bound_low, relative_slack, absolute_slack));
                    bound_high = _mm512_max_ps(zero, _mm512_fmsub_ps(bound_high, relative_slack, absolute_slack));
                    const __m512 key_low = _mm512_mul_ps(bound_low, bound_low);
                    const __m512 key_high = _mm512_mul_ps(bound_high, bound_high);
                    alignas(64) float keys[kQueryVectors];
                    _mm512_store_ps(keys, key_low);
                    _mm512_store_ps(keys + 16, key_high);
                    if (sampling) {
                        for (int j = 0; j < kQueryVectors; ++j) sample_keys_[j][b * kLanes + lane] = keys[j];
                    } else {
                        for (int j : streams) {
                            const float key = keys[j];
                            if (key >= lower_squared[j] && key < upper_squared[j])
                                materialized[j].push_back((static_cast<uint64_t>(float_bits(key)) << 32) |
                                                          static_cast<uint32_t>(row));
                        }
                    }
                    ++vectors_here;
                }
            }
            thread_vectors[thread] = vectors_here;
        }
        long long vectors = 0;
        for (long long count : thread_vectors) vectors += count;
        result.work.level[0] += static_cast<double>(vectors) * kQueryVectors * (kPqSubspaces + 2) / kDimension;
    }

    // Prepares the IVF-residual query state: inner-product LUT [subspace][residual-centroid][query-vector]
    // and squared query-to-coarse-centre distances [coarse-centre][query-vector].
    void ivfpq_prepare(QueryResult& result) {
        const IvfPqIndex& index = *ivf_index_;
        ivfpq_lut_.resize(static_cast<size_t>(kPqSubspaces) * kPqCentroids * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int s = 0; s < kPqSubspaces; ++s) {
            for (int c = 0; c < kPqCentroids; ++c) {
                float* entry = ivfpq_lut_.data() + (static_cast<size_t>(s) * kPqCentroids + c) * kQueryVectors;
#pragma omp simd
                for (int j = 0; j < kQueryVectors; ++j) entry[j] = 0.f;
                for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                    const float centroid_coordinate =
                        index.codebook[(static_cast<size_t>(s) * kPqCentroids + c) * kPqSubspaceDimensions + d];
                    const float* q = query_.transposed[s * kPqSubspaceDimensions + d];
#pragma omp simd
                    for (int j = 0; j < kQueryVectors; ++j) entry[j] += centroid_coordinate * q[j];
                }
            }
        }
        ivfpq_center_qc2_.resize(static_cast<size_t>(index.nlist) * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int c = 0; c < index.nlist; ++c) {
            const float* centroid = index.centers.data() + static_cast<size_t>(c) * kDimension;
            for (int j = 0; j < kQueryVectors; ++j)
                ivfpq_center_qc2_[static_cast<size_t>(c) * kQueryVectors + j] = squared_distance(query_.vectors[j], centroid);
        }
        result.work.cluster_bounds += static_cast<double>(index.nlist) * kQueryVectors;
    }

    // IVF residual-PQ key pass. For each vector v assigned to coarse centre c:
    //   d2_j = ||q_j - c||^2 + T_v - 2 <q_j, r_hat_v>
    //   LB_j = max(0, sqrt(max(0, d2_j - margin_d2)) - error_v - margin_error)
    // T_v = ||r_hat||^2 + 2<c, r_hat>; error_v = ||v - (c + r_hat)||. The margins cover fp16 rounding of T/error.
    // Keys are LB_j^2, conservatively slackened, and materialized exactly like the plain-PQ key pass.
    void ivfpq_lbsort_bound_pass(const std::vector<int>& streams, const float* upper_squared, const float* lower_squared,
                                 long long sample_stride, QueryResult& result) {
        const IvfPqIndex& index = *ivf_index_;
        const long long n = data_.base.rows;
        const long long row_blocks = (n + kLanes - 1) / kLanes;
        const bool sampling = sample_stride > 0;
        const long long blocks = sampling ? row_blocks / sample_stride : row_blocks;
        const int threads = omp_get_max_threads();
        if (static_cast<int>(thread_materialized_.size()) < threads) thread_materialized_.resize(threads);
        std::vector<long long> thread_vectors(threads, 0);
        const float* lut = ivfpq_lut_.data();
        const float* qc2_table = ivfpq_center_qc2_.data();
        const __m512 zero = _mm512_setzero_ps(), two = _mm512_set1_ps(2.0f);
        const __m512 rel = _mm512_set1_ps(1.0f / 1024.0f), abs_margin = _mm512_set1_ps(1e-4f);
#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
            long long vectors_here = 0;
            auto& materialized = thread_materialized_[thread];
            if (!sampling) {
                materialized.resize(kQueryVectors);
                for (int j : streams) materialized[j].clear();
            }
#pragma omp for schedule(dynamic, sampling ? 8 : 256)
            for (long long b = 0; b < blocks; ++b) {
                const long long block = sampling ? b * sample_stride + sample_stride / 2 : b;
                const long long row_start = block * kLanes;
                if (row_start >= n) continue;
                const long long rows_here = std::min<long long>(kLanes, n - row_start);
                for (long long lane = 0; lane < rows_here; ++lane) {
                    const long long row = row_start + lane;
                    const uint8_t* code = index.codes.data() + static_cast<size_t>(row) * kPqSubspaces;
                    __m512 low[4], high[4];
                    for (int u = 0; u < 4; ++u) {
                        const float* entry = lut + (static_cast<size_t>(u) * kPqCentroids + code[u]) * kQueryVectors;
                        low[u] = _mm512_loadu_ps(entry);
                        high[u] = _mm512_loadu_ps(entry + 16);
                    }
                    for (int s = 4; s < kPqSubspaces; s += 4)
                        for (int u = 0; u < 4; ++u) {
                            const float* entry =
                                lut + (static_cast<size_t>(s + u) * kPqCentroids + code[s + u]) * kQueryVectors;
                            low[u] = _mm512_add_ps(low[u], _mm512_loadu_ps(entry));
                            high[u] = _mm512_add_ps(high[u], _mm512_loadu_ps(entry + 16));
                        }
                    const __m512 acc_low = _mm512_add_ps(_mm512_add_ps(low[0], low[1]), _mm512_add_ps(low[2], low[3]));
                    const __m512 acc_high = _mm512_add_ps(_mm512_add_ps(high[0], high[1]), _mm512_add_ps(high[2], high[3]));
                    const int c = index.cid[row];
                    const float* qc2 = qc2_table + static_cast<size_t>(c) * kQueryVectors;
                    const float TS = index.T[row], ES = index.error[row];
                    const float inv1024 = 1.0f / 1024.0f;
                    const float marginT_s = std::fabs(TS) * inv1024 + 1e-4f;
                    const float marginE_s = std::fabs(ES) * inv1024 + 1e-4f;
                    const float Elo_s = std::max(0.0f, ES - marginE_s);
                    const float Ehi_s = ES + marginE_s;
                    const __m512 T = _mm512_set1_ps(TS);
                    const __m512 error = _mm512_set1_ps(ES);
                    const __m512 qc2_low = _mm512_loadu_ps(qc2);
                    const __m512 qc2_high = _mm512_loadu_ps(qc2 + 16);
                    const __m512 d2_low_raw = _mm512_sub_ps(_mm512_add_ps(qc2_low, T), _mm512_mul_ps(two, acc_low));
                    const __m512 d2_high_raw = _mm512_sub_ps(_mm512_add_ps(qc2_high, T), _mm512_mul_ps(two, acc_high));
                    const __m512 margin_d2 = _mm512_add_ps(_mm512_mul_ps(_mm512_abs_ps(T), rel), abs_margin);
                    const __m512 err_high = _mm512_add_ps(error, _mm512_add_ps(_mm512_mul_ps(_mm512_abs_ps(error), rel), abs_margin));
                    __m512 bound_low = _mm512_max_ps(
                        zero, _mm512_sub_ps(_mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_sub_ps(d2_low_raw, margin_d2))), err_high));
                    __m512 bound_high = _mm512_max_ps(
                        zero, _mm512_sub_ps(_mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_sub_ps(d2_high_raw, margin_d2))), err_high));
                    if (ivfpq_tight_bound_) {
                        // Paper reverse-triangle term.
                        const __m512 err_low = _mm512_set1_ps(Elo_s);
                        const __m512 rev_low = _mm512_max_ps(
                            zero, _mm512_sub_ps(err_low, _mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_add_ps(d2_low_raw, margin_d2)))));
                        const __m512 rev_high = _mm512_max_ps(
                            zero, _mm512_sub_ps(err_low, _mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_add_ps(d2_high_raw, margin_d2)))));
                        bound_low = _mm512_max_ps(bound_low, rev_low);
                        bound_high = _mm512_max_ps(bound_high, rev_high);
                        // Norm-aware bound: use ||v||^2 and T/err intervals to pin the error projection along v_hat.
                        const float C2 = index.coarse_norm2[c];
                        const float V2 = data_.base_squared_norms[row];
                        const float Tlo = TS - marginT_s, Thi = TS + marginT_s;
                        if (C2 + Thi > 1e-12f) {
                            const float t_lo = std::sqrt(std::max(1e-12f, C2 + Tlo));
                            const float t_hi = std::sqrt(std::max(1e-12f, C2 + Thi));
                            const float h_lo = 0.5f * (V2 - C2 - Thi - Ehi_s * Ehi_s);
                            const float h_hi = 0.5f * (V2 - C2 - Tlo - Elo_s * Elo_s);
                            const float c0 = h_lo / t_lo, c1 = h_lo / t_hi, c2v = h_hi / t_lo, c3v = h_hi / t_hi;
                            const float cmin = std::min(std::min(c0, c1), std::min(c2v, c3v));
                            const float cmax = std::max(std::max(c0, c1), std::max(c2v, c3v));
                            const float min_c_abs =
                                (cmin <= 0.0f && cmax >= 0.0f) ? 0.0f : std::min(std::fabs(cmin), std::fabs(cmax));
                            const float eperp_max = std::sqrt(std::max(0.0f, Ehi_s * Ehi_s - min_c_abs * min_c_abs));
                            const __m512 qn2_low = _mm512_loadu_ps(query_.squared_norm);
                            const __m512 qn2_high = _mm512_loadu_ps(query_.squared_norm + 16);
                            const __m512 inv_tlo = _mm512_set1_ps(1.0f / t_lo);
                            const __m512 inv_thi = _mm512_set1_ps(1.0f / t_hi);
                            const __m512 C2v = _mm512_set1_ps(C2), V2v = _mm512_set1_ps(V2);
                            const __m512 half = _mm512_set1_ps(0.5f), cminv = _mm512_set1_ps(cmin), cmaxv = _mm512_set1_ps(cmax);
                            const __m512 epv = _mm512_set1_ps(eperp_max), safety = _mm512_set1_ps(2e-4f);
                            auto tighten = [&](const __m512 acc, const __m512 qc2v, const __m512 qn2v, __m512 bound) -> __m512 {
                                const __m512 g = _mm512_add_ps(
                                    _mm512_mul_ps(half, _mm512_sub_ps(_mm512_add_ps(qn2v, C2v), qc2v)), acc);
                                const __m512 qp0 = _mm512_mul_ps(g, inv_tlo), qp1 = _mm512_mul_ps(g, inv_thi);
                                const __m512 qpmin = _mm512_min_ps(qp0, qp1), qpmax = _mm512_max_ps(qp0, qp1);
                                const __m512 ceq = _mm512_max_ps(
                                    _mm512_max_ps(_mm512_mul_ps(cminv, qpmin), _mm512_mul_ps(cminv, qpmax)),
                                    _mm512_max_ps(_mm512_mul_ps(cmaxv, qpmin), _mm512_mul_ps(cmaxv, qpmax)));
                                __m512 min_qp2 = _mm512_min_ps(_mm512_mul_ps(qpmin, qpmin), _mm512_mul_ps(qpmax, qpmax));
                                const __mmask16 cross =
                                    _mm512_cmp_ps_mask(qpmin, zero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(qpmax, zero, _CMP_GE_OQ);
                                min_qp2 = _mm512_mask_mov_ps(min_qp2, cross, zero);
                                const __m512 qperp =
                                    _mm512_sqrt_ps(_mm512_max_ps(zero, _mm512_sub_ps(qn2v, min_qp2)));
                                const __m512 qe = _mm512_add_ps(ceq, _mm512_add_ps(_mm512_mul_ps(qperp, epv), safety));
                                const __m512 lb2 = _mm512_sub_ps(
                                    _mm512_add_ps(qn2v, V2v), _mm512_mul_ps(two, _mm512_add_ps(g, qe)));
                                const __m512 lb_new = _mm512_sqrt_ps(_mm512_max_ps(zero, lb2));
                                return _mm512_max_ps(bound, lb_new);
                            };
                            bound_low = tighten(acc_low, qc2_low, qn2_low, bound_low);
                            bound_high = tighten(acc_high, qc2_high, qn2_high, bound_high);
                        }
                    }
                    const __m512 key_low = _mm512_mul_ps(bound_low, bound_low);
                    const __m512 key_high = _mm512_mul_ps(bound_high, bound_high);
                    alignas(64) float keys[kQueryVectors];
                    _mm512_store_ps(keys, key_low);
                    _mm512_store_ps(keys + 16, key_high);
                    if (sampling) {
                        for (int j = 0; j < kQueryVectors; ++j) sample_keys_[j][b * kLanes + lane] = keys[j];
                    } else {
                        for (int j : streams) {
                            const float key = keys[j];
                            if (key >= lower_squared[j] && key < upper_squared[j])
                                materialized[j].push_back((static_cast<uint64_t>(float_bits(key)) << 32) |
                                                          static_cast<uint32_t>(row));
                        }
                    }
                    ++vectors_here;
                }
            }
            thread_vectors[thread] = vectors_here;
        }
        long long vectors = 0;
        for (long long count : thread_vectors) vectors += count;
        result.work.level[0] += static_cast<double>(vectors) * kQueryVectors * (kPqSubspaces + 4) / kDimension;
    }

    // Int8-decoded residual-vector bound pass (bound_mode 3).
    // Vectors x = quant(v_hat) live in a blocked VNNI layout; the selected int8 bound (2 = norm-aware,
    // 3 = Cauchy only, 4 = max(Cauchy, plain)) is computed for 16 rows x 32 query streams per block by
    // int8ivf::for_block_keys<mode>. Sampling writes key^2 into
    // sample_keys_; the materialisation pass appends (float_bits(key^2), row) entries with lower <= key^2 < upper.
    void int8_ivfpq_lbsort_bound_pass(const std::vector<int>& streams, const float* upper_squared, const float* lower_squared,
                                      long long sample_stride, QueryResult& result) {
        if (sample_stride == 0 && int8_kernel_mode_ == 3 && static_cast<int>(streams.size()) < kQueryVectors) {
            int8_ivfpq_lbsort_bound_pass_active_k3(streams, upper_squared, lower_squared, result);
            return;
        }
        const int8ivf::Index& index = *int8_index_;
        const long long n = data_.base.rows;
        const long long row_blocks = (n + kLanes - 1) / kLanes;
        const bool sampling = sample_stride > 0;
        const long long blocks = sampling ? row_blocks / sample_stride : row_blocks;
        const int threads = omp_get_max_threads();
        if (static_cast<int>(thread_materialized_.size()) < threads) thread_materialized_.resize(threads);
        std::vector<long long> thread_vectors(threads, 0);
        const float* v2 = data_.base_squared_norms.data();
        bool active[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) active[j] = false;
        for (int j : streams) active[j] = true;
        const long long base_hint = (lbsort_target_ + threads - 1) / threads;
        const size_t per_thread_hint = static_cast<size_t>(
            std::max<long long>(256, base_hint + std::max<long long>(128, base_hint / 16)));
        if (!sampling) {
            for (int t = 0; t < threads; ++t) {
                auto& mat = thread_materialized_[t];
                if (static_cast<int>(mat.size()) < kQueryVectors) mat.resize(kQueryVectors);
                for (int j : streams) {
                    auto& vec = mat[j];
                    if (vec.size() < per_thread_hint) vec.resize(per_thread_hint);
                }
            }
        }
#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
            long long vectors_here = 0;
            auto& materialized = thread_materialized_[thread];
            size_t counts[kQueryVectors] = {};
            if (!sampling) {
                if (static_cast<int>(materialized.size()) < kQueryVectors) materialized.resize(kQueryVectors);
                for (int j : streams) counts[j] = 0;
            }
#pragma omp for schedule(static)
            for (long long b = 0; b < blocks; ++b) {
                const long long block = sampling ? b * sample_stride + sample_stride / 2 : b;
                const long long row0 = block * kLanes;
                if (row0 >= n) continue;
                const long long rows_here = std::min<long long>(kLanes, n - row0);
                const __mmask16 valid =
                    rows_here == kLanes ? static_cast<__mmask16>(0xFFFFu) : static_cast<__mmask16>((1u << rows_here) - 1u);
                auto emit = [&](int j, __m512 key) {
                    if (!active[j]) return;
                    if (sampling) {
                        _mm512_storeu_ps(sample_keys_[j].data() + static_cast<size_t>(b) * kLanes, key);
                        return;
                    }
                    const __m512 vlo = _mm512_set1_ps(lower_squared[j]);
                    const __m512 vhi = _mm512_set1_ps(upper_squared[j]);
                    __mmask16 mask =
                        _mm512_cmp_ps_mask(key, vlo, _CMP_GE_OQ) & _mm512_cmp_ps_mask(key, vhi, _CMP_LT_OQ) & valid;
                    if (mask) {
                        const size_t pop = static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(mask)));
                        auto& vec = materialized[j];
                        size_t c = counts[j];
                        if (c + pop > vec.size()) vec.resize(std::max(c + pop + 512, vec.size() * 2));
                        const __m512i keybits = _mm512_castps_si512(key);
                        const __m512i rows32 =
                            _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(row0)), _mm512_load_si512(kLaneRows));
                        const __m512i pairs_lo =
                            _mm512_permutex2var_epi32(rows32, _mm512_load_si512(kPairIdxLo), keybits);
                        const __m512i pairs_hi =
                            _mm512_permutex2var_epi32(rows32, _mm512_load_si512(kPairIdxHi), keybits);
                        uint64_t* dst = vec.data() + c;
                        const __mmask8 mlo = static_cast<__mmask8>(mask & 0xFF);
                        const __mmask8 mhi = static_cast<__mmask8>((mask >> 8) & 0xFF);
                        _mm512_mask_compressstoreu_epi64(dst, mlo, pairs_lo);
                        _mm512_mask_compressstoreu_epi64(
                            dst + __builtin_popcount(static_cast<unsigned>(mlo)), mhi, pairs_hi);
                        counts[j] = c + pop;
                    }
                };
                if (int8_kernel_mode_ == 4)
                    int8ivf::for_block_keys<4>(index, int8_query_, block, v2, emit);
                else if (int8_kernel_mode_ == 3)
                    int8ivf::for_block_keys<3>(index, int8_query_, block, v2, emit);
                else
                    int8ivf::for_block_keys<2>(index, int8_query_, block, v2, emit);
                vectors_here += rows_here;
            }
            if (!sampling)
                for (int j : streams) materialized[j].resize(counts[j]);
            thread_vectors[thread] = vectors_here;
        }
        long long vectors = 0;
        for (long long count : thread_vectors) vectors += count;
        result.work.level[0] += static_cast<double>(vectors) * kQueryVectors * (kPqSubspaces + 4) / kDimension;
    }

    // Active-stream extension pass: only the requested streams are evaluated in the VNNI dot loop
    // and the bound loop; work accounting is kept identical to the full pass.
    void int8_ivfpq_lbsort_bound_pass_active_k3(const std::vector<int>& streams, const float* upper_squared,
                                                const float* lower_squared, QueryResult& result) {
        const int8ivf::Index& index = *int8_index_;
        const long long n = data_.base.rows;
        const long long row_blocks = (n + kLanes - 1) / kLanes;
        const int threads = omp_get_max_threads();
        if (static_cast<int>(thread_materialized_.size()) < threads) thread_materialized_.resize(threads);
        std::vector<long long> thread_vectors(threads, 0);
        const float* v2 = data_.base_squared_norms.data();
        uint32_t active_mask = 0;
        for (int j : streams) active_mask |= (1u << j);
#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
            long long vectors_here = 0;
            auto& materialized = thread_materialized_[thread];
            if (static_cast<int>(materialized.size()) < kQueryVectors) materialized.resize(kQueryVectors);
            for (int j : streams) materialized[j].clear();
#pragma omp for schedule(static)
            for (long long block = 0; block < row_blocks; ++block) {
                const long long row0 = block * kLanes;
                if (row0 >= n) continue;
                const long long rows_here = std::min<long long>(kLanes, n - row0);
                const __mmask16 valid =
                    rows_here == kLanes ? static_cast<__mmask16>(0xFFFFu) : static_cast<__mmask16>((1u << rows_here) - 1u);
                auto emit = [&](int j, __m512 key) {
                    const __m512 vlo = _mm512_set1_ps(lower_squared[j]);
                    const __m512 vhi = _mm512_set1_ps(upper_squared[j]);
                    __mmask16 mask =
                        _mm512_cmp_ps_mask(key, vlo, _CMP_GE_OQ) & _mm512_cmp_ps_mask(key, vhi, _CMP_LT_OQ) & valid;
                    if (mask) {
                        alignas(64) float kbuf[kLanes];
                        _mm512_store_ps(kbuf, key);
                        auto& vec = materialized[j];
                        while (mask) {
                            const int lane = __builtin_ctz(static_cast<unsigned>(mask));
                            mask = static_cast<__mmask16>(mask & (mask - 1));
                            const uint32_t bits = float_bits(kbuf[lane]);
                            vec.push_back((static_cast<uint64_t>(bits) << 32) | static_cast<uint32_t>(row0 + lane));
                        }
                    }
                };
                int8ivf::for_block_keys_active_k3(index, int8_query_, block, v2, active_mask, emit);
                vectors_here += rows_here;
            }
            thread_vectors[thread] = vectors_here;
        }
        long long vectors = 0;
        for (long long count : thread_vectors) vectors += count;
        result.work.level[0] += static_cast<double>(vectors) * kQueryVectors * (kPqSubspaces + 4) / kDimension;
    }

    // ta_pca128_int8_lbsort_m<m> / ta_pq32_lbsort_m<m> / ta_ivfpq_lbsort_m<m>: incremental rank-contract streams.
    // Stream j orders every base vector x by key_j(x) = max_{l <= L} LB_l(q_j, x), the int8 joint PCA bounds of levels 0..L
    // (L = --lbsort-levels; LB_l = max(0, sqrt(S_l (1 - 1e-4) - 1e-6) - e_l), S_l = ||prefix_l(q) - prefix_l(x~)||^2 +
    // (beta_l(q) - beta_l(x))^2, a lower bound on ||q - x||), and emits lowest-first under the rank contract with budget m
    // (same emission rule as emit_stream). Only vectors with key_j^2 < T_j^2 are materialized: one pass over the int8 block
    // data with all threads, T_j chosen from a 1/S block sample so that about --lbsort-target vectors qualify. Materialized
    // entries are MSD-bucketed by the float bits of key^2; a bucket is sorted only when emission reaches it. A count
    // "unscored vectors with key^2 <= v" with v >= T_j^2 is unknown; when a stream has scored every materialized vector and
    // still needs such a count, it blocks and an extension pass materializes the band T_j^2 <= key^2 < T_j'^2.
    // TA: all streams advance by ta_row_batch rows (in parallel), then TA consumes those rows: newly reached passages are
    // scored; t_j(r) = (r + 1 - m)-th smallest of the first r + 1 emitted distances (0 if r + 1 <= m); TA stops at the first
    // row r with K-th best <= mean_j t_j(r). Exact for any m: unemitted vectors of stream j have true rank > r + 1 - m.
    QueryResult ta_lbsort_streams(int query_index, int k, const SearchOptions& options, int order_budget_m,
                                  bool exclude_documents = false, int bound_mode = 0,
                                  const std::string& variant = std::string()) {
        const long long n = data_.base.rows;
        if (exclude_documents && order_budget_m != 0)
            throw std::runtime_error("document-node exclusion is implemented for m=0 only");
        if (bound_mode == 1 && !pq32_index_) throw std::runtime_error("PQ32 index not built");
        if (bound_mode == 2 && !ivf_index_) throw std::runtime_error("IVF-PQ index not built");
        if (bound_mode >= 3 && !int8_index_) throw std::runtime_error("int8 IVF-PQ index not built");
        if (bound_mode == 0 && !int8_certificate_) throw std::runtime_error("int8 certificate index not built");
        QueryResult result;
        LbsortStatistics& statistics = result.lbsort;
        auto start = Clock::now();
        ++epoch_;
        prepare_query(data_, nullptr, query_index, query_);
        lbsort_bound_mode_ = bound_mode;
        ivfpq_tight_bound_ = options.ivfpq_tight_bound;
        if (bound_mode == 2)
            ivfpq_prepare(result);
        else if (bound_mode >= 3) {
            int8ivf::quantize_query(&query_.vectors[0][0], int8_query_);
            int8_kernel_mode_ = bound_mode == 4 ? 4 : (bound_mode == 5 ? 3 : 2);
        }
        else if (bound_mode == 1)
            pq_lookup_table_build();
        else
            prepare_query_int8(*int8_certificate_, query_);
        if (exclude_documents) {
            const size_t entries = static_cast<size_t>(kQueryVectors) * data_.passage_count;
            if (stream_doc_seen_.size() < entries) stream_doc_seen_.assign(entries, 0);
            ++stream_doc_token_;
            if (stream_doc_token_ == 0) {
                std::fill(stream_doc_seen_.begin(), stream_doc_seen_.end(), 0);
                stream_doc_token_ = 1;
            }
#ifdef R9_PASSAGE_PRUNE
            if (passage_best_.size() < entries) passage_best_.assign(entries, -1.0f);
            else std::fill(passage_best_.begin(), passage_best_.begin() + entries, -1.0f);
#endif
        }
        lbsort_cascade_levels_ = std::max(0, std::min(kInt8Levels - 1, options.lbsort_cascade_levels));
        lbsort_sample_stride_ = std::max(1, options.lbsort_sample_stride);
        lbsort_target_ = options.lbsort_target;
        bucket_bits_ = 16;
        bucket_div_ = 4;
        emit_batch_ = 0;
        int kernel_mode_override = -1;
        for (size_t p = 0; p < variant.size();) {
            const char key = variant[p++];
            size_t q = p;
            while (q < variant.size() && variant[q] >= '0' && variant[q] <= '9') ++q;
            if (q == p) throw std::runtime_error("bad variant tag " + variant);
            const int value = std::stoi(variant.substr(p, q - p));
            p = q;
            if (key == 'b') bucket_bits_ = value;
            else if (key == 'd') bucket_div_ = value;
            else if (key == 'e') emit_batch_ = value;
            else if (key == 'k') kernel_mode_override = value;
            else throw std::runtime_error("unknown variant key in " + variant);
        }
        bucket_bits_ = std::max(10, std::min(22, bucket_bits_));
        bucket_div_ = std::max(1, bucket_div_);
        emit_batch_ = std::max(0, std::min(64, emit_batch_));
        if (kernel_mode_override >= 0) {
            if (bound_mode < 3 || kernel_mode_override > 4)
                throw std::runtime_error("k<mode> requires an int8 bound mode and mode in 0..4");
            int8_kernel_mode_ = kernel_mode_override;
        }
        std::vector<int> all_streams(kQueryVectors);
        std::iota(all_streams.begin(), all_streams.end(), 0);

        // ---- sample pass: key^2 of every lane of every S-th block, per stream; T_j from it.
        auto phase_start = Clock::now();
        alignas(64) float upper_squared[kQueryVectors], lower_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) { upper_squared[j] = INFINITY; lower_squared[j] = 0; }
        const long long block_count = bound_mode == 0 ? int8_certificate_->block_count : (n + kLanes - 1) / kLanes;
        const long long sample_blocks = block_count / lbsort_sample_stride_;
        sample_keys_.resize(kQueryVectors);
        for (auto& keys : sample_keys_) keys.resize(sample_blocks * kLanes);
        if (bound_mode == 2)
            ivfpq_lbsort_bound_pass(all_streams, upper_squared, lower_squared, lbsort_sample_stride_, result);
        else if (bound_mode >= 3)
            int8_ivfpq_lbsort_bound_pass(all_streams, upper_squared, lower_squared, lbsort_sample_stride_, result);
        else if (bound_mode == 1)
            pq_lbsort_bound_pass(all_streams, upper_squared, lower_squared, lbsort_sample_stride_, result);
        else
            lbsort_bound_pass(all_streams, upper_squared, lower_squared, lbsort_sample_stride_, result);
#pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < kQueryVectors; ++j) upper_squared[j] = threshold_from_sample(j, static_cast<double>(options.lbsort_target));
        statistics.sample_ms = milliseconds_since(phase_start);

        // ---- LB pass: materialize every vector with key^2 < T_j^2; then bucket per stream.
        phase_start = Clock::now();
        if (bound_mode == 2)
            ivfpq_lbsort_bound_pass(all_streams, upper_squared, lower_squared, 0, result);
        else if (bound_mode >= 3)
            int8_ivfpq_lbsort_bound_pass(all_streams, upper_squared, lower_squared, 0, result);
        else if (bound_mode == 1)
            pq_lbsort_bound_pass(all_streams, upper_squared, lower_squared, 0, result);
        else
            lbsort_bound_pass(all_streams, upper_squared, lower_squared, 0, result);
        statistics.lb_pass_ms = milliseconds_since(phase_start);
        phase_start = Clock::now();
        streams_.resize(kQueryVectors);
#pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < kQueryVectors; ++j) {
            streams_[j].reset();
            append_segment(j, lower_squared[j], upper_squared[j]);
        }
        statistics.bucketing_ms = milliseconds_since(phase_start);

        // ---- incremental emission + TA.
#ifdef R9_PARALLEL_EMIT
        emit_prev_consumed_.assign(kQueryVectors, 0);
#endif
        TopKHeap heap(k);
        std::vector<int> batch_passages;
        int rows_ready = 0;
        while (true) {
            const long long row_limit = exclude_documents ? data_.passage_count : n;
            const int target_rows = static_cast<int>(std::min<long long>(rows_ready + options.ta_row_batch, row_limit));
            if (target_rows <= rows_ready) break;  // every vector emitted by every stream: every passage scored
            auto emission_start = Clock::now();
            const double extension_ms_before = statistics.extension_ms;
#ifdef R9_PARALLEL_EMIT
            if (exclude_documents && order_budget_m == 0 && omp_get_max_threads() >= 32) {
                emit_batch_parallel_m0(target_rows, options, result);
            } else
#endif
            {
            std::vector<int> pending = all_streams;
            while (!pending.empty()) {
                std::vector<char> blocked(kQueryVectors, 0);
#pragma omp parallel for schedule(dynamic, 1)
                for (int p = 0; p < static_cast<int>(pending.size()); ++p)
                    blocked[pending[p]] = emit_lbsort_rows(pending[p], target_rows, order_budget_m, exclude_documents) ? 1 : 0;
                std::vector<int> still_blocked;
                for (int j : pending)
                    if (blocked[j]) still_blocked.push_back(j);
                if (!still_blocked.empty()) {
                    // One extension pass also serves every stream that has scored at least half of its materialized vectors
                    // (it would likely block soon), so the number of full passes stays small.
                    std::vector<int> extend = still_blocked;
                    for (int j = 0; j < kQueryVectors; ++j)
                        if (!blocked[j] && std::isfinite(streams_[j].complete_squared) && 2 * streams_[j].scored_pointer >= streams_[j].materialized) {
                            streams_[j].needed_squared = 0;
                            extend.push_back(j);
                        }
                    std::sort(extend.begin(), extend.end());
                    extend_lbsort_streams(extend, options, result);
                }
                pending.swap(still_blocked);
            }
            }
            statistics.emission_ms += milliseconds_since(emission_start) - (statistics.extension_ms - extension_ms_before);
            ++result.searches;

            auto scoring_start = Clock::now();
            batch_passages.clear();
            for (int row = rows_ready; row < target_rows; ++row)
                for (int j = 0; j < kQueryVectors; ++j) {
                    const int passage = data_.row_to_passage[streams_[j].column[row].second];
                    if (scored_stamp_[passage] != epoch_) {
                        scored_stamp_[passage] = epoch_;
                        first_seen_row_[passage] = row;
                        batch_passages.push_back(passage);
                    }
                }
            score_passages(batch_passages, result);
            bool stopped = false;
            size_t cursor = 0;
            for (int row = rows_ready; row < target_rows; ++row) {
                while (cursor < batch_passages.size() && first_seen_row_[batch_passages[cursor]] == row) {
                    heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                    ++cursor;
                }
                double threshold = 0;
                for (int j = 0; j < kQueryVectors; ++j) threshold += streams_[j].threshold[row];
                threshold /= kQueryVectors;
                if (heap.full() && heap.kth() <= threshold) {
                    stopped = true;
                    result.stop_row = row;
                    for (; cursor < batch_passages.size(); ++cursor) heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                    break;
                }
            }
            result.ta_scoring_ms += milliseconds_since(scoring_start);
            rows_ready = target_rows;
            if (stopped) { result.ta_stopped = true; break; }
        }
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);

        // ---- statistics
        statistics.emitted_rows = rows_ready;
        result.final_list_length = rows_ready;
        double peak_bytes = 0;
        for (auto& keys : sample_keys_) peak_bytes += keys.capacity() * sizeof(float);
        for (auto& per_thread : thread_materialized_)
            for (auto& entries : per_thread) peak_bytes += entries.capacity() * sizeof(uint64_t);
        for (int j = 0; j < kQueryVectors; ++j) {
            LbsortStream& stream = streams_[j];
            statistics.materialized_mean += static_cast<double>(stream.materialized) / kQueryVectors;
            statistics.materialized_max = std::max(statistics.materialized_max, static_cast<double>(stream.materialized));
            statistics.popped_mean += static_cast<double>(stream.scored_pointer) / kQueryVectors;
            statistics.popped_max = std::max(statistics.popped_max, static_cast<double>(stream.scored_pointer));
            statistics.lazy_sort_cpu_ms += stream.lazy_sort_ms;
            result.work.exact += static_cast<double>(stream.exact_computed);
            result.certificate_survivors += stream.materialized;
            for (int s = 0; s < stream.segment_count; ++s) {
                const LbsortSegment& segment = stream.segments[s];
                peak_bytes += segment.entries.capacity() * sizeof(uint64_t) + segment.bucket_start.capacity() * sizeof(uint32_t) +
                              segment.bucket_sorted.capacity();
            }
            peak_bytes += stream.scratch.capacity() * sizeof(uint32_t) + stream.emitted_sorted.capacity() * sizeof(Scored) * 2 +
                          stream.column.capacity() * sizeof(std::pair<float, int>) + stream.threshold.capacity() * sizeof(float);
        }
        statistics.peak_megabytes = peak_bytes / (1 << 20);
        result.certificate_ms = statistics.lb_pass_ms + statistics.extension_ms;
        result.search_ms = statistics.sample_ms + statistics.lb_pass_ms + statistics.bucketing_ms + statistics.emission_ms + statistics.extension_ms;
        return result;
    }

    // Exact iterative rank-contract arm with:
    //   * coarse-cluster and tiny-group angle bounds used as hierarchical prefilter/bounds,
    //   * per-vector residual-PQ bounds with reverse triangle term + norm-aware tightening,
    //   * lazy best-first materialisation: groups are expanded in angle-bound bins on demand,
    //     then their vectors in residual-bound order (no global materialisation/bucketing pass).
    // m = 0 only; each stream emits one row per passage (the closest node of that passage).
    QueryResult ta_ivfpq_bestfirst_streams(int query_index, int k, const SearchOptions& options) {
        if (!ivf_index_ || !ivf_index_->has_groups) throw std::runtime_error("IVF-PQ group metadata not loaded");
        QueryResult result;
        LbsortStatistics& statistics = result.lbsort;
        auto start = Clock::now();
        ++epoch_;
        prepare_query(data_, nullptr, query_index, query_);
        const size_t seen_entries = static_cast<size_t>(kQueryVectors) * data_.passage_count;
        if (stream_doc_seen_.size() < seen_entries) stream_doc_seen_.assign(seen_entries, 0);
        ++stream_doc_token_;
        if (stream_doc_token_ == 0) {
            std::fill(stream_doc_seen_.begin(), stream_doc_seen_.end(), 0);
            stream_doc_token_ = 1;
        }
        auto prep_start = Clock::now();
        ivfpq_prepare_bestfirst(result);
        statistics.lb_pass_ms = milliseconds_since(prep_start);

        bf_streams_.resize(kQueryVectors);
        for (int j = 0; j < kQueryVectors; ++j) bf_streams_[j].reset();

        TopKHeap heap(k);
        std::vector<int> batch_passages;
        int rows_ready = 0;
        while (true) {
            const int target_rows = static_cast<int>(std::min<long long>(rows_ready + options.ta_row_batch, data_.passage_count));
            if (target_rows <= rows_ready) break;
            auto emission_start = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
            for (int j = 0; j < kQueryVectors; ++j) bf_emit_rows(j, target_rows);
            statistics.emission_ms += milliseconds_since(emission_start);
            ++result.searches;

            auto scoring_start = Clock::now();
            batch_passages.clear();
            for (int row = rows_ready; row < target_rows; ++row)
                for (int j = 0; j < kQueryVectors; ++j) {
                    const int passage = data_.row_to_passage[bf_streams_[j].column[row].second];
                    if (scored_stamp_[passage] != epoch_) {
                        scored_stamp_[passage] = epoch_;
                        first_seen_row_[passage] = row;
                        batch_passages.push_back(passage);
                    }
                }
            score_passages(batch_passages, result);
            bool stopped = false;
            size_t cursor = 0;
            for (int row = rows_ready; row < target_rows; ++row) {
                while (cursor < batch_passages.size() && first_seen_row_[batch_passages[cursor]] == row) {
                    heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                    ++cursor;
                }
                double threshold = 0;
                for (int j = 0; j < kQueryVectors; ++j) threshold += bf_streams_[j].threshold[row];
                threshold /= kQueryVectors;
                if (heap.full() && heap.kth() <= threshold) {
                    stopped = true;
                    result.stop_row = row;
                    for (; cursor < batch_passages.size(); ++cursor)
                        heap.push(passage_score_[batch_passages[cursor]], batch_passages[cursor]);
                    break;
                }
            }
            result.ta_scoring_ms += milliseconds_since(scoring_start);
            rows_ready = target_rows;
            if (stopped) {
                result.ta_stopped = true;
                break;
            }
        }
        result.top = heap.sorted();
        result.total_ms = milliseconds_since(start);
        statistics.emitted_rows = rows_ready;
        result.final_list_length = rows_ready;

        double sum_vectors = 0, sum_exact = 0, sum_groups = 0, sum_clusters = 0;
        long long max_vectors = 0, max_exact = 0, max_open = 0;
        for (int j = 0; j < kQueryVectors; ++j) {
            const BestFirstStream& stream = bf_streams_[j];
            sum_vectors += static_cast<double>(stream.vector_bounds);
            max_vectors = std::max(max_vectors, stream.vector_bounds);
            sum_exact += static_cast<double>(stream.exact_computed);
            max_exact = std::max(max_exact, stream.exact_computed);
            sum_groups += static_cast<double>(stream.expanded_groups);
            sum_clusters += static_cast<double>(stream.expanded_clusters);
            max_open = std::max(max_open, stream.peak_open);
            result.work.level[0] += static_cast<double>(stream.vector_bounds) * (kPqSubspaces + 4) / kDimension;
            result.work.exact += static_cast<double>(stream.exact_computed);
            result.certificate_survivors += stream.vector_bounds;
        }
        statistics.materialized_mean = sum_vectors / kQueryVectors;
        statistics.materialized_max = static_cast<double>(max_vectors);
        statistics.popped_mean = sum_exact / kQueryVectors;
        statistics.popped_max = static_cast<double>(max_exact);
        statistics.peak_megabytes = static_cast<double>(max_open) * sizeof(BfNode) * kQueryVectors / (1 << 20);
        result.certificate_ms = statistics.lb_pass_ms;
        result.search_ms = statistics.lb_pass_ms + statistics.emission_ms;
        return result;
    }

   private:
    using Scored = std::pair<float, int>;  // (squared distance, row); ties by row
    struct LbsortSegment {
        std::vector<uint64_t> entries;       // (float bits of key^2) << 32 | row, grouped by bucket; a bucket is sorted lazily
        std::vector<uint32_t> bucket_start;  // [buckets + 1]
        std::vector<uint8_t> bucket_sorted;
        uint32_t key_minimum = 0;
        int shift = 0, buckets = 0, cursor_bucket = 0;
        float lower_squared = 0, upper_squared = 0;  // holds every vector with lower <= key^2 < upper
    };
    // Monotone radix heap over uint64_t keys (float bits of exact squared distance << 32 | row).
    // Used by the m=0 document emission path: candidates are scored in LB order, so every
    // inserted exact key is >= the last extracted key and the radix heap is valid.
    struct ScoredRadixHeap {
        std::vector<uint64_t> buckets[65];
        uint64_t last = 0;
        size_t count = 0;
        static inline uint32_t bits_of(float value) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }
        static inline float float_of(uint32_t bits) {
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        static inline int bucket_index(uint64_t key, uint64_t last_key) {
            const uint64_t x = key ^ last_key;
            return x == 0 ? 0 : 64 - __builtin_clzll(x);
        }
        void reset() {
            for (auto& bucket : buckets) bucket.clear();
            last = 0;
            count = 0;
        }
        inline void push(uint64_t key) {
            buckets[bucket_index(key, last)].push_back(key);
            ++count;
        }
        inline bool empty() const { return count == 0; }
        inline size_t size() const { return count; }
        inline uint64_t top() {
            if (buckets[0].empty()) {
                int i = 1;
                while (buckets[i].empty()) ++i;
                std::vector<uint64_t> moved;
                moved.swap(buckets[i]);
                uint64_t new_last = std::numeric_limits<uint64_t>::max();
                for (uint64_t key : moved) new_last = std::min(new_last, key);
                last = new_last;
                for (uint64_t key : moved) buckets[bucket_index(key, last)].push_back(key);
            }
            return buckets[0].back();
        }
        inline uint64_t pop() {
            const uint64_t key = top();
            buckets[0].pop_back();
            --count;
            return key;
        }
    };
    // Exactness-preserving d-ary min-heap over packed keys (float bits << 32 | row).
    // Supports arbitrary inserts (the emission loop peeks the minimum before scoring all
    // candidates below it), and gives the same extraction order as the binary pair heap.
#ifndef R9_DARY_ARITY
#define R9_DARY_ARITY 8
#endif
    struct PackedMinHeap {
        static constexpr int kArity = R9_DARY_ARITY;
        std::vector<uint64_t> entries;
        static inline uint32_t bits_of(float value) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }
        static inline float float_of(uint32_t bits) {
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        void clear() { entries.clear(); }
        bool empty() const { return entries.empty(); }
        size_t size() const { return entries.size(); }
        inline uint64_t top() const { return entries[0]; }
        inline void push(uint64_t key) {
            size_t i = entries.size();
            entries.push_back(key);
            while (i > 0) {
                const size_t parent = (i - 1) / kArity;
                if (!(key < entries[parent])) break;
                entries[i] = entries[parent];
                i = parent;
            }
            entries[i] = key;
        }
        inline uint64_t pop() {
            const uint64_t result = entries[0];
            const uint64_t key = entries.back();
            entries.pop_back();
            const size_t n = entries.size();
            if (n == 0) return result;
            size_t i = 0;
            while (true) {
                const size_t first_child = i * kArity + 1;
                if (first_child >= n) break;
                size_t best_index = first_child;
                uint64_t best = entries[first_child];
                const size_t end = std::min(n, first_child + kArity);
                for (size_t j = first_child + 1; j < end; ++j) {
                    if (entries[j] < best) {
                        best = entries[j];
                        best_index = j;
                    }
                }
                if (!(best < key)) break;
                entries[i] = best;
                i = best_index;
            }
            entries[i] = key;
            return result;
        }
    };
    struct LbsortStream {
        std::vector<LbsortSegment> segments;
        int segment_count = 0;
        float complete_squared = 0;  // every vector with key^2 < complete_squared is materialized
        long long materialized = 0, scored_pointer = 0, pointer_offset = 0;
        long long exact_computed = 0;  // actual exact distances (skipped duplicate-document nodes are not counted)
        int pointer_segment = 0;
        std::vector<Scored> scored_unemitted;  // min-heap (std::greater)
#ifdef R9_RADIX_HEAP
        ScoredRadixHeap radix_heap;
#endif
#ifdef R9_DARY_HEAP
        PackedMinHeap dary_heap;
#endif
#ifdef R9_PARALLEL_EMIT
        long long bsp_required_pointer = 0;
        long long bsp_batch_start_pointer = 0;
        long long bsp_batch_start_rows = 0;
        long long bsp_batch_required_start = 0;
#endif
        std::vector<Scored> emitted_sorted;
        std::priority_queue<float> lower_part;                                          // the r + 1 - m smallest
        std::priority_queue<float, std::vector<float>, std::greater<float>> upper_part;  // the m largest
        std::vector<std::pair<float, int>> column;  // (distance, row) in emission order
        std::vector<float> threshold;               // t_j(r)
        std::vector<uint32_t> scratch;
        float needed_squared = 0;
        double lazy_sort_ms = 0;
        void reset() {
            segment_count = 0;
            complete_squared = 0;
            materialized = scored_pointer = pointer_offset = 0;
            exact_computed = 0;
            pointer_segment = 0;
            scored_unemitted.clear();
#ifdef R9_RADIX_HEAP
            radix_heap.reset();
#endif
#ifdef R9_DARY_HEAP
            dary_heap.clear();
#endif
#ifdef R9_PARALLEL_EMIT
            bsp_required_pointer = 0;
            bsp_batch_start_pointer = 0;
            bsp_batch_start_rows = 0;
            bsp_batch_required_start = 0;
#endif
            emitted_sorted.clear();
            lower_part = {};
            upper_part = {};
            column.clear();
            threshold.clear();
            needed_squared = 0;
            lazy_sort_ms = 0;
        }
    };
    // Hierarchical best-first search state (one per query-vector stream).
    struct BfNode {
        float bound2 = 0.0f;
        int id = 0;
        uint8_t type = 0;  // 0 = coarse cluster, 1 = tiny group, 2 = vector
    };
    struct BfNodeGreater {
        bool operator()(const BfNode& a, const BfNode& b) const {
            if (a.bound2 != b.bound2) return a.bound2 > b.bound2;
            if (a.type != b.type) return a.type > b.type;
            return a.id > b.id;
        }
    };
    struct BestFirstStream {
        std::priority_queue<BfNode, std::vector<BfNode>, BfNodeGreater> vector_heap;
        std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> exact;
        std::vector<std::pair<float, int>> column;
        std::vector<float> threshold;
        int bin = 0;  // next group angle-bound bin to expand
        long long vector_bounds = 0, group_bounds = 0, expanded_clusters = 0, expanded_groups = 0, exact_computed = 0;
        long long peak_open = 0;
        void reset() {
            vector_heap = {};
            exact = {};
            column.clear();
            threshold.clear();
            bin = 0;
            vector_bounds = group_bounds = expanded_clusters = expanded_groups = exact_computed = 0;
            peak_open = 0;
        }
    };
    static uint32_t float_bits(float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    // ------------------------------------------------------------------ best-first IVF arm helpers
    void ivfpq_prepare_bestfirst(QueryResult& result) {
        const IvfPqIndex& index = *ivf_index_;
        const int G = index.group_count;
        if (G <= 0) throw std::runtime_error("IVF-PQ group metadata not loaded");
        const int nlist = index.nlist;
        // Per-stream residual LUT [j][subspace][centroid] (fits L1 for one stream: 32 KiB).
        ivfpq_lut_perq_.resize(static_cast<size_t>(kQueryVectors) * kPqSubspaces * kPqCentroids);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < kQueryVectors; ++j) {
            float* out = ivfpq_lut_perq_.data() + static_cast<size_t>(j) * kPqSubspaces * kPqCentroids;
            for (int s = 0; s < kPqSubspaces; ++s) {
                const float* q = query_.vectors[j] + s * kPqSubspaceDimensions;
                for (int c = 0; c < kPqCentroids; ++c) {
                    const float* centroid =
                        index.codebook.data() + (static_cast<size_t>(s) * kPqCentroids + c) * kPqSubspaceDimensions;
                    float sum = 0;
                    for (int d = 0; d < kPqSubspaceDimensions; ++d) sum += q[d] * centroid[d];
                    out[s * kPqCentroids + c] = sum;
                }
            }
        }
        // Group-direction LUT [subspace][centroid][query-vector] (32 streams packed per row).
        grp_lut_.resize(static_cast<size_t>(kPqSubspaces) * kPqCentroids * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int s = 0; s < kPqSubspaces; ++s) {
            for (int c = 0; c < kPqCentroids; ++c) {
                float* entry = grp_lut_.data() + (static_cast<size_t>(s) * kPqCentroids + c) * kQueryVectors;
                for (int j = 0; j < kQueryVectors; ++j) entry[j] = 0.0f;
                const float* centroid =
                    index.group_codebook.data() + (static_cast<size_t>(s) * kPqCentroids + c) * kPqSubspaceDimensions;
                for (int d = 0; d < kPqSubspaceDimensions; ++d) {
                    const float* q = query_.transposed[s * kPqSubspaceDimensions + d];
                    const float value = centroid[d];
#pragma omp simd
                    for (int j = 0; j < kQueryVectors; ++j) entry[j] += value * q[j];
                }
            }
        }
        ivfpq_center_qc2_.resize(static_cast<size_t>(nlist) * kQueryVectors);
#pragma omp parallel for schedule(static)
        for (int c = 0; c < nlist; ++c) {
            const float* centroid = index.centers.data() + static_cast<size_t>(c) * kDimension;
            for (int j = 0; j < kQueryVectors; ++j)
                ivfpq_center_qc2_[static_cast<size_t>(c) * kQueryVectors + j] = squared_distance(query_.vectors[j], centroid);
        }
        result.work.cluster_bounds += static_cast<double>(nlist) * kQueryVectors;
        ivfpq_cluster_bound2_.resize(static_cast<size_t>(nlist) * kQueryVectors);
        const float nmin = index.nmin;
#pragma omp parallel for schedule(static)
        for (int c = 0; c < nlist; ++c) {
            const float C2 = index.coarse_norm2[c];
            const float cn = index.coarse_norm[c];
            const float theta = index.coarse_theta[c];
            for (int j = 0; j < kQueryVectors; ++j) {
                const float qn2 = query_.squared_norm[j];
                const float qn = std::sqrt(std::max(0.0f, qn2));
                const float qc2 = ivfpq_center_qc2_[static_cast<size_t>(c) * kQueryVectors + j];
                const float inner = 0.5f * (qn2 + C2 - qc2);
                ivfpq_cluster_bound2_[static_cast<size_t>(c) * kQueryVectors + j] =
                    angle_bound_squared(inner, cn, theta, qn, nmin);
            }
        }

        // Group angle bounds: one vectorized pass over groups, all 32 query vectors at once.
        // Effective group lower bound = max(group angle bound, its coarse-cluster angle bound),
        // both admissible lower bounds on every ||q_j - v|| in the group.
        bf_group_bounds_.assign(static_cast<size_t>(kQueryVectors) * G, 0.0f);
        const int block = 1024;
        const int threads = omp_get_max_threads();
        std::vector<std::vector<float>> local(threads, std::vector<float>(static_cast<size_t>(kQueryVectors) * block));
        long long group_evaluations = 0;
        const __m512 zero = _mm512_setzero_ps();
        auto qnorm = [&](int j) { return std::sqrt(std::max(0.0f, query_.squared_norm[j])); };
#pragma omp parallel reduction(+ : group_evaluations)
        {
            const int tid = omp_get_thread_num();
            std::vector<float>& buf = local[tid];
#pragma omp for schedule(dynamic, 1)
            for (int g0 = 0; g0 < G; g0 += block) {
                const int count = std::min(block, G - g0);
                for (int i = 0; i < count; ++i) {
                    const int g = g0 + i;
                    const uint8_t* code = index.group_codes.data() + static_cast<size_t>(g) * kPqSubspaces;
                    __m512 low = zero, high = zero;
                    for (int s = 0; s < kPqSubspaces; ++s) {
                        const float* entry = grp_lut_.data() + (static_cast<size_t>(s) * kPqCentroids + code[s]) * kQueryVectors;
                        low = _mm512_add_ps(low, _mm512_loadu_ps(entry));
                        high = _mm512_add_ps(high, _mm512_loadu_ps(entry + 16));
                    }
                    alignas(64) float ip[kQueryVectors];
                    _mm512_store_ps(ip, low);
                    _mm512_store_ps(ip + 16, high);
                    const float unorm = index.group_unorm[g];
                    const float theta = index.group_theta[g];
                    const int c = index.group_cluster[g];
                    const float* cluster_b2 = ivfpq_cluster_bound2_.data() + static_cast<size_t>(c) * kQueryVectors;
                    for (int j = 0; j < kQueryVectors; ++j) {
                        float b2 = angle_bound_squared(ip[j], unorm, theta, qnorm(j), nmin);
                        if (cluster_b2[j] > b2) b2 = cluster_b2[j];
                        buf[static_cast<size_t>(j) * block + i] = b2;
                    }
                    ++group_evaluations;
                }
                for (int j = 0; j < kQueryVectors; ++j)
                    std::memcpy(bf_group_bounds_.data() + static_cast<size_t>(j) * G + g0,
                                buf.data() + static_cast<size_t>(j) * block, static_cast<size_t>(count) * sizeof(float));
            }
        }
        result.work.level[1] += static_cast<double>(group_evaluations) * kQueryVectors * (kPqSubspaces + 4) / kDimension;

        // Per-stream bin order over group lower bounds.  Expanding one bin expands all its groups;
        // the bin lower edge is an admissible lower bound for every remaining group in that bin.
        bf_bin_count_ = 512;
        bf_bin_width2_ = 0.0025f;
        bf_group_order_.resize(static_cast<size_t>(kQueryVectors) * G);
        bf_bin_start_.resize(static_cast<size_t>(kQueryVectors) * (bf_bin_count_ + 1));
        const float inv_width = 1.0f / bf_bin_width2_;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < kQueryVectors; ++j) {
            const float* bounds = bf_group_bounds_.data() + static_cast<size_t>(j) * G;
            int counts[512] = {};
            for (int g = 0; g < G; ++g) {
                int b = static_cast<int>(bounds[g] * inv_width);
                if (b < 0) b = 0;
                if (b >= bf_bin_count_) b = bf_bin_count_ - 1;
                ++counts[b];
            }
            int* start = bf_bin_start_.data() + static_cast<size_t>(j) * (bf_bin_count_ + 1);
            start[0] = 0;
            for (int b = 0; b < bf_bin_count_; ++b) start[b + 1] = start[b] + counts[b];
            int cursor[512];
            std::memcpy(cursor, start, sizeof(int) * bf_bin_count_);
            int32_t* order = bf_group_order_.data() + static_cast<size_t>(j) * G;
            for (int g = 0; g < G; ++g) {
                int b = static_cast<int>(bounds[g] * inv_width);
                if (b < 0) b = 0;
                if (b >= bf_bin_count_) b = bf_bin_count_ - 1;
                order[cursor[b]++] = g;
            }
        }
        // The per-group bound matrix is no longer needed once the bin order is built.
        std::vector<float>().swap(bf_group_bounds_);
    }

    float ivfpq_vector_bound2(int row, int j) {
        const IvfPqIndex& index = *ivf_index_;
        const int c = index.cid[row];
        const uint8_t* code = index.codes.data() + static_cast<size_t>(row) * kPqSubspaces;
        const float* lut = ivfpq_lut_perq_.data() + static_cast<size_t>(j) * kPqSubspaces * kPqCentroids;
        float acc = 0.0f;
        for (int s = 0; s < kPqSubspaces; ++s) acc += lut[s * kPqCentroids + code[s]];
        const float qn2 = query_.squared_norm[j];
        const float C2 = index.coarse_norm2[c];
        const float qc2 = ivfpq_center_qc2_[static_cast<size_t>(c) * kQueryVectors + j];
        const float T = index.T[row];
        const float E = index.error[row];
        const float d2 = qc2 + T - 2.0f * acc;
        const float inv = 1.0f / 1024.0f;
        const float marginT = std::fabs(T) * inv + 1e-4f;
        const float marginE = std::fabs(E) * inv + 1e-4f;
        const float Tlo = T - marginT, Thi = T + marginT;
        const float Elo = std::max(0.0f, E - marginE), Ehi = E + marginE;
        float lb_fwd = std::sqrt(std::max(0.0f, d2 - marginT)) - Ehi;
        if (lb_fwd < 0.0f) lb_fwd = 0.0f;
        float lb_rev = Elo - std::sqrt(std::max(0.0f, d2 + marginT));
        if (lb_rev < 0.0f) lb_rev = 0.0f;
        float lb = std::max(lb_fwd, lb_rev);
        // Norm-aware tightening: uses ||v||^2 to pin the error's projection along v_hat.
        const float V2 = data_.base_squared_norms[row];
        if (C2 + Thi > 1e-12f) {
            const float t_lo = std::sqrt(std::max(1e-12f, C2 + Tlo));
            const float t_hi = std::sqrt(std::max(1e-12f, C2 + Thi));
            const float g = 0.5f * (qn2 + C2 - qc2) + acc;
            const float h_lo = 0.5f * (V2 - C2 - Thi - Ehi * Ehi);
            const float h_hi = 0.5f * (V2 - C2 - Tlo - Elo * Elo);
            const float c0 = h_lo / t_lo, c1 = h_lo / t_hi, c2 = h_hi / t_lo, c3 = h_hi / t_hi;
            const float cmin = std::min(std::min(c0, c1), std::min(c2, c3));
            const float cmax = std::max(std::max(c0, c1), std::max(c2, c3));
            const float qp0 = g / t_lo, qp1 = g / t_hi;
            const float qpmin = std::min(qp0, qp1), qpmax = std::max(qp0, qp1);
            const float ceq = std::max(std::max(cmin * qpmin, cmin * qpmax), std::max(cmax * qpmin, cmax * qpmax));
            const float min_qp2 = (qpmin <= 0.0f && qpmax >= 0.0f) ? 0.0f : std::min(qpmin * qpmin, qpmax * qpmax);
            const float qperp_max = std::sqrt(std::max(0.0f, qn2 - min_qp2));
            const float min_c2 = (cmin <= 0.0f && cmax >= 0.0f) ? 0.0f : std::min(cmin * cmin, cmax * cmax);
            const float eperp_max = std::sqrt(std::max(0.0f, Ehi * Ehi - min_c2));
            const float qe_max = ceq + qperp_max * eperp_max + 2e-4f;
            const float lb2_new = qn2 + V2 - 2.0f * (g + qe_max);
            if (lb2_new > 0.0f) {
                const float lb_new = std::sqrt(lb2_new);
                if (lb_new > lb) lb = lb_new;
            }
        }
        return lb * lb;
    }

    void bf_expand_bin(int j, BestFirstStream& stream, unsigned int* seen, unsigned int token) {
        const IvfPqIndex& index = *ivf_index_;
        const int G = index.group_count;
        const int B = bf_bin_count_;
        const int* start = bf_bin_start_.data() + static_cast<size_t>(j) * (B + 1);
        while (stream.bin < B && start[stream.bin] == start[stream.bin + 1]) ++stream.bin;
        if (stream.bin >= B) return;
        const int32_t* order = bf_group_order_.data() + static_cast<size_t>(j) * G;
        for (int idx = start[stream.bin]; idx < start[stream.bin + 1]; ++idx) {
            const int g = order[idx];
            ++stream.expanded_groups;
            const int v0 = index.group_vptr[g], v1 = index.group_vptr[g + 1];
            for (int vi = v0; vi < v1; ++vi) {
                const int row = index.group_vorder[vi];
                if (seen[data_.row_to_passage[row]] == token) continue;
                const float b2 = ivfpq_vector_bound2(row, j);
                stream.vector_heap.push({b2, row, 2});
                ++stream.vector_bounds;
            }
        }
        ++stream.bin;
    }

    bool bf_emit_one_row(int j, unsigned int* seen, unsigned int token) {
        BestFirstStream& stream = bf_streams_[j];
        const int B = bf_bin_count_;
        const float width = bf_bin_width2_;
        const int* start = bf_bin_start_.data() + static_cast<size_t>(j) * (B + 1);
        const float infinity = std::numeric_limits<float>::infinity();
        while (true) {
            while (stream.bin < B && start[stream.bin] == start[stream.bin + 1]) ++stream.bin;
            const float D = stream.exact.empty() ? infinity : stream.exact.top().first;
            const float g_lower = stream.bin < B ? static_cast<float>(stream.bin) * width : infinity;
            const float v_lower = stream.vector_heap.empty() ? infinity : stream.vector_heap.top().bound2;
            if (!stream.exact.empty()) {
                if (g_lower > D && v_lower > D) break;
                if (g_lower <= D && g_lower <= v_lower && stream.bin < B) {
                    bf_expand_bin(j, stream, seen, token);
                } else {
                    BfNode node = stream.vector_heap.top();
                    stream.vector_heap.pop();
                    const int row = node.id;
                    const int passage = data_.row_to_passage[row];
                    if (seen[passage] == token) continue;
                    const float d2 = squared_distance(query_.vectors[j], data_.base.row(row));
                    stream.exact.push({d2, row});
                    ++stream.exact_computed;
                }
            } else {
                // Need at least one exact candidate before bounded expansion can stop.
                if (!stream.vector_heap.empty()) {
                    BfNode node = stream.vector_heap.top();
                    stream.vector_heap.pop();
                    const int row = node.id;
                    const int passage = data_.row_to_passage[row];
                    if (seen[passage] == token) continue;
                    const float d2 = squared_distance(query_.vectors[j], data_.base.row(row));
                    stream.exact.push({d2, row});
                    ++stream.exact_computed;
                } else if (stream.bin < B) {
                    bf_expand_bin(j, stream, seen, token);
                } else {
                    return false;
                }
            }
            const long long open_size = static_cast<long long>(stream.vector_heap.size()) + static_cast<long long>(stream.exact.size());
            if (open_size > stream.peak_open) stream.peak_open = open_size;
        }
        const Scored top = stream.exact.top();
        stream.exact.pop();
        const int row = top.second;
        const int passage = data_.row_to_passage[row];
        if (seen[passage] == token) return true;  // skipped duplicate node; caller asks again
        seen[passage] = token;
        const float distance = std::sqrt(std::max(0.0f, top.first));
        stream.column.push_back({distance, row});
        stream.threshold.push_back(distance);
        return true;
    }

    void bf_emit_rows(int j, int target_rows) {
        unsigned int* seen = stream_doc_seen_.data() + static_cast<size_t>(j) * data_.passage_count;
        const unsigned int token = stream_doc_token_;
        while (static_cast<int>(bf_streams_[j].column.size()) < target_rows)
            if (!bf_emit_one_row(j, seen, token)) break;
    }

    float threshold_from_sample(int j, double target_count) {
        const long long position = static_cast<long long>(std::ceil(target_count / lbsort_sample_stride_));
        std::vector<float>& keys = sample_keys_[j];
        if (position >= static_cast<long long>(keys.size())) return INFINITY;
        std::nth_element(keys.begin(), keys.begin() + position, keys.end());
        return keys[position];
    }

    // Collects the thread-local materialized entries of stream j into a new segment [lower, upper) and MSD-buckets them by
    // the float bits of key^2 (about 4 entries per bucket, at most 65536 buckets).
    void append_segment(int j, float lower_squared, float upper_squared) {
        LbsortStream& stream = streams_[j];
        if (stream.segment_count == static_cast<int>(stream.segments.size())) stream.segments.emplace_back();
        LbsortSegment& segment = stream.segments[stream.segment_count++];
        segment.lower_squared = lower_squared;
        segment.upper_squared = upper_squared;
        segment.cursor_bucket = 0;
        size_t total = 0;
        uint32_t key_minimum = std::numeric_limits<uint32_t>::max(), key_maximum = 0;
        for (auto& per_thread : thread_materialized_) {
            if (static_cast<int>(per_thread.size()) <= j) continue;
            for (uint64_t entry : per_thread[j]) {
                const uint32_t key = static_cast<uint32_t>(entry >> 32);
                key_minimum = std::min(key_minimum, key);
                key_maximum = std::max(key_maximum, key);
            }
            total += per_thread[j].size();
        }
        stream.materialized += static_cast<long long>(total);
        stream.complete_squared = upper_squared;
        if (total == 0) {
            segment.entries.clear();
            segment.buckets = 0;
            segment.bucket_start.assign(1, 0);
            segment.bucket_sorted.clear();
            return;
        }
        int wanted = 1;
        const long long target_buckets =
            std::max<long long>(1, static_cast<long long>(total) / std::max(1, bucket_div_));
        while (wanted < target_buckets && wanted < (1 << bucket_bits_)) wanted <<= 1;
        int shift = 0;
        while (((key_maximum - key_minimum) >> shift) >= static_cast<uint32_t>(wanted)) ++shift;
        segment.key_minimum = key_minimum;
        segment.shift = shift;
        segment.buckets = static_cast<int>((key_maximum - key_minimum) >> shift) + 1;
        segment.bucket_start.assign(segment.buckets + 1, 0);
        for (auto& per_thread : thread_materialized_) {
            if (static_cast<int>(per_thread.size()) <= j) continue;
            for (uint64_t entry : per_thread[j]) ++segment.bucket_start[((static_cast<uint32_t>(entry >> 32) - key_minimum) >> shift) + 1];
        }
        for (int b = 0; b < segment.buckets; ++b) segment.bucket_start[b + 1] += segment.bucket_start[b];
        stream.scratch.assign(segment.bucket_start.begin(), segment.bucket_start.end() - 1);
        segment.entries.resize(total);
        for (auto& per_thread : thread_materialized_) {
            if (static_cast<int>(per_thread.size()) <= j) continue;
            for (uint64_t entry : per_thread[j])
                segment.entries[stream.scratch[(static_cast<uint32_t>(entry >> 32) - key_minimum) >> shift]++] = entry;
        }
        segment.bucket_sorted.assign(segment.buckets, 0);
    }

    void ensure_bucket_sorted(LbsortStream& stream, LbsortSegment& segment, int bucket) {
        if (segment.bucket_sorted[bucket]) return;
        const size_t first = segment.bucket_start[bucket], last = segment.bucket_start[bucket + 1];
        const size_t count = last - first;
        if (count <= 1) {
            segment.bucket_sorted[bucket] = 1;
            return;
        }
#ifndef R9_NO_SORT_TIMER
        auto sort_start = Clock::now();
#endif
        if (count <= 32) {
            uint64_t* a = segment.entries.data() + first;
            for (size_t i = 1; i < count; ++i) {
                const uint64_t value = a[i];
                size_t j = i;
                while (j > 0 && a[j - 1] > value) { a[j] = a[j - 1]; --j; }
                a[j] = value;
            }
        } else {
            std::sort(segment.entries.begin() + first, segment.entries.begin() + last);
        }
        segment.bucket_sorted[bucket] = 1;
#ifndef R9_NO_SORT_TIMER
        stream.lazy_sort_ms += milliseconds_since(sort_start);
#endif
    }

    static constexpr long long kUnknownCount = std::numeric_limits<long long>::max() / 4;
    // Number of materialized vectors with key^2 <= value (all of them if value < complete_squared), else kUnknownCount.
    long long lbsort_count_at_most(LbsortStream& stream, float value) {
        if (!(value < stream.complete_squared)) return kUnknownCount;
        long long count = 0;
        for (int s = 0; s < stream.segment_count; ++s) {
            LbsortSegment& segment = stream.segments[s];
            if (segment.upper_squared <= value) { count += static_cast<long long>(segment.entries.size()); continue; }
            if (value < segment.lower_squared || segment.buckets == 0) break;
            const uint32_t key = float_bits(value);
            if (key < segment.key_minimum) break;
            const uint32_t bucket = (key - segment.key_minimum) >> segment.shift;
            if (bucket >= static_cast<uint32_t>(segment.buckets)) { count += static_cast<long long>(segment.entries.size()); break; }
            ensure_bucket_sorted(stream, segment, static_cast<int>(bucket));
            auto first = segment.entries.begin() + segment.bucket_start[bucket], last = segment.entries.begin() + segment.bucket_start[bucket + 1];
            count += segment.bucket_start[bucket] + (std::upper_bound(first, last, (static_cast<uint64_t>(key) << 32) | 0xFFFFFFFFull) - first);
            break;
        }
        return count;
    }

    // Scores (exact squared distance) the materialized vectors at positions [scored_pointer, target) in key order.
    void lbsort_score_until(LbsortStream& stream, int j, long long target) {
        int rows[16];
        while (stream.scored_pointer < target) {
            const int chunk = static_cast<int>(std::min<long long>(16, target - stream.scored_pointer));
            for (int c = 0; c < chunk; ++c) {
                while (stream.pointer_offset >= static_cast<long long>(stream.segments[stream.pointer_segment].entries.size())) {
                    ++stream.pointer_segment;
                    stream.pointer_offset = 0;
                }
                LbsortSegment& segment = stream.segments[stream.pointer_segment];
                while (segment.bucket_start[segment.cursor_bucket + 1] <= stream.pointer_offset) ++segment.cursor_bucket;
                ensure_bucket_sorted(stream, segment, segment.cursor_bucket);
                rows[c] = static_cast<int>(segment.entries[stream.pointer_offset] & 0xFFFFFFFFull);
                ++stream.pointer_offset;
                const char* row_pointer = reinterpret_cast<const char*>(data_.base.row(rows[c]));
                for (int line = 0; line < kDimension * static_cast<int>(sizeof(float)); line += 64) _mm_prefetch(row_pointer + line, _MM_HINT_T0);
            }
            for (int c = 0; c < chunk; ++c) {
                stream.scored_unemitted.push_back({squared_distance(query_.vectors[j], data_.base.row(rows[c])), rows[c]});
                std::push_heap(stream.scored_unemitted.begin(), stream.scored_unemitted.end(), std::greater<Scored>());
            }
            stream.scored_pointer += chunk;
            stream.exact_computed += chunk;
        }
    }

    // Takes the next materialized vector in key (lower-bound) order, without scoring it.
    bool lbsort_take_candidate(LbsortStream& stream, int& row, uint32_t* key_bits = nullptr) {
        while (stream.pointer_segment < stream.segment_count &&
               stream.pointer_offset >= static_cast<long long>(stream.segments[stream.pointer_segment].entries.size())) {
            ++stream.pointer_segment;
            stream.pointer_offset = 0;
        }
        if (stream.pointer_segment >= stream.segment_count) return false;
        LbsortSegment& segment = stream.segments[stream.pointer_segment];
        while (segment.bucket_start[segment.cursor_bucket + 1] <= stream.pointer_offset) ++segment.cursor_bucket;
        ensure_bucket_sorted(stream, segment, segment.cursor_bucket);
        const uint64_t entry = segment.entries[stream.pointer_offset++];
        row = static_cast<int>(entry & 0xFFFFFFFFull);
        if (key_bits) *key_bits = static_cast<uint32_t>(entry >> 32);
        return true;
    }

#ifdef R9_PARALLEL_EMIT
    inline void doc_heap_push(LbsortStream& stream, float d2, int row) {
#ifdef R9_DARY_HEAP
        const uint64_t key = (static_cast<uint64_t>(PackedMinHeap::bits_of(d2)) << 32) | static_cast<uint32_t>(row);
        stream.dary_heap.push(key);
#else
        stream.scored_unemitted.push_back({d2, row});
        std::push_heap(stream.scored_unemitted.begin(), stream.scored_unemitted.end(), std::greater<Scored>());
#endif
    }
    inline bool doc_heap_empty(const LbsortStream& stream) {
#ifdef R9_DARY_HEAP
        return stream.dary_heap.empty();
#else
        return stream.scored_unemitted.empty();
#endif
    }
    inline Scored doc_heap_top(LbsortStream& stream) {
#ifdef R9_DARY_HEAP
        const uint64_t key = stream.dary_heap.top();
        return {PackedMinHeap::float_of(static_cast<uint32_t>(key >> 32)), static_cast<int>(static_cast<uint32_t>(key))};
#else
        return stream.scored_unemitted.front();
#endif
    }
    inline Scored doc_heap_pop(LbsortStream& stream) {
#ifdef R9_DARY_HEAP
        const uint64_t key = stream.dary_heap.pop();
        return {PackedMinHeap::float_of(static_cast<uint32_t>(key >> 32)), static_cast<int>(static_cast<uint32_t>(key))};
#else
        std::pop_heap(stream.scored_unemitted.begin(), stream.scored_unemitted.end(), std::greater<Scored>());
        const Scored emitted = stream.scored_unemitted.back();
        stream.scored_unemitted.pop_back();
        return emitted;
#endif
    }

    // Emits rows for stream j using only already-scored heap entries.
    // Returns 0 = target reached, 1 = needs more scored candidates (needed set to exact count,
    // or -1 when the next chunk size must be guessed), 2 = blocked (needs extension).
    int emit_doc_rows_bsp(int j, int target_rows, long long* needed) {
        *needed = 0;
        LbsortStream& stream = streams_[j];
        unsigned int* seen = stream_doc_seen_.data() + static_cast<size_t>(j) * data_.passage_count;
        const unsigned int token = stream_doc_token_;
        auto set_needed = [&](long long exact) {
            const long long remaining = stream.materialized - stream.scored_pointer;
            if (remaining <= 0) { *needed = 0; return; }
            *needed = exact > 0 ? std::min(exact, remaining) : -1;
        };
        while (static_cast<int>(stream.column.size()) < target_rows) {
            while (true) {
                if (doc_heap_empty(stream)) {
                    if (stream.scored_pointer >= stream.materialized) {
                        stream.needed_squared = stream.complete_squared;
                        return 2;
                    }
                    set_needed(0);
                    return 1;
                }
                const Scored top = doc_heap_top(stream);
                const long long count = lbsort_count_at_most(stream, top.first);
                if (count == kUnknownCount) {
                    if (stream.scored_pointer >= stream.materialized) {
                        stream.needed_squared = top.first;
                        return 2;
                    }
                    set_needed(0);
                    return 1;
                }
                if (stream.scored_pointer >= count) {
                    stream.bsp_required_pointer = std::max(stream.bsp_required_pointer, count);
                    break;
                }
                set_needed(count - stream.scored_pointer);
                return 1;
            }
            const Scored emitted = doc_heap_pop(stream);
            const int passage = data_.row_to_passage[emitted.second];
            if (seen[passage] == token) continue;
            seen[passage] = token;
            const float distance = std::sqrt(std::max(0.0f, emitted.first));
            stream.column.push_back({distance, emitted.second});
            stream.threshold.push_back(distance);
        }
        return 0;
    }

    // Bulk-synchronous emission for the m=0 document path. Instead of letting each of the 32
    // streams score its own candidates serially, traversal, exact scoring and heap merge are
    // separated into whole-team phases so that all threads participate in exact scoring.
    void emit_batch_parallel_m0(int target_rows, const SearchOptions& options, QueryResult& result) {
        const int P = kQueryVectors;
        const unsigned int token = stream_doc_token_;
        std::vector<long long> batch_start(P);
        std::vector<long long> chunk(P);
        std::vector<long long> needed(P, 0);
        for (int j = 0; j < P; ++j) {
            batch_start[j] = streams_[j].scored_pointer;
            streams_[j].bsp_batch_start_pointer = streams_[j].scored_pointer;
            streams_[j].bsp_batch_start_rows = static_cast<long long>(streams_[j].column.size());
            streams_[j].bsp_batch_required_start = streams_[j].bsp_required_pointer;
            chunk[j] = std::max<long long>(4096, emit_prev_consumed_[j] * 6 / 5 + 64);
        }
        std::vector<char> done(P, 0), blocked(P, 0);
        std::vector<int> active(P), need_more, next_need, blocked_list;
        std::vector<int> status(P, 0);
        std::iota(active.begin(), active.end(), 0);
        const int n_active = P;
#pragma omp parallel for schedule(dynamic, 1)
        for (int idx = 0; idx < n_active; ++idx) {
            const int j = active[idx];
            status[j] = emit_doc_rows_bsp(j, target_rows, &needed[j]);
        }
        need_more.clear();
        for (int j = 0; j < P; ++j) {
            if (status[j] == 0) done[j] = 1;
            else if (status[j] == 2) blocked[j] = 1;
            else need_more.push_back(j);
        }
        while (true) {
            if (need_more.empty()) {
                blocked_list.clear();
                for (int j = 0; j < P; ++j)
                    if (blocked[j]) blocked_list.push_back(j);
                if (blocked_list.empty()) break;
                std::vector<int> extend = blocked_list;
                for (int j = 0; j < P; ++j)
                    if (!blocked[j] && std::isfinite(streams_[j].complete_squared) &&
                        2 * std::min(streams_[j].scored_pointer,
                                     ((streams_[j].bsp_required_pointer + 11) / 12) * 12) >= streams_[j].materialized) {
                        streams_[j].needed_squared = 0;
                        extend.push_back(j);
                    }
                std::sort(extend.begin(), extend.end());
                extend_lbsort_streams(extend, options, result);
                for (int j : blocked_list) blocked[j] = 0;
                const int n_blocked = static_cast<int>(blocked_list.size());
#pragma omp parallel for schedule(dynamic, 1)
                for (int idx = 0; idx < n_blocked; ++idx) {
                    const int j = blocked_list[idx];
                    status[j] = emit_doc_rows_bsp(j, target_rows, &needed[j]);
                }
                need_more.clear();
                for (int j : blocked_list) {
                    if (status[j] == 0) done[j] = 1;
                    else if (status[j] == 2) blocked[j] = 1;
                    else need_more.push_back(j);
                }
                continue;
            }
            const int nm = static_cast<int>(need_more.size());
            bsp_offsets_.assign(nm + 1, 0);
            for (int idx = 0; idx < nm; ++idx) {
                const int j = need_more[idx];
                const long long remaining = streams_[j].materialized - streams_[j].scored_pointer;
                long long want = needed[j] > chunk[j] ? needed[j] : chunk[j];
                if (want > remaining) want = remaining;
                if (want < 1) want = remaining > 0 ? 1 : 0;
                bsp_offsets_[idx + 1] = bsp_offsets_[idx] + want;
            }
            const size_t total = static_cast<size_t>(bsp_offsets_[nm]);
            bsp_task_row_.assign(total, -1);
            bsp_task_stream_.resize(total);
            bsp_task_d2_.assign(total, -1.0f);
#pragma omp parallel for schedule(dynamic, 1)
            for (int idx = 0; idx < nm; ++idx) {
                const int j = need_more[idx];
                LbsortStream& stream = streams_[j];
                const long long base = chunk[j];
                const long long count = bsp_offsets_[idx + 1] - bsp_offsets_[idx];
                const size_t off = static_cast<size_t>(bsp_offsets_[idx]);
                for (long long c = 0; c < count; ++c) {
                    int row;
                    if (!lbsort_take_candidate(stream, row)) break;
                    ++stream.scored_pointer;
                    bsp_task_row_[off + c] = row;
                    bsp_task_stream_[off + c] = static_cast<unsigned char>(j);
                }
                chunk[j] = std::max<long long>(512, base * 3 / 2);
                if (needed[j] > chunk[j]) chunk[j] = needed[j];
            }
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < total; ++i) {
                const int row = bsp_task_row_[i];
                if (row < 0) continue;
                const int j = bsp_task_stream_[i];
                const unsigned int* seen = stream_doc_seen_.data() + static_cast<size_t>(j) * data_.passage_count;
                if (seen[data_.row_to_passage[row]] == token) continue;
                bsp_task_d2_[i] = squared_distance(query_.vectors[j], data_.base.row(row));
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int idx = 0; idx < nm; ++idx) {
                const int j = need_more[idx];
                LbsortStream& stream = streams_[j];
                for (long long i = bsp_offsets_[idx]; i < bsp_offsets_[idx + 1]; ++i) {
                    if (bsp_task_d2_[i] < 0.0f) continue;
                    doc_heap_push(stream, bsp_task_d2_[i], bsp_task_row_[i]);
                    ++stream.exact_computed;
                }
                status[j] = emit_doc_rows_bsp(j, target_rows, &needed[j]);
            }
            next_need.clear();
            for (int j : need_more) {
                if (status[j] == 0) done[j] = 1;
                else if (status[j] == 2) blocked[j] = 1;
                else next_need.push_back(j);
            }
            need_more.swap(next_need);
        }
        for (int j = 0; j < P; ++j) {
            long long consumed = streams_[j].bsp_required_pointer - streams_[j].bsp_batch_required_start;
            if (consumed < 0) consumed = 0;
            emit_prev_consumed_[j] = consumed;
        }
    }
#endif

    // m=0 document stream. Popping the validated exact minimum gives the closest node of its passage; that passage is
    // then emitted once. Every later node of the same passage is dropped (before paying for an exact distance when it is
    // encountered in key order, or after scoring when it was already in the heap). Rows and thresholds are per passage.
    bool emit_lbsort_doc_rows_m0(int j, int target_rows) {
        LbsortStream& stream = streams_[j];
        unsigned int* seen = stream_doc_seen_.data() + static_cast<size_t>(j) * data_.passage_count;
        const unsigned int token = stream_doc_token_;
        const int batch_size = emit_batch_ > 0 ? emit_batch_ : 1;
        const bool do_prefetch = emit_batch_ > 0;
        std::vector<int> batch_rows;
        batch_rows.reserve(batch_size);
#ifdef R9_PASSAGE_PRUNE
        float* passage_best = passage_best_.data() + static_cast<size_t>(j) * data_.passage_count;
        uint32_t batch_lb[64];
#endif
#ifdef R9_DARY_HEAP
        auto heap_push = [&](float d2, int row) {
            const uint64_t key = (static_cast<uint64_t>(PackedMinHeap::bits_of(d2)) << 32) | static_cast<uint32_t>(row);
            stream.dary_heap.push(key);
        };
        auto heap_empty = [&]() { return stream.dary_heap.empty(); };
        auto heap_top = [&]() -> Scored {
            const uint64_t key = stream.dary_heap.top();
            return {PackedMinHeap::float_of(static_cast<uint32_t>(key >> 32)), static_cast<int>(static_cast<uint32_t>(key))};
        };
        auto heap_pop = [&]() -> Scored {
            const uint64_t key = stream.dary_heap.pop();
            return {PackedMinHeap::float_of(static_cast<uint32_t>(key >> 32)), static_cast<int>(static_cast<uint32_t>(key))};
        };
#elif defined(R9_RADIX_HEAP)
        auto heap_push = [&](float d2, int row) {
            const uint64_t key = (static_cast<uint64_t>(ScoredRadixHeap::bits_of(d2)) << 32) | static_cast<uint32_t>(row);
            stream.radix_heap.push(key);
        };
        auto heap_empty = [&]() { return stream.radix_heap.empty(); };
        auto heap_top = [&]() -> Scored {
            const uint64_t key = stream.radix_heap.top();
            return {ScoredRadixHeap::float_of(static_cast<uint32_t>(key >> 32)), static_cast<int>(static_cast<uint32_t>(key))};
        };
        auto heap_pop = [&]() -> Scored {
            const uint64_t key = stream.radix_heap.pop();
            return {ScoredRadixHeap::float_of(static_cast<uint32_t>(key >> 32)), static_cast<int>(static_cast<uint32_t>(key))};
        };
#else
        auto heap_push = [&](float d2, int row) {
            stream.scored_unemitted.push_back({d2, row});
            std::push_heap(stream.scored_unemitted.begin(), stream.scored_unemitted.end(), std::greater<Scored>());
        };
        auto heap_empty = [&]() { return stream.scored_unemitted.empty(); };
        auto heap_top = [&]() -> Scored { return stream.scored_unemitted.front(); };
        auto heap_pop = [&]() -> Scored {
            std::pop_heap(stream.scored_unemitted.begin(), stream.scored_unemitted.end(), std::greater<Scored>());
            const Scored emitted = stream.scored_unemitted.back();
            stream.scored_unemitted.pop_back();
            return emitted;
        };
#endif
        // Takes up to `limit` next key-ordered candidates, prefetches their base rows, and pushes exact distances
        // of candidates whose passage has not been emitted yet. Returns number of scored rows; `taken` is entries consumed.
        auto take_batch = [&](int limit, int& taken) -> int {
            batch_rows.clear();
            taken = 0;
            while (taken < limit && stream.scored_pointer < stream.materialized) {
                int row;
#ifdef R9_PASSAGE_PRUNE
                if (!lbsort_take_candidate(stream, row, &batch_lb[taken])) break;
#else
                if (!lbsort_take_candidate(stream, row)) break;
#endif
                ++stream.scored_pointer;
                batch_rows.push_back(row);
                ++taken;
            }
            int scored = 0;
            int passages[64];
            if (do_prefetch) {
                for (int row : batch_rows)
                    _mm_prefetch(reinterpret_cast<const char*>(data_.row_to_passage.data() + row), _MM_HINT_T0);
                for (int row : batch_rows) {
                    const char* row_pointer = reinterpret_cast<const char*>(data_.base.row(row));
                    for (int line = 0; line < kDimension * static_cast<int>(sizeof(float)); line += 64)
                        _mm_prefetch(row_pointer + line, _MM_HINT_T0);
                }
                for (int i = 0; i < taken; ++i) {
                    passages[i] = data_.row_to_passage[batch_rows[i]];
                    _mm_prefetch(reinterpret_cast<const char*>(seen + passages[i]), _MM_HINT_T0);
                }
                for (int i = 0; i < taken; ++i) {
                    if (seen[passages[i]] == token) continue;
                    const int row = batch_rows[i];
#ifdef R9_PASSAGE_PRUNE
                    const float previous_best = passage_best[passages[i]];
                    if (previous_best >= 0.0f && previous_best <= ScoredRadixHeap::float_of(batch_lb[i])) continue;
                    const float d2 = squared_distance(query_.vectors[j], data_.base.row(row));
                    ++stream.exact_computed;
                    if (previous_best < 0.0f || d2 < previous_best) {
                        passage_best[passages[i]] = d2;
                        heap_push(d2, row);
                        ++scored;
                    }
#else
                    heap_push(squared_distance(query_.vectors[j], data_.base.row(row)), row);
                    ++stream.exact_computed;
                    ++scored;
#endif
                }
                return scored;
            }
            for (int i = 0; i < taken; ++i) {
                const int row = batch_rows[i];
                const int passage = data_.row_to_passage[row];
                if (seen[passage] == token) continue;
#ifdef R9_PASSAGE_PRUNE
                const float previous_best = passage_best[passage];
                if (previous_best >= 0.0f && previous_best <= ScoredRadixHeap::float_of(batch_lb[i])) continue;
                const float d2 = squared_distance(query_.vectors[j], data_.base.row(row));
                ++stream.exact_computed;
                if (previous_best < 0.0f || d2 < previous_best) {
                    passage_best[passage] = d2;
                    heap_push(d2, row);
                    ++scored;
                }
#else
                heap_push(squared_distance(query_.vectors[j], data_.base.row(row)), row);
                ++stream.exact_computed;
                ++scored;
#endif
            }
            return scored;
        };
        while (static_cast<int>(stream.column.size()) < target_rows) {
            while (true) {
                if (heap_empty()) {
                    if (stream.scored_pointer >= stream.materialized) {
                        stream.needed_squared = stream.complete_squared;
                        return true;
                    }
                    int taken = 0;
                    const int scored = take_batch(batch_size, taken);
                    if (scored > 0) continue;
                    if (taken == 0) {
                        stream.needed_squared = stream.complete_squared;
                        return true;
                    }
                    continue;  // all taken candidates belonged to already emitted passages
                }
                const float top = heap_top().first;
                const long long count = lbsort_count_at_most(stream, top);
                if (count == kUnknownCount) {
                    if (stream.scored_pointer >= stream.materialized) {
                        stream.needed_squared = top;
                        return true;
                    }
                } else if (stream.scored_pointer >= count) {
                    break;  // every materialized candidate with LB <= top has been handled
                }
                int taken = 0;
                take_batch(batch_size, taken);
                if (taken == 0) {
                    stream.needed_squared = std::max(top, stream.complete_squared);
                    return true;
                }
                continue;
            }
            const Scored emitted = heap_pop();
            const int passage = data_.row_to_passage[emitted.second];
            if (seen[passage] == token) continue;  // was scored before its passage was emitted through another node
            seen[passage] = token;
            const float distance = std::sqrt(std::max(0.0f, emitted.first));
            stream.column.push_back({distance, emitted.second});
            stream.threshold.push_back(distance);
        }
        return false;
    }

    // Emits rows of stream j until it has target_rows rows (port of emit_stream's rule). Returns true if the stream is blocked
    // because it needs a count above complete_squared after scoring every materialized vector (needed_squared is set).
    bool emit_lbsort_rows(int j, int target_rows, int order_budget_m, bool exclude_documents = false) {
        if (exclude_documents) {
            if (order_budget_m != 0) throw std::runtime_error("document-node exclusion is implemented for m=0 only");
            return emit_lbsort_doc_rows_m0(j, target_rows);
        }
        LbsortStream& stream = streams_[j];
        constexpr long long kDistanceBatch = 8;
        while (static_cast<int>(stream.column.size()) < target_rows) {
            const long long position = static_cast<long long>(stream.column.size()) + 1;
            while (true) {
                long long target;
                const bool exhausted = stream.scored_pointer >= stream.materialized;
                if (!stream.scored_unemitted.empty()) {
                    const Scored candidate = stream.scored_unemitted.front();
                    const long long closer_emitted =
                        std::lower_bound(stream.emitted_sorted.begin(), stream.emitted_sorted.end(), candidate) - stream.emitted_sorted.begin();
                    const long long allowed_unknown = position + order_budget_m - closer_emitted - 1;
                    const long long due_rank = position - order_budget_m;
                    Scored due{};
                    if (due_rank >= 1)  // due_rank-th smallest of emitted + {candidate}
                        due = due_rank - 1 < closer_emitted ? stream.emitted_sorted[due_rank - 1]
                              : due_rank - 1 == closer_emitted ? candidate
                                                                : stream.emitted_sorted[due_rank - 2];
                    const long long candidate_count = lbsort_count_at_most(stream, candidate.first);
                    if (candidate_count == kUnknownCount) {
                        if (exhausted) { stream.needed_squared = candidate.first; return true; }
                        target = stream.scored_pointer + 1;
                    } else {
                        target = candidate_count - allowed_unknown;
                    }
                    if (due_rank >= 1) {
                        const long long due_count = lbsort_count_at_most(stream, due.first);
                        if (due_count == kUnknownCount) {
                            if (exhausted) { stream.needed_squared = due.first; return true; }
                            target = std::max(target, stream.scored_pointer + 1);
                        } else {
                            target = std::max(target, due_count);
                        }
                    }
                    if (target <= stream.scored_pointer) break;
                } else {
                    if (exhausted) { stream.needed_squared = stream.complete_squared; return true; }
                    target = stream.scored_pointer + 1;
                }
                target = std::min(std::max(target, stream.scored_pointer + kDistanceBatch), stream.materialized);
                lbsort_score_until(stream, j, target);
            }
            std::pop_heap(stream.scored_unemitted.begin(), stream.scored_unemitted.end(), std::greater<Scored>());
            const Scored emitted = stream.scored_unemitted.back();
            stream.scored_unemitted.pop_back();
            stream.emitted_sorted.insert(std::upper_bound(stream.emitted_sorted.begin(), stream.emitted_sorted.end(), emitted), emitted);
            const float distance = std::sqrt(std::max(0.0f, emitted.first));
            stream.column.push_back({distance, emitted.second});
            stream.upper_part.push(distance);
            if (static_cast<int>(stream.upper_part.size()) > order_budget_m) {
                stream.lower_part.push(stream.upper_part.top());
                stream.upper_part.pop();
            }
            stream.threshold.push_back(stream.lower_part.empty() ? 0.0f : stream.lower_part.top());
        }
        return false;
    }

    // Extension pass for blocked streams: materializes the band complete_squared <= key^2 < T'^2, with T' from the sample
    // (extension_factor times the materialized count) and above the needed value.
    void extend_lbsort_streams(const std::vector<int>& blocked_streams, const SearchOptions& options, QueryResult& result) {
        auto start = Clock::now();
        alignas(64) float upper_squared[kQueryVectors], lower_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) upper_squared[j] = lower_squared[j] = 0;
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < static_cast<int>(blocked_streams.size()); ++b) {
            const int j = blocked_streams[b];
            LbsortStream& stream = streams_[j];
            lower_squared[j] = stream.complete_squared;
            float upper = threshold_from_sample(j, options.lbsort_extension_factor * std::max<double>(1.0, stream.materialized));
            upper = std::max(upper, stream.needed_squared * 1.1025f);
            upper = std::max(upper, std::nextafter(stream.needed_squared, INFINITY));
            upper = std::max(upper, std::nextafter(stream.complete_squared, INFINITY));
            upper_squared[j] = upper;
        }
        if (lbsort_bound_mode_ == 2)
            ivfpq_lbsort_bound_pass(blocked_streams, upper_squared, lower_squared, 0, result);
        else if (lbsort_bound_mode_ >= 3)
            int8_ivfpq_lbsort_bound_pass(blocked_streams, upper_squared, lower_squared, 0, result);
        else if (lbsort_bound_mode_ == 1)
            pq_lbsort_bound_pass(blocked_streams, upper_squared, lower_squared, 0, result);
        else
            lbsort_bound_pass(blocked_streams, upper_squared, lower_squared, 0, result);
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < static_cast<int>(blocked_streams.size()); ++b)
            append_segment(blocked_streams[b], lower_squared[blocked_streams[b]], upper_squared[blocked_streams[b]]);
        result.lbsort.extension_streams += static_cast<int>(blocked_streams.size());
        result.lbsort.extension_passes += 1;
        result.lbsort.extension_ms += milliseconds_since(start);
    }

    // One pass over the int8 block data for the given streams (all threads). Per (block, stream): level-0 joint bound for
    // 16 lanes (level 0 decoded once per block, shared by 4 streams at a time), then levels 1..L for lanes whose bound is
    // still below the (generous) radius; key = max of the computed level bounds. sample_stride > 0: every sample_stride-th
    // block, radius infinite, key^2 of every lane written to sample_keys_. Otherwise every block; lanes with
    // lower_squared[j] <= key^2 < upper_squared[j] are appended to thread_materialized_[thread][j].
    void lbsort_bound_pass(const std::vector<int>& streams, const float* upper_squared, const float* lower_squared, long long sample_stride,
                           QueryResult& result) {
        const Int8CertificateIndex& index = *int8_certificate_;
        const int stream_count = static_cast<int>(streams.size());
        const int cascade_levels = lbsort_cascade_levels_;
        alignas(64) float generous_radius[kQueryVectors];
        for (int j : streams)
            generous_radius[j] = std::isinf(upper_squared[j]) ? INFINITY : std::nextafter(std::sqrt(upper_squared[j]) * (1.0f + 1e-5f), INFINITY);
        const bool sampling = sample_stride > 0;
        const long long blocks = sampling ? index.block_count / sample_stride : index.block_count;
        const int threads = omp_get_max_threads();
        if (static_cast<int>(thread_materialized_.size()) < threads) thread_materialized_.resize(threads);
        std::vector<std::array<double, kInt8Levels>> thread_counts(threads);
        const __m512 relative_slack = _mm512_set1_ps(1.0f - 1e-4f), absolute_slack = _mm512_set1_ps(1e-6f), zero = _mm512_setzero_ps();
#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
            long long counts[kInt8Levels] = {};  // (block, stream) evaluations per level, in lanes; on the stack (no false sharing)
            auto& materialized = thread_materialized_[thread];
            if (!sampling) {
                materialized.resize(kQueryVectors);
                for (int j : streams) materialized[j].clear();
            }
            alignas(64) float decoded[kInt8Levels][kLevelDimensions][kLanes];
            alignas(64) float key_lanes[kLanes];
#pragma omp for schedule(dynamic, sampling ? 8 : 256)
            for (long long b = 0; b < blocks; ++b) {
                const long long block = sampling ? b * sample_stride + sample_stride / 2 : b;
                const long long slot0 = block * kLanes;
                const int8_t* block_codes = index.codes + block * kDimension * kLanes;
                const float* block_beyond = index.beyond + block * kInt8Levels * kLanes;
                const float* block_error = index.error + block * kInt8Levels * kLanes;
                __m512 level0[kLevelDimensions];
                for (int d = 0; d < kLevelDimensions; ++d)
                    level0[d] = _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(block_codes + d * kLanes)))),
                        _mm512_set1_ps(index.step[d]));
                const __m512 beyond0 = _mm512_load_ps(block_beyond), error0 = _mm512_load_ps(block_error);
                unsigned decoded_levels = 1;
                for (int group = 0; group < stream_count; group += 4) {
                    const int group_size = std::min(4, stream_count - group);
                    int group_j[4];
                    for (int u = 0; u < 4; ++u) group_j[u] = streams[group + std::min(u, group_size - 1)];
                    const float* q0 = query_.projected_full[group_j[0]];
                    const float* q1 = query_.projected_full[group_j[1]];
                    const float* q2 = query_.projected_full[group_j[2]];
                    const float* q3 = query_.projected_full[group_j[3]];
                    __m512 level0_sum[4] = {zero, zero, zero, zero};
                    for (int d = 0; d < kLevelDimensions; ++d) {
                        const __m512 difference0 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q0[d]));
                        const __m512 difference1 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q1[d]));
                        const __m512 difference2 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q2[d]));
                        const __m512 difference3 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q3[d]));
                        level0_sum[0] = _mm512_fmadd_ps(difference0, difference0, level0_sum[0]);
                        level0_sum[1] = _mm512_fmadd_ps(difference1, difference1, level0_sum[1]);
                        level0_sum[2] = _mm512_fmadd_ps(difference2, difference2, level0_sum[2]);
                        level0_sum[3] = _mm512_fmadd_ps(difference3, difference3, level0_sum[3]);
                    }
                    for (int u = 0; u < group_size; ++u) {
                        const int j = group_j[u];
                        const float* qp = query_.projected_full[j];
                        __m512 sum = level0_sum[u];
                        const __m512 radius = _mm512_set1_ps(generous_radius[j]);
                        __m512 gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][0]), beyond0);
                        __m512 slackened = _mm512_fmsub_ps(_mm512_fmadd_ps(gap, gap, sum), relative_slack, absolute_slack);
                        __m512 reach = _mm512_add_ps(radius, error0);
                        __mmask16 mask = _mm512_cmp_ps_mask(slackened, _mm512_mul_ps(reach, reach), _CMP_LT_OQ);
                        counts[0] += kLanes;
                        if (!mask) continue;
                        // key = max over evaluated levels of max(0, sqrt(slackened_l) - e_l); the square roots are deferred to
                        // the (rare) blocks with a lane surviving every level.
                        __m512 slackened_by_level[kInt8Levels];
                        slackened_by_level[0] = slackened;
                        int last_level = 0;
                        for (int level = 1; level <= cascade_levels && mask; ++level) {
                            if (!(decoded_levels >> level & 1u)) {
                                for (int d = 0; d < kLevelDimensions; ++d) {
                                    const int dimension = level * kLevelDimensions + d;
                                    _mm512_store_ps(decoded[level][d],
                                                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(
                                                                      reinterpret_cast<const __m128i*>(block_codes + dimension * kLanes)))),
                                                                  _mm512_set1_ps(index.step[dimension])));
                                }
                                decoded_levels |= 1u << level;
                            }
                            __m512 partial[4] = {sum, zero, zero, zero};
                            for (int d = 0; d < kLevelDimensions; d += 4)
                                for (int u2 = 0; u2 < 4; ++u2) {
                                    const __m512 difference = _mm512_sub_ps(_mm512_load_ps(decoded[level][d + u2]),
                                                                            _mm512_set1_ps(qp[level * kLevelDimensions + d + u2]));
                                    partial[u2] = _mm512_fmadd_ps(difference, difference, partial[u2]);
                                }
                            sum = _mm512_add_ps(_mm512_add_ps(partial[0], partial[1]), _mm512_add_ps(partial[2], partial[3]));
                            gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][level]), _mm512_load_ps(block_beyond + level * kLanes));
                            slackened = _mm512_fmsub_ps(_mm512_fmadd_ps(gap, gap, sum), relative_slack, absolute_slack);
                            const __m512 error = _mm512_load_ps(block_error + level * kLanes);
                            reach = _mm512_add_ps(radius, error);
                            mask &= _mm512_cmp_ps_mask(slackened, _mm512_mul_ps(reach, reach), _CMP_LT_OQ);
                            slackened_by_level[level] = slackened;
                            last_level = level;
                            counts[level] += kLanes;
                        }
                        if (!mask) continue;
                        __m512 key = zero;
                        for (int level = 0; level <= last_level; ++level)
                            key = _mm512_max_ps(key, _mm512_sub_ps(_mm512_sqrt_ps(_mm512_max_ps(zero, slackened_by_level[level])),
                                                                   _mm512_load_ps(block_error + level * kLanes)));
                        key = _mm512_mul_ps(key, key);
                        if (sampling) {
                            _mm512_storeu_ps(sample_keys_[j].data() + b * kLanes, key);
                            continue;
                        }
                        _mm512_store_ps(key_lanes, key);
                        const float upper = upper_squared[j], lower = lower_squared[j];
                        unsigned remaining = mask;
                        while (remaining) {
                            const int lane = __builtin_ctz(remaining);
                            remaining &= remaining - 1;
                            const int row = index.lane_row[slot0 + lane];
                            const float key_squared = key_lanes[lane];
                            if (row >= 0 && key_squared < upper && key_squared >= lower)
                                materialized[j].push_back((static_cast<uint64_t>(float_bits(key_squared)) << 32) | static_cast<uint32_t>(row));
                        }
                    }
                }
            }
            for (int level = 0; level < kInt8Levels; ++level) thread_counts[thread][level] = static_cast<double>(counts[level]);
        }
        for (auto& counts : thread_counts) {
            result.work.level[0] += counts[0] * (kLevelDimensions + 3) / kDimension;
            for (int level = 1; level < kInt8Levels; ++level) result.work.level[level] += counts[level] * (kLevelDimensions + 2) / kDimension;
        }
    }

    // Rank-contract emission of one stream (port of PCARankCertificate::emit, emission loop). `candidates` holds
    // (LB^2, row) for every vector with LB^2 <= cutoff_squared (complete below the cutoff). Returns the number of
    // exact distances computed. Fills `column` with (distance, row) and `threshold` with t_j(r).
    double emit_stream(int j, std::vector<std::pair<float, int>>& candidates, float cutoff_squared, int order_budget_m, int depth,
                       std::vector<std::pair<float, int>>& column, std::vector<float>& threshold) {
        using Scored = std::pair<float, int>;  // (squared distance, row); ties by row
        std::sort(candidates.begin(), candidates.end());
        const long long sorted_count = static_cast<long long>(candidates.size());
        std::vector<float> sorted_lower_bounds(sorted_count);
        for (long long s = 0; s < sorted_count; ++s) sorted_lower_bounds[s] = candidates[s].first;
        constexpr long long kUnknownCount = std::numeric_limits<long long>::max() / 4;
        auto lower_bound_count_at_most = [&](float value) -> long long {
            if (value > cutoff_squared) return kUnknownCount;  // list incomplete above the cutoff
            return std::upper_bound(sorted_lower_bounds.begin(), sorted_lower_bounds.end(), value) - sorted_lower_bounds.begin();
        };
        std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> scored_unemitted;
        std::vector<Scored> emitted_sorted;
        emitted_sorted.reserve(depth);
        column.clear();
        threshold.clear();
        long long scored_pointer = 0;
        double exact_count = 0;
        constexpr long long kDistanceBatch = 8;
        std::priority_queue<float> lower_part;                                          // the r + 1 - m smallest
        std::priority_queue<float, std::vector<float>, std::greater<float>> upper_part;  // the m largest
        for (int position = 1; position <= depth; ++position) {
            while (true) {
                long long target;
                if (!scored_unemitted.empty()) {
                    const Scored candidate = scored_unemitted.top();
                    const long long closer_emitted =
                        std::lower_bound(emitted_sorted.begin(), emitted_sorted.end(), candidate) - emitted_sorted.begin();
                    const long long allowed_unknown = position + order_budget_m - closer_emitted - 1;
                    const long long due_rank = position - order_budget_m;
                    Scored due{};
                    if (due_rank >= 1)  // due_rank-th smallest of emitted + {candidate}
                        due = due_rank - 1 < closer_emitted ? emitted_sorted[due_rank - 1]
                              : due_rank - 1 == closer_emitted ? candidate
                                                                : emitted_sorted[due_rank - 2];
                    const long long candidate_count = lower_bound_count_at_most(candidate.first);
                    target = candidate_count == kUnknownCount ? scored_pointer + 1 : candidate_count - allowed_unknown;
                    if (due_rank >= 1) {
                        const long long due_count = lower_bound_count_at_most(due.first);
                        target = std::max(target, due_count == kUnknownCount ? scored_pointer + 1 : due_count);
                    }
                    if (target <= scored_pointer) break;
                } else {
                    target = scored_pointer + 1;
                }
                if (scored_pointer >= sorted_count) throw std::runtime_error("stream cutoff too small");
                target = std::min(std::max(target, scored_pointer + kDistanceBatch), sorted_count);
                for (long long s = scored_pointer; s < target; ++s) {
                    const int row = candidates[s].second;
                    scored_unemitted.push({squared_distance(query_.vectors[j], data_.base.row(row)), row});
                }
                exact_count += static_cast<double>(target - scored_pointer);
                scored_pointer = target;
            }
            const Scored emitted = scored_unemitted.top();
            scored_unemitted.pop();
            emitted_sorted.insert(std::upper_bound(emitted_sorted.begin(), emitted_sorted.end(), emitted), emitted);
            const float distance = std::sqrt(std::max(0.0f, emitted.first));
            column.push_back({distance, emitted.second});
            upper_part.push(distance);
            if (static_cast<int>(upper_part.size()) > order_budget_m) { lower_part.push(upper_part.top()); upper_part.pop(); }
            threshold.push_back(lower_part.empty() ? 0.0f : lower_part.top());
        }
        return exact_count;
    }

    // int8 cascade over all clusters with radius U_j = sqrt(cutoff_squared[j]); returns, per stream, (LB^2, row) of every
    // vector surviving all 8 levels (LB = max(level-7 joint bound, ring bound), with the same float slack).
    std::vector<std::vector<std::pair<float, int>>> int8_stream_bound_pass(const std::vector<float>& cutoff_squared, QueryResult& result) {
        const Int8CertificateIndex& index = *int8_certificate_;
        const int clusters = index.cluster_count;
        alignas(64) float radii[kQueryVectors], radius_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) {
            radii[j] = std::nextafter(std::sqrt(cutoff_squared[j]) * (1.0f + 1e-6f), INFINITY);
            radius_squared[j] = radii[j] * radii[j];
        }
        const int threads = omp_get_max_threads();
        std::vector<std::vector<std::vector<std::pair<float, int>>>> thread_candidates(threads);
        std::vector<std::array<double, kInt8Levels + 1>> thread_counts(threads);
        std::vector<double> thread_bytes(threads, 0.0);
        long long skipped_pairs = 0;
        const __m512 relative_slack = _mm512_set1_ps(1.0f - 1e-4f), absolute_slack = _mm512_set1_ps(1e-6f);
#pragma omp parallel reduction(+ : skipped_pairs)
        {
            const int thread = omp_get_thread_num();
            auto& counts = thread_counts[thread];
            counts.fill(0.0);
            auto& candidates = thread_candidates[thread];
            candidates.assign(kQueryVectors, {});
            alignas(64) float decoded[kInt8Levels][kLevelDimensions][kLanes];
            alignas(64) float joint_lanes[kLanes], error_lanes[kLanes], ring_lanes[kLanes];
#pragma omp for schedule(dynamic, 16)
            for (int c = 0; c < clusters; ++c) {
                const float* centroid_distance = cluster_distance_.data() + static_cast<size_t>(c) * kQueryVectors;
                int active[kQueryVectors], active_count = 0;
                for (int j = 0; j < kQueryVectors; ++j) {
                    const float gap = centroid_distance[j] - index.cluster_radius[c];
                    if (!(gap > 0 && gap * (1.0f - 1e-5f) - 1e-6f >= radii[j])) active[active_count++] = j;
                }
                const long long first = index.cluster_first_block[c], end = index.cluster_first_block[c + 1];
                skipped_pairs += static_cast<long long>(kQueryVectors - active_count) * (end - first) * kLanes;
                if (active_count == 0) continue;
                for (long long block = first; block < end; ++block) {
                    const long long slot0 = block * kLanes;
                    const int8_t* block_codes = index.codes + block * kDimension * kLanes;
                    const float* block_beyond = index.beyond + block * kInt8Levels * kLanes;
                    const float* block_error = index.error + block * kInt8Levels * kLanes;
                    __m512 level0[kLevelDimensions];
                    for (int d = 0; d < kLevelDimensions; ++d)
                        level0[d] = _mm512_mul_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(block_codes + d * kLanes)))),
                            _mm512_set1_ps(index.step[d]));
                    const __m512 beyond0 = _mm512_load_ps(block_beyond), error0 = _mm512_load_ps(block_error);
                    const __m512 ring = _mm512_loadu_ps(index.ring_radius + slot0);
                    unsigned decoded_levels = 1;
                    thread_bytes[thread] += kLevelDimensions * kLanes + 3 * kLanes * sizeof(float);
                    for (int a = 0; a < active_count; ++a) {
                        const int j = active[a];
                        const float* qp = query_.projected_full[j];
                        __m512 sum = _mm512_setzero_ps();
                        for (int d = 0; d < kLevelDimensions; ++d) {
                            const __m512 difference = _mm512_sub_ps(level0[d], _mm512_set1_ps(qp[d]));
                            sum = _mm512_fmadd_ps(difference, difference, sum);
                        }
                        const __m512 radius = _mm512_set1_ps(radii[j]);
                        __m512 gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][0]), beyond0);
                        __m512 joint = _mm512_fmadd_ps(gap, gap, sum);
                        __m512 error = error0;
                        __m512 reach = _mm512_add_ps(radius, error);
                        __mmask16 mask = _mm512_cmp_ps_mask(_mm512_fmsub_ps(joint, relative_slack, absolute_slack),
                                                            _mm512_mul_ps(reach, reach), _CMP_LT_OQ);
                        const __m512 ring_gap = _mm512_sub_ps(_mm512_set1_ps(centroid_distance[j]), ring);
                        const __m512 ring_bound = _mm512_fmsub_ps(_mm512_mul_ps(ring_gap, ring_gap), relative_slack, absolute_slack);
                        mask &= _mm512_cmp_ps_mask(ring_bound, _mm512_set1_ps(radius_squared[j]), _CMP_LT_OQ);
                        counts[0] += kLanes;
                        for (int level = 1; level < kInt8Levels && mask; ++level) {
                            if (!(decoded_levels >> level & 1u)) {
                                for (int d = 0; d < kLevelDimensions; ++d) {
                                    const int dimension = level * kLevelDimensions + d;
                                    _mm512_store_ps(decoded[level][d],
                                                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(
                                                                      reinterpret_cast<const __m128i*>(block_codes + dimension * kLanes)))),
                                                                  _mm512_set1_ps(index.step[dimension])));
                                }
                                decoded_levels |= 1u << level;
                                thread_bytes[thread] += kLevelDimensions * kLanes + 2 * kLanes * sizeof(float);
                            }
                            __m512 partial[4] = {sum, _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                            for (int d = 0; d < kLevelDimensions; d += 4)
                                for (int u = 0; u < 4; ++u) {
                                    const __m512 difference = _mm512_sub_ps(_mm512_load_ps(decoded[level][d + u]),
                                                                            _mm512_set1_ps(qp[level * kLevelDimensions + d + u]));
                                    partial[u] = _mm512_fmadd_ps(difference, difference, partial[u]);
                                }
                            sum = _mm512_add_ps(_mm512_add_ps(partial[0], partial[1]), _mm512_add_ps(partial[2], partial[3]));
                            gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][level]), _mm512_load_ps(block_beyond + level * kLanes));
                            joint = _mm512_fmadd_ps(gap, gap, sum);
                            error = _mm512_load_ps(block_error + level * kLanes);
                            reach = _mm512_add_ps(radius, error);
                            mask &= _mm512_cmp_ps_mask(_mm512_fmsub_ps(joint, relative_slack, absolute_slack), _mm512_mul_ps(reach, reach),
                                                       _CMP_LT_OQ);
                            counts[level] += kLanes;
                        }
                        if (!mask) continue;
                        _mm512_store_ps(joint_lanes, _mm512_fmsub_ps(joint, relative_slack, absolute_slack));
                        _mm512_store_ps(error_lanes, error);
                        _mm512_store_ps(ring_lanes, ring_bound);
                        unsigned remaining = mask;
                        while (remaining) {
                            const int lane = __builtin_ctz(remaining);
                            remaining &= remaining - 1;
                            const float joint_gap = std::max(0.0f, std::sqrt(std::max(0.0f, joint_lanes[lane])) - error_lanes[lane]);
                            const float lower_bound_squared = std::max(joint_gap * joint_gap, std::max(0.0f, ring_lanes[lane]));
                            candidates[j].push_back({lower_bound_squared, index.lane_row[slot0 + lane]});
                            counts[kInt8Levels] += 1;
                        }
                    }
                }
            }
        }
        std::vector<std::vector<std::pair<float, int>>> merged(kQueryVectors);
        for (int j = 0; j < kQueryVectors; ++j) {
            size_t total = 0;
            for (auto& per_thread : thread_candidates) total += per_thread[j].size();
            merged[j].reserve(total);
            for (auto& per_thread : thread_candidates) merged[j].insert(merged[j].end(), per_thread[j].begin(), per_thread[j].end());
        }
        for (double bytes : thread_bytes) result.certificate_bytes += bytes;
        for (auto& counts : thread_counts) {
            result.work.level[0] += counts[0] * (kLevelDimensions + 3) / kDimension;
            for (int level = 1; level < kInt8Levels; ++level) result.work.level[level] += counts[level] * (kLevelDimensions + 2) / kDimension;
            result.certificate_survivors += static_cast<long long>(counts[kInt8Levels]);
        }
        result.clusters_skipped_fraction =
            static_cast<double>(skipped_pairs) / (static_cast<double>(index.block_count) * kLanes * kQueryVectors);
        return merged;
    }
    void score_passages(const std::vector<int>& passages, QueryResult& result) {
        const int count = static_cast<int>(passages.size());
        double vectors = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : vectors)
        for (int i = 0; i < count; ++i) {
            const int p = passages[i];
            passage_score_[p] = chamfer_score(query_, data_.base, data_.base_squared_norms.data(), data_.passage_offsets[p],
                                              data_.passage_offsets[p + 1]);
            vectors += static_cast<double>(data_.passage_offsets[p + 1] - data_.passage_offsets[p]);
        }
        result.passages_scored += count;
        result.work.scoring += vectors * kQueryVectors;
    }

    // Returns the passages not yet scored that own a vector v with ||q_j - v|| < radii[j] for some j.
    // int8 variant: same contract as certificate_pass. Level 0 of each block is decoded once into 16 registers and
    // shared by all active query vectors; deeper levels are decoded lazily (once per block) into an L1 buffer.
    std::vector<int> int8_certificate_pass(const std::vector<float>& radii, QueryResult& result) {
        const Int8CertificateIndex& index = *int8_certificate_;
        const int clusters = index.cluster_count;
        alignas(64) float radius_squared[kQueryVectors], include_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) {
            radius_squared[j] = radii[j] * radii[j];
            include_squared[j] = radius_squared[j] * (1.0f + 1e-5f) + 1e-6f;
        }
        const int threads = omp_get_max_threads();
        std::vector<std::vector<int>> thread_missed(threads);
        std::vector<std::array<double, kInt8Levels + 1>> thread_counts(threads);
        std::vector<double> thread_bytes(threads, 0.0);
        long long skipped_pairs = 0;
        const __m512 relative_slack = _mm512_set1_ps(1.0f - 1e-4f), absolute_slack = _mm512_set1_ps(1e-6f);
#pragma omp parallel reduction(+ : skipped_pairs)
        {
            const int thread = omp_get_thread_num();
            auto& counts = thread_counts[thread];
            counts.fill(0.0);
            auto& missed = thread_missed[thread];
            missed.clear();
            alignas(64) float decoded[kInt8Levels][kLevelDimensions][kLanes];
            float centroid_distance[kQueryVectors];
#pragma omp for schedule(dynamic, 16)
            for (int c = 0; c < clusters; ++c) {
                const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
                int active[kQueryVectors], active_count = 0;
                for (int j = 0; j < kQueryVectors; ++j) {
                    centroid_distance[j] = std::sqrt(squared_distance(query_.vectors[j], centroid));
                    const float gap = centroid_distance[j] - index.cluster_radius[c];
                    if (!(gap > 0 && gap * (1.0f - 1e-5f) - 1e-6f >= radii[j])) active[active_count++] = j;
                }
                const long long first = index.cluster_first_block[c], end = index.cluster_first_block[c + 1];
                skipped_pairs += static_cast<long long>(kQueryVectors - active_count) * (end - first) * kLanes;
                if (active_count == 0) continue;
                for (long long block = first; block < end; ++block) {
                    const long long slot0 = block * kLanes;
                    const int8_t* block_codes = index.codes + block * kDimension * kLanes;
                    const float* block_beyond = index.beyond + block * kInt8Levels * kLanes;
                    const float* block_error = index.error + block * kInt8Levels * kLanes;
                    __m512 level0[kLevelDimensions];
                    for (int d = 0; d < kLevelDimensions; ++d)
                        level0[d] = _mm512_mul_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(block_codes + d * kLanes)))),
                            _mm512_set1_ps(index.step[d]));
                    const __m512 beyond0 = _mm512_load_ps(block_beyond), error0 = _mm512_load_ps(block_error);
                    const __m512 ring = _mm512_loadu_ps(index.ring_radius + slot0);
                    unsigned decoded_levels = 1;
                    thread_bytes[thread] += kLevelDimensions * kLanes + 3 * kLanes * sizeof(float);  // codes + beyond + error + ring
                    // Level 0 for 4 query vectors at a time: 4 independent FMA chains instead of one 16-long chain.
                    for (int group = 0; group < active_count; group += 4) {
                        const int group_size = std::min(4, active_count - group);
                        int group_j[4];
                        for (int u = 0; u < 4; ++u) group_j[u] = active[group + std::min(u, group_size - 1)];
                        const float* q0 = query_.projected_full[group_j[0]];
                        const float* q1 = query_.projected_full[group_j[1]];
                        const float* q2 = query_.projected_full[group_j[2]];
                        const float* q3 = query_.projected_full[group_j[3]];
                        __m512 level0_sum[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                        for (int d = 0; d < kLevelDimensions; ++d) {
                            const __m512 difference0 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q0[d]));
                            const __m512 difference1 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q1[d]));
                            const __m512 difference2 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q2[d]));
                            const __m512 difference3 = _mm512_sub_ps(level0[d], _mm512_set1_ps(q3[d]));
                            level0_sum[0] = _mm512_fmadd_ps(difference0, difference0, level0_sum[0]);
                            level0_sum[1] = _mm512_fmadd_ps(difference1, difference1, level0_sum[1]);
                            level0_sum[2] = _mm512_fmadd_ps(difference2, difference2, level0_sum[2]);
                            level0_sum[3] = _mm512_fmadd_ps(difference3, difference3, level0_sum[3]);
                        }
                      for (int u = 0; u < group_size; ++u) {
                        const int j = group_j[u];
                        const float* qp = query_.projected_full[j];
                        __m512 sum = level0_sum[u];
                        // Joint bound: (prefix, beyond) is a point in R^17; its distance to (prefix(q), beyond(q)) minus the
                        // prefix quantization error is a lower bound, so survive iff S' < (t + error)^2 (no sqrt).
                        const __m512 radius = _mm512_set1_ps(radii[j]);
                        __m512 gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][0]), beyond0);
                        __m512 joint = _mm512_fmadd_ps(gap, gap, sum);
                        __m512 reach = _mm512_add_ps(radius, error0);
                        __mmask16 mask = _mm512_cmp_ps_mask(_mm512_fmsub_ps(joint, relative_slack, absolute_slack),
                                                            _mm512_mul_ps(reach, reach), _CMP_LT_OQ);
                        const __m512 ring_gap = _mm512_sub_ps(_mm512_set1_ps(centroid_distance[j]), ring);
                        mask &= _mm512_cmp_ps_mask(_mm512_fmsub_ps(_mm512_mul_ps(ring_gap, ring_gap), relative_slack, absolute_slack),
                                                   _mm512_set1_ps(radius_squared[j]), _CMP_LT_OQ);
                        counts[0] += kLanes;
                        for (int level = 1; level < kInt8Levels && mask; ++level) {
                            if (!(decoded_levels >> level & 1u)) {
                                for (int d = 0; d < kLevelDimensions; ++d) {
                                    const int dimension = level * kLevelDimensions + d;
                                    _mm512_store_ps(decoded[level][d],
                                                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(
                                                                      reinterpret_cast<const __m128i*>(block_codes + dimension * kLanes)))),
                                                                  _mm512_set1_ps(index.step[dimension])));
                                }
                                decoded_levels |= 1u << level;
                                thread_bytes[thread] += kLevelDimensions * kLanes + 2 * kLanes * sizeof(float);  // codes + beyond + error
                            }
                            __m512 partial[4] = {sum, _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                            for (int d = 0; d < kLevelDimensions; d += 4) {
                                for (int u2 = 0; u2 < 4; ++u2) {
                                    const __m512 difference = _mm512_sub_ps(_mm512_load_ps(decoded[level][d + u2]),
                                                                            _mm512_set1_ps(qp[level * kLevelDimensions + d + u2]));
                                    partial[u2] = _mm512_fmadd_ps(difference, difference, partial[u2]);
                                }
                            }
                            sum = _mm512_add_ps(_mm512_add_ps(partial[0], partial[1]), _mm512_add_ps(partial[2], partial[3]));
                            gap = _mm512_sub_ps(_mm512_set1_ps(query_.beyond_full[j][level]), _mm512_load_ps(block_beyond + level * kLanes));
                            joint = _mm512_fmadd_ps(gap, gap, sum);
                            reach = _mm512_add_ps(radius, _mm512_load_ps(block_error + level * kLanes));
                            mask &= _mm512_cmp_ps_mask(_mm512_fmsub_ps(joint, relative_slack, absolute_slack), _mm512_mul_ps(reach, reach),
                                                       _CMP_LT_OQ);
                            counts[level] += kLanes;
                        }
                        unsigned remaining = mask;
                        while (remaining) {
                            const int lane = __builtin_ctz(remaining);
                            remaining &= remaining - 1;
                            const int passage = index.lane_passage[slot0 + lane];
                            if (scored_stamp_[passage] == epoch_ || missed_stamp_[passage] == epoch_) continue;
                            counts[kInt8Levels] += 1;
                            if (squared_distance(query_.vectors[j], data_.base.row(index.lane_row[slot0 + lane])) < include_squared[j]) {
                                missed_stamp_[passage] = epoch_;  // benign race: duplicates removed below
                                missed.push_back(passage);
                            }
                        }
                    }
                      }
                }
            }
        }
        std::vector<int> all_missed;
        for (auto& missed : thread_missed) all_missed.insert(all_missed.end(), missed.begin(), missed.end());
        std::sort(all_missed.begin(), all_missed.end());
        all_missed.erase(std::unique(all_missed.begin(), all_missed.end()), all_missed.end());
        result.work.cluster_bounds = static_cast<double>(clusters) * kQueryVectors;
        for (double bytes : thread_bytes) result.certificate_bytes += bytes;
        for (auto& counts : thread_counts) {
            result.work.level[0] += counts[0] * (kLevelDimensions + 3) / kDimension;  // 16 dims + error/beyond + ring
            for (int level = 1; level < kInt8Levels; ++level) result.work.level[level] += counts[level] * (kLevelDimensions + 2) / kDimension;
            result.work.exact += counts[kInt8Levels];
            result.certificate_survivors += static_cast<long long>(counts[kInt8Levels]);
        }
        result.clusters_skipped_fraction =
            static_cast<double>(skipped_pairs) / (static_cast<double>(index.block_count) * kLanes * kQueryVectors);
        return all_missed;
    }

    std::vector<int> certificate_pass(const std::vector<float>& radii, QueryResult& result) {
        const CertificateIndex& index = *certificate_;
        const int clusters = index.cluster_count;
        alignas(64) float radius_squared[kQueryVectors], include_squared[kQueryVectors];
        for (int j = 0; j < kQueryVectors; ++j) {
            radius_squared[j] = radii[j] * radii[j];
            include_squared[j] = radius_squared[j] * (1.0f + 1e-5f) + 1e-6f;  // keep borderline vectors
        }
        cluster_distance_.resize(static_cast<size_t>(clusters) * kQueryVectors);
        const int threads = omp_get_max_threads();
        std::vector<std::vector<int>> thread_missed(threads);
        std::vector<std::array<double, kLevels + 2>> thread_counts(threads);
        long long skipped_pairs = 0;
#pragma omp parallel reduction(+ : skipped_pairs)
        {
            const int thread = omp_get_thread_num();
            auto& counts = thread_counts[thread];
            counts.fill(0.0);
            auto& missed = thread_missed[thread];
            missed.clear();
#pragma omp for schedule(dynamic, 16)
            for (int c = 0; c < clusters; ++c) {
                const float* centroid = index.centroids.data() + static_cast<size_t>(c) * kDimension;
                float* distances = cluster_distance_.data() + static_cast<size_t>(c) * kQueryVectors;
                int active[kQueryVectors], active_count = 0;
                for (int j = 0; j < kQueryVectors; ++j) {
                    distances[j] = std::sqrt(squared_distance(query_.vectors[j], centroid));
                    const float gap = distances[j] - index.cluster_radius[c];
                    if (!(gap > 0 && gap * (1.0f - 1e-5f) - 1e-6f >= radii[j])) active[active_count++] = j;
                }
                const long long first = index.cluster_first_block[c], end = index.cluster_first_block[c + 1];
                skipped_pairs += static_cast<long long>(kQueryVectors - active_count) * (end - first) * kLanes;
                for (long long block = first; block < end; ++block) {
                    const long long slot0 = block * kLanes;
                    for (int a = 0; a < active_count; ++a) {
                        const int j = active[a];
                        const float* qp = query_.projected[j];
                        alignas(64) float prefix[kLanes], bound[kLanes];
                        const float centroid_distance = distances[j];
                        // Level 0: ring bound and PCA-16 bound.
                        {
                            const float* coordinates = index.level_coordinates[0] + block * kLevelDimensions * kLanes;
                            const float* beyond = index.level_beyond[0] + slot0;
                            const float* ring = index.ring_radius + slot0;
                            const float query_beyond = query_.beyond[j][0];
#pragma omp simd
                            for (int lane = 0; lane < kLanes; ++lane) prefix[lane] = 0.f;
                            for (int d = 0; d < kLevelDimensions; ++d) {
                                const float q = qp[d];
#pragma omp simd
                                for (int lane = 0; lane < kLanes; ++lane) {
                                    float difference = coordinates[d * kLanes + lane] - q;
                                    prefix[lane] += difference * difference;
                                }
                            }
#pragma omp simd
                            for (int lane = 0; lane < kLanes; ++lane) {
                                float gap = query_beyond - beyond[lane];
                                float ring_gap = centroid_distance - ring[lane];
                                bound[lane] = std::max(prefix[lane] + gap * gap, ring_gap * ring_gap);
                            }
                        }
                        counts[0] += kLanes;
                        unsigned mask = 0;
                        for (int lane = 0; lane < kLanes; ++lane)
                            if (bound[lane] * (1.0f - 1e-4f) - 1e-6f < radius_squared[j]) mask |= 1u << lane;
                        for (int level = 1; level < kLevels && mask; ++level) {
                            const float* coordinates = index.level_coordinates[level] + block * kLevelDimensions * kLanes;
                            const float* beyond = index.level_beyond[level] + slot0;
                            const float query_beyond = query_.beyond[j][level];
                            for (int d = 0; d < kLevelDimensions; ++d) {
                                const float q = qp[level * kLevelDimensions + d];
#pragma omp simd
                                for (int lane = 0; lane < kLanes; ++lane) {
                                    float difference = coordinates[d * kLanes + lane] - q;
                                    prefix[lane] += difference * difference;
                                }
                            }
#pragma omp simd
                            for (int lane = 0; lane < kLanes; ++lane) {
                                float gap = query_beyond - beyond[lane];
                                bound[lane] = prefix[lane] + gap * gap;
                            }
                            counts[level] += kLanes;
                            unsigned next = 0;
                            for (int lane = 0; lane < kLanes; ++lane)
                                if ((mask >> lane & 1u) && bound[lane] * (1.0f - 1e-4f) - 1e-6f < radius_squared[j]) next |= 1u << lane;
                            mask = next;
                        }
                        while (mask) {
                            const int lane = __builtin_ctz(mask);
                            mask &= mask - 1;
                            const int passage = index.lane_passage[slot0 + lane];
                            if (scored_stamp_[passage] == epoch_ || missed_stamp_[passage] == epoch_) continue;
                            counts[kLevels] += 1;
                            if (squared_distance(query_.vectors[j], data_.base.row(index.lane_row[slot0 + lane])) < include_squared[j]) {
                                missed_stamp_[passage] = epoch_;  // benign race: duplicates removed below
                                missed.push_back(passage);
                            }
                        }
                    }
                }
            }
        }
        std::vector<int> all_missed;
        for (auto& missed : thread_missed) all_missed.insert(all_missed.end(), missed.begin(), missed.end());
        std::sort(all_missed.begin(), all_missed.end());
        all_missed.erase(std::unique(all_missed.begin(), all_missed.end()), all_missed.end());
        result.work.cluster_bounds = static_cast<double>(clusters) * kQueryVectors;
        for (auto& counts : thread_counts) {
            result.work.level[0] += counts[0] * (kLevelDimensions + 3) / kDimension;  // 16 dims + beyond gap + ring
            for (int level = 1; level < kLevels; ++level) result.work.level[level] += counts[level] * (kLevelDimensions + 2) / kDimension;
            result.work.exact += counts[kLevels];
            result.certificate_survivors += static_cast<long long>(counts[kLevels]);
        }
        result.clusters_skipped_fraction =
            static_cast<double>(skipped_pairs) / (static_cast<double>(index.block_count) * kLanes * kQueryVectors);
        return all_missed;
    }

    const Dataset& data_;
    hnswlib::HierarchicalNSW<float>* hnsw_;
    const CertificateIndex* certificate_;
    const Int8CertificateIndex* int8_certificate_;
    const Pq32Index* pq32_index_;
    const IvfPqIndex* ivf_index_;
    const int8ivf::Index* int8_index_ = nullptr;
    PreparedQuery query_;
    int8ivf::Query int8_query_;
    int epoch_ = 0;
    std::vector<int> scored_stamp_, missed_stamp_, first_seen_row_;
    std::vector<float> passage_score_;
    std::vector<float> cluster_distance_;
    std::vector<int> cluster_vector_count_;
    // ta_pca128_int8_lbsort_m<m>
    int lbsort_cascade_levels_ = 7;
    long long lbsort_sample_stride_ = 256;
    long long lbsort_target_ = 32768;
    std::vector<std::vector<float>> sample_keys_;                  // [stream][sample lane]
    std::vector<std::vector<std::vector<uint64_t>>> thread_materialized_;  // [thread][stream]
    std::vector<LbsortStream> streams_;
    std::vector<unsigned int> stream_doc_seen_;  // [stream][passage], stamped once per emission round
#ifdef R9_PARALLEL_EMIT
    std::vector<long long> emit_prev_consumed_;  // per-stream candidates consumed in the previous TA batch
    std::vector<int> bsp_task_row_;
    std::vector<unsigned char> bsp_task_stream_;
    std::vector<float> bsp_task_d2_;
    std::vector<long long> bsp_offsets_;
#endif
#ifdef R9_PASSAGE_PRUNE
    std::vector<float> passage_best_;  // [stream][passage]: best exact squared distance scored so far
#endif
    unsigned int stream_doc_token_ = 0;
    std::vector<float> pq_lookup_table_;  // [subspace][centroid][query-vector]
    std::vector<float> ivfpq_lut_;          // inner products <q_j, residual-centroid>
    std::vector<float> ivfpq_center_qc2_;   // [coarse centre][query-vector]
    // ta_ivfpq_bf_m0_doc
    std::vector<float> ivfpq_lut_perq_;     // [query-vector][subspace][residual-centroid]
    std::vector<float> grp_lut_;            // [subspace][group-centroid][query-vector]
    std::vector<float> ivfpq_cluster_bound2_;  // [coarse centre][query-vector]
    std::vector<float> bf_group_bounds_;    // [query-vector][group], transient during prepare
    std::vector<int32_t> bf_group_order_;   // [query-vector][group], ordered by bound bin
    std::vector<int32_t> bf_bin_start_;     // [query-vector][bin + 1]
    int bf_bin_count_ = 512;
    float bf_bin_width2_ = 0.0025f;
    std::vector<BestFirstStream> bf_streams_;
    int lbsort_bound_mode_ = 0;             // 0 = PCA128 int8, 1 = PQ32, 2 = IVF residual PQ
    int int8_kernel_mode_ = 2;              // 2 = norm-aware, 3 = Cauchy only, 4 = max(Cauchy, plain)
    int bucket_bits_ = 16;                  // bucket cap = 1 << bucket_bits_
    int bucket_div_ = 4;                    // target entries per bucket = bucket_div_
    int emit_batch_ = 0;                    // 0 = original scalar doc emission; N>0 = batch N candidates + prefetch
    bool ivfpq_tight_bound_ = false;
};

// ---------------------------------------------------------------- main
static std::vector<int> parse_integers(const std::string& text) {
    std::vector<int> values;
    size_t start = 0;
    while (start < text.size()) {
        size_t comma = text.find(',', start);
        if (comma == std::string::npos) comma = text.size();
        values.push_back(std::stoi(text.substr(start, comma - start)));
        start = comma + 1;
    }
    return values;
}
static std::vector<std::string> parse_strings(const std::string& text) {
    std::vector<std::string> values;
    size_t start = 0;
    while (start < text.size()) {
        size_t comma = text.find(',', start);
        if (comma == std::string::npos) comma = text.size();
        values.push_back(text.substr(start, comma - start));
        start = comma + 1;
    }
    return values;
}

int main(int argc, char** argv) {
    std::string directory = ".", base_path, queries_path, offsets_path, hnsw_path, pca_mean_path,
                pca_components_path, centroids_path, assignment_path, ground_truth_passages_path, ground_truth_scores_path,
                output_path = "chamfer_results.tsv", methods_text = "flat_scan,hnsw_ta_pca64_cascade_m0", k_text = "10,100";
    SearchOptions options;
    int query_limit = -1, flat_scan_queries = -1, warmup_queries = 20;
    std::vector<int> query_ids;
    int pq_training_sample = 1000000, pq_iterations = 25;
    std::string ivf_dir, int8_dir;
    double int8_clip_deviations = 6.0;
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + argument);
            return argv[++i];
        };
        if (argument == "--directory") directory = next();
        else if (argument == "--base") base_path = next();
        else if (argument == "--queries") queries_path = next();
        else if (argument == "--passage-offsets") offsets_path = next();
        else if (argument == "--hnsw") hnsw_path = next();
        else if (argument == "--pca-mean") pca_mean_path = next();
        else if (argument == "--pca-components") pca_components_path = next();
        else if (argument == "--kmeans-centroids") centroids_path = next();
        else if (argument == "--kmeans-assignment") assignment_path = next();
        else if (argument == "--ground-truth-passages") ground_truth_passages_path = next();
        else if (argument == "--ground-truth-scores") ground_truth_scores_path = next();
        else if (argument == "--output") output_path = next();
        else if (argument == "--methods") methods_text = next();
        else if (argument == "--k") k_text = next();
        else if (argument == "--initial-list") options.initial_list = std::stoi(next());
        else if (argument == "--max-list") options.max_list = std::stoi(next());
        else if (argument == "--ta-row-batch") options.ta_row_batch = std::stoi(next());
        else if (argument == "--queries-limit") query_limit = std::stoi(next());
        else if (argument == "--query-ids") query_ids = parse_integers(next());
        else if (argument == "--flat-scan-queries") flat_scan_queries = std::stoi(next());
        else if (argument == "--warmup-queries") warmup_queries = std::stoi(next());
        else if (argument == "--int8-clip") int8_clip_deviations = std::stod(next());
        else if (argument == "--lbsort-levels") options.lbsort_cascade_levels = std::stoi(next());
        else if (argument == "--lbsort-target") options.lbsort_target = std::stoll(next());
        else if (argument == "--lbsort-sample-stride") options.lbsort_sample_stride = std::stoi(next());
        else if (argument == "--lbsort-extension-factor") options.lbsort_extension_factor = std::stod(next());
        else if (argument == "--ivfpq-tight-bound") options.ivfpq_tight_bound = true;
        else if (argument == "--pq-training-sample") pq_training_sample = std::stoi(next());
        else if (argument == "--pq-iterations") pq_iterations = std::stoi(next());
        else if (argument == "--ivf-dir") ivf_dir = next();
        else if (argument == "--int8-dir") int8_dir = next();
        else throw std::runtime_error("unknown argument " + argument);
    }
    auto default_path = [&](std::string& path, const std::string& name) { if (path.empty()) path = directory + "/" + name; };
    default_path(base_path, "hnsw/lotte_base.fbin");
    default_path(queries_path, "hnsw/lotte_queries.fbin");
    default_path(offsets_path, "bench/passage_offsets.i64");
    default_path(hnsw_path, "hnsw/lotte_hnsw_M16_efc200.bin");
    default_path(pca_mean_path, "bench/pca_mean.f32");
    default_path(pca_components_path, "bench/pca_components.f32");
    default_path(centroids_path, "layout/kmeans65536_centroids.f32");
    default_path(assignment_path, "layout/kmeans65536_assignment.i32");
    default_path(ground_truth_passages_path, "bench/ground_truth_passages_top1000.i32");
    default_path(ground_truth_scores_path, "bench/ground_truth_scores_top1000.f32");
    const std::vector<std::string> methods = parse_strings(methods_text);
    const std::vector<int> k_values = parse_integers(k_text);
    auto uses = [&](const std::string& name) { return std::find(methods.begin(), methods.end(), name) != methods.end(); };

    auto load_start = Clock::now();
    Dataset data;
    data.base = load_fbin(base_path);
    data.queries = load_fbin(queries_path);
    data.query_count = static_cast<int>(data.queries.rows / kQueryVectors);
    data.passage_offsets = read_raw<long long>(offsets_path);
    data.passage_count = static_cast<int>(data.passage_offsets.size()) - 1;
    if (data.passage_offsets.back() != data.base.rows || data.base.columns != kDimension)
        throw std::runtime_error("passage offsets / base mismatch");
    data.row_to_passage.resize(data.base.rows);
    data.base_squared_norms.resize(data.base.rows);
#pragma omp parallel for schedule(static)
    for (int p = 0; p < data.passage_count; ++p)
        for (long long r = data.passage_offsets[p]; r < data.passage_offsets[p + 1]; ++r) {
            data.row_to_passage[r] = p;
            const float* x = data.base.row(r);
            double norm = 0;
            for (int d = 0; d < kDimension; ++d) norm += static_cast<double>(x[d]) * x[d];
            data.base_squared_norms[r] = static_cast<float>(norm);
        }
    data.base_squared_norms.resize(((data.base.rows + kLanes - 1) / kLanes) * kLanes, 0.0f);
    std::printf("loaded %lld vectors, %d passages, %d queries in %.1f s (threads %d)\n", data.base.rows, data.passage_count,
                data.query_count, milliseconds_since(load_start) / 1000.0, omp_get_max_threads());
    std::fflush(stdout);

    std::unique_ptr<CountingL2Space> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw;
    CertificateIndex certificate;
    const bool needs_hnsw = uses("hnsw_ta") || uses("hnsw_ta_pca64_cascade_m0") || uses("hnsw_ta_pca128_int8_cascade_m0");
    if (needs_hnsw) {
        auto hnsw_start = Clock::now();
        space = std::make_unique<CountingL2Space>(kDimension);
        hnsw = std::make_unique<hnswlib::HierarchicalNSW<float>>(space.get(), hnsw_path, false, data.base.rows);
        std::printf("loaded HNSW in %.1f s\n", milliseconds_since(hnsw_start) / 1000.0);
        std::fflush(stdout);
    }
    const std::string stream_prefix = "ta_pca128_int8_certificate_m";
    auto method_tag = [](const std::string& method) -> std::string {
        const size_t p = method.find("__");
        return p == std::string::npos ? std::string() : method.substr(p + 2);
    };
    auto strip_tag = [](const std::string& method) -> std::string {
        const size_t p = method.find("__");
        return p == std::string::npos ? method : method.substr(0, p);
    };
    auto parse_stream_budget = [](std::string suffix) {
        if (suffix.size() > 4 && suffix.compare(suffix.size() - 4, 4, "_doc") == 0) suffix.resize(suffix.size() - 4);
        return std::stoi(suffix);
    };
    auto is_document_variant = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.size() > 4 && base.compare(base.size() - 4, 4, "_doc") == 0;
    };
    auto stream_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(stream_prefix, 0) == 0 ? parse_stream_budget(base.substr(stream_prefix.size())) : -1;
    };
    const std::string lbsort_prefix = "ta_pca128_int8_lbsort_m";
    auto lbsort_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(lbsort_prefix, 0) == 0 ? parse_stream_budget(base.substr(lbsort_prefix.size())) : -1;
    };
    const std::string pq_lbsort_prefix = "ta_pq32_lbsort_m";
    auto pq_lbsort_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(pq_lbsort_prefix, 0) == 0 ? parse_stream_budget(base.substr(pq_lbsort_prefix.size())) : -1;
    };
    const std::string ivfpq_lbsort_prefix = "ta_ivfpq_lbsort_m";
    auto ivfpq_lbsort_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(ivfpq_lbsort_prefix, 0) == 0 ? parse_stream_budget(base.substr(ivfpq_lbsort_prefix.size())) : -1;
    };
    const std::string ivfpq_int8_lbsort_prefix = "ta_ivfpq_int8_lbsort_m";
    auto ivfpq_int8_lbsort_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(ivfpq_int8_lbsort_prefix, 0) == 0
                   ? parse_stream_budget(base.substr(ivfpq_int8_lbsort_prefix.size()))
                   : -1;
    };
    const std::string ivfpq_int8c_lbsort_prefix = "ta_ivfpq_int8c_lbsort_m";
    auto ivfpq_int8c_lbsort_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(ivfpq_int8c_lbsort_prefix, 0) == 0
                   ? parse_stream_budget(base.substr(ivfpq_int8c_lbsort_prefix.size()))
                   : -1;
    };
    const std::string ivfpq_bf_prefix = "ta_ivfpq_bf_m";
    auto ivfpq_bf_budget_of = [&](const std::string& method) {
        const std::string base = strip_tag(method);
        return base.rfind(ivfpq_bf_prefix, 0) == 0 ? parse_stream_budget(base.substr(ivfpq_bf_prefix.size())) : -1;
    };
    bool uses_pca_streams = false, uses_pq_streams = false, uses_ivfpq_streams = false, uses_ivfpq_groups = false;
    bool uses_int8_streams = false;
    for (const std::string& method : methods) {
        uses_pca_streams |= stream_budget_of(method) >= 0 || lbsort_budget_of(method) >= 0;
        uses_pq_streams |= pq_lbsort_budget_of(method) >= 0;
        uses_ivfpq_streams |= ivfpq_lbsort_budget_of(method) >= 0;
        uses_ivfpq_streams |= ivfpq_bf_budget_of(method) >= 0;
        uses_ivfpq_groups |= ivfpq_bf_budget_of(method) >= 0;
        uses_int8_streams |= ivfpq_int8_lbsort_budget_of(method) >= 0;
        uses_int8_streams |= ivfpq_int8c_lbsort_budget_of(method) >= 0;
    }
    std::printf("lbsort options: levels %d target %lld sample stride %d extension factor %.1f ta_row_batch %d\n",
                options.lbsort_cascade_levels, options.lbsort_target, options.lbsort_sample_stride, options.lbsort_extension_factor,
                options.ta_row_batch);
    Int8CertificateIndex int8_certificate;
    if (uses("hnsw_ta_pca128_int8_cascade_m0") || uses_pca_streams)
        build_int8_certificate_index(data, pca_mean_path, pca_components_path, centroids_path, assignment_path, int8_clip_deviations,
                                     int8_certificate);
    Pq32Index pq32_index;
    if (uses_pq_streams) build_pq32_index(data, pq_training_sample, pq_iterations, pq32_index);
    IvfPqIndex ivfpq_index;
    if (uses_ivfpq_streams) {
        if (ivf_dir.empty()) ivf_dir = directory + "/ivf_raw";
        load_ivfpq_index(ivf_dir, ivfpq_index, uses_ivfpq_groups);
    }
    int8ivf::Index int8_index;
    if (uses_int8_streams) {
        if (int8_dir.empty()) int8_dir = directory + "/opt_work/int8/data";
        auto int8_start = Clock::now();
        int8ivf::load_index(int8_dir, data.base.rows, int8_index);
#if INT8_PACKED_ROWS
        int8ivf::prepare_packed_rows(int8_index, data.base_squared_norms.data());
#endif
        std::printf("loaded int8 IVF-PQ index: %lld vectors, 128 B blocked int8 + 12 B metadata in %.1f s\n",
                    data.base.rows, milliseconds_since(int8_start) / 1000.0);
    }
    if (uses("hnsw_ta_pca64_cascade_m0"))
        build_certificate_index(data, pca_mean_path, pca_components_path, centroids_path, assignment_path, certificate);
    std::fflush(stdout);

    std::vector<int32_t> ground_truth_passages = read_raw<int32_t>(ground_truth_passages_path);
    std::vector<float> ground_truth_scores = read_raw<float>(ground_truth_scores_path);
    const int ground_truth_depth = static_cast<int>(ground_truth_scores.size() / data.query_count);

    for (int q : query_ids)
        if (q < 0 || q >= data.query_count) throw std::runtime_error("--query-ids contains out-of-range query");
    const int queries_to_run =
        !query_ids.empty() ? static_cast<int>(query_ids.size())
                           : (query_limit > 0 ? std::min(query_limit, data.query_count) : data.query_count);
    ChamferSearcher searcher(data, hnsw.get(), &certificate, &int8_certificate, &pq32_index, &ivfpq_index);
    searcher.set_int8_index(uses_int8_streams ? &int8_index : nullptr);
    auto certificate_kind_of = [](const std::string& method) {
        return method == "hnsw_ta_pca64_cascade_m0" ? 1 : method == "hnsw_ta_pca128_int8_cascade_m0" ? 2 : 0;
    };
    FILE* output = std::fopen(output_path.c_str(), "w");
    std::fprintf(output,
                 "query\tk\tmethod\ttotal_ms\tsearch_ms\tta_scoring_ms\tcertificate_ms\tmissed_scoring_ms\tlist_length\tsearches\t"
                 "ta_stopped\tstop_row\tradius_shift\tpassages_scored\tmissed_passages\tcertificate_survivors\tcluster_skipped_fraction\t"
                 "units_hnsw\tunits_scoring\tunits_cluster\tunits_level0\tunits_level1\tunits_level2\tunits_level3\tunits_level4\tunits_level5\tunits_level6\tunits_level7\tunits_exact\t"
                 "work_fraction\trecall_vs_ground_truth\tmax_score_error\tcertificate_bytes\t"
                 "lb_pass_ms\tsample_ms\tbucketing_ms\temission_ms\tlazy_sort_cpu_ms\textension_ms\textension_streams\textension_passes\t"
                 "emitted_rows\tmaterialized_mean\tmaterialized_max\tpopped_mean\tpopped_max\tpeak_megabytes\n");
    const double linear_scan_units = static_cast<double>(kQueryVectors) * data.base.rows;
    for (int k : k_values) {
        if (k > ground_truth_depth) throw std::runtime_error("k exceeds ground truth depth");
        for (const std::string& method : methods) {
            double total_ms_sum = 0, work_sum = 0, recall_sum = 0;
            std::vector<double> times, works;
            const int method_queries = (method == "flat_scan" && flat_scan_queries > 0) ? std::min(flat_scan_queries, queries_to_run) : queries_to_run;
            for (int w = 0; w < warmup_queries; ++w) {
                const int qw = query_ids.empty() ? w : query_ids[w % query_ids.size()];
                if (method == "flat_scan") searcher.flat_scan(qw, k);
                else if (ivfpq_bf_budget_of(method) >= 0)
                    searcher.ta_ivfpq_bestfirst_streams(qw, k, options);
                else if (ivfpq_int8_lbsort_budget_of(method) >= 0)
                    searcher.ta_lbsort_streams(qw, k, options, ivfpq_int8_lbsort_budget_of(method), is_document_variant(method), 3, method_tag(method));
                else if (ivfpq_int8c_lbsort_budget_of(method) >= 0)
                    searcher.ta_lbsort_streams(qw, k, options, ivfpq_int8c_lbsort_budget_of(method), is_document_variant(method), 4, method_tag(method));
                else if (ivfpq_lbsort_budget_of(method) >= 0)
                    searcher.ta_lbsort_streams(qw, k, options, ivfpq_lbsort_budget_of(method), is_document_variant(method), 2, method_tag(method));
                else if (pq_lbsort_budget_of(method) >= 0)
                    searcher.ta_lbsort_streams(qw, k, options, pq_lbsort_budget_of(method), is_document_variant(method), 1, method_tag(method));
                else if (lbsort_budget_of(method) >= 0)
                    searcher.ta_lbsort_streams(qw, k, options, lbsort_budget_of(method), is_document_variant(method), 0, method_tag(method));
                else if (stream_budget_of(method) >= 0)
                    searcher.ta_certificate_streams(qw, k, options, stream_budget_of(method), is_document_variant(method));
                else searcher.hnsw_ta(qw, k, options, certificate_kind_of(method));
            }
            for (int qi = 0; qi < method_queries; ++qi) {
                const int q = query_ids.empty() ? qi : query_ids[qi];
                QueryResult result =
                    method == "flat_scan"
                        ? searcher.flat_scan(q, k)
                        : ivfpq_bf_budget_of(method) >= 0
                              ? searcher.ta_ivfpq_bestfirst_streams(q, k, options)
                        : ivfpq_int8_lbsort_budget_of(method) >= 0
                              ? searcher.ta_lbsort_streams(q, k, options, ivfpq_int8_lbsort_budget_of(method), is_document_variant(method), 3, method_tag(method))
                        : ivfpq_int8c_lbsort_budget_of(method) >= 0
                              ? searcher.ta_lbsort_streams(q, k, options, ivfpq_int8c_lbsort_budget_of(method), is_document_variant(method), 4, method_tag(method))
                        : ivfpq_lbsort_budget_of(method) >= 0
                              ? searcher.ta_lbsort_streams(q, k, options, ivfpq_lbsort_budget_of(method), is_document_variant(method), 2, method_tag(method))
                        : pq_lbsort_budget_of(method) >= 0
                              ? searcher.ta_lbsort_streams(q, k, options, pq_lbsort_budget_of(method), is_document_variant(method), 1, method_tag(method))
                        : lbsort_budget_of(method) >= 0
                              ? searcher.ta_lbsort_streams(q, k, options, lbsort_budget_of(method), is_document_variant(method), 0, method_tag(method))
                        : stream_budget_of(method) >= 0
                              ? searcher.ta_certificate_streams(q, k, options, stream_budget_of(method), is_document_variant(method))
                              : searcher.hnsw_ta(q, k, options, certificate_kind_of(method));
                if (std::getenv("KERN_DUMP") != nullptr) {
                    std::fprintf(stderr, "DUMP %d %s", q, method.c_str());
                    for (const auto& entry : result.top)
                        std::fprintf(stderr, " %d:%.9g", entry.second, static_cast<double>(entry.first));
                    std::fprintf(stderr, "\n");
                }
                // Recall vs the GPU fp32 ground truth: a returned passage counts if its score <= true K-th score (+tolerance).
                const float true_kth = ground_truth_scores[static_cast<size_t>(q) * ground_truth_depth + k - 1];
                int hits = 0;
                double max_error = 0;
                for (auto& [score, passage] : result.top) {
                    if (score <= true_kth + 1e-5f) ++hits;
                }
                for (int r = 0; r < k && r < static_cast<int>(result.top.size()); ++r)
                    max_error = std::max(max_error, std::fabs(static_cast<double>(result.top[r].first) -
                                                              ground_truth_scores[static_cast<size_t>(q) * ground_truth_depth + r]));
                const double recall = static_cast<double>(hits) / k;
                const double work_fraction = result.work.total() / linear_scan_units;
                std::fprintf(output,
                             "%d\t%d\t%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%d\t%d\t%d\t%d\t%.6f\t%d\t%d\t%lld\t%.5f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.6f\t%.4f\t%.3g\t%.0f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%d\t%d\t%d\t%.1f\t%.0f\t%.1f\t%.0f\t%.1f\n",
                             q, k, method.c_str(), result.total_ms, result.search_ms, result.ta_scoring_ms, result.certificate_ms,
                             result.missed_scoring_ms, result.final_list_length, result.searches, result.ta_stopped ? 1 : 0,
                             result.stop_row, result.radius_shift, result.passages_scored, result.missed_passages,
                             result.certificate_survivors, result.clusters_skipped_fraction, result.work.hnsw, result.work.scoring,
                             result.work.cluster_bounds, result.work.level[0], result.work.level[1], result.work.level[2],
                             result.work.level[3], result.work.level[4], result.work.level[5], result.work.level[6],
                             result.work.level[7], result.work.exact, work_fraction, recall, max_error, result.certificate_bytes,
                             result.lbsort.lb_pass_ms, result.lbsort.sample_ms, result.lbsort.bucketing_ms, result.lbsort.emission_ms,
                             result.lbsort.lazy_sort_cpu_ms, result.lbsort.extension_ms, result.lbsort.extension_streams,
                             result.lbsort.extension_passes, result.lbsort.emitted_rows, result.lbsort.materialized_mean,
                             result.lbsort.materialized_max, result.lbsort.popped_mean, result.lbsort.popped_max, result.lbsort.peak_megabytes);
                total_ms_sum += result.total_ms;
                work_sum += work_fraction;
                recall_sum += recall;
                times.push_back(result.total_ms);
                works.push_back(work_fraction);
            }
            std::fflush(output);
            std::sort(times.begin(), times.end());
            std::sort(works.begin(), works.end());
            std::printf("k=%d %-26s queries %d  time median %.2f ms mean %.2f ms  work median %.2f%% mean %.2f%%  recall %.5f\n", k,
                        method.c_str(), method_queries, times[times.size() / 2], total_ms_sum / method_queries,
                        100 * works[works.size() / 2], 100 * work_sum / method_queries, recall_sum / method_queries);
            std::fflush(stdout);
        }
    }
    std::fclose(output);
    return 0;
}
