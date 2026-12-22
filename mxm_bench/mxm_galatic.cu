// GALATIC CUDA SpGEMM benchmark: R = A * A (compatible with bench/mxm_spla.cpp)
// usage: mxm_galatic <file.mtx> [semiring=plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup=2] [niters=5] [--verify-each-iter]
//
// Compile in Google Colab (from GALATIC/ directory, or with -I<path_to_GALATIC>/include -I<path_to_GALATIC>/source/device):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_75 -Iinclude -Isource mxm_galatic.cu -o mxm_galatic

#include "CSR.cuh"
#include "SemiRingInterface.h"
#include "dCSR.cuh"
#include <cub/cub.cuh>
#if defined(CCCL_MAJOR_VERSION) && CCCL_MAJOR_VERSION >= 3
    #include <cuda/functional>
CUB_NAMESPACE_BEGIN
using Min = ::cuda::minimum<>;
using Max = ::cuda::maximum<>;
CUB_NAMESPACE_END
#endif

#include "device/Multiply.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct PlusTimesSR : SemiRing<int32_t, int32_t, int32_t> {
    __host__ __device__ int32_t multiply(const int32_t& a, const int32_t& b) const { return a * b; }
    __host__ __device__ int32_t add(const int32_t& a, const int32_t& b) const { return a + b; }
    __host__ __device__ static int32_t AdditiveIdentity() { return 0; }
};

struct MinPlusSR : SemiRing<int32_t, int32_t, int32_t> {
    __host__ __device__ int32_t multiply(const int32_t& a, const int32_t& b) const {
        return (a == INT32_MAX || b == INT32_MAX) ? INT32_MAX : (a + b);
    }
    __host__ __device__ int32_t add(const int32_t& a, const int32_t& b) const { return a < b ? a : b; }
    __host__ __device__ static int32_t AdditiveIdentity() { return INT32_MAX; }
};

struct LorLandSR : SemiRing<int32_t, int32_t, int32_t> {
    __host__ __device__ int32_t multiply(const int32_t& a, const int32_t& b) const { return (a && b) ? 1 : 0; }
    __host__ __device__ int32_t add(const int32_t& a, const int32_t& b) const { return (a || b) ? 1 : 0; }
    __host__ __device__ static int32_t AdditiveIdentity() { return 0; }
};

struct GalaticPair {
    float   weight;
    int32_t vertex;
};

struct PairMinSR : SemiRing<GalaticPair, GalaticPair, GalaticPair> {
    __host__ __device__ GalaticPair multiply(const GalaticPair& a, const GalaticPair& b) const {
        return GalaticPair{a.weight, b.vertex};
    }
    __host__ __device__ GalaticPair add(const GalaticPair& a, const GalaticPair& b) const {
        if (a.weight == b.weight) {
            return a.vertex < b.vertex ? a : b;
        }
        return a.weight < b.weight ? a : b;
    }
    __host__ __device__ static GalaticPair AdditiveIdentity() {
#ifdef __CUDA_ARCH__
        return GalaticPair{__int_as_float(0x7f800000), -1};
#else
        return GalaticPair{std::numeric_limits<float>::infinity(), -1};
#endif
    }
};

struct PairPlusSR : SemiRing<GalaticPair, GalaticPair, GalaticPair> {
    __host__ __device__ GalaticPair multiply(const GalaticPair& a, const GalaticPair& b) const {
        return GalaticPair{a.weight, b.vertex};
    }
    __host__ __device__ GalaticPair add(const GalaticPair& a, const GalaticPair& b) const {
        return GalaticPair{a.weight + b.weight, a.vertex + b.vertex};
    }
    __host__ __device__ static GalaticPair AdditiveIdentity() { return GalaticPair{0.0f, 0}; }
};

static bool load_mtx_edges(const std::string&                        path,
                           std::size_t&                              n_out,
                           std::size_t&                              raw_nnz,
                           std::vector<std::pair<uint32_t, uint32_t>>& edges) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "failed to open " << path << "\n";
        return false;
    }

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '%') {
            break;
        }
    }

    std::size_t n_rows = 0, n_cols = 0, n_entries = 0;
    {
        std::istringstream hdr(line);
        if (!(hdr >> n_rows >> n_cols >> n_entries)) {
            std::cerr << "failed to parse mtx header in " << path << "\n";
            return false;
        }
    }
    raw_nnz = n_entries;

    edges.clear();
    edges.reserve(n_entries);
    while (edges.size() < n_entries && std::getline(in, line)) {
        if (line.empty() || line[0] == '%') {
            continue;
        }
        std::istringstream ls(line);
        uint32_t           r = 0, c = 0;
        if (!(ls >> r >> c)) {
            continue;
        }
        if (r == 0 || c == 0 || r > n_rows || c > n_cols) {
            std::cerr << "invalid 1-based index (" << r << ", " << c << ") in " << path << "\n";
            return false;
        }
        edges.emplace_back(r - 1u, c - 1u);
    }

    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    n_out = std::max(n_rows, n_cols);
    return true;
}

template<typename T, typename FillFn>
static void build_csr_from_edges(std::size_t                                     n,
                                 const std::vector<std::pair<uint32_t, uint32_t>>& edges,
                                 CSR<T>&                                         csr,
                                 FillFn                                          fill_val) {
    csr.alloc(n, n, edges.size());
    std::fill(csr.row_offsets.get(), csr.row_offsets.get() + n + 1, 0u);

    for (const auto& e : edges) {
        csr.row_offsets[e.first + 1]++;
    }
    for (std::size_t i = 0; i < n; ++i) {
        csr.row_offsets[i + 1] += csr.row_offsets[i];
    }
    for (std::size_t k = 0; k < edges.size(); ++k) {
        csr.col_ids[k] = edges[k].second;
        csr.data[k]    = fill_val(edges[k]);
    }
}

static inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline std::uint64_t hash_tuple_int(std::uint32_t r, std::uint32_t c, std::int32_t v) {
    std::uint64_t h = splitmix64(r);
    h               = splitmix64(h ^ c);
    h               = splitmix64(h ^ static_cast<std::uint32_t>(v));
    return h;
}

static inline std::uint64_t hash_tuple_pair(std::uint32_t r, std::uint32_t c, float w, std::int32_t v) {
    std::uint32_t wb = 0;
    std::memcpy(&wb, &w, sizeof(wb));
    std::uint64_t h = splitmix64(r);
    h               = splitmix64(h ^ c);
    h               = splitmix64(h ^ wb);
    h               = splitmix64(h ^ static_cast<std::uint32_t>(v));
    return h;
}

static inline std::int64_t calc_checksum(const CSR<int32_t>& hR) {
    std::int64_t checksum = 0;
    for (std::size_t i = 0; i < hR.nnz; ++i) {
        checksum += hR.data[i];
    }
    return checksum;
}

static inline std::int64_t calc_checksum(const CSR<GalaticPair>& hR) {
    std::int64_t checksum = 0;
    for (std::size_t i = 0; i < hR.nnz; ++i) {
        checksum += static_cast<std::int64_t>(hR.data[i].weight) + static_cast<std::int64_t>(hR.data[i].vertex);
    }
    return checksum;
}

static inline std::uint64_t calc_hash(const CSR<int32_t>& hR) {
    std::uint64_t h = 0;
    for (std::size_t r = 0; r < hR.rows; ++r) {
        for (std::size_t k = hR.row_offsets[r]; k < hR.row_offsets[r + 1]; ++k) {
            h ^= hash_tuple_int(static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(hR.col_ids[k]), hR.data[k]);
        }
    }
    return h;
}

static inline std::uint64_t calc_hash(const CSR<GalaticPair>& hR) {
    std::uint64_t h = 0;
    for (std::size_t r = 0; r < hR.rows; ++r) {
        for (std::size_t k = hR.row_offsets[r]; k < hR.row_offsets[r + 1]; ++k) {
            h ^= hash_tuple_pair(static_cast<std::uint32_t>(r),
                                 static_cast<std::uint32_t>(hR.col_ids[k]),
                                 hR.data[k].weight,
                                 hR.data[k].vertex);
        }
    }
    return h;
}

#ifndef GALATIC_THREADS
    #define GALATIC_THREADS 256
#endif
#ifndef GALATIC_BLOCKS_PER_MP
    #define GALATIC_BLOCKS_PER_MP 1
#endif
#ifndef GALATIC_NNZ_PER_THREAD
    #define GALATIC_NNZ_PER_THREAD 2
#endif
#ifndef GALATIC_INPUT_PER_THREAD
    #define GALATIC_INPUT_PER_THREAD 4
#endif
#ifndef GALATIC_RETAIN_PER_THREAD
    #define GALATIC_RETAIN_PER_THREAD 2
#endif
#ifndef GALATIC_MAX_CHUNKS
    #define GALATIC_MAX_CHUNKS 16
#endif
#ifndef GALATIC_MAX_CHUNKS_GEN
    #define GALATIC_MAX_CHUNKS_GEN 256
#endif
#ifndef GALATIC_PATH_OPTIONS
    #define GALATIC_PATH_OPTIONS 8
#endif

template<typename SR, typename ValT = typename SR::output_t>
static int run_bench(const std::string& path,
                     const std::string& semiring_name,
                     const CSR<ValT>&   hA,
                     std::size_t        raw_nnz,
                     int                warmup,
                     int                niters,
                     bool               verify_each_iter) {
    dCSR<ValT> dA;
    convert(dA, hA);
    cudaError_t init_err = cudaDeviceSynchronize();
    if (init_err == cudaErrorMemoryAllocation) {
        std::cerr << "[OOM] GALATIC CUDA out of memory during input upload: " << cudaGetErrorString(init_err) << "\n";
        return 3;
    }
    if (init_err != cudaSuccess) {
        std::cerr << "[ERROR] GALATIC CUDA error during input upload: " << cudaGetErrorString(init_err) << "\n";
        return 1;
    }

    GPUMatrixMatrixMultiplyTraits traits(GALATIC_THREADS,
                                         GALATIC_BLOCKS_PER_MP,
                                         GALATIC_NNZ_PER_THREAD,
                                         GALATIC_INPUT_PER_THREAD,
                                         GALATIC_RETAIN_PER_THREAD,
                                         GALATIC_MAX_CHUNKS,
                                         GALATIC_MAX_CHUNKS_GEN,
                                         GALATIC_PATH_OPTIONS);
    traits.preferLoadBalancing         = true;
    constexpr int REAL_BLOCKS_PER_MP   = (256 * GALATIC_BLOCKS_PER_MP + GALATIC_THREADS - 1) / GALATIC_THREADS;

    SR             sr{};
    ExecutionStats stats;
    stats.measure_all = false;

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    dCSR<ValT>          dR;
    std::vector<double> laps;
    laps.reserve(niters);

    std::size_t   last_nnz      = 0;
    std::int64_t  last_checksum = 0;
    std::uint64_t last_hash     = 0;

    for (int i = 0; i < warmup + niters; ++i) {
        dR.reset();
        dR.rows = 0;
        dR.cols = 0;
        dR.nnz  = 0;
        cudaDeviceSynchronize();
        cudaEventRecord(ev_start, 0);
        ACSpGEMM::MultiplyImplementation<typename SR::leftInput_t,
                                         GALATIC_THREADS,
                                         REAL_BLOCKS_PER_MP,
                                         GALATIC_NNZ_PER_THREAD,
                                         GALATIC_INPUT_PER_THREAD,
                                         GALATIC_RETAIN_PER_THREAD,
                                         GALATIC_MAX_CHUNKS,
                                         GALATIC_MAX_CHUNKS_GEN,
                                         GALATIC_PATH_OPTIONS,
                                         false,
                                         ValT,
                                         ValT,
                                         ValT,
                                         SR>(dA, dA, dR, traits, stats, sr);
        cudaEventRecord(ev_stop, 0);
        cudaEventSynchronize(ev_stop);
        cudaError_t k_err = cudaGetLastError();
        if (k_err == cudaErrorMemoryAllocation) {
            std::cerr << "[OOM] GALATIC CUDA out of memory on iter=" << i << ": " << cudaGetErrorString(k_err) << "\n";
            return 3;
        }
        cudaError_t s_err = cudaDeviceSynchronize();
        if (s_err == cudaErrorMemoryAllocation) {
            std::cerr << "[OOM] GALATIC CUDA out of memory on iter=" << i << ": " << cudaGetErrorString(s_err) << "\n";
            return 3;
        }
        if (k_err != cudaSuccess || s_err != cudaSuccess) {
            cudaError_t e = (k_err != cudaSuccess) ? k_err : s_err;
            std::cerr << "[ERROR] GALATIC CUDA error on iter=" << i << ": " << cudaGetErrorString(e) << "\n";
            return 1;
        }

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        if (i >= warmup) {
            laps.push_back(static_cast<double>(ms));
        }
        if (verify_each_iter) {
            CSR<ValT> hR;
            convert(hR, dR);
            cudaDeviceSynchronize();
            last_nnz      = hR.nnz;
            last_checksum = calc_checksum(hR);
            last_hash     = calc_hash(hR);
            std::cout << "iter_check iter=" << i << " warmup=" << (i < warmup ? 1 : 0)
                      << " time_ms=" << ms << " nnz=" << last_nnz
                      << " checksum=" << last_checksum << " hash=" << std::hex << last_hash
                      << std::dec << "\n";
        } else {
            std::cout << "iter_check iter=" << i << " warmup=" << (i < warmup ? 1 : 0)
                      << " time_ms=" << ms << "\n";
        }
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);

    if (!verify_each_iter) {
        CSR<ValT> hR;
        convert(hR, dR);
        cudaDeviceSynchronize();
        last_nnz      = hR.nnz;
        last_checksum = calc_checksum(hR);
        last_hash     = calc_hash(hR);
    }

    double mean = 0.0;
    double best = laps.empty() ? 0.0 : laps[0];
    for (double t : laps) {
        mean += t;
        best = std::min(best, t);
    }
    if (!laps.empty()) {
        mean /= static_cast<double>(laps.size());
    }

    std::cout << "galatic " << semiring_name << " " << path << " N=" << hA.rows << " nnz(A)=" << raw_nnz
              << " nnz(R)=" << last_nnz << " checksum=" << last_checksum
              << " hash=" << std::hex << last_hash << std::dec
              << " mean_ms=" << mean << " min_ms=" << best << "\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: mxm_galatic <file.mtx> [plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup] [niters]\n";
        return 2;
    }

    const std::string path     = argv[1];
    const std::string semiring = argc > 2 ? argv[2] : "plus_times";
    const int         warmup   = argc > 3 ? std::atoi(argv[3]) : 2;
    const int         niters   = argc > 4 ? std::atoi(argv[4]) : 5;
    bool              verify_each_iter = false;
    if (const char* env_v = std::getenv("VERIFY_EACH_ITER")) {
        verify_each_iter = (std::string(env_v) == "1");
    }
    for (int a = 5; a < argc; ++a) {
        if (std::string(argv[a]) == "--verify-each-iter") {
            verify_each_iter = true;
        }
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::cerr << "env: CUDA " << prop.name << " (sm_" << prop.major << prop.minor << ")"
              << " tile=(" << GALATIC_THREADS << "," << GALATIC_BLOCKS_PER_MP << ","
              << GALATIC_NNZ_PER_THREAD << "," << GALATIC_INPUT_PER_THREAD << ","
              << GALATIC_RETAIN_PER_THREAD << "," << GALATIC_MAX_CHUNKS << ","
              << GALATIC_MAX_CHUNKS_GEN << "," << GALATIC_PATH_OPTIONS << ")\n";

    std::size_t                                n       = 0;
    std::size_t                                raw_nnz = 0;
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    if (!load_mtx_edges(path, n, raw_nnz, edges)) {
        return 1;
    }

    if (semiring == "pair_min" || semiring == "pair_plus") {
        CSR<GalaticPair> hA;
        build_csr_from_edges(n, edges, hA, [](const std::pair<uint32_t, uint32_t>& e) {
            return GalaticPair{1.0f, static_cast<int32_t>(e.second)};
        });
        if (semiring == "pair_min") {
            return run_bench<PairMinSR>(path, semiring, hA, raw_nnz, warmup, niters, verify_each_iter);
        }
        return run_bench<PairPlusSR>(path, semiring, hA, raw_nnz, warmup, niters, verify_each_iter);
    }

    CSR<int32_t> hA;
    build_csr_from_edges(n, edges, hA, [](const std::pair<uint32_t, uint32_t>&) { return 1; });

    if (semiring == "plus_times") {
        return run_bench<PlusTimesSR>(path, semiring, hA, raw_nnz, warmup, niters, verify_each_iter);
    }
    if (semiring == "min_plus") {
        return run_bench<MinPlusSR>(path, semiring, hA, raw_nnz, warmup, niters, verify_each_iter);
    }
    if (semiring == "lor_land") {
        return run_bench<LorLandSR>(path, semiring, hA, raw_nnz, warmup, niters, verify_each_iter);
    }

    std::cerr << "unknown semiring " << semiring
              << " (supported: plus_times, min_plus, lor_land, pair_min, pair_plus)\n";
    return 2;
}
