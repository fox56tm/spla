// Small SuiteSparse:GraphBLAS mxm benchmark: C = A * A (same matrix loading as mxm_spla)
// usage: mxm_graphblas <file.mtx> [semiring=plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup=2] [niters=5] [--verify-each-iter]
#include <GraphBLAS.h>
#ifdef I
    #undef I
#endif
#include <spla.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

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

struct GbPair {
    float   weight;
    int32_t vertex;
};

struct GbMetrics {
    std::size_t   nnz      = 0;
    std::int64_t  checksum = 0;
    std::uint64_t hash     = 0;
};

static bool read_gb_metrics(GrB_Matrix C, GrB_Type type, bool is_pair, GbMetrics& m) {
    GrB_Index nnz = 0;
    if (GrB_Matrix_nvals(&nnz, C) != GrB_SUCCESS) {
        return false;
    }
    m.nnz      = static_cast<std::size_t>(nnz);
    m.checksum = 0;
    m.hash     = 0;
    if (nnz == 0) {
        return true;
    }
    std::vector<GrB_Index> ci(nnz), cj(nnz);
    if (type == GrB_BOOL) {
        GrB_Index              n = nnz;
        std::vector<uint8_t>   cv(nnz);
        if (GrB_Matrix_extractTuples_BOOL(ci.data(), cj.data(), reinterpret_cast<bool*>(cv.data()), &n, C) != GrB_SUCCESS) {
            return false;
        }
        for (GrB_Index k = 0; k < n; ++k) {
            const std::int32_t v = cv[k] ? 1 : 0;
            m.checksum += v;
            m.hash ^= hash_tuple_int(static_cast<std::uint32_t>(ci[k]), static_cast<std::uint32_t>(cj[k]), v);
        }
    } else if (is_pair) {
        GrB_Index           n = nnz;
        std::vector<GbPair> cv(nnz);
        if (GrB_Matrix_extractTuples_UDT(ci.data(), cj.data(), cv.data(), &n, C) != GrB_SUCCESS) {
            return false;
        }
        for (GrB_Index k = 0; k < n; ++k) {
            m.checksum += static_cast<std::int64_t>(cv[k].weight) + static_cast<std::int64_t>(cv[k].vertex);
            m.hash ^= hash_tuple_pair(static_cast<std::uint32_t>(ci[k]), static_cast<std::uint32_t>(cj[k]), cv[k].weight, cv[k].vertex);
        }
    } else {
        GrB_Index            n = nnz;
        std::vector<int32_t> cv(nnz);
        if (GrB_Matrix_extractTuples_INT32(ci.data(), cj.data(), cv.data(), &n, C) != GrB_SUCCESS) {
            return false;
        }
        for (GrB_Index k = 0; k < n; ++k) {
            m.checksum += cv[k];
            m.hash ^= hash_tuple_int(static_cast<std::uint32_t>(ci[k]), static_cast<std::uint32_t>(cj[k]), cv[k]);
        }
    }
    return true;
}

static void gb_mul_pair(void* z, const void* x, const void* y) {
    const auto* a = static_cast<const GbPair*>(x);
    const auto* b = static_cast<const GbPair*>(y);
    auto*       r = static_cast<GbPair*>(z);
    r->weight     = a->weight;
    r->vertex     = b->vertex;
}

static void gb_min_pair(void* z, const void* x, const void* y) {
    const auto* a = static_cast<const GbPair*>(x);
    const auto* b = static_cast<const GbPair*>(y);
    auto*       r = static_cast<GbPair*>(z);
    if (a->weight == b->weight) {
        *r = a->vertex < b->vertex ? *a : *b;
    } else {
        *r = a->weight < b->weight ? *a : *b;
    }
}

static void gb_plus_pair(void* z, const void* x, const void* y) {
    const auto* a = static_cast<const GbPair*>(x);
    const auto* b = static_cast<const GbPair*>(y);
    auto*       r = static_cast<GbPair*>(z);
    r->weight     = a->weight + b->weight;
    r->vertex     = a->vertex + b->vertex;
}

static void gb_first_pair(void* z, const void* x, const void*) {
    *static_cast<GbPair*>(z) = *static_cast<const GbPair*>(x);
}

#define OK(x)                                                         \
    do {                                                              \
        GrB_Info info_ = (x);                                         \
        if (info_ != GrB_SUCCESS) {                                   \
            std::cerr << #x << " failed: " << info_ << "\n";          \
            return 1;                                                 \
        }                                                             \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: mxm_graphblas <file.mtx> [plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup] [niters]\n";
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

    const bool is_pair = (semiring == "pair_min" || semiring == "pair_plus");
    if (semiring != "plus_times" && semiring != "min_plus" && semiring != "lor_land" && !is_pair) {
        std::cerr << "unknown semiring " << semiring << "\n";
        return 2;
    }

    spla::MtxLoader loader;
    if (!loader.load(path, true, false, false)) {
        std::cerr << "failed to load " << path << "\n";
        return 1;
    }
    const GrB_Index N  = loader.get_n_rows();
    const auto&     Ai = loader.get_Ai();
    const auto&     Aj = loader.get_Aj();
    const GrB_Index nv = loader.get_n_values();

    std::vector<GrB_Index> I(Ai.begin(), Ai.end()), J(Aj.begin(), Aj.end());

    OK(GrB_init(GrB_BLOCKING));

    GrB_Type     type         = GrB_INT32;
    GrB_BinaryOp pair_mul_op  = nullptr;
    GrB_BinaryOp pair_add_op  = nullptr;
    GrB_BinaryOp pair_dup_op  = nullptr;
    GrB_Monoid   pair_monoid  = nullptr;
    GrB_Semiring sr           = nullptr;

    if (semiring == "plus_times") {
        sr = GrB_PLUS_TIMES_SEMIRING_INT32;
    } else if (semiring == "min_plus") {
        sr = GrB_MIN_PLUS_SEMIRING_INT32;
    } else if (semiring == "lor_land") {
        sr   = GrB_LOR_LAND_SEMIRING_BOOL;
        type = GrB_BOOL;
    } else {
        OK(GrB_Type_new(&type, sizeof(GbPair)));
        OK(GrB_BinaryOp_new(&pair_mul_op, gb_mul_pair, type, type, type));
        OK(GrB_BinaryOp_new(&pair_dup_op, gb_first_pair, type, type, type));
        if (semiring == "pair_min") {
            OK(GrB_BinaryOp_new(&pair_add_op, gb_min_pair, type, type, type));
            GbPair id{std::numeric_limits<float>::infinity(), -1};
            OK(GrB_Monoid_new_UDT(&pair_monoid, pair_add_op, &id));
        } else {
            OK(GrB_BinaryOp_new(&pair_add_op, gb_plus_pair, type, type, type));
            GbPair id{0.0f, 0};
            OK(GrB_Monoid_new_UDT(&pair_monoid, pair_add_op, &id));
        }
        OK(GrB_Semiring_new(&sr, pair_monoid, pair_mul_op));
    }

    GrB_Matrix A, C;
    OK(GrB_Matrix_new(&A, type, N, N));
    OK(GrB_Matrix_new(&C, type, N, N));
    if (type == GrB_BOOL) {
        bool* vals = new bool[nv];
        for (GrB_Index k = 0; k < nv; ++k) vals[k] = true;
        OK(GrB_Matrix_build_BOOL(A, I.data(), J.data(), vals, nv, GrB_FIRST_BOOL));
        delete[] vals;
    } else if (is_pair) {
        std::vector<GbPair> vals(nv);
        for (GrB_Index k = 0; k < nv; ++k) {
            vals[k] = GbPair{1.0f, static_cast<int32_t>(Aj[k])};
        }
        OK(GrB_Matrix_build_UDT(A, I.data(), J.data(), vals.data(), nv, pair_dup_op));
    } else {
        std::vector<int32_t> vals(nv, 1);
        OK(GrB_Matrix_build_INT32(A, I.data(), J.data(), vals.data(), nv, GrB_FIRST_INT32));
    }

    std::vector<double> laps;
    GbMetrics           last_m;
    for (int i = 0; i < warmup + niters; ++i) {
        OK(GrB_Matrix_clear(C));
        auto t0 = std::chrono::steady_clock::now();
        OK(GrB_mxm(C, nullptr, nullptr, sr, A, A, nullptr));
        auto t1 = std::chrono::steady_clock::now();
        const double lap_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (i >= warmup) laps.push_back(lap_ms);
        if (verify_each_iter) {
            if (!read_gb_metrics(C, type, is_pair, last_m)) {
                std::cerr << "read_gb_metrics failed\n";
                return 1;
            }
            std::cout << "iter_check iter=" << i << " warmup=" << (i < warmup ? 1 : 0)
                      << " time_ms=" << lap_ms << " nnz=" << last_m.nnz
                      << " checksum=" << last_m.checksum << " hash=" << std::hex << last_m.hash
                      << std::dec << "\n";
        } else {
            std::cout << "iter_check iter=" << i << " warmup=" << (i < warmup ? 1 : 0)
                      << " time_ms=" << lap_ms << "\n";
        }
    }

    if (!verify_each_iter) {
        if (!read_gb_metrics(C, type, is_pair, last_m)) {
            std::cerr << "read_gb_metrics failed\n";
            return 1;
        }
    }

    double mean = 0, best = laps[0];
    for (double t : laps) {
        mean += t;
        best = std::min(best, t);
    }
    mean /= laps.size();

    std::cout << "graphblas " << semiring << " " << path << " N=" << N << " nnz(A)=" << nv << " nnz(R)=" << last_m.nnz
              << " checksum=" << last_m.checksum << " hash=" << std::hex << last_m.hash << std::dec
              << " mean_ms=" << mean << " min_ms=" << best << "\n";
    GrB_Matrix_free(&A);
    GrB_Matrix_free(&C);
    if (is_pair) {
        GrB_Semiring_free(&sr);
        GrB_Monoid_free(&pair_monoid);
        GrB_BinaryOp_free(&pair_mul_op);
        GrB_BinaryOp_free(&pair_add_op);
        GrB_BinaryOp_free(&pair_dup_op);
        GrB_Type_free(&type);
    }
    GrB_finalize();
    return 0;
}
