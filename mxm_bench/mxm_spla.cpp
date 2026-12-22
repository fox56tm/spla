// Small spla OpenCL mxm benchmark: R = A * A
// usage: mxm_spla <file.mtx> [semiring=plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup=2] [niters=5] [--verify-each-iter]
#include <spla.hpp>

#include <algorithm>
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

struct IterMetrics {
    std::size_t   nnz      = 0;
    std::int64_t  checksum = 0;
    std::uint64_t hash     = 0;
};

static IterMetrics read_spla_metrics(const spla::ref_ptr<spla::Matrix>& R, bool is_pair) {
    IterMetrics                  m;
    spla::ref_ptr<spla::MemView> rows = spla::MemView::make(), cols = spla::MemView::make(), vals = spla::MemView::make();
    if (R->read(rows, cols, vals) == spla::Status::Ok && vals->get_buffer() != nullptr) {
        const auto* r = static_cast<const spla::uint*>(rows->get_buffer());
        const auto* c = static_cast<const spla::uint*>(cols->get_buffer());
        if (is_pair) {
            m.nnz         = vals->get_size() / sizeof(spla::T_PAIR);
            const auto* v = static_cast<const spla::T_PAIR*>(vals->get_buffer());
            for (std::size_t i = 0; i < m.nnz; ++i) {
                m.checksum += static_cast<std::int64_t>(v[i].weight) + static_cast<std::int64_t>(v[i].vertex);
                m.hash ^= hash_tuple_pair(r[i], c[i], v[i].weight, v[i].vertex);
            }
        } else {
            m.nnz         = vals->get_size() / sizeof(std::int32_t);
            const auto* v = static_cast<const std::int32_t*>(vals->get_buffer());
            for (std::size_t i = 0; i < m.nnz; ++i) {
                m.checksum += v[i];
                m.hash ^= hash_tuple_int(r[i], c[i], v[i]);
            }
        }
    }
    return m;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: mxm_spla <file.mtx> [plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup] [niters]\n";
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

    // operators are created by the library on first use: init it before touching spla::MULT_INT etc.
    spla::Library* library = spla::Library::get();
    bool           saw_oom = false;
    bool           saw_cpu_fallback = false;
    std::string    fallback_reason;
    library->set_message_callback([&](spla::Status status, const std::string& msg, const std::string& file, const std::string& fn, int line) {
        std::cerr << "[spla status=" << static_cast<int>(status) << "] " << msg
                  << " (" << file << ":" << line << " " << fn << ")\n";
        if (msg.find("OUT_OF_RESOURCES") != std::string::npos ||
            msg.find("ALLOCATION_FAILURE") != std::string::npos ||
            msg.find("OUT_OF_HOST_MEMORY") != std::string::npos ||
            msg.find("out of memory") != std::string::npos) {
            saw_oom = true;
        }
        if (status == spla::Status::NotImplemented ||
            msg.find("fallback to CPU") != std::string::npos ||
            msg.find("falling back to CPU") != std::string::npos) {
            saw_cpu_fallback = true;
            if (fallback_reason.empty()) {
                fallback_reason = msg;
            }
        }
    });

    spla::ref_ptr<spla::OpBinary> mul, add;
    bool                          is_pair    = false;
    int                           init_value = 0;
    spla::T_PAIR                  init_pair;
    if (semiring == "plus_times") {
        mul = spla::MULT_INT;
        add = spla::PLUS_INT;
    } else if (semiring == "min_plus") {
        mul        = spla::PLUS_INT;
        add        = spla::MIN_INT;
        init_value = std::numeric_limits<int>::max();
    } else if (semiring == "lor_land") {
        mul = spla::LAND_INT;
        add = spla::LOR_INT;
    } else if (semiring == "pair_min") {
        is_pair   = true;
        mul       = spla::MUL_PAIR;
        add       = spla::MIN_PAIR;
        init_pair = spla::T_PAIR(std::numeric_limits<float>::infinity(), -1);
    } else if (semiring == "pair_plus") {
        is_pair   = true;
        mul       = spla::MUL_PAIR;
        add       = spla::PLUS_PAIR;
        init_pair = spla::T_PAIR(0.0f, 0);
    } else {
        std::cerr << "unknown semiring " << semiring << "\n";
        return 2;
    }

    spla::MtxLoader loader;
    if (!loader.load(path, true, false, false)) {// keep graph as is: directed, loops kept
        std::cerr << "failed to load " << path << "\n";
        return 1;
    }

    const spla::uint N = loader.get_n_rows();
    auto             A = spla::Matrix::make(N, N, is_pair ? spla::PAIR : spla::INT);
    auto             R = spla::Matrix::make(N, N, is_pair ? spla::PAIR : spla::INT);
    auto             init = spla::Scalar::make(is_pair ? spla::PAIR : spla::INT);
    if (is_pair) {
        init->set_pair(init_pair);
    } else {
        init->set_int(init_value);
    }

    const auto& Ai = loader.get_Ai();
    const auto& Aj = loader.get_Aj();
    if (is_pair) {
        for (std::size_t k = 0; k < loader.get_n_values(); ++k) {
            A->set_pair(Ai[k], Aj[k], spla::T_PAIR(1.0f, static_cast<int>(Aj[k])));
        }
    } else {
        for (std::size_t k = 0; k < loader.get_n_values(); ++k) A->set_int(Ai[k], Aj[k], 1);
    }

    std::string info;
    library->get_accelerator_info(info);
    std::cerr << "env: " << info << "\n";

    std::vector<double> laps;
    spla::Timer         timer;
    IterMetrics         last_metrics;
    for (int i = 0; i < warmup + niters; ++i) {
        R->clear();
        timer.lap_begin();
        const spla::Status st = spla::exec_mxm(R, A, A, mul, add, init);
        timer.lap_end();
        if (saw_cpu_fallback) {
            std::cerr << "[CPU_FALLBACK] spla fell back to CPU on iter=" << i << ": " << fallback_reason << "\n";
        }
        if (st != spla::Status::Ok) {
            if (saw_oom) {
                std::cerr << "[OOM] spla OpenCL out of memory on iter=" << i << " (status=" << static_cast<int>(st) << ")\n";
                return 3;
            }
            std::cerr << "[ERROR] spla exec_mxm failed on iter=" << i << " status=" << static_cast<int>(st) << "\n";
            std::cout << "spla " << semiring << " " << path << " FAILED status=" << static_cast<int>(st) << "\n";
            return 1;
        }
        const double lap_ms = timer.get_laps_ms().back();
        if (i >= warmup) laps.push_back(lap_ms);
        if (verify_each_iter) {
            last_metrics = read_spla_metrics(R, is_pair);
            std::cout << "iter_check iter=" << i << " warmup=" << (i < warmup ? 1 : 0)
                      << " time_ms=" << lap_ms << " nnz=" << last_metrics.nnz
                      << " checksum=" << last_metrics.checksum << " hash=" << std::hex << last_metrics.hash
                      << std::dec << "\n";
        } else {
            std::cout << "iter_check iter=" << i << " warmup=" << (i < warmup ? 1 : 0)
                      << " time_ms=" << lap_ms << "\n";
        }
    }

    if (!verify_each_iter) {
        last_metrics = read_spla_metrics(R, is_pair);
    }

    double mean = 0, best = laps.empty() ? 0 : laps[0];
    for (double t : laps) {
        mean += t;
        best = std::min(best, t);
    }
    if (!laps.empty()) mean /= laps.size();

    std::cout << "spla " << semiring << " " << path << " N=" << N << " nnz(A)=" << loader.get_n_values()
              << " nnz(R)=" << last_metrics.nnz << " checksum=" << last_metrics.checksum
              << " hash=" << std::hex << last_metrics.hash << std::dec
              << " mean_ms=" << mean << " min_ms=" << best << "\n";
    return 0;
}
