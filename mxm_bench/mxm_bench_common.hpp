#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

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

struct BenchArgs {
    std::string path;
    std::string semiring         = "plus_times";
    int         warmup           = 2;
    int         niters           = 5;
    bool        verify_each_iter = false;
};

static inline bool parse_bench_args(int argc, char** argv, const char* prog_name, BenchArgs& out) {
    if (argc < 2) {
        std::cerr << "usage: " << prog_name
                  << " <file.mtx> [plus_times|min_plus|lor_land|pair_min|pair_plus] [warmup] [niters] [--verify-each-iter]\n";
        return false;
    }
    out.path     = argv[1];
    out.semiring = argc > 2 ? argv[2] : "plus_times";
    out.warmup   = argc > 3 ? std::atoi(argv[3]) : 2;
    out.niters   = argc > 4 ? std::atoi(argv[4]) : 5;
    if (const char* env_v = std::getenv("VERIFY_EACH_ITER")) {
        out.verify_each_iter = (std::string(env_v) == "1");
    }
    for (int a = 5; a < argc; ++a) {
        if (std::string(argv[a]) == "--verify-each-iter") {
            out.verify_each_iter = true;
        }
    }
    return true;
}
