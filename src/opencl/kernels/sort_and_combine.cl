#include "common_func.cl"

#if SAC_KEY_BITS == 64
typedef ulong SacKey;
#else
typedef uint SacKey;
#endif

#define SAC_TILE (SAC_THREADS * SAC_ELEMENTS_PER_THREAD)
#define SAC_RADIX_BITS 4u
#define SAC_RADIX_DIGITS 16u
#define SAC_COUNTER_LANES 8u
#define SAC_COUNTER_LANES_LOG 3u
#define SAC_PACKED_COUNTERS 9u

#if (SAC_ELEMENTS_PER_THREAD > 4) && ((SAC_ELEMENTS_PER_THREAD & (SAC_ELEMENTS_PER_THREAD - 1)) == 0)
#define SAC_EXCHANGE_ADDR(index) LM_ADDR(index)
#define SAC_EXCHANGE_SLOTS LM_SIZE(SAC_TILE)
#else
#define SAC_EXCHANGE_ADDR(index) (index)
#define SAC_EXCHANGE_SLOTS SAC_TILE
#endif

typedef union {
    struct {
        uint digits[SAC_RADIX_DIGITS][SAC_THREADS];
    } radix;
    struct {
        SacKey         keys[SAC_EXCHANGE_SLOTS];
        SAC_VALUE_TYPE values[SAC_EXCHANGE_SLOTS];
    } exchange;
    SacKey first[SAC_THREADS + 1u];
} SacScratch;

static void spla_sac_block_radix_sort(volatile __local SacScratch* scratch,
                                      SacKey                       keys[SAC_ELEMENTS_PER_THREAD],
                                      SAC_VALUE_TYPE               values[SAC_ELEMENTS_PER_THREAD],
                                      const uint                   sort_bits,
                                      const uint                   thread_id) {
    uint ranks[SAC_ELEMENTS_PER_THREAD];
    uint digits[SAC_ELEMENTS_PER_THREAD];
    uint prefixes[SAC_ELEMENTS_PER_THREAD];

    for (uint bit = 0; bit < sort_bits; bit += SAC_RADIX_BITS) {
        const uint pass_bits = min(SAC_RADIX_BITS, sort_bits - bit);
        const uint mask      = (1u << pass_bits) - 1u;
        uint       packed[SAC_PACKED_COUNTERS];

        for (uint lane = 0; lane < SAC_PACKED_COUNTERS; ++lane) {
            packed[lane] = 0u;
        }
        for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
            const uint digit = (uint)((keys[i] >> bit) & mask);
            const uint lane  = digit & (SAC_COUNTER_LANES - 1u);
            const uint sub   = digit >> SAC_COUNTER_LANES_LOG;
            prefixes[i] = (packed[lane] >> (16u * sub)) & 0xffffu;
            packed[lane] += 1u << (16u * sub);
            digits[i] = digit;
        }
        for (uint digit = 0; digit < SAC_RADIX_DIGITS; ++digit) {
            const uint lane = digit & (SAC_COUNTER_LANES - 1u);
            const uint sub  = digit >> SAC_COUNTER_LANES_LOG;
            scratch->radix.digits[digit][thread_id] = (packed[lane] >> (16u * sub)) & 0xffffu;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint global_prefix[SAC_RADIX_DIGITS];
        uint running = 0u;
        for (uint digit = 0; digit < SAC_RADIX_DIGITS; ++digit) {
            global_prefix[digit] = running;
            for (uint other = 0; other < SAC_THREADS; ++other) {
                running += scratch->radix.digits[digit][other];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint same_prefix[SAC_RADIX_DIGITS];
        for (uint digit = 0; digit < SAC_RADIX_DIGITS; ++digit) {
            uint count = 0u;
            for (uint other = 0; other < thread_id; ++other) {
                count += scratch->radix.digits[digit][other];
            }
            same_prefix[digit] = count;
        }
        for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
            ranks[i] = global_prefix[digits[i]] + same_prefix[digits[i]] + prefixes[i];
        }

        for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
            const uint slot = SAC_EXCHANGE_ADDR(ranks[i]);
            scratch->exchange.keys[slot] = keys[i];
            scratch->exchange.values[slot] = values[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
            const uint slot = SAC_EXCHANGE_ADDR(thread_id * SAC_ELEMENTS_PER_THREAD + i);
            keys[i]   = scratch->exchange.keys[slot];
            values[i] = scratch->exchange.values[slot];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void spla_sac_sort_test_kernel(__global const SacKey*         g_keys_in,
                                        __global const SAC_VALUE_TYPE* g_values_in,
                                        __global SacKey*                g_keys_out,
                                        __global SAC_VALUE_TYPE*        g_values_out,
                                        const uint                      sort_bits) {
    const uint thread_id = get_local_id(0);
    __local SacScratch scratch;

    SacKey         keys[SAC_ELEMENTS_PER_THREAD];
    SAC_VALUE_TYPE values[SAC_ELEMENTS_PER_THREAD];
    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot = thread_id * SAC_ELEMENTS_PER_THREAD + i;
        keys[i]         = g_keys_in[slot];
        values[i]       = g_values_in[slot];
    }

    spla_sac_block_radix_sort(&scratch, keys, values, sort_bits, thread_id);

    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot    = thread_id * SAC_ELEMENTS_PER_THREAD + i;
        g_keys_out[slot]   = keys[i];
        g_values_out[slot] = values[i];
    }
}
