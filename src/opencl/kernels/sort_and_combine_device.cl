#ifndef SPLA_SORT_AND_COMBINE_DEVICE_CL
#define SPLA_SORT_AND_COMBINE_DEVICE_CL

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
#define SAC_PACKED_COUNTERS 8u

#ifndef SAC_COL_BITS
#define SAC_COL_BITS 0u
#endif
#ifndef SAC_ADD_VALUES
#define SAC_ADD_VALUES(a, b) ((a) + (b))
#endif
#ifndef SAC_ADDITIVE_IDENTITY
#define SAC_ADDITIVE_IDENTITY 0
#endif
#ifndef SAC_SAME_ELEMENT
#define SAC_SAME_ELEMENT(a, b) ((a) == (b))
#endif
#ifndef SAC_SAME_ROW
#define SAC_SAME_ROW(a, b) (((a) >> SAC_COL_BITS) == ((b) >> SAC_COL_BITS))
#endif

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
    struct {
        uint           states[2][SAC_THREADS];
        SacKey         indices[2][SAC_THREADS];
        SAC_VALUE_TYPE values[2][SAC_THREADS];
        uint           block_state;
        SacKey         block_index;
        SAC_VALUE_TYPE block_value;
    } scan;
    SacKey first[SAC_THREADS + 1u];
} SacScratch;

typedef struct {
    uint           state;
    SacKey         index;
    SAC_VALUE_TYPE value;
} SacEntry;

static inline uint spla_sac_memoffset(uint state) {
    return ((state >> 1) & 0x7fffu) - 1u;
}

static inline SacEntry spla_sac_make_entry(uint state, SacKey index, SAC_VALUE_TYPE value) {
    SacEntry entry;
    entry.state = state;
    entry.index = index;
    entry.value = value;
    return entry;
}

static inline SacEntry spla_sac_combine_op(SacEntry a, SacEntry b) {
    const uint new_state = (SAC_SAME_ROW(a.index, b.index) ? (a.state & 0xfffefffeu) : (a.state & 0xfffeu)) + b.state;
    const SAC_VALUE_TYPE addend = SAC_SAME_ELEMENT(a.index, b.index) ? a.value : (SAC_VALUE_TYPE)(SAC_ADDITIVE_IDENTITY);
    return spla_sac_make_entry(new_state, b.index, SAC_ADD_VALUES(addend, b.value));
}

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

static uint spla_sac_combine_entries(volatile __local SacScratch* scratch,
                                     SacKey                       keys[SAC_ELEMENTS_PER_THREAD],
                                     SAC_VALUE_TYPE               values[SAC_ELEMENTS_PER_THREAD],
                                     SacEntry                     entries[SAC_ELEMENTS_PER_THREAD],
                                     const uint                   thread_id) {
    scratch->first[SAC_THREADS] = (SacKey)~0;
    scratch->first[thread_id]   = keys[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    const SacKey next_thread_key = scratch->first[thread_id + 1u];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const SacKey current = keys[i];
        const SacKey next    = i + 1u < SAC_ELEMENTS_PER_THREAD ? keys[i + 1u] : next_thread_key;
        entries[i].state     = (SAC_SAME_ROW(current, next) ? 0u : 0x10000u) |
                               (SAC_SAME_ELEMENT(current, next) ? 0u : 0x20003u);
        entries[i].index     = current;
        entries[i].value     = values[i];
    }

    SacEntry aggregate = entries[0];
    for (uint i = 1; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        aggregate = spla_sac_combine_op(aggregate, entries[i]);
    }
    scratch->scan.states[0][thread_id] = aggregate.state;
    scratch->scan.indices[0][thread_id] = aggregate.index;
    scratch->scan.values[0][thread_id] = aggregate.value;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint source = 0u;
    uint target = 1u;
    for (uint offset = 1u; offset < SAC_THREADS; offset <<= 1u) {
        const SacEntry value = spla_sac_make_entry(scratch->scan.states[source][thread_id],
                                                   scratch->scan.indices[source][thread_id],
                                                   scratch->scan.values[source][thread_id]);
        const SacEntry left = thread_id >= offset ? spla_sac_make_entry(scratch->scan.states[source][thread_id - offset],
                                                                        scratch->scan.indices[source][thread_id - offset],
                                                                        scratch->scan.values[source][thread_id - offset])
                                                   : value;
        barrier(CLK_LOCAL_MEM_FENCE);
        const SacEntry updated = thread_id >= offset ? spla_sac_combine_op(left, value) : value;
        scratch->scan.states[target][thread_id]  = updated.state;
        scratch->scan.indices[target][thread_id] = updated.index;
        scratch->scan.values[target][thread_id]  = updated.value;
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint previous = source;
        source = target;
        target = previous;
    }

    if (thread_id == SAC_THREADS - 1u) {
        scratch->scan.block_state = scratch->scan.states[source][thread_id];
        scratch->scan.block_index = scratch->scan.indices[source][thread_id];
        scratch->scan.block_value = scratch->scan.values[source][thread_id];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const SacEntry accumulate = spla_sac_make_entry(scratch->scan.block_state,
                                                    scratch->scan.block_index,
                                                    scratch->scan.block_value);
    const SacEntry seed = thread_id == 0u ? entries[0]
                                          : spla_sac_make_entry(scratch->scan.states[source][thread_id - 1u],
                                                                scratch->scan.indices[source][thread_id - 1u],
                                                                scratch->scan.values[source][thread_id - 1u]);
    SacEntry running = thread_id == 0u ? entries[0] : spla_sac_combine_op(seed, entries[0]);
    entries[0] = running;
    for (uint i = 1; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        running    = spla_sac_combine_op(running, entries[i]);
        entries[i] = running;
    }

    return spla_sac_memoffset(accumulate.state) + 1u;
}

static uint spla_sac_sort_and_combine_entries(volatile __local SacScratch* scratch,
                                              SacKey                       keys[SAC_ELEMENTS_PER_THREAD],
                                              SAC_VALUE_TYPE               values[SAC_ELEMENTS_PER_THREAD],
                                              SacEntry                     entries[SAC_ELEMENTS_PER_THREAD],
                                              const uint                   sort_bits,
                                              const uint                   thread_id) {
    spla_sac_block_radix_sort(scratch, keys, values, sort_bits, thread_id);
    return spla_sac_combine_entries(scratch, keys, values, entries, thread_id);
}

#endif
