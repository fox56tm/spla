#ifndef SPLA_SORT_AND_COMBINE_DEVICE_CL
#define SPLA_SORT_AND_COMBINE_DEVICE_CL

#include "block_radix_sort.cl"
#include "common_func.cl"

#if SAC_KEY_BITS == 64
typedef ulong SacKey;
#else
typedef uint SacKey;
#endif

#define SAC_TILE (SAC_THREADS * SAC_ELEMENTS_PER_THREAD)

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

SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH(SacRadixSortScratch, SacKey, SAC_VALUE_TYPE, SAC_THREADS, SAC_EXCHANGE_SLOTS)
SPLA_DEFINE_BLOCK_RADIX_SORT(spla_sac_radix_sort,
                             SacRadixSortScratch,
                             SacKey,
                             SAC_VALUE_TYPE,
                             SAC_THREADS,
                             SAC_ELEMENTS_PER_THREAD,
                             SAC_EXCHANGE_ADDR,
                             SAC_EXCHANGE_SLOTS)

typedef union {
    SacRadixSortScratch radix_sort;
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

static inline int spla_sac_same_row(SacKey a, SacKey b, const uint col_bits, const uint dynamic_col_bits) {
    return dynamic_col_bits != 0u ? ((a >> col_bits) == (b >> col_bits) ? 1 : 0)
                                  : (SAC_SAME_ROW(a, b) ? 1 : 0);
}

static inline SacEntry spla_sac_combine_op(SacEntry a, SacEntry b, const uint col_bits, const uint dynamic_col_bits) {
    const uint new_state =
            (spla_sac_same_row(a.index, b.index, col_bits, dynamic_col_bits) ? (a.state & 0xfffefffeu)
                                                                             : (a.state & 0xfffeu)) +
            b.state;
    const SAC_VALUE_TYPE addend = SAC_SAME_ELEMENT(a.index, b.index) ? a.value : (SAC_VALUE_TYPE)(SAC_ADDITIVE_IDENTITY);
    return spla_sac_make_entry(new_state, b.index, SAC_ADD_VALUES(addend, b.value));
}

static uint spla_sac_combine_entries(volatile __local SacScratch* scratch,
                                     SacKey                       keys[SAC_ELEMENTS_PER_THREAD],
                                     SAC_VALUE_TYPE               values[SAC_ELEMENTS_PER_THREAD],
                                      SacEntry                     entries[SAC_ELEMENTS_PER_THREAD],
                                      const uint                   col_bits,
                                      const uint                   dynamic_col_bits,
                                      const uint                   thread_id) {

    scratch->first[SAC_THREADS] = (SacKey)~0;
    scratch->first[thread_id]   = keys[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    const SacKey next_thread_key = scratch->first[thread_id + 1u];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const SacKey current = keys[i];
        const SacKey next    = i + 1u < SAC_ELEMENTS_PER_THREAD ? keys[i + 1u] : next_thread_key;
        entries[i].state     = (spla_sac_same_row(current, next, col_bits, dynamic_col_bits) ? 0u : 0x10000u) |
                               (SAC_SAME_ELEMENT(current, next) ? 0u : 0x20003u);
        entries[i].index     = current;
        entries[i].value     = values[i];
    }

    SacEntry aggregate = entries[0];
    for (uint i = 1; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        aggregate = spla_sac_combine_op(aggregate, entries[i], col_bits, dynamic_col_bits);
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
        const SacEntry updated =
                thread_id >= offset ? spla_sac_combine_op(left, value, col_bits, dynamic_col_bits) : value;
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
    SacEntry running = thread_id == 0u ? entries[0]
                                       : spla_sac_combine_op(seed, entries[0], col_bits, dynamic_col_bits);
    entries[0] = running;
    for (uint i = 1; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        running    = spla_sac_combine_op(running, entries[i], col_bits, dynamic_col_bits);
        entries[i] = running;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    return spla_sac_memoffset(accumulate.state) + 1u;
}

static uint spla_sac_sort_and_combine_entries(volatile __local SacScratch* scratch,
                                               SacKey                       keys[SAC_ELEMENTS_PER_THREAD],
                                               SAC_VALUE_TYPE               values[SAC_ELEMENTS_PER_THREAD],
                                               SacEntry                     entries[SAC_ELEMENTS_PER_THREAD],
                                               const uint                   sort_bits,
                                               const uint                   thread_id) {
    spla_sac_radix_sort((volatile __local SacRadixSortScratch*)scratch, keys, values, sort_bits, thread_id);
    return spla_sac_combine_entries(scratch, keys, values, entries, 0u, 0u, thread_id);
}

static uint spla_sac_sort_and_combine_entries_with_col_bits(volatile __local SacScratch* scratch,
                                                            SacKey                       keys[SAC_ELEMENTS_PER_THREAD],
                                                            SAC_VALUE_TYPE               values[SAC_ELEMENTS_PER_THREAD],
                                                            SacEntry entries[SAC_ELEMENTS_PER_THREAD],
                                                            const uint sort_bits,
                                                            const uint col_bits,
                                                            const uint thread_id) {
    spla_sac_radix_sort((volatile __local SacRadixSortScratch*)scratch, keys, values, sort_bits, thread_id);
    return spla_sac_combine_entries(scratch, keys, values, entries, col_bits, 1u, thread_id);
}


#endif
