#ifndef SPLA_SORT_AND_COMBINE_DEVICE_CL
#define SPLA_SORT_AND_COMBINE_DEVICE_CL

#include "sort_radix.cl"
#include "common_func.cl"

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif
#if defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1)
#ifdef cl_khr_subgroup_shuffle_relative
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle_relative : enable
#endif
#endif
#endif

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

#if (SAC_ELEMENTS_PER_THREAD >= 4) && ((SAC_ELEMENTS_PER_THREAD & (SAC_ELEMENTS_PER_THREAD - 1)) == 0)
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

#if (SAC_THREADS > 32u)
#define SAC_SCAN_PART_SLOTS SAC_THREADS
#else
#define SAC_SCAN_PART_SLOTS 32u
#endif

typedef union {
    SacRadixSortScratch radix_sort;
    struct {
        uint           states[SAC_THREADS];
        SacKey         indices[SAC_THREADS];
        SAC_VALUE_TYPE values[SAC_THREADS];
        uint           part_states[SAC_SCAN_PART_SLOTS];
        SacKey         part_indices[SAC_SCAN_PART_SLOTS];
        SAC_VALUE_TYPE part_values[SAC_SCAN_PART_SLOTS];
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

#if defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1)
static inline SAC_VALUE_TYPE spla_sac_shuffle_up_value(const SAC_VALUE_TYPE val, const uint delta) {
    union {
        SAC_VALUE_TYPE v;
        struct {
            uint w0;
            uint w1;
        } s;
    } src, dst;
    src.v    = val;
    dst.s.w0 = sub_group_shuffle_up(src.s.w0, delta);
    if (sizeof(SAC_VALUE_TYPE) > sizeof(uint)) {
        dst.s.w1 = sub_group_shuffle_up(src.s.w1, delta);
    }
    return dst.v;
}
#endif

static inline SacEntry spla_sac_combine_op(SacEntry a, SacEntry b, const uint col_bits, const uint dynamic_col_bits) {
    const uint new_state =
            (spla_sac_same_row(a.index, b.index, col_bits, dynamic_col_bits) ? (a.state & 0xfffefffeu)
                                                                             : (a.state & 0xfffeu)) +
            b.state;
    const SAC_VALUE_TYPE addend = SAC_SAME_ELEMENT(a.index, b.index) ? a.value : SAC_ADDITIVE_IDENTITY;
    return spla_sac_make_entry(new_state, b.index, SAC_ADD_VALUES(addend, b.value));
}

static inline uint spla_sac_combine_entries(__local SacScratch* scratch,
                                     SacKey              keys[SAC_ELEMENTS_PER_THREAD],
                                     SAC_VALUE_TYPE      values[SAC_ELEMENTS_PER_THREAD],
                                     uint                states[SAC_ELEMENTS_PER_THREAD],
                                     const uint          col_bits,
                                     const uint          dynamic_col_bits,
                                     const uint          thread_id) {

    scratch->first[SAC_THREADS] = (SacKey)~0;
    scratch->first[thread_id]   = keys[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    const SacKey next_thread_key = scratch->first[thread_id + 1u];
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const SacKey current = keys[i];
        const SacKey next    = i + 1u < SAC_ELEMENTS_PER_THREAD ? keys[i + 1u] : next_thread_key;
        states[i]            = (spla_sac_same_row(current, next, col_bits, dynamic_col_bits) ? 0u : 0x10000u) |
                               (SAC_SAME_ELEMENT(current, next) ? 0u : 0x20003u);
    }

    SacEntry aggregate = spla_sac_make_entry(states[0], keys[0], values[0]);
    #pragma unroll
    for (uint i = 1; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        aggregate = spla_sac_combine_op(aggregate,
                                        spla_sac_make_entry(states[i], keys[i], values[i]),
                                        col_bits,
                                        dynamic_col_bits);
    }

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
    // CUB WarpScanSmem (HasIdentity = false) + BlockScanWarpScans using portable cl_khr_subgroups:
    // 1) Intra-subgroup inclusive scan of SacEntry in scratch->scan.{states,indices,values}.
    // 2) Publish inclusive lane results and subgroup aggregates to scratch->scan.part_* across 1 barrier.
    // 3) Compute subgroup prefixes and block aggregate in registers, then scan per-thread entries[].
    const uint sg_size = get_sub_group_size();
    const uint sg_log2 = 31u - (uint) clz(sg_size);
    const uint sg_id   = thread_id >> sg_log2;
    const uint sg_lid  = thread_id & (sg_size - 1u);
    const uint num_sg  = get_num_sub_groups();

    SacEntry partial = aggregate;
#if defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1)
    // Register-only intra-subgroup inclusive scan via cl_khr_subgroup_shuffle_relative (no SLM or sub_group_barrier).
    for (uint step = 0u; (1u << step) < sg_size; ++step) {
        const uint           offset     = 1u << step;
        const uint           shfl_state = sub_group_shuffle_up(partial.state, offset);
        const SacKey         shfl_index = sub_group_shuffle_up(partial.index, offset);
        const SAC_VALUE_TYPE shfl_value = spla_sac_shuffle_up_value(partial.value, offset);
        if (sg_lid >= offset) {
            const SacEntry addend = spla_sac_make_entry(shfl_state, shfl_index, shfl_value);
            partial               = spla_sac_combine_op(addend, partial, col_bits, dynamic_col_bits);
        }
    }
    const uint           prev_state     = sub_group_shuffle_up(partial.state, 1u);
    const SacKey         prev_index     = sub_group_shuffle_up(partial.index, 1u);
    const SAC_VALUE_TYPE prev_value     = spla_sac_shuffle_up_value(partial.value, 1u);
    const SacEntry       lane_exclusive = spla_sac_make_entry(prev_state, prev_index, prev_value);
#else
    for (uint step = 0u; (1u << step) < sg_size; ++step) {
        const uint offset = 1u << step;
        scratch->scan.states[thread_id]  = partial.state;
        scratch->scan.indices[thread_id] = partial.index;
        scratch->scan.values[thread_id]  = partial.value;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_lid >= offset) {
            const SacEntry addend = spla_sac_make_entry(scratch->scan.states[thread_id - offset],
                                                        scratch->scan.indices[thread_id - offset],
                                                        scratch->scan.values[thread_id - offset]);
            partial = spla_sac_combine_op(addend, partial, col_bits, dynamic_col_bits);
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

    scratch->scan.states[thread_id]  = partial.state;
    scratch->scan.indices[thread_id] = partial.index;
    scratch->scan.values[thread_id]  = partial.value;
#endif
    if (sg_lid == sg_size - 1u) {
        scratch->scan.part_states[sg_id]  = partial.state;
        scratch->scan.part_indices[sg_id] = partial.index;
        scratch->scan.part_values[sg_id]  = partial.value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SacEntry accumulate = spla_sac_make_entry(scratch->scan.part_states[0u],
                                              scratch->scan.part_indices[0u],
                                              scratch->scan.part_values[0u]);
    SacEntry sg_prefix  = accumulate;
    for (uint s = 1u; s < num_sg; ++s) {
        if (sg_id == s) {
            sg_prefix = accumulate;
        }
        const SacEntry addend = spla_sac_make_entry(scratch->scan.part_states[s],
                                                    scratch->scan.part_indices[s],
                                                    scratch->scan.part_values[s]);
        accumulate = spla_sac_combine_op(accumulate, addend, col_bits, dynamic_col_bits);
    }

    const SacEntry first_entry = spla_sac_make_entry(states[0], keys[0], values[0]);
    SacEntry       running     = first_entry;
    if (sg_lid > 0u) {
#if !(defined(SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE) && (SPLA_HAS_SUBGROUP_SHUFFLE_RELATIVE == 1))
        const SacEntry lane_exclusive = spla_sac_make_entry(scratch->scan.states[thread_id - 1u],
                                                            scratch->scan.indices[thread_id - 1u],
                                                            scratch->scan.values[thread_id - 1u]);
#endif
        const SacEntry seed = sg_id == 0u
                                    ? lane_exclusive
                                    : spla_sac_combine_op(sg_prefix, lane_exclusive, col_bits, dynamic_col_bits);
        running = spla_sac_combine_op(seed, first_entry, col_bits, dynamic_col_bits);
    } else if (sg_id > 0u) {
        running = spla_sac_combine_op(sg_prefix, first_entry, col_bits, dynamic_col_bits);
    }
#else
    // 2-level inclusive raking scan (CUB BlockScanRaking pattern) over SAC_THREADS SacEntry aggregates.
    scratch->scan.states[thread_id]  = aggregate.state;
    scratch->scan.indices[thread_id] = aggregate.index;
    scratch->scan.values[thread_id]  = aggregate.value;
    barrier(CLK_LOCAL_MEM_FENCE);

#if (SAC_THREADS <= 32u) || ((SAC_THREADS & 31u) != 0u)
    if (thread_id == 0u) {
        SacEntry running = spla_sac_make_entry(scratch->scan.states[0u],
                                               scratch->scan.indices[0u],
                                               scratch->scan.values[0u]);
        for (uint i = 1u; i < SAC_THREADS; ++i) {
            const SacEntry cur = spla_sac_make_entry(scratch->scan.states[i],
                                                     scratch->scan.indices[i],
                                                     scratch->scan.values[i]);
            running = spla_sac_combine_op(running, cur, col_bits, dynamic_col_bits);
            scratch->scan.states[i]  = running.state;
            scratch->scan.indices[i] = running.index;
            scratch->scan.values[i]  = running.value;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#else
    const uint seg_len = SAC_THREADS / 32u;
    if (thread_id < 32u) {
        const uint base = thread_id * seg_len;
        SacEntry upsweep = spla_sac_make_entry(scratch->scan.states[base],
                                               scratch->scan.indices[base],
                                               scratch->scan.values[base]);
        for (uint i = 1u; i < seg_len; ++i) {
            const SacEntry cur = spla_sac_make_entry(scratch->scan.states[base + i],
                                                     scratch->scan.indices[base + i],
                                                     scratch->scan.values[base + i]);
            upsweep = spla_sac_combine_op(upsweep, cur, col_bits, dynamic_col_bits);
        }
        scratch->scan.part_states[thread_id]  = upsweep.state;
        scratch->scan.part_indices[thread_id] = upsweep.index;
        scratch->scan.part_values[thread_id]  = upsweep.value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (thread_id == 0u) {
        SacEntry running = spla_sac_make_entry(scratch->scan.part_states[0u],
                                               scratch->scan.part_indices[0u],
                                               scratch->scan.part_values[0u]);
        for (uint i = 1u; i < 32u; ++i) {
            const SacEntry cur = spla_sac_make_entry(scratch->scan.part_states[i],
                                                     scratch->scan.part_indices[i],
                                                     scratch->scan.part_values[i]);
            running = spla_sac_combine_op(running, cur, col_bits, dynamic_col_bits);
            scratch->scan.part_states[i]  = running.state;
            scratch->scan.part_indices[i] = running.index;
            scratch->scan.part_values[i]  = running.value;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (thread_id < 32u) {
        const uint base = thread_id * seg_len;
        SacEntry running = spla_sac_make_entry(scratch->scan.states[base],
                                               scratch->scan.indices[base],
                                               scratch->scan.values[base]);
        if (thread_id > 0u) {
            const SacEntry prefix = spla_sac_make_entry(scratch->scan.part_states[thread_id - 1u],
                                                      scratch->scan.part_indices[thread_id - 1u],
                                                      scratch->scan.part_values[thread_id - 1u]);
            running = spla_sac_combine_op(prefix, running, col_bits, dynamic_col_bits);
            scratch->scan.states[base]  = running.state;
            scratch->scan.indices[base] = running.index;
            scratch->scan.values[base]  = running.value;
        }
        for (uint i = 1u; i < seg_len; ++i) {
            const SacEntry cur = spla_sac_make_entry(scratch->scan.states[base + i],
                                                     scratch->scan.indices[base + i],
                                                     scratch->scan.values[base + i]);
            running = spla_sac_combine_op(running, cur, col_bits, dynamic_col_bits);
            scratch->scan.states[base + i]  = running.state;
            scratch->scan.indices[base + i] = running.index;
            scratch->scan.values[base + i]  = running.value;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    const SacEntry accumulate  = spla_sac_make_entry(scratch->scan.states[SAC_THREADS - 1u],
                                                     scratch->scan.indices[SAC_THREADS - 1u],
                                                     scratch->scan.values[SAC_THREADS - 1u]);
    const SacEntry first_entry = spla_sac_make_entry(states[0], keys[0], values[0]);
    const SacEntry seed        = thread_id == 0u ? first_entry
                                                 : spla_sac_make_entry(scratch->scan.states[thread_id - 1u],
                                                                       scratch->scan.indices[thread_id - 1u],
                                                                       scratch->scan.values[thread_id - 1u]);
    SacEntry running = thread_id == 0u ? first_entry
                                       : spla_sac_combine_op(seed, first_entry, col_bits, dynamic_col_bits);
#endif

    states[0] = running.state;
    keys[0]   = running.index;
    values[0] = running.value;
    #pragma unroll
    for (uint i = 1; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        running   = spla_sac_combine_op(running,
                                        spla_sac_make_entry(states[i], keys[i], values[i]),
                                        col_bits,
                                        dynamic_col_bits);
        states[i] = running.state;
        keys[i]   = running.index;
        values[i] = running.value;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    return spla_sac_memoffset(accumulate.state) + 1u;
}

static inline uint spla_sac_sort_and_combine_entries(__local SacScratch* scratch,
                                                      SacKey              keys[SAC_ELEMENTS_PER_THREAD],
                                                      SAC_VALUE_TYPE      values[SAC_ELEMENTS_PER_THREAD],
                                                      SacEntry            entries[SAC_ELEMENTS_PER_THREAD],
                                                      const uint          sort_bits,
                                                      const uint          thread_id) {
    uint states[SAC_ELEMENTS_PER_THREAD];
    spla_sac_radix_sort((__local SacRadixSortScratch*)scratch, keys, values, sort_bits, thread_id);
    if (sort_bits > 0u) {
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint count = spla_sac_combine_entries(scratch, keys, values, states, 0u, 0u, thread_id);
    #pragma unroll
    for (uint i = 0u; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        entries[i].state = states[i];
        entries[i].index = keys[i];
        entries[i].value = values[i];
    }
    return count;
}

static inline uint spla_sac_sort_and_combine_entries_with_col_bits(__local SacScratch* scratch,
                                                             SacKey              keys[SAC_ELEMENTS_PER_THREAD],
                                                             SAC_VALUE_TYPE      values[SAC_ELEMENTS_PER_THREAD],
                                                             uint                states[SAC_ELEMENTS_PER_THREAD],
                                                             const uint          sort_bits,
                                                             const uint          col_bits,
                                                             const uint          thread_id) {
    spla_sac_radix_sort((__local SacRadixSortScratch*)scratch, keys, values, sort_bits, thread_id);
    if (sort_bits > 0u) {
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return spla_sac_combine_entries(scratch, keys, values, states, col_bits, 1u, thread_id);
}


#endif
