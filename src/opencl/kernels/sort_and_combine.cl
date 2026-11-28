#include "sort_and_combine_device.cl"

__kernel void spla_sac_sort_kernel(__global const SacKey*         g_keys_in,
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

    spla_sac_radix_sort((volatile __local SacRadixSortScratch*)&scratch, keys, values, sort_bits, thread_id);

    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot    = thread_id * SAC_ELEMENTS_PER_THREAD + i;
        g_keys_out[slot]   = keys[i];
        g_values_out[slot] = values[i];
    }
}

__kernel void spla_sac_combine_kernel(__global const SacKey*         g_keys_in,
                                      __global const SAC_VALUE_TYPE* g_values_in,
                                      __global SacKey*               g_keys_out,
                                      __global SAC_VALUE_TYPE*       g_values_out,
                                      __global uint*                 g_states_out,
                                      __global uint*                 g_count_out) {
    const uint thread_id = get_local_id(0);
    __local SacScratch scratch;

    SacKey         keys[SAC_ELEMENTS_PER_THREAD];
    SAC_VALUE_TYPE values[SAC_ELEMENTS_PER_THREAD];
    SacEntry       entries[SAC_ELEMENTS_PER_THREAD];
    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot = thread_id * SAC_ELEMENTS_PER_THREAD + i;
        keys[i]         = g_keys_in[slot];
        values[i]       = g_values_in[slot];
    }

    const uint count = spla_sac_combine_entries(&scratch, keys, values, entries, SAC_COL_BITS, thread_id);

    for (uint i = 0; i < SAC_ELEMENTS_PER_THREAD; ++i) {
        const uint slot    = thread_id * SAC_ELEMENTS_PER_THREAD + i;
        g_keys_out[slot]   = entries[i].index;
        g_values_out[slot] = entries[i].value;
        g_states_out[slot] = entries[i].state;
    }
    if (thread_id == 0u) {
        g_count_out[0] = count;
    }
}
