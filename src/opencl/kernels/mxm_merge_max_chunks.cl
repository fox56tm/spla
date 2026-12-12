#ifndef SPLA_MXM_MERGE_MAX_CHUNKS_CL
#define SPLA_MXM_MERGE_MAX_CHUNKS_CL

#ifndef MMC_THREADS
#define MMC_THREADS 256u
#endif
#ifndef MMC_INPUT_ELEMENTS_PER_THREAD
#define MMC_INPUT_ELEMENTS_PER_THREAD 4u
#endif
#ifndef MMC_MAX_CHUNKS
#define MMC_MAX_CHUNKS 16u
#endif
#ifndef MMC_PATH_OPTIONS
#define MMC_PATH_OPTIONS 8u
#endif
#ifndef MMC_PATH_BITS
#define MMC_PATH_BITS 4u
#endif
#ifndef MMC_KEY_BITS
#define MMC_KEY_BITS 32u
#endif
#ifndef MMC_LEFT_TYPE
#define MMC_LEFT_TYPE int
#endif
#ifndef MMC_RIGHT_TYPE
#define MMC_RIGHT_TYPE int
#endif
#ifndef MMC_VALUE_TYPE
#define MMC_VALUE_TYPE int
#endif
#ifndef MMC_ADD
#define MMC_ADD(a, b) ((a) + (b))
#endif
#ifndef MMC_MUL
#define MMC_MUL(a, b) ((a) * (b))
#endif
#ifndef MMC_ADDITIVE_IDENTITY
#define MMC_ADDITIVE_IDENTITY 0
#endif
#ifndef MMC_INDEX_TYPE
#define MMC_INDEX_TYPE uint
#endif
#ifndef WARP_SIZE
#define WARP_SIZE 32u
#endif

#define MMC_ELEMENTS_PER_THREAD (2u * MMC_INPUT_ELEMENTS_PER_THREAD)
#define MMC_TILE (MMC_THREADS * MMC_ELEMENTS_PER_THREAD)
#define MMC_THRESHOLD MMC_TILE
#define MMC_SAMPLE_COUNT (MMC_MAX_CHUNKS * (MMC_PATH_OPTIONS + 1u))

#define MMC_POW2_SMEAR_1(x) ((x) | ((x) >> 1u))
#define MMC_POW2_SMEAR_2(x) (MMC_POW2_SMEAR_1(x) | (MMC_POW2_SMEAR_1(x) >> 2u))
#define MMC_POW2_SMEAR_4(x) (MMC_POW2_SMEAR_2(x) | (MMC_POW2_SMEAR_2(x) >> 4u))
#define MMC_POW2_SMEAR_8(x) (MMC_POW2_SMEAR_4(x) | (MMC_POW2_SMEAR_4(x) >> 8u))
#define MMC_POW2_SMEAR_16(x) (MMC_POW2_SMEAR_8(x) | (MMC_POW2_SMEAR_8(x) >> 16u))
#define MMC_POW2_CEIL(x)                                                         \
    (((x) & ((x) - 1u)) == 0u ? (x) : (MMC_POW2_SMEAR_16(x) + 1u))

#ifndef MMC_LENGTH_SAMPLES_PER_THREAD
#define MMC_LENGTH_SAMPLES_PER_THREAD ((MMC_SAMPLE_COUNT + MMC_THREADS - 1u) / MMC_THREADS)
#endif
#ifndef MMC_PATH_SCAN_SIZE
#define MMC_PATH_SCAN_SIZE MMC_POW2_CEIL(MMC_THREADS * MMC_LENGTH_SAMPLES_PER_THREAD)
#endif
#ifndef MMC_PATH_ENCODING_BITS
#if MMC_MAX_CHUNKS * MMC_PATH_BITS <= 32u
#define MMC_PATH_ENCODING_BITS 32u
#else
#define MMC_PATH_ENCODING_BITS 64u
#endif
#endif
#define MMC_PATH_MASK (((MmcPath) 1 << MMC_PATH_BITS) - (MmcPath) 1)

#define MMC_RESTART_OFF 0u
#define MMC_RESTART_WRONG_CASE 1u
#define MMC_RESTART_FIRST_ITERATION 2u
#define MMC_RESTART_ITERATION_FINISH 3u
#define MMC_RESTART_ITERATION_UNKNOWN 4u
#define MMC_HALVE_FACTOR 2u
#define MMC_INVALID_OFFSET 0xFFFFFFFFu

#if MMC_PATH_ENCODING_BITS == 64u
typedef ulong MmcPath;
#else
typedef uint MmcPath;
#endif

typedef struct {
    uint chunk;
    uint sample;
} MmcSamplePayload;

#define WD_THREADS MMC_THREADS
#define WD_ELEMENTS_PER_THREAD_IN 1u
#define WD_MAX_ELEMENTS_PER_THREAD_OUT MMC_ELEMENTS_PER_THREAD
#define WD_SCAN_SUM_SIZE MMC_THREADS
#define WD_SCAN_MAX_SIZE MMC_TILE
#define WD_BLOCKIN 1u
#define WD_BLOCKOUT 0u

#define SAC_THREADS MMC_THREADS
#define SAC_ELEMENTS_PER_THREAD MMC_ELEMENTS_PER_THREAD
#define SAC_KEY_BITS MMC_KEY_BITS
#define SAC_COL_BITS 0u
#define SAC_VALUE_TYPE MMC_VALUE_TYPE
#define SAC_ADDITIVE_IDENTITY MMC_ADDITIVE_IDENTITY
#define SAC_ADD_VALUES(a, b) MMC_ADD(a, b)
#define SAC_SAME_ELEMENT(a, b) ((a) == (b))
#define SAC_SAME_ROW(a, b) 1

#define CHUNK_VALUE_TYPE MMC_VALUE_TYPE
#define CHUNK_DIRECT_VALUE_TYPE MMC_RIGHT_TYPE
#define CHUNK_MULTIPLIER_TYPE MMC_LEFT_TYPE
#define CHUNK_INDEX_BITS 32u

#include "common_func.cl"
#include "sort_radix.cl"
#include "prefix_sum.cl"
#include "chunk.cl"
#include "work_distribution.cl"
#include "sort_and_combine_device.cl"

#if (MMC_LENGTH_SAMPLES_PER_THREAD > 4u) && ((MMC_LENGTH_SAMPLES_PER_THREAD & (MMC_LENGTH_SAMPLES_PER_THREAD - 1u)) == 0u)
#define MMC_SAMPLE_EXCHANGE_ADDR(index) LM_ADDR(index)
#define MMC_SAMPLE_EXCHANGE_SLOTS LM_SIZE(MMC_SAMPLE_SLOTS)
#else
#define MMC_SAMPLE_EXCHANGE_ADDR(index) (index)
#define MMC_SAMPLE_EXCHANGE_SLOTS MMC_SAMPLE_SLOTS
#endif

#define MMC_SAMPLE_SLOTS (MMC_THREADS * MMC_LENGTH_SAMPLES_PER_THREAD)
#define MMC_SAMPLE_ID_SLOT(wip, sample) ((wip) * LM_SIZE(MMC_PATH_OPTIONS) + LM_ADDR(sample))
#define MMC_INDEX_SLOTS MMC_THREADS
#define MMC_INDEX_EXCHANGE_ADDR(index) (index)

SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH(MmcIndexSortScratch, ChunkSortType, uint, MMC_THREADS, MMC_INDEX_SLOTS)
SPLA_DEFINE_BLOCK_RADIX_SORT(spla_mmc_sort_index,
                             MmcIndexSortScratch,
                             ChunkSortType,
                             uint,
                             MMC_THREADS,
                             1u,
                             MMC_INDEX_EXCHANGE_ADDR,
                             MMC_INDEX_SLOTS)

SPLA_DEFINE_BLOCK_RADIX_SORT_SCRATCH(MmcSampleSortScratch, uint, MmcSamplePayload, MMC_THREADS, MMC_SAMPLE_EXCHANGE_SLOTS)
SPLA_DEFINE_BLOCK_RADIX_SORT(spla_mmc_sort_samples,
                             MmcSampleSortScratch,
                             uint,
                             MmcSamplePayload,
                             MMC_THREADS,
                             MMC_LENGTH_SAMPLES_PER_THREAD,
                             MMC_SAMPLE_EXCHANGE_ADDR,
                             MMC_SAMPLE_EXCHANGE_SLOTS)

static inline uint spla_mmc_ceil_div(const uint value, const uint divisor) {
    return (value + divisor - 1u) / divisor;
}

static inline MmcPath spla_mmc_path_max(const MmcPath a, const MmcPath b) {
    MmcPath result = (MmcPath) 0;
    for (uint chunk = 0u; chunk < MMC_MAX_CHUNKS; ++chunk) {
        const uint    shift = chunk * MMC_PATH_BITS;
        const MmcPath left  = (a >> shift) & MMC_PATH_MASK;
        const MmcPath right = (b >> shift) & MMC_PATH_MASK;
        result |= (left > right ? left : right) << shift;
    }
    return result;
}

SPLA_DEFINE_BLOCK_SCAN(spla_mmc_scan_path, MmcPath, spla_mmc_path_max, (MmcPath) 0)

static inline void spla_mmc_local_atomic_min(volatile __local uint* target, const uint value) {
    uint expected = *target;
    while (expected > value) {
        const uint previous = atomic_cmpxchg(target, expected, value);
        if (previous == expected || previous == value) {
            return;
        }
        expected = previous;
    }
}

static inline void spla_mmc_local_atomic_add(volatile __local uint* target, const uint value) {
    atomic_add(target, value);
}

static inline uint spla_mmc_value_bytes(const uint value_kind) {
    return value_kind == 0u ? (uint) sizeof(MMC_RIGHT_TYPE) : (uint) sizeof(MMC_VALUE_TYPE);
}

static inline __global const ChunkIndex* spla_mmc_index_ptr(__global const uchar* chunks,
                                                            __global const uchar* direct_indices_base,
                                                            const uint            kind,
                                                            const ulong           byte_offset
                                                            CHUNK_MULTI_SEGMENT_CONST_PARAMS) {
    if (kind == 0u) {
#if CHUNK_MULTI_SEGMENT
        __global const uchar* seg_ptr = spla_chunk_select_const_segment(
                spla_chunk_pointer_segment(byte_offset), chunks CHUNK_MULTI_SEGMENT_ARGS);
        return (__global const ChunkIndex*) (seg_ptr + spla_chunk_pointer_offset(byte_offset));
#else
        return (__global const ChunkIndex*) (chunks + byte_offset);
#endif
    }
    return (__global const ChunkIndex*) (direct_indices_base + byte_offset);
}

static inline MMC_VALUE_TYPE spla_mmc_read_value(__global const uchar* chunks,
                                                  __global const uchar* direct_values_base,
                                                  const uint            value_kind,
                                                  const ulong           byte_offset,
                                                  const uint            element,
                                                  const MMC_LEFT_TYPE   multiplier
                                                  CHUNK_MULTI_SEGMENT_CONST_PARAMS) {
    if (value_kind == 0u) {
        const __global MMC_RIGHT_TYPE* values = (__global const MMC_RIGHT_TYPE*) (direct_values_base + byte_offset);
        return (MMC_VALUE_TYPE) MMC_MUL(multiplier, values[element]);
    }
#if CHUNK_MULTI_SEGMENT
    __global const uchar* seg_ptr = spla_chunk_select_const_segment(
            spla_chunk_pointer_segment(byte_offset), chunks CHUNK_MULTI_SEGMENT_ARGS);
    const __global MMC_VALUE_TYPE* values = (__global const MMC_VALUE_TYPE*) (seg_ptr + spla_chunk_pointer_offset(byte_offset));
#else
    const __global MMC_VALUE_TYPE* values = (__global const MMC_VALUE_TYPE*) (chunks + byte_offset);
#endif
    return values[element];
}

typedef struct {
    uint           run_flag;
    uint           restart;
    uint           halve_step;
    uint           row;
    uint           segment;
    int            num_chunks;
    int            sum_out;
    uint           completed;
    MmcPath        use_path;
    uint           use_max_id;
    uint           rem_counter;
    uint           long_chunk_offset;
    ulong          index_offset[MMC_MAX_CHUNKS];
    ulong          value_offset[MMC_MAX_CHUNKS];
    uint           index_kind[MMC_MAX_CHUNKS];
    uint           value_kind[MMC_MAX_CHUNKS];
    MMC_LEFT_TYPE  multiplier[MMC_MAX_CHUNKS];
    uint           element_count[MMC_MAX_CHUNKS];
    uint           take_elements[MMC_MAX_CHUNKS];
    uint           indexing[MMC_MAX_CHUNKS];
} MxMMergeMaxChunksCommon;

typedef struct {
    MmcPath          path_input[LM_SIZE(MMC_PATH_SCAN_SIZE)];
    MmcPath          paths[LM_SIZE(MMC_PATH_SCAN_SIZE)];
    MmcSamplePayload sample_payload[LM_SIZE(MMC_LENGTH_SAMPLES_PER_THREAD)];
    uint             down_stream_count[LM_SIZE(MMC_THREADS + 1u)];
    uint             down_stream_indices[LM_SIZE(MMC_THREADS + 1u)];
    uint             sample_ids_per_chunk[MMC_MAX_CHUNKS][LM_SIZE(MMC_PATH_OPTIONS)];
    uint             changed;
} MxMMergeMaxChunksSample;

typedef struct {
    int work_sum[MMC_THREADS + 1u];
    int scan_sum[LM_SIZE(WD_SCAN_SUM_SIZE)];
    int work_offsets[LM_SIZE(MMC_TILE)];
    int scan_max[LM_SIZE(MMC_TILE)];
} MxMMergeMaxChunksWork;

typedef struct {
    MMC_VALUE_TYPE data[LM_SIZE(MMC_THREADS)];
    uint           index[LM_SIZE(MMC_THREADS)];
} MxMMergeMaxChunksOut;

typedef union {
    ChunkSortType           sort_keys[MMC_MAX_CHUNKS];
    MmcIndexSortScratch     index_sort;
    MmcSampleSortScratch    sample_sort;
    MxMMergeMaxChunksSample sample;
    MxMMergeMaxChunksWork   work;
    SacScratch              sac;
    MxMMergeMaxChunksOut    out;
} MxMMergeMaxChunksScratch;

static void spla_mmc_load_restart(volatile __local MxMMergeMaxChunksCommon* common,
                                  __global const uint*                    restart_element_count,
                                  __global const ulong*                   restart_indices,
                                  __global const uint*                    restart_index_kind,
                                  __global const ulong*                   restart_values,
                                  __global const uint*                    restart_value_kind,
                                  __global const MMC_LEFT_TYPE*           restart_multiplier,
                                  const uint                              block,
                                  const uint                              lid,
                                  const uint                              threads) {
    for (uint wip = lid; wip < (uint) common->num_chunks; wip += threads) {
        const uint slot = block * MMC_MAX_CHUNKS + wip;
        common->element_count[wip] = restart_element_count[slot];
        common->index_offset[wip]  = restart_indices[slot];
        common->index_kind[wip]    = restart_index_kind[slot];
        common->value_offset[wip]  = restart_values[slot];
        common->value_kind[wip]    = restart_value_kind[slot];
        common->multiplier[wip]    = restart_multiplier[slot];
        common->indexing[wip]      = wip;
    }
}

static void spla_mmc_write_restart(volatile __local MxMMergeMaxChunksCommon* common,
                                   __global uint*                            restart_element_count,
                                   __global ulong*                           restart_indices,
                                   __global uint*                            restart_index_kind,
                                   __global ulong*                           restart_values,
                                   __global uint*                            restart_value_kind,
                                   __global MMC_LEFT_TYPE*                   restart_multiplier,
                                   const uint                                block,
                                   const uint                                lid,
                                   const uint                                threads) {
    for (uint wip = lid; wip < (uint) common->num_chunks; wip += threads) {
        const uint slot   = block * MMC_MAX_CHUNKS + wip;
        const uint source = common->indexing[wip];
        restart_element_count[slot] = common->element_count[source];
        restart_indices[slot]       = common->index_offset[source];
        restart_index_kind[slot]    = common->index_kind[source];
        restart_values[slot]        = common->value_offset[source];
        restart_value_kind[slot]    = common->value_kind[source];
        restart_multiplier[slot]    = common->multiplier[source];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static void spla_mmc_load_samples(volatile __local MxMMergeMaxChunksCommon* common,
                                  __global const uchar*                    chunks,
                                  __global const uchar*                    direct_indices_base,
                                  volatile __local uint*                   sample_ids,
                                  const uint                               lid,
                                  const uint                               threads
                                  CHUNK_MULTI_SEGMENT_CONST_PARAMS) {
    const uint total_samples = (uint) common->num_chunks * MMC_PATH_OPTIONS;
    for (uint idx = lid; idx < total_samples; idx += threads) {
        const uint wip    = idx / MMC_PATH_OPTIONS;
        const uint sample = idx % MMC_PATH_OPTIONS;
        const uint source = common->indexing[wip];
        const uint count  = common->element_count[source];
        const uint step   = spla_mmc_ceil_div(count, MMC_PATH_OPTIONS);
        const uint test   = min(count - 1u, step * sample);
        const uint id     = count > 0u
                                    ? (uint) spla_mmc_index_ptr((__global const uchar*) chunks,
                                                                (__global const uchar*) direct_indices_base,
                                                                common->index_kind[source],
                                                                common->index_offset[source]
                                                                CHUNK_MULTI_SEGMENT_ARGS)[test]
                                    : (uint) ~0;
        sample_ids[MMC_SAMPLE_ID_SLOT(wip, sample)] = id;
    }
}

__kernel void spla_mxm_merge_max_chunks_kernel(__global const uint* restrict         block_offsets,
                                               __global const uint* restrict         shared_rows,
                                               __global const ulong* restrict        output_row_list_heads,
                                               __global uint* restrict               output_row_count,
                                               __global uchar* restrict              chunks,
                                               __global uint* restrict               chunk_alloc,
                                               const uint                            chunk_size,
                                               __global ulong* restrict              chunks_pointers,
                                               __global uint* restrict               chunk_pointer_alloc,
                                               const uint                            chunk_pointer_capacity,
                                               __global uint* restrict               run_flag,
                                               __global uint* restrict               restart_completion,
                                               __global uint* restrict               shared_rows_handled,
                                               __global const MMC_INDEX_TYPE* restrict direct_indices_base,
                                               __global const MMC_RIGHT_TYPE* restrict direct_values_base,
                                               __global ulong* restrict              restart_chunk_indices,
                                               __global uint* restrict               restart_chunk_indices_kind,
                                               __global ulong* restrict              restart_chunk_values,
                                               __global uint* restrict               restart_chunk_values_kind,
                                               __global MMC_LEFT_TYPE* restrict      restart_multiplier,
                                               __global uint* restrict               restart_chunk_element_count,
                                               __global uint* restrict               restart_num_chunks,
                                               const uint                            restart_offset,
                                               __global uint* restrict               chunk_pointer_pos,
                                               const uint                            segment
                                               CHUNK_MULTI_SEGMENT_PARAMS) {
    (void) block_offsets;

    const uint lid   = (uint) get_local_id(0);
    const uint block = (uint) get_group_id(0);

    __local MxMMergeMaxChunksCommon common;
    __local MxMMergeMaxChunksScratch scratch;
    __local volatile uint anti_licm_zero;

    if (lid == 0u) {
        anti_licm_zero = 0u;
        const uint handled = shared_rows_handled[block + restart_offset];
        common.row         = shared_rows[block];
        common.segment     = segment;
        common.run_flag    = *run_flag;
        common.restart     = restart_completion[block + restart_offset];
        common.sum_out     = common.restart > MMC_RESTART_FIRST_ITERATION ? (int) output_row_count[common.row] : 0;
        common.halve_step  = 0u;
        common.completed   = 0u;
        if (handled == 0u) {
            common.num_chunks = 0;
        } else {
            common.num_chunks = -1;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.num_chunks < 0) {
        return;
    }

    if (lid == 0u && common.restart < MMC_RESTART_FIRST_ITERATION) {
        ulong      head         = output_row_list_heads[common.row];
        uint       chunk_slots  = 0u;
        uint       total        = 0u;
        while (head != 0ul) {
            const uint   first     = (uint) spla_chunk_row_pointer_is_first(head);
            const uint   seg       = spla_chunk_row_pointer_segment(head);
            const uint   off       = spla_chunk_row_pointer_offset(head);
#if CHUNK_MULTI_SEGMENT
            __global uchar* seg_ptr = spla_chunk_select_segment(seg, chunks CHUNK_MULTI_SEGMENT_ARGS);
#else
            __global uchar* seg_ptr = chunks;
#endif
            __global uchar* header = seg_ptr + off;
            const uint   entries   = spla_chunk_num_entries(header);
            uint         count     = 0u;
            uint         base      = 0u;
            ulong        index_rel = 0ul;
            ulong        value_rel = 0ul;
            MMC_LEFT_TYPE multiplier = MMC_ADDITIVE_IDENTITY;
            uint         value_kind  = 1u;
            uint         index_kind  = 0u;

            if (chunk_slots >= MMC_MAX_CHUNKS) {
                common.run_flag = 1u;
                atomic_or(run_flag, CHUNK_FAIL_CHUNKS);
                break;
            }

            scratch.sort_keys[chunk_slots] = spla_chunk_sort_key(header);

            if (spla_chunk_is_direct(header) != 0) {
                count     = entries;
                index_rel = spla_direct_indices_offset(header);
                value_rel = spla_direct_values_offset(header);
                value_kind  = 0u;
                index_kind  = 1u;
                multiplier = spla_direct_multiplier(header);
                spla_chunk_set_first_consumed(header);
                head = spla_chunk_read_next_front(header);
            } else if (first != 0u) {
                count     = spla_chunk_first_count_cleared(header);
                index_rel = spla_chunk_pack_pointer(
                        seg, off + CHUNK_MEMBER_OFFSET + entries * (uint) sizeof(MMC_VALUE_TYPE));
                value_rel = spla_chunk_pack_pointer(seg, off + CHUNK_MEMBER_OFFSET);
                spla_chunk_set_first_consumed(header);
                head = spla_chunk_read_next_front(header);
            } else {
                count     = spla_chunk_last_count_cleared(header);
                base      = entries - count;
                index_rel = spla_chunk_pack_pointer(
                        seg,
                        off + CHUNK_MEMBER_OFFSET + entries * (uint) sizeof(MMC_VALUE_TYPE) +
                                base * (uint) sizeof(MMC_INDEX_TYPE));
                value_rel = spla_chunk_pack_pointer(seg,
                                                    off + CHUNK_MEMBER_OFFSET + base * (uint) sizeof(MMC_VALUE_TYPE));
                spla_chunk_set_last_consumed(header);
                head = spla_chunk_read_next_back(header);
            }

            common.index_offset[chunk_slots] = index_rel;
            common.value_offset[chunk_slots] = value_rel;
            common.index_kind[chunk_slots]   = index_kind;
            common.value_kind[chunk_slots]   = value_kind;
            common.multiplier[chunk_slots]   = multiplier;
            common.element_count[chunk_slots] = count;
            ++chunk_slots;
            total += count;
        }

        common.num_chunks = (int) chunk_slots;
        common.completed  = total < MMC_THRESHOLD ? 1u : 0u;
        if (common.restart == MMC_RESTART_OFF) {
            restart_num_chunks[block] = chunk_slots;
        }
    } else if (lid == 0u) {
        common.num_chunks = (int) restart_num_chunks[block];
        common.completed  = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (common.run_flag != 0u) {
        return;
    }

    if (common.restart < MMC_RESTART_FIRST_ITERATION) {
        ChunkSortType keys[1];
        uint          payload[1];
        payload[0] = lid;
        if (lid < (uint) common.num_chunks) {
            keys[0] = scratch.sort_keys[lid];
        } else {
            keys[0] = (ChunkSortType) ~0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        spla_mmc_sort_index((__local MmcIndexSortScratch*) &scratch.index_sort, keys, payload, MMC_KEY_BITS, lid);
        for (uint i = lid; i < MMC_MAX_CHUNKS; i += MMC_THREADS) {
            common.indexing[i] = payload[0];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!common.completed) {
        if (common.restart >= MMC_RESTART_FIRST_ITERATION) {
            spla_mmc_load_restart(&common,
                                  restart_chunk_element_count,
                                  restart_chunk_indices,
                                  restart_chunk_indices_kind,
                                  restart_chunk_values,
                                  restart_chunk_values_kind,
                                  restart_multiplier,
                                  block,
                                  lid,
                                  MMC_THREADS);
            if (lid == 0u && common.restart == MMC_RESTART_ITERATION_FINISH) {
                common.completed = 1u;
            }
        } else if (lid == 0u) {
            common.restart = MMC_RESTART_FIRST_ITERATION;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        spla_mmc_load_samples(&common,
                              (__global const uchar*) chunks,
                              (__global const uchar*) direct_indices_base,
                              (volatile __local uint*) &scratch.sample.sample_ids_per_chunk[0][0],
                              lid,
                              MMC_THREADS
                              CHUNK_MULTI_SEGMENT_ARGS);
    } else if (lid == 0u) {
        common.restart = MMC_RESTART_WRONG_CASE;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    while (true) {
        const uint lid_s = lid + anti_licm_zero;
        if (!common.completed) {
            uint             output_count[MMC_LENGTH_SAMPLES_PER_THREAD];
            uint             sample_ids[MMC_LENGTH_SAMPLES_PER_THREAD];
            const uint       path_items = MMC_PATH_SCAN_SIZE / MMC_THREADS;

            {
                uint             ids[LM_SIZE(MMC_LENGTH_SAMPLES_PER_THREAD)];
                MmcSamplePayload payloads[LM_SIZE(MMC_LENGTH_SAMPLES_PER_THREAD)];

                #pragma unroll
                for (uint i = 0u; i < MMC_LENGTH_SAMPLES_PER_THREAD; ++i) {
                    const uint sample_slot = i * MMC_THREADS + lid_s;
                    const uint chunk       = sample_slot / (MMC_PATH_OPTIONS + 1u);
                    const uint sample      = sample_slot - chunk * (MMC_PATH_OPTIONS + 1u);
                    if (chunk < (uint) common.num_chunks) {
                        ids[LM_ADDR(i)] = sample == 0u ? 0u
                                                       : scratch.sample.sample_ids_per_chunk[chunk][LM_ADDR(sample - 1u)];
                        payloads[LM_ADDR(i)].chunk  = chunk;
                        payloads[LM_ADDR(i)].sample = sample;
                    } else {
                        ids[LM_ADDR(i)] = (uint) ~0;
                        payloads[LM_ADDR(i)].chunk  = MMC_MAX_CHUNKS;
                        payloads[LM_ADDR(i)].sample = MMC_PATH_OPTIONS + 1u;
                    }
                }

                barrier(CLK_LOCAL_MEM_FENCE);
                spla_mmc_sort_samples((__local MmcSampleSortScratch*) &scratch.sample_sort,
                                      ids,
                                      payloads,
                                      MMC_KEY_BITS,
                                      lid_s);
                barrier(CLK_LOCAL_MEM_FENCE);

                #pragma unroll
                for (uint i = 0u; i < MMC_LENGTH_SAMPLES_PER_THREAD; ++i) {
                    const uint     slot    = lid_s * path_items + i;
                    const uint     chunk   = payloads[LM_ADDR(i)].chunk;
                    const uint     sample  = payloads[LM_ADDR(i)].sample;
                    const MmcPath  encoded = chunk < MMC_MAX_CHUNKS ? (MmcPath) sample << (chunk * MMC_PATH_BITS) : (MmcPath) 0;
                    scratch.sample.path_input[LM_ADDR(slot)] = encoded;
                    scratch.sample.paths[LM_ADDR(slot)]      = encoded;
                    sample_ids[i]                            = ids[LM_ADDR(i)];
                    output_count[i]                          = 0u;
                }
            }
            for (uint i = MMC_LENGTH_SAMPLES_PER_THREAD; i < path_items; ++i) {
                const uint slot = lid_s * path_items + i;
                scratch.sample.path_input[LM_ADDR(slot)] = (MmcPath) 0;
                scratch.sample.paths[LM_ADDR(slot)]      = (MmcPath) 0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            spla_mmc_scan_path(scratch.sample.paths, MMC_PATH_SCAN_SIZE, MMC_THREADS, lid_s);
            #pragma unroll
            for (uint i = 0u; i < MMC_LENGTH_SAMPLES_PER_THREAD; ++i) {
                const uint slot = lid_s * path_items + i;
                scratch.sample.paths[LM_ADDR(slot)] = spla_mmc_path_max(scratch.sample.paths[LM_ADDR(slot)],
                                                                        scratch.sample.path_input[LM_ADDR(slot)]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint chunk = 0u; chunk < (uint) common.num_chunks; ++chunk) {
                const uint count = common.element_count[common.indexing[chunk]];
                const uint step  = spla_mmc_ceil_div(count, MMC_PATH_OPTIONS);
                #pragma unroll
                for (uint i = 0u; i < MMC_LENGTH_SAMPLES_PER_THREAD; ++i) {
                    const MmcPath field = (scratch.sample.paths[LM_ADDR(lid_s * path_items + i)] >> (chunk * MMC_PATH_BITS)) & MMC_PATH_MASK;
                    output_count[i] += min(count, step * (uint) field);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            scratch.sample.down_stream_count[LM_ADDR(MMC_THREADS)]  = (uint) ~0;
            scratch.sample.down_stream_indices[LM_ADDR(MMC_THREADS)] = 0u;
            scratch.sample.down_stream_indices[LM_ADDR(lid_s)]       = sample_ids[0];
            if (lid == 0u) {
                common.use_path        = (MmcPath) 0;
                common.use_max_id      = 0u;
                scratch.sample.changed = 0u;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            #pragma unroll
            for (uint i = MMC_LENGTH_SAMPLES_PER_THREAD - 1u; i > 0u; --i) {
                if (sample_ids[i - 1u] == sample_ids[i]) {
                    output_count[i - 1u] = output_count[i];
                }
            }
            scratch.sample.down_stream_count[LM_ADDR(lid_s)] = output_count[0];
            barrier(CLK_LOCAL_MEM_FENCE);

            const int propagate = sample_ids[0] == scratch.sample.down_stream_indices[LM_ADDR(lid_s + 1u)] &&
                                  sample_ids[0] != (uint) ~0;
            do {
                const uint next_count = scratch.sample.down_stream_count[LM_ADDR(lid_s + 1u)];
                const int  changed    = propagate && next_count != output_count[0];
                barrier(CLK_LOCAL_MEM_FENCE);
                if (changed) {
                    scratch.sample.down_stream_count[LM_ADDR(lid_s)] = next_count;
                    output_count[0]                                  = next_count;
                }
#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
                if (sub_group_any(changed) && get_sub_group_local_id() == 0u) {
                    scratch.sample.changed = 1u;
                }
#else
                if (changed) {
                    scratch.sample.changed = 1u;
                }
#endif
                barrier(CLK_LOCAL_MEM_FENCE);
                const int changed_any = scratch.sample.changed != 0u;
                if (!changed_any) {
                    break;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid == 0u) {
                    scratch.sample.changed = 0u;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            } while (true);

            if (sample_ids[MMC_LENGTH_SAMPLES_PER_THREAD - 1u] ==
                scratch.sample.down_stream_indices[LM_ADDR(lid_s + 1u)]) {
                output_count[MMC_LENGTH_SAMPLES_PER_THREAD - 1u] =
                        scratch.sample.down_stream_count[LM_ADDR(lid_s + 1u)];
            }
            #pragma unroll
            for (uint i = MMC_LENGTH_SAMPLES_PER_THREAD - 1u; i > 0u; --i) {
                if (sample_ids[i - 1u] == sample_ids[i]) {
                    output_count[i - 1u] = output_count[i];
                }
            }

            if (output_count[MMC_LENGTH_SAMPLES_PER_THREAD - 1u] <= MMC_THRESHOLD &&
                scratch.sample.down_stream_count[LM_ADDR(lid_s + 1u)] > MMC_THRESHOLD) {
                common.use_path   = scratch.sample.paths[LM_ADDR(lid_s * path_items + (MMC_LENGTH_SAMPLES_PER_THREAD - 1u))];
                common.use_max_id = scratch.sample.down_stream_indices[LM_ADDR(lid_s + 1u)];
            }
            #pragma unroll
            for (uint i = 0u; i + 1u < MMC_LENGTH_SAMPLES_PER_THREAD; ++i) {
                if (output_count[i] <= MMC_THRESHOLD &&
                    output_count[i + 1u] > MMC_THRESHOLD) {
                    common.use_path   = scratch.sample.paths[LM_ADDR(lid_s * path_items + i)];
                    common.use_max_id = sample_ids[i + 1u];
                }
            }
            if (lid == 0u) {
                common.completed = 1u;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (common.use_path == (MmcPath) 0) {
                if (lid == 0u) {
                    common.use_max_id = (uint) ~0;
                    common.halve_step = 1u;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid_s < (uint) common.num_chunks) {
                    const uint source = common.indexing[lid_s];
                    const uint count  = common.element_count[source];
                    if (count > 1u) {
                        const uint step = spla_mmc_ceil_div(count, MMC_PATH_OPTIONS * MMC_HALVE_FACTOR);
                        const uint id   = spla_mmc_index_ptr((__global const uchar*) chunks,
                                                             (__global const uchar*) direct_indices_base,
                                                             common.index_kind[source],
                                                             common.index_offset[source]
                                                             CHUNK_MULTI_SEGMENT_ARGS)[step];
                        spla_mmc_local_atomic_min(&common.use_max_id, id);
                    }
                }

                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid == 0u) {
                    for (uint chunk = 0u; chunk < (uint) common.num_chunks; ++chunk) {
                        const uint source = common.indexing[chunk];
                        if (common.element_count[source] > 0u &&
                            spla_mmc_index_ptr((__global const uchar*) chunks,
                                               (__global const uchar*) direct_indices_base,
                                               common.index_kind[source],
                                               common.index_offset[source]
                                               CHUNK_MULTI_SEGMENT_ARGS)[0] < common.use_max_id) {
                            common.use_path |= (MmcPath) 1 << (chunk * MMC_PATH_BITS);
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

#if defined(SPLA_HAS_SUBGROUPS) && (SPLA_HAS_SUBGROUPS == 1)
            {
                const uint sg_size = get_sub_group_size();
                const uint sg_log2 = 31u - (uint) clz(sg_size);
                const uint sg_id   = lid_s >> sg_log2;
                const uint sg_lid  = lid_s & (sg_size - 1u);
                const uint num_sg  = get_num_sub_groups();
                for (uint chunk = sg_id; chunk < (uint) common.num_chunks; chunk += num_sg) {
                    const uint    source  = common.indexing[chunk];
                    const MmcPath field   = (common.use_path >> (chunk * MMC_PATH_BITS)) & MMC_PATH_MASK;
                    const uint    count   = common.element_count[source];
                    const uint    divisor = common.halve_step != 0u ? MMC_PATH_OPTIONS * MMC_HALVE_FACTOR : MMC_PATH_OPTIONS;
                    const uint    step    = spla_mmc_ceil_div(count, divisor);
                    const uint    start   = step > 0u && field > 0u ? step * (field - 1u) : 0u;
                    const uint    end     = min(count, step * (uint) field);
                    uint          current = end;

                    const __global MMC_INDEX_TYPE* indices = spla_mmc_index_ptr((__global const uchar*) chunks,
                                                                                (__global const uchar*) direct_indices_base,
                                                                                common.index_kind[source],
                                                                                common.index_offset[source]
                                                                                CHUNK_MULTI_SEGMENT_ARGS);
                    for (uint i = start + sg_lid; i < end; i += sg_size) {
                        const uint next = i + 1u < count ? (uint) indices[i + 1u] : (uint) ~0;
                        if ((uint) indices[i] < common.use_max_id && common.use_max_id <= next) {
                            current = i + 1u;
                            break;
                        }
                    }
                    const uint found = sub_group_reduce_min(current);
                    if (sg_lid == 0u) {
                        common.take_elements[chunk] = found;
                        if (found != count) {
                            common.completed = 0u;
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
#else
            if (lid < (uint) common.num_chunks) {
                const uint    source  = common.indexing[lid];
                const MmcPath field   = (common.use_path >> (lid * MMC_PATH_BITS)) & MMC_PATH_MASK;
                const uint    count   = common.element_count[source];
                const uint    divisor = common.halve_step != 0u ? MMC_PATH_OPTIONS * MMC_HALVE_FACTOR : MMC_PATH_OPTIONS;
                const uint    step    = spla_mmc_ceil_div(count, divisor);
                common.take_elements[lid] = min(count, step * (uint) field);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint chunk = 0u; chunk < (uint) common.num_chunks; ++chunk) {
                const uint    source  = common.indexing[chunk];
                const MmcPath field   = (common.use_path >> (chunk * MMC_PATH_BITS)) & MMC_PATH_MASK;
                const uint    count   = common.element_count[source];
                const uint    divisor = common.halve_step != 0u ? MMC_PATH_OPTIONS * MMC_HALVE_FACTOR : MMC_PATH_OPTIONS;
                const uint    step    = spla_mmc_ceil_div(count, divisor);
                const uint    start   = step > 0u && field > 0u ? step * (field - 1u) : 0u;
                const uint    end     = min(count, step * (uint) field);
                const __global MMC_INDEX_TYPE* indices = spla_mmc_index_ptr((__global const uchar*) chunks,
                                                                            (__global const uchar*) direct_indices_base,
                                                                            common.index_kind[source],
                                                                            common.index_offset[source]
                                                                            CHUNK_MULTI_SEGMENT_ARGS);
                for (uint i = start + lid; i < end; i += MMC_THREADS) {
                    const uint next = i + 1u < count ? (uint) indices[i + 1u] : (uint) ~0;
                    if ((uint) indices[i] < common.use_max_id && common.use_max_id <= next) {
                        spla_mmc_local_atomic_min(&common.take_elements[chunk], i + 1u);
                        break;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < (uint) common.num_chunks &&
                common.take_elements[lid] != common.element_count[common.indexing[lid]]) {
                common.completed = 0u;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
#endif
        } else {
            if (lid_s < (uint) common.num_chunks) {
                common.take_elements[lid_s] = common.element_count[common.indexing[lid_s]];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        {
            const uint lid_w = lid + anti_licm_zero;
            int thread_counts[1];
            thread_counts[0] = lid_w < (uint) common.num_chunks ? (int) common.take_elements[lid_w] : 0;

            wd_initialize(scratch.work.work_sum, scratch.work.scan_sum, thread_counts, lid_w);
        }

        SacEntry entries[MMC_ELEMENTS_PER_THREAD];
        uint     num_out;
        {
            SacKey         keys[MMC_ELEMENTS_PER_THREAD];
            MMC_VALUE_TYPE values[MMC_ELEMENTS_PER_THREAD];
            {
                const uint lid_w = lid + anti_licm_zero;
                int work_element[MMC_ELEMENTS_PER_THREAD];
                int within_element[MMC_ELEMENTS_PER_THREAD];
                wd_assign_striped(scratch.work.work_sum,
                                  scratch.work.work_offsets,
                                  scratch.work.scan_max,
                                  work_element,
                                  within_element,
                                  (int) MMC_TILE,
                                  lid_w);

                #pragma unroll
                for (uint i = 0u; i < MMC_ELEMENTS_PER_THREAD; ++i) {
                    if (work_element[i] >= 0) {
                        const uint source  = common.indexing[(uint) work_element[i]];
                        const uint element = (uint) within_element[i];
                        const __global MMC_INDEX_TYPE* indices = spla_mmc_index_ptr((__global const uchar*) chunks,
                                                                                   (__global const uchar*) direct_indices_base,
                                                                                   common.index_kind[source],
                                                                                   common.index_offset[source]
                                                                                   CHUNK_MULTI_SEGMENT_ARGS);
                        keys[i]   = (SacKey) indices[element];
                        values[i] = spla_mmc_read_value((__global const uchar*) chunks,
                                                        (__global const uchar*) direct_values_base,
                                                        common.value_kind[source],
                                                        common.value_offset[source],
                                                        element,
                                                        common.multiplier[source]
                                                        CHUNK_MULTI_SEGMENT_ARGS);
                    } else {
                        keys[i]   = (SacKey) ~0;
                        values[i] = MMC_ADDITIVE_IDENTITY;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint lid_sac = lid + anti_licm_zero;
            num_out = spla_sac_sort_and_combine_entries((__local SacScratch*) &scratch.sac,
                                                        keys,
                                                        values,
                                                        entries,
                                                        MMC_KEY_BITS,
                                                        lid_sac);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid == 0u) {
            uint  chunk_offset = MMC_INVALID_OFFSET;
            int   ignored      = 0;
            if (!spla_chunk_alloc(num_out, chunk_alloc, chunk_size, &chunk_offset, &ignored, 0)) {
                atomic_or(run_flag, CHUNK_FAIL_POOL);
                common.run_flag = 1u;
            } else {
                const uint position = atomic_add(chunk_pointer_alloc, 1u);
                if (position >= chunk_pointer_capacity) {
                    chunk_offset    = MMC_INVALID_OFFSET;
                    common.run_flag = 1u;
                    atomic_or(run_flag, CHUNK_FAIL_POINTERS);
                    if (position == chunk_pointer_capacity) {
                        *chunk_pointer_pos = chunk_pointer_capacity;
                    }
                } else {
                    __global uchar* header = spla_chunk_place(chunks,
                                                               chunk_offset,
                                                               num_out,
                                                               (ChunkIndex) common.row,
                                                               CHUNK_STARTING_OFFSET_FLAG | (uint) common.sum_out,
                                                               0u,
                                                               0u);
                    chunks_pointers[position] =
                            spla_chunk_pack_pointer(common.segment, (uint) (header - chunks));
                    common.sum_out += (int) num_out;
                    output_row_count[common.row] = (uint) common.sum_out;
                }
            }
            common.long_chunk_offset = chunk_offset;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (common.run_flag != 0u) {
            restart_completion[block + restart_offset] = common.restart;
            spla_mmc_write_restart(&common,
                                   restart_chunk_element_count,
                                   restart_chunk_indices,
                                   restart_chunk_indices_kind,
                                   restart_chunk_values,
                                   restart_chunk_values_kind,
                                   restart_multiplier,
                                   block,
                                   lid,
                                   MMC_THREADS);
            return;
        }

        __global uchar*          out_header  = spla_chunk_header(chunks, common.long_chunk_offset);
        __global MMC_VALUE_TYPE* out_values  = spla_chunk_values(out_header, num_out);
        __global MMC_INDEX_TYPE* out_indices = spla_chunk_indices(out_header, num_out);
        for (uint written = 0u; written < num_out; written += MMC_THREADS) {
            #pragma unroll
            for (uint i = 0u; i < MMC_ELEMENTS_PER_THREAD; ++i) {
                const uint state    = entries[i].state;
                const uint memoffset = spla_sac_memoffset(state);
                if ((state & 1u) != 0u && memoffset >= written && memoffset < written + MMC_THREADS) {
                    const uint slot = memoffset - written;
                    scratch.out.data[LM_ADDR(slot)]  = entries[i].value;
                    scratch.out.index[LM_ADDR(slot)] = entries[i].index;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (written + lid < num_out) {
                out_values[written + lid]  = scratch.out.data[LM_ADDR(lid)];
                out_indices[written + lid] = (MMC_INDEX_TYPE) scratch.out.index[LM_ADDR(lid)];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (common.completed) {
            break;
        }

        if (lid == 0u) {
            common.rem_counter = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint wip = lid; wip < (uint) common.num_chunks; wip += MMC_THREADS) {
            const uint source = common.indexing[wip];
            const uint rem    = common.take_elements[wip];
            uint       count  = common.element_count[source] - rem;
            const uint stride = spla_mmc_value_bytes(common.value_kind[source]);

            common.element_count[source] = count;
            common.index_offset[source] += (ulong) rem * (ulong) sizeof(MMC_INDEX_TYPE);
            common.value_offset[source] += (ulong) rem * (ulong) stride;

            spla_mmc_local_atomic_add(&common.rem_counter, count);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        spla_mmc_load_samples(&common,
                              (__global const uchar*) chunks,
                              (__global const uchar*) direct_indices_base,
                              (volatile __local uint*) &scratch.sample.sample_ids_per_chunk[0][0],
                              lid,
                              MMC_THREADS
                              CHUNK_MULTI_SEGMENT_ARGS);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid == 0u) {
            common.completed  = common.rem_counter < MMC_THRESHOLD ? 1u : 0u;
            common.restart    = common.completed != 0u ? MMC_RESTART_ITERATION_FINISH : MMC_RESTART_ITERATION_UNKNOWN;
            common.halve_step = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        shared_rows_handled[block + restart_offset] = 1u;
    }
}

#endif
