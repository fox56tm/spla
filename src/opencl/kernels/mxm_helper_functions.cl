/**********************************************************************************/
/* This file is part of spla project                                              */
/* https://github.com/SparseLinearAlgebra/spla                                    */
/**********************************************************************************/
/* MIT License                                                                    */
/*                                                                                */
/* Copyright (c) 2023 SparseLinearAlgebra                                         */
/*                                                                                */
/* Permission is hereby granted, free of charge, to any person obtaining a copy   */
/* of this software and associated documentation files (the "Software"), to deal  */
/* in the Software without restriction, including without limitation the rights   */
/* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell      */
/* copies of the Software, and to permit persons to whom the Software is          */
/* furnished to do so, subject to the following conditions:                       */
/*                                                                                */
/* The above copyright notice and this permission notice shall be included in all */
/* copies or substantial portions of the Software.                                */
/*                                                                                */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR     */
/* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,       */
/* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE    */
/* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER         */
/* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,  */
/* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE  */
/* SOFTWARE.                                                                      */
/**********************************************************************************/

#ifndef SPLA_MXM_HELPER_FUNCTIONS_CL
#define SPLA_MXM_HELPER_FUNCTIONS_CL

#include "common_def.cl"
#include "common_func.cl"

#ifndef UPDATE_VALUE_TYPE
    #define UPDATE_VALUE_TYPE uint
#endif

#ifndef UPDATE_VALUE_COUNT
    #define UPDATE_VALUE_COUNT 8u
#endif

#ifdef cl_khr_int64_base_atomics
    #pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif
#ifdef cl_khr_int64_extended_atomics
    #pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
#endif

#ifdef UPDATE_VALUE_TYPE_64
static inline void spla_mxm_atomic_min(__global UPDATE_VALUE_TYPE* sv, const UPDATE_VALUE_TYPE value) {
    union {
        UPDATE_VALUE_TYPE value;
        ulong             bits;
    } expected, desired;
    expected.bits = *(__global const ulong*) sv;
    while (expected.value > value) {
        desired.value = value;
        if (atom_cmpxchg((volatile __global ulong*) sv, expected.bits, desired.bits) == expected.bits) {
            break;
        }
        expected.bits = *(__global const ulong*) sv;
    }
}

static inline void spla_mxm_atomic_max(__global UPDATE_VALUE_TYPE* sv, const UPDATE_VALUE_TYPE value) {
    union {
        UPDATE_VALUE_TYPE value;
        ulong             bits;
    } expected, desired;
    expected.bits = *(__global const ulong*) sv;
    while (expected.value < value) {
        desired.value = value;
        if (atom_cmpxchg((volatile __global ulong*) sv, expected.bits, desired.bits) == expected.bits) {
            break;
        }
        expected.bits = *(__global const ulong*) sv;
    }
}

static inline void spla_mxm_atomic_min_local(__local UPDATE_VALUE_TYPE* sv, const UPDATE_VALUE_TYPE value) {
    union {
        UPDATE_VALUE_TYPE value;
        ulong             bits;
    } expected, desired;
    expected.bits = *(__local const ulong*) sv;
    while (expected.value > value) {
        desired.value = value;
        if (atom_cmpxchg((volatile __local ulong*) sv, expected.bits, desired.bits) == expected.bits) {
            break;
        }
        expected.bits = *(__local const ulong*) sv;
    }
}

static inline void spla_mxm_atomic_max_local(__local UPDATE_VALUE_TYPE* sv, const UPDATE_VALUE_TYPE value) {
    union {
        UPDATE_VALUE_TYPE value;
        ulong             bits;
    } expected, desired;
    expected.bits = *(__local const ulong*) sv;
    while (expected.value < value) {
        desired.value = value;
        if (atom_cmpxchg((volatile __local ulong*) sv, expected.bits, desired.bits) == expected.bits) {
            break;
        }
        expected.bits = *(__local const ulong*) sv;
    }
}
#endif

#define MXM_WARP_SIZE 32u

static inline UPDATE_VALUE_TYPE spla_mxm_warp_reduce_min(const UPDATE_VALUE_TYPE             value,
                                                         volatile __local UPDATE_VALUE_TYPE* scratch) {
    const uint local_id = (uint) get_local_id(0);
    const uint lane_id  = local_id % MXM_WARP_SIZE;
    const uint base     = local_id - lane_id;

    scratch[LM_ADDR(local_id)] = value;
    barrier(CLK_LOCAL_MEM_FENCE);

    UPDATE_VALUE_TYPE reduced = value;
    for (uint offset = 1u; offset < MXM_WARP_SIZE; offset <<= 1u) {
        if (lane_id + offset < MXM_WARP_SIZE) {
            reduced = min(reduced, scratch[LM_ADDR(local_id + offset)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        scratch[LM_ADDR(local_id)] = reduced;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    return scratch[LM_ADDR(base)];
}

static inline UPDATE_VALUE_TYPE spla_mxm_warp_reduce_max(const UPDATE_VALUE_TYPE             value,
                                                         volatile __local UPDATE_VALUE_TYPE* scratch) {
    const uint local_id = (uint) get_local_id(0);
    const uint lane_id  = local_id % MXM_WARP_SIZE;
    const uint base     = local_id - lane_id;

    scratch[LM_ADDR(local_id)] = value;
    barrier(CLK_LOCAL_MEM_FENCE);

    UPDATE_VALUE_TYPE reduced = value;
    for (uint offset = 1u; offset < MXM_WARP_SIZE; offset <<= 1u) {
        if (lane_id + offset < MXM_WARP_SIZE) {
            reduced = max(reduced, scratch[LM_ADDR(local_id + offset)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        scratch[LM_ADDR(local_id)] = reduced;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    return scratch[LM_ADDR(base)];
}

static inline void spla_mxm_update_min_value_global(__global UPDATE_VALUE_TYPE*         sv,
                                                    const UPDATE_VALUE_TYPE             value,
                                                    volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE reduced = spla_mxm_warp_reduce_min(value, scratch);
    const uint              lane_id = (uint) get_local_id(0) % MXM_WARP_SIZE;
    if (lane_id == 0u) {
#ifdef UPDATE_VALUE_TYPE_64
        spla_mxm_atomic_min(sv, reduced);
#else
        atomic_min(sv, reduced);
#endif
    }
}

static inline void spla_mxm_update_max_value_global(__global UPDATE_VALUE_TYPE*         sv,
                                                    const UPDATE_VALUE_TYPE             value,
                                                    volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE reduced = spla_mxm_warp_reduce_max(value, scratch);
    const uint              lane_id = (uint) get_local_id(0) % MXM_WARP_SIZE;
    if (lane_id == 0u) {
#ifdef UPDATE_VALUE_TYPE_64
        spla_mxm_atomic_max(sv, reduced);
#else
        atomic_max(sv, reduced);
#endif
    }
}

static inline void spla_mxm_update_min_value_local(__local UPDATE_VALUE_TYPE*          sv,
                                                   const UPDATE_VALUE_TYPE             value,
                                                   volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE reduced = spla_mxm_warp_reduce_min(value, scratch);
    const uint              lane_id = (uint) get_local_id(0) % MXM_WARP_SIZE;
    if (lane_id == 0u) {
#ifdef UPDATE_VALUE_TYPE_64
        spla_mxm_atomic_min_local(sv, reduced);
#else
        atomic_min(sv, reduced);
#endif
    }
}

static inline void spla_mxm_update_max_value_local(__local UPDATE_VALUE_TYPE*          sv,
                                                   const UPDATE_VALUE_TYPE             value,
                                                   volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE reduced = spla_mxm_warp_reduce_max(value, scratch);
    const uint              lane_id = (uint) get_local_id(0) % MXM_WARP_SIZE;
    if (lane_id == 0u) {
#ifdef UPDATE_VALUE_TYPE_64
        spla_mxm_atomic_max_local(sv, reduced);
#else
        atomic_max(sv, reduced);
#endif
    }
}

static inline UPDATE_VALUE_TYPE spla_mxm_local_min(const __private UPDATE_VALUE_TYPE* values,
                                                   const int                          num,
                                                   const UPDATE_VALUE_TYPE            initial) {
    UPDATE_VALUE_TYPE reduced = initial;
#pragma unroll
    for (int i = 0; i < (int) UPDATE_VALUE_COUNT; ++i) {
        if (i < num) {
            reduced = min(reduced, values[i]);
        }
    }
    return reduced;
}

static inline UPDATE_VALUE_TYPE spla_mxm_local_max(const __private UPDATE_VALUE_TYPE* values,
                                                   const int                          num,
                                                   const UPDATE_VALUE_TYPE            initial) {
    UPDATE_VALUE_TYPE reduced = initial;
#pragma unroll
    for (int i = 0; i < (int) UPDATE_VALUE_COUNT; ++i) {
        if (i < num) {
            reduced = max(reduced, values[i]);
        }
    }
    return reduced;
}

static inline void spla_mxm_update_min_value_array_global(__global UPDATE_VALUE_TYPE*         sv,
                                                          const __private UPDATE_VALUE_TYPE*  values,
                                                          const int                           num,
                                                          volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE local_value = spla_mxm_local_min(values, num, *sv);
    spla_mxm_update_min_value_global(sv, local_value, scratch);
}

static inline void spla_mxm_update_max_value_array_global(__global UPDATE_VALUE_TYPE*         sv,
                                                          const __private UPDATE_VALUE_TYPE*  values,
                                                          const int                           num,
                                                          volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE local_value = spla_mxm_local_max(values, num, *sv);
    spla_mxm_update_max_value_global(sv, local_value, scratch);
}

static inline void spla_mxm_update_min_value_array_local(__local UPDATE_VALUE_TYPE*          sv,
                                                         const __private UPDATE_VALUE_TYPE*  values,
                                                         const int                           num,
                                                         volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE local_value = spla_mxm_local_min(values, num, *sv);
    spla_mxm_update_min_value_local(sv, local_value, scratch);
}

static inline void spla_mxm_update_max_value_array_local(__local UPDATE_VALUE_TYPE*          sv,
                                                         const __private UPDATE_VALUE_TYPE*  values,
                                                         const int                           num,
                                                         volatile __local UPDATE_VALUE_TYPE* scratch) {
    const UPDATE_VALUE_TYPE local_value = spla_mxm_local_max(values, num, *sv);
    spla_mxm_update_max_value_local(sv, local_value, scratch);
}

static inline void spla_mxm_update_min_value_array_full_global(__global UPDATE_VALUE_TYPE*         sv,
                                                               const __private UPDATE_VALUE_TYPE*  values,
                                                               volatile __local UPDATE_VALUE_TYPE* scratch) {
    spla_mxm_update_min_value_array_global(sv, values, (int) UPDATE_VALUE_COUNT, scratch);
}

static inline void spla_mxm_update_max_value_array_full_global(__global UPDATE_VALUE_TYPE*         sv,
                                                               const __private UPDATE_VALUE_TYPE*  values,
                                                               volatile __local UPDATE_VALUE_TYPE* scratch) {
    spla_mxm_update_max_value_array_global(sv, values, (int) UPDATE_VALUE_COUNT, scratch);
}

static inline void spla_mxm_update_min_value_array_full_local(__local UPDATE_VALUE_TYPE*          sv,
                                                              const __private UPDATE_VALUE_TYPE*  values,
                                                              volatile __local UPDATE_VALUE_TYPE* scratch) {
    spla_mxm_update_min_value_array_local(sv, values, (int) UPDATE_VALUE_COUNT, scratch);
}

static inline void spla_mxm_update_max_value_array_full_local(__local UPDATE_VALUE_TYPE*          sv,
                                                              const __private UPDATE_VALUE_TYPE*  values,
                                                              volatile __local UPDATE_VALUE_TYPE* scratch) {
    spla_mxm_update_max_value_array_local(sv, values, (int) UPDATE_VALUE_COUNT, scratch);
}

#endif
