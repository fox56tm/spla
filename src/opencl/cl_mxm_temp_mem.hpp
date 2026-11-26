#ifndef SPLA_CL_MXM_TEMP_MEM_HPP
#define SPLA_CL_MXM_TEMP_MEM_HPP

#include <core/common.hpp>

#include <cstddef>

namespace spla {
    namespace cl_mxm {

        static inline std::size_t temp_mem_size_bytes(uint c_rows) {
            return aligns(static_cast<std::size_t>(c_rows) * (2u * sizeof(uint)), 16u);
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_TEMP_MEM_HPP
