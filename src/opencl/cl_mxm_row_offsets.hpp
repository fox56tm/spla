#ifndef SPLA_CL_MXM_ROW_OFFSETS_HPP
#define SPLA_CL_MXM_ROW_OFFSETS_HPP

#include <core/top.hpp>
#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_alloc.hpp>
#include <opencl/cl_prefix_sum.hpp>

#include <spla/config.hpp>

#include <cstddef>
#include <limits>

namespace spla {
    namespace cl_mxm {

        static inline Status compute_row_offsets(cl::CommandQueue& queue,
                                                 cl::Buffer&       inout,
                                                 uint              c_rows,
                                                 CLAlloc*          tmp_alloc) {
            const uint max_items = static_cast<uint>(std::numeric_limits<int>::max());
            if (get_acc_cl() == nullptr) {
                return Status::NoAcceleration;
            }
            if (tmp_alloc == nullptr || inout.get() == nullptr || c_rows >= max_items) {
                LOG_MSG(Status::InvalidArgument,
                        "compute_row_offsets: invalid args tmp_alloc=" << (tmp_alloc != nullptr)
                                                                       << " inout=" << (inout.get() != nullptr)
                                                                       << " c_rows=" << c_rows);
                return Status::InvalidArgument;
            }

            const std::size_t required_bytes = (static_cast<std::size_t>(c_rows) + 1u) * sizeof(uint);
            if (inout.getInfo<CL_MEM_SIZE>() < required_bytes) {
                LOG_MSG(Status::InvalidArgument,
                        "compute_row_offsets: inout buffer too small (" << inout.getInfo<CL_MEM_SIZE>()
                                                                        << " < " << required_bytes << ")");
                return Status::InvalidArgument;
            }

            cl_exclusive_scan<uint>(queue,
                                    inout,
                                    c_rows + 1u,
                                    PLUS_UINT.template cast_safe<TOpBinary<uint, uint, uint>>(),
                                    tmp_alloc);
            return Status::Ok;
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_ROW_OFFSETS_HPP
