#ifndef SPLA_CL_MXM_HELPER_FUNCTIONS_HPP
#define SPLA_CL_MXM_HELPER_FUNCTIONS_HPP

#include <core/common.hpp>
#include <core/ttype.hpp>
#include <opencl/cl_program_builder.hpp>
#include <opencl/generated/auto_mxm_helper_functions.hpp>

#include <spla/config.hpp>

#include <string>

namespace spla {
    namespace cl_mxm {

        struct HelperFunctionsConfig {
            ref_ptr<Type> value_type;
            uint          value_count = 8u;
        };

        static inline Status validate_mxm_helper_functions_config(const HelperFunctionsConfig& config) {
            if (config.value_type.get() == nullptr) {
                LOG_MSG(Status::InvalidArgument, "validate_mxm_helper_functions_config: value_type is null");
                return Status::InvalidArgument;
            }
            const std::string& cpp_type = config.value_type->get_cpp();
            if (cpp_type != "uint" && cpp_type != "int") {
                LOG_MSG(Status::InvalidArgument, "validate_mxm_helper_functions_config: unsupported cpp_type=" << cpp_type);
                return Status::InvalidArgument;
            }
            if (config.value_count == 0u || config.value_count > 8u) {
                LOG_MSG(Status::InvalidArgument, "validate_mxm_helper_functions_config: invalid value_count=" << config.value_count);
                return Status::InvalidArgument;
            }
            return Status::Ok;
        }

        static inline CLProgramBuilder& setup_mxm_helper_functions_builder(CLProgramBuilder&            builder,
                                                                           const HelperFunctionsConfig& config) {
            return builder.set_name("mxm_helper_functions")
                    .add_type("UPDATE_VALUE_TYPE", config.value_type)
                    .add_define("UPDATE_VALUE_COUNT", static_cast<int>(config.value_count))
                    .set_source(source_mxm_helper_functions);
        }

    }// namespace cl_mxm
}// namespace spla

#endif//SPLA_CL_MXM_HELPER_FUNCTIONS_HPP
