#ifndef SPLA_CL_MXM_HPP
#define SPLA_CL_MXM_HPP

#include <schedule/schedule_tasks.hpp>

#include <core/dispatcher.hpp>
#include <core/registry.hpp>
#include <core/tmatrix.hpp>
#include <core/top.hpp>
#include <core/tscalar.hpp>
#include <core/ttype.hpp>

#include <opencl/cl_accelerator.hpp>
#include <opencl/cl_formats.hpp>
#include <opencl/cl_mxm_pipeline.hpp>

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>

namespace spla {

    template<typename T>
    static inline std::string cl_mxm_identity_literal(T value) {
        if constexpr (std::is_same<T, float>::value) {
            std::ostringstream stream;
            stream << std::setprecision(std::numeric_limits<float>::max_digits10) << value;
            std::string text = stream.str();
            if (text.find_first_of(".eE") == std::string::npos) {
                text += ".0";
            }
            return text + "f";
        } else if constexpr (std::is_same<T, Pair>::value) {
            auto fmt_float = [](float f) -> std::string {
                if (std::isinf(f)) {
                    return f < 0.0f ? "-INFINITY" : "INFINITY";
                }
                if (std::isnan(f)) {
                    return "NAN";
                }
                return cl_mxm_identity_literal(f);
            };
            return "make_pair(" + fmt_float(value.weight) + ", " + std::to_string(value.vertex) + ")";
        } else if constexpr (std::is_same<T, uint>::value) {
            return std::to_string(value) + "u";
        } else {
            return std::to_string(value);
        }
    }

    template<typename T>
    class Algo_mxm_cl final : public RegistryAlgo {
    public:
        ~Algo_mxm_cl() override = default;

        std::string get_name() override {
            return "mxm";
        }

        std::string get_description() override {
            return "generic sparse matrix matrix product on opencl device";
        }

        Status execute(const DispatchContext& ctx) override {
            TIME_PROFILE_SCOPE("opencl/mxm");

            auto t = ctx.task.template cast_safe<ScheduleTask_mxm>();
            if (!t) {
                LOG_MSG(Status::InvalidArgument, "mxm: task is not ScheduleTask_mxm");
                return Status::InvalidArgument;
            }

            auto R           = t->R.template cast_safe<TMatrix<T>>();
            auto A           = t->A.template cast_safe<TMatrix<T>>();
            auto B           = t->B.template cast_safe<TMatrix<T>>();
            auto op_multiply = t->op_multiply.template cast_safe<TOpBinary<T, T, T>>();
            auto op_add      = t->op_add.template cast_safe<TOpBinary<T, T, T>>();
            auto init        = t->init.template cast_safe<TScalar<T>>();

            if (!R || !A || !B || !op_multiply || !op_add || !init) {
                LOG_MSG(Status::InvalidArgument, "mxm: null or mismatched typed matrix/op/scalar argument");
                return Status::InvalidArgument;
            }

            const auto additive_identity = cl_mxm_identity_literal(init->get_value());
            if (additive_identity.empty()) {
                LOG_MSG(Status::InvalidArgument, "mxm: unsupported additive identity literal");
                return Status::InvalidArgument;
            }

            if (R->get_n_rows() != A->get_n_rows() || R->get_n_cols() != B->get_n_cols() ||
                A->get_n_cols() != B->get_n_rows()) {
                LOG_MSG(Status::InvalidArgument,
                        "mxm: incompatible matrix dimensions R(" << R->get_n_rows() << "x" << R->get_n_cols()
                                                                 << ") A(" << A->get_n_rows() << "x" << A->get_n_cols()
                                                                 << ") B(" << B->get_n_rows() << "x" << B->get_n_cols() << ")");
                return Status::InvalidArgument;
            }

            R->validate_wd(FormatMatrix::AccCsr);
            A->validate_rw(FormatMatrix::AccCsr);
            B->validate_rw(FormatMatrix::AccCsr);

            auto* p_cl_acc = get_acc_cl();
            if (p_cl_acc == nullptr) {
                return Status::NoAcceleration;
            }

            auto*       p_cl_R = R->template get<CLCsr<T>>();
            const auto* p_cl_A = A->template get<CLCsr<T>>();
            const auto* p_cl_B = B->template get<CLCsr<T>>();
            auto&       queue  = p_cl_acc->get_queue_default();

            return cl_mxm::multiply(queue,
                                    *p_cl_A,
                                    *p_cl_B,
                                    *p_cl_R,
                                    A->get_n_rows(),
                                    A->get_n_cols(),
                                    B->get_n_rows(),
                                    B->get_n_cols(),
                                    op_multiply,
                                    op_add,
                                    additive_identity);
        }
    };

}// namespace spla

#endif//SPLA_CL_MXM_HPP
