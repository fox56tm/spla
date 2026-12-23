cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(mxm_bench LANGUAGES C CXX)

option(ENABLE_GALATIC "Build mxm_galatic (CUDA)" ON)
option(ENABLE_SPLA "Build mxm_spla (OpenCL)" ON)
option(ENABLE_GRAPHBLAS "Build mxm_graphblas (SuiteSparse:GraphBLAS)" ON)

set(GALATIC_REPO "https://github.com/richardlett/GALATIC.git" CACHE STRING "GALATIC git repository")
set(GALATIC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/GALATIC" CACHE PATH "Path to GALATIC repository")
set(GRAPHBLAS_REPO "https://github.com/DrTimothyAldenDavis/GraphBLAS.git" CACHE STRING "SuiteSparse:GraphBLAS git repository")
set(GRAPHBLAS_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/GraphBLAS" CACHE PATH "Path to SuiteSparse:GraphBLAS repository")
set(GRAPHBLAS_DIR "" CACHE PATH "Root prefix of custom SuiteSparse:GraphBLAS")

if(NOT GRAPHBLAS_DIR AND DEFINED ENV{GRAPHBLAS_DIR} AND NOT "$ENV{GRAPHBLAS_DIR}" STREQUAL "")
    set(GRAPHBLAS_DIR "$ENV{GRAPHBLAS_DIR}")
endif()
if(GRAPHBLAS_DIR)
    unset(GraphBLAS_DIR CACHE)
    list(PREPEND CMAKE_PREFIX_PATH "${GRAPHBLAS_DIR}")
    set(GraphBLAS_ROOT "${GRAPHBLAS_DIR}")
endif()

set(GALATIC_THREADS 256 CACHE STRING "GALATIC tile threads")
set(GALATIC_BLOCKS_PER_MP 1 CACHE STRING "GALATIC blocks per MP")
set(GALATIC_NNZ_PER_THREAD 2 CACHE STRING "GALATIC nnz per thread")
set(GALATIC_INPUT_PER_THREAD 4 CACHE STRING "GALATIC input per thread")
set(GALATIC_RETAIN_PER_THREAD 2 CACHE STRING "GALATIC retain per thread")
set(GALATIC_MAX_CHUNKS 16 CACHE STRING "GALATIC max chunks")
set(GALATIC_MAX_CHUNKS_GEN 256 CACHE STRING "GALATIC max generalized chunks")
set(GALATIC_PATH_OPTIONS 8 CACHE STRING "GALATIC path options")

set(CMAKE_CXX_EXTENSIONS OFF)

if(ENABLE_SPLA OR ENABLE_GRAPHBLAS)
    set(SPLA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(SPLA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SPLA_BUILD_OPENCL ON CACHE BOOL "" FORCE)
    set(SPLA_FORCE_SIMD16 OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}/spla")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

if(ENABLE_GALATIC)
    if(NOT EXISTS "${GALATIC_DIR}/include")
        include(FetchContent)
        FetchContent_Declare(galatic
            GIT_REPOSITORY "${GALATIC_REPO}"
            GIT_TAG        HEAD
            GIT_SHALLOW    TRUE
            SOURCE_DIR     "${GALATIC_DIR}"
        )
        FetchContent_Populate(galatic)
        set(_galatic_spgemm_cuh "${GALATIC_DIR}/include/device/acSpGEMM_SpGEMM.cuh")
        if(EXISTS "${_galatic_spgemm_cuh}")
            file(READ "${_galatic_spgemm_cuh}" _galatic_src)
            string(REPLACE "printf(\"colRange: %u rowRange: %u" "// printf(\"colRange: %u rowRange: %u" _galatic_src "${_galatic_src}")
            file(WRITE "${_galatic_spgemm_cuh}" "${_galatic_src}")
        endif()
    endif()

    enable_language(CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES AND DEFINED ENV{CUDA_ARCH} AND NOT "$ENV{CUDA_ARCH}" STREQUAL "")
        string(REGEX REPLACE "^sm_" "" _env_cuda_arch "$ENV{CUDA_ARCH}")
        set(CMAKE_CUDA_ARCHITECTURES "${_env_cuda_arch}")
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES native)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 75)
        endif()
    endif()

    add_executable(mxm_galatic mxm_galatic.cu)
    target_compile_features(mxm_galatic PRIVATE cuda_std_17)
    target_compile_options(mxm_galatic PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_include_directories(mxm_galatic PRIVATE
        "${GALATIC_DIR}/include"
        "${GALATIC_DIR}/source"
    )
    target_compile_definitions(mxm_galatic PRIVATE
        GALATIC_THREADS=${GALATIC_THREADS}
        GALATIC_BLOCKS_PER_MP=${GALATIC_BLOCKS_PER_MP}
        GALATIC_NNZ_PER_THREAD=${GALATIC_NNZ_PER_THREAD}
        GALATIC_INPUT_PER_THREAD=${GALATIC_INPUT_PER_THREAD}
        GALATIC_RETAIN_PER_THREAD=${GALATIC_RETAIN_PER_THREAD}
        GALATIC_MAX_CHUNKS=${GALATIC_MAX_CHUNKS}
        GALATIC_MAX_CHUNKS_GEN=${GALATIC_MAX_CHUNKS_GEN}
        GALATIC_PATH_OPTIONS=${GALATIC_PATH_OPTIONS}
    )

    # CUDA 13.0 (CCCL 3.0) removed unused <cub/iterator/transform_input_iterator.cuh>
    find_path(CCCL_TRANSFORM_INPUT_ITER
        NAMES cub/iterator/transform_input_iterator.cuh
        HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        NO_DEFAULT_PATH
    )
    if(NOT CCCL_TRANSFORM_INPUT_ITER)
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/compat_inc/cub/iterator/transform_input_iterator.cuh" "#pragma once\n")
        target_include_directories(mxm_galatic PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/compat_inc")
    endif()
endif()

if(ENABLE_SPLA)
    add_executable(mxm_spla mxm_spla.cpp)
    target_link_libraries(mxm_spla PRIVATE spla)
    target_compile_features(mxm_spla PRIVATE cxx_std_17)
endif()

if(ENABLE_GRAPHBLAS)
    find_package(GraphBLAS CONFIG QUIET)
    if(TARGET SuiteSparse::GraphBLAS)
        set(GRAPHBLAS_TARGET SuiteSparse::GraphBLAS)
    elseif(TARGET GraphBLAS::GraphBLAS)
        set(GRAPHBLAS_TARGET GraphBLAS::GraphBLAS)
    else()
        message(STATUS "SuiteSparse:GraphBLAS not found locally; fetching from ${GRAPHBLAS_REPO} into ${GRAPHBLAS_SRC_DIR}")
        include(FetchContent)
        set(GRAPHBLAS_DEMO OFF CACHE BOOL "" FORCE)
        set(GRAPHBLAS_TESTS OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(graphblas
            GIT_REPOSITORY "${GRAPHBLAS_REPO}"
            GIT_TAG        stable
            GIT_SHALLOW    TRUE
            SOURCE_DIR     "${GRAPHBLAS_SRC_DIR}"
        )
        FetchContent_MakeAvailable(graphblas)
        if(TARGET SuiteSparse::GraphBLAS)
            set(GRAPHBLAS_TARGET SuiteSparse::GraphBLAS)
        elseif(TARGET GraphBLAS::GraphBLAS)
            set(GRAPHBLAS_TARGET GraphBLAS::GraphBLAS)
        elseif(TARGET GraphBLAS)
            set(GRAPHBLAS_TARGET GraphBLAS)
        else()
            message(FATAL_ERROR "Fetched GraphBLAS, but no GraphBLAS target was defined.")
        endif()
    endif()

    add_executable(mxm_graphblas mxm_graphblas.cpp)
    target_link_libraries(mxm_graphblas PRIVATE spla ${GRAPHBLAS_TARGET})
    target_compile_features(mxm_graphblas PRIVATE cxx_std_17)
endif()

add_custom_target(clean_bench
    COMMAND ${CMAKE_COMMAND} -E rm -rf
        "${GALATIC_DIR}"
        "${GRAPHBLAS_SRC_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/matrices"
        "${CMAKE_CURRENT_SOURCE_DIR}/__pycache__"
        "${CMAKE_CURRENT_SOURCE_DIR}/mxm_galatic"
        "${CMAKE_CURRENT_SOURCE_DIR}/mxm_spla"
        "${CMAKE_CURRENT_SOURCE_DIR}/mxm_graphblas"
        "${CMAKE_CURRENT_SOURCE_DIR}/bench_errors.log"
    COMMENT "Cleaning downloaded repos (GALATIC, GraphBLAS), matrices, binaries, and temp files"
)
