cmake_minimum_required(VERSION 3.20)
project(qfn_quant_dot CXX)

# Standalone fixture over the pinned GGML CPU implementation. The pinned tree is not modified.
#   cmake -S . -B <private-build> -DLLAMA_DIR=<pinned llama.cpp tree> -DCMAKE_BUILD_TYPE=Release
#   cmake --build <private-build> --target quant-dot -j
#   <private-build>/quant-dot --out results.json
set(LLAMA_DIR "" CACHE PATH "pinned llama.cpp source tree")
if(NOT LLAMA_DIR)
    message(FATAL_ERROR "set -DLLAMA_DIR=<pinned llama.cpp checkout>")
endif()

set(LLAMA_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON     OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL             OFF CACHE BOOL "" FORCE)
set(GGML_METAL             OFF CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY OFF CACHE BOOL "" FORCE)
set(GGML_CUDA              OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN            OFF CACHE BOOL "" FORCE)
set(GGML_HIP               OFF CACHE BOOL "" FORCE)
set(GGML_SYCL              OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL            OFF CACHE BOOL "" FORCE)
set(GGML_MUSA              OFF CACHE BOOL "" FORCE)
set(GGML_RPC               OFF CACHE BOOL "" FORCE)
set(GGML_BLAS              OFF CACHE BOOL "" FORCE)
set(GGML_ACCELERATE        OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP            OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE            ON  CACHE BOOL "compile ggml for the build CPU; pass -DGGML_NATIVE=OFF for cross builds")
set(BUILD_SHARED_LIBS      OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL        OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS  OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE         OFF CACHE BOOL "" FORCE)

set(PINNED_COMMIT "" CACHE STRING "pinned llama.cpp commit recorded in the export manifest")
file(SHA256 "${LLAMA_DIR}/src/models/qwen4exp.cpp" QFN_QWEN4EXP_SHA)
file(SHA256 "${LLAMA_DIR}/ggml/src/ggml-cpu/ggml-cpu.c" QFN_GGML_CPU_SHA)

add_subdirectory(${LLAMA_DIR} ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

add_executable(quant-dot quant_dot.cpp)
target_compile_definitions(quant-dot PRIVATE
    QFN_COMMIT="${PINNED_COMMIT}"
    QFN_QWEN4EXP_SHA="${QFN_QWEN4EXP_SHA}"
    QFN_GGML_CPU_SHA="${QFN_GGML_CPU_SHA}")
target_include_directories(quant-dot PRIVATE
    ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include)
target_link_libraries(quant-dot PRIVATE ggml)
set_target_properties(quant-dot PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
