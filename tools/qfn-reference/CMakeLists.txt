cmake_minimum_required(VERSION 3.20)
project(qfn_logits CXX)

# Standalone runner over the pinned llama.cpp tree. The tree is NOT modified:
# it is added as a subdirectory with every optional component disabled, so the only
# targets built are ggml (CPU), llama and this runner.
#
#   cmake -S . -B build -DLLAMA_DIR=/path/to/llama.cpp-918fe468... -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --target qfn-logits -j
#
# The build is intentionally CPU-only: Metal, CUDA, Vulkan, BLAS/Accelerate and curl are off,
# so the binary cannot dispatch GPU work even if the machine has a GPU.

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
set(GGML_NATIVE            ON  CACHE BOOL "compile ggml for the build CPU; pass -DGGML_NATIVE=OFF for a portable/cross build")
set(BUILD_SHARED_LIBS      OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL        OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS  OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE         OFF CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_DIR} ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

add_executable(qfn-logits qfn_logits.cpp)
target_include_directories(qfn-logits PRIVATE
    ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include)
target_link_libraries(qfn-logits PRIVATE llama)
set_target_properties(qfn-logits PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
