cmake_minimum_required(VERSION 3.19)
project(vision_reference LANGUAGES C CXX)

set(LLAMA_DIR "" CACHE PATH "Clean pinned llama.cpp checkout")
find_package(Git REQUIRED)
execute_process(COMMAND ${GIT_EXECUTABLE} -C "${LLAMA_DIR}" rev-parse HEAD
                RESULT_VARIABLE PIN_STATUS OUTPUT_VARIABLE PIN OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(COMMAND ${GIT_EXECUTABLE} -C "${LLAMA_DIR}" diff --quiet HEAD --
                RESULT_VARIABLE DIFF_STATUS)
if(NOT PIN_STATUS EQUAL 0 OR NOT DIFF_STATUS EQUAL 0 OR
   NOT PIN STREQUAL "918fe468dbaae80bcdaf975c1b368023f2578ead")
    message(FATAL_ERROR "LLAMA_DIR must be an unmodified checkout at 918fe468")
endif()

foreach(OPTION IN ITEMS
    BUILD_SHARED_LIBS LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TOOLS
    LLAMA_BUILD_SERVER LLAMA_BUILD_COMMON LLAMA_CURL GGML_METAL GGML_ACCELERATE
    GGML_CUDA GGML_VULKAN GGML_HIP GGML_SYCL GGML_OPENCL GGML_MUSA GGML_RPC
    GGML_BLAS GGML_OPENMP GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS GGML_LLAMAFILE)
    set(${OPTION} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)
add_executable(vision-reference vision_reference.cpp)
target_compile_features(vision-reference PRIVATE cxx_std_17)
target_link_libraries(vision-reference PRIVATE mtmd)

# CPU-only text oracle for AUX-05: the prompt chunks, image grid/positions and the first
# logits row the text decoder produces for one QFN image prompt.
add_executable(mtmd-text-reference mtmd_text_reference.cpp)
target_compile_features(mtmd-text-reference PRIVATE cxx_std_17)
target_link_libraries(mtmd-text-reference PRIVATE mtmd)
