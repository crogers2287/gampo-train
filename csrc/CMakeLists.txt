cmake_minimum_required(VERSION 3.24)
project(strata_train LANGUAGES C CXX)
include(CTest)
option(STRATA_TRAIN_CPU_ONLY "Build CPU parity tests without CUDA or PyTorch" OFF)
if(NOT STRATA_TRAIN_CPU_ONLY)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
  endif()
  enable_language(CUDA)
endif()
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if(NOT CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(STRATA_TRAIN_WITH_MMQ "Include llama.cpp MMQ forward kernels (Q8_0, Q6_K, IQ3_XXS, IQ3_S) for benchmarking" ON)
option(STRATA_TRAIN_PTXAS_VERBOSE "Pass -Xptxas=-v to inspect register counts and spills" OFF)
set(STRATA_TORCH_DIR "" CACHE PATH "Path to PyTorch package root (containing include/ and lib/)")

# InsanelyBiased Strata (git submodule third_party/InsanelyBiasedStrata, which carries its own llama.cpp submodule).
# Override with -DSTRATA_ROOT=<path to an InsanelyBiased Strata checkout>.
get_filename_component(STRATA_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/InsanelyBiasedStrata" ABSOLUTE)
set(STRATA_ROOT "${STRATA_ROOT_DEFAULT}" CACHE PATH "Path to an InsanelyBiased Strata checkout (with submodules)")
set(STRATA_WT_ROOT "${STRATA_ROOT}")
if(EXISTS "${STRATA_WT_ROOT}/third_party/llama.cpp/ggml/src/ggml-common.h")
  set(STRATA_LLAMA_DIR "${STRATA_WT_ROOT}/third_party/llama.cpp")
else()
  message(FATAL_ERROR "ggml not found under ${STRATA_WT_ROOT}/third_party/llama.cpp: run git submodule update --init --recursive")
endif()
set(GGML_DIR "${STRATA_LLAMA_DIR}/ggml")
set(GGML_CUDA_DIR "${GGML_DIR}/src/ggml-cuda")
message(STATUS "Using ggml from: ${GGML_DIR}")

# ------------------------------------------------------------------------------------------------------------------
# CPU dequantization parity test
# ------------------------------------------------------------------------------------------------------------------
add_executable(test_dequant_cpu
    tests/test_dequant_cpu.cpp
    "${GGML_DIR}/src/ggml-quants.c"
)
target_include_directories(test_dequant_cpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${GGML_DIR}/include"
    "${GGML_DIR}/src"
)
if(MSVC)
  target_compile_options(test_dequant_cpu PRIVATE /wd4244 /wd4267 /wd4305)
endif()

if(BUILD_TESTING)
  add_test(NAME dequant_cpu COMMAND test_dequant_cpu)
endif()
if(STRATA_TRAIN_CPU_ONLY)
  return()
endif()

find_package(CUDAToolkit REQUIRED)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_library(strata_qwen4_loop SHARED qwen4_loop.cu)
  set_target_properties(strata_qwen4_loop PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

# ------------------------------------------------------------------------------------------------------------------
# Core CUDA kernels
# ------------------------------------------------------------------------------------------------------------------
set(KERNEL_SOURCES
    basalt_nvfp4.cu
    qwen4_router.cu
    routing_kernels.cu
    moe_kernels.cu
    moe_mmq_fwd.cu
    loss_kernels.cu
)

if(STRATA_TRAIN_WITH_MMQ)
  list(APPEND KERNEL_SOURCES
      "${STRATA_WT_ROOT}/src/prefill/ggml_cuda_host.cu"
      "${GGML_CUDA_DIR}/quantize.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q8_0.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q6_k.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_xxs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_s.cu"
  )
endif()

add_library(strata_train_kernels SHARED ${KERNEL_SOURCES})
target_compile_definitions(strata_train_kernels PRIVATE STRATA_TRAIN_EXPORTS)
if(STRATA_TRAIN_WITH_MMQ)
  target_compile_definitions(strata_train_kernels PRIVATE STRATA_TRAIN_WITH_MMQ=1)
endif()
target_include_directories(strata_train_kernels PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${STRATA_WT_ROOT}/include"
    "${GGML_DIR}/include"
    "${GGML_DIR}/src"
    "${GGML_CUDA_DIR}"
)
# Link static CUDA runtime so CUDA 13.2 runtime stays completely isolated from PyTorch's cudart64_12.dll.
target_link_libraries(strata_train_kernels PRIVATE CUDA::cudart_static)
set_target_properties(strata_train_kernels PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(strata_train_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=/bigobj>
)
if(STRATA_TRAIN_PTXAS_VERBOSE)
  target_compile_options(strata_train_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
endif()
# Apply -use_fast_math ONLY to llama.cpp's MMQ TUs (matching Strata's build), keeping strict IEEE expf in our
# routing and loss kernels so K2 routing and K3 logsumexp match PyTorch to <= 1 ULP!
if(STRATA_TRAIN_WITH_MMQ)
  set_source_files_properties(
      "${GGML_CUDA_DIR}/quantize.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q8_0.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q6_k.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_xxs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_s.cu"
      PROPERTIES COMPILE_OPTIONS "-use_fast_math"
  )
endif()

# ------------------------------------------------------------------------------------------------------------------
# Native PyTorch TORCH_LIBRARY extension
# ------------------------------------------------------------------------------------------------------------------
if(UNIX)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
      "from pathlib import Path; import torch; print(Path(torch.__file__).parent); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
      OUTPUT_VARIABLE torch_info OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  string(REPLACE "\n" ";" torch_info "${torch_info}")
  list(GET torch_info 0 torch_root)
  list(GET torch_info 1 torch_abi)
  if(STRATA_TORCH_DIR AND NOT STRATA_TORCH_DIR STREQUAL torch_root)
    message(FATAL_ERROR "Select the matching Torch environment with -DPython3_EXECUTABLE=<python>")
  endif()
  set(STRATA_TORCH_DIR "${torch_root}")
endif()

if(STRATA_TORCH_DIR AND EXISTS "${STRATA_TORCH_DIR}/include/torch/library.h")
  add_library(strata_train_torch SHARED torch_ext.cpp)
  target_include_directories(strata_train_torch PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${STRATA_TORCH_DIR}/include"
      "${STRATA_TORCH_DIR}/include/torch/csrc/api/include"
      "${CUDAToolkit_INCLUDE_DIRS}"
  )
  if(MSVC)
    target_compile_definitions(strata_train_torch PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(strata_train_torch PRIVATE /bigobj /wd4624 /wd4267 /wd4244)
  endif()
  target_link_libraries(strata_train_torch PRIVATE strata_train_kernels)
  if(UNIX)
    target_compile_features(strata_train_torch PRIVATE cxx_std_20)
    target_compile_definitions(strata_train_torch PRIVATE _GLIBCXX_USE_CXX11_ABI=${torch_abi})
    foreach(lib IN ITEMS c10 c10_cuda torch_cpu torch_cuda)
      find_library(torch_${lib} NAMES ${lib} PATHS "${STRATA_TORCH_DIR}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
      target_link_libraries(strata_train_torch PRIVATE "${torch_${lib}}")
    endforeach()
    set_target_properties(strata_train_torch PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
  else()
    target_link_libraries(strata_train_torch PRIVATE
        "${STRATA_TORCH_DIR}/lib/c10.lib"
        "${STRATA_TORCH_DIR}/lib/c10_cuda.lib"
        "${STRATA_TORCH_DIR}/lib/torch_cpu.lib"
        "${STRATA_TORCH_DIR}/lib/torch_cuda.lib"
    )
  endif()
  message(STATUS "Building PyTorch extension strata_train_torch against ${STRATA_TORCH_DIR}")
else()
  message(STATUS "STRATA_TORCH_DIR not set; skipping strata_train_torch")
endif()
