cmake_minimum_required(VERSION 3.26.4 FATAL_ERROR)
project(freekv_cpp LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # RTX 3090 is sm_86. Avoid CMake's "native" GPU probing, which can hang or
  # fail on shared machines when NVML/nvidia-smi is unhealthy.
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(Torch REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

add_subdirectory(${CMAKE_SOURCE_DIR}/../../3rdparty/pybind11 ${CMAKE_BINARY_DIR}/pybind11)
file(GLOB CPP_SOURCES "src/*.cu" "src/*.cpp")
pybind11_add_module(freekv_cpp MODULE ${PYTORCH_CPP_SOURCES} ${CPP_SOURCES})

target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../../3rdparty/pybind11/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../../3rdparty/flashinfer/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../../3rdparty/cutlass/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../../3rdparty/cutlass/tools/util/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../../3rdparty/raft/cpp/include)
set(FREEKV_RAFT_CCCL_DIR ${CMAKE_SOURCE_DIR}/../../3rdparty/raft/cpp/build/_deps/cccl-src)
if(EXISTS ${FREEKV_RAFT_CCCL_DIR})
  target_include_directories(freekv_cpp BEFORE PRIVATE
    ${FREEKV_RAFT_CCCL_DIR}/libcudacxx/include
    ${FREEKV_RAFT_CCCL_DIR}/thrust
    ${FREEKV_RAFT_CCCL_DIR}/cub
  )
endif()
if(DEFINED ENV{CONDA_PREFIX})
  target_include_directories(freekv_cpp PRIVATE
    $ENV{CONDA_PREFIX}/include
    $ENV{CONDA_PREFIX}/include/rapids/libcudacxx
  )
endif()
target_compile_options(freekv_cpp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda --expt-relaxed-constexpr>)

target_compile_definitions(freekv_cpp PRIVATE
  FLASHINFER_ENABLE_BF16
  SPDLOG_FMT_EXTERNAL
  FMT_HEADER_ONLY
  LIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE
  RAFT_SYSTEM_LITTLE_ENDIAN=1
  THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA
  THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP
  THRUST_DISABLE_ABI_NAMESPACE
  THRUST_IGNORE_ABI_NAMESPACE_ERROR
)

set_target_properties(freekv_cpp
PROPERTIES CXX_STANDARD                        17
           CXX_STANDARD_REQUIRED               ON
           CUDA_STANDARD                       17
           CUDA_STANDARD_REQUIRED              ON
           POSITION_INDEPENDENT_CODE           ON
           INTERFACE_POSITION_INDEPENDENT_CODE ON)

option(FREEKV_USE_RAFT_CMAKE "Configure the full RAFT/RAPIDS CMake project" OFF)
if(FREEKV_USE_RAFT_CMAKE)
  include(${CMAKE_SOURCE_DIR}/../../3rdparty/raft/cpp/template/cmake/thirdparty/fetch_rapids.cmake)
  include(rapids-cmake)
  include(rapids-cpm)
  include(rapids-cuda)
  include(rapids-export)
  include(rapids-find)

  rapids_cpm_init()
  set(LOCAL_RAFT_CPP_SOURCE_DIR ${CMAKE_SOURCE_DIR}/../../3rdparty/raft/cpp)
  add_subdirectory(${LOCAL_RAFT_CPP_SOURCE_DIR} ${CMAKE_BINARY_DIR}/raft_external)
  target_link_libraries(freekv_cpp PRIVATE raft::raft)
endif()

target_link_libraries(freekv_cpp PRIVATE ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} Python::Python pybind11::module)
