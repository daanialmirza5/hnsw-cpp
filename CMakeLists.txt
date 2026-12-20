cmake_minimum_required(VERSION 3.16)
project(hnsw_cpp VERSION 0.1.0 LANGUAGES CXX)

option(HNSW_AVX2 "Use the AVX2 distance kernels on x86-64" ON)
option(HNSW_NATIVE "Compile for the build machine's CPU (-march=native); overrides HNSW_AVX2" OFF)
option(HNSW_SANITIZE "Build tests with AddressSanitizer and UBSan" OFF)
option(HNSW_BUILD_BENCH "Build the benchmark tool" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# The library itself is header-only.
add_library(hnsw INTERFACE)
add_library(hnsw::hnsw ALIAS hnsw)
target_include_directories(hnsw INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(hnsw INTERFACE cxx_std_17)

# CPU flags: which SIMD kernels get compiled in.
add_library(hnsw_cpu INTERFACE)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _cpu)
if(HNSW_NATIVE AND NOT MSVC)
  # Same flag hnswlib's pip build uses, so benchmark comparisons are like for like.
  target_compile_options(hnsw_cpu INTERFACE -march=native)
elseif(HNSW_AVX2 AND _cpu MATCHES "x86_64|amd64")
  if(MSVC)
    target_compile_options(hnsw_cpu INTERFACE /arch:AVX2)
  else()
    target_compile_options(hnsw_cpu INTERFACE -mavx2 -mfma)
  endif()
endif()

# Python package (built by scikit-build-core via `pip install .`).
if(SKBUILD)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core MODULE python/bindings.cpp)
  target_link_libraries(_core PRIVATE hnsw hnsw_cpu)
  install(TARGETS _core DESTINATION hnsw_cpp)
  return()
endif()

# Warnings (and optional sanitizers) for our own tests, example and benchmark.
add_library(hnsw_flags INTERFACE)
target_link_libraries(hnsw_flags INTERFACE hnsw_cpu)
if(MSVC)
  target_compile_options(hnsw_flags INTERFACE /W4 /permissive- /EHsc)
else()
  target_compile_options(hnsw_flags INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
endif()
if(HNSW_SANITIZE AND NOT MSVC)
  target_compile_options(hnsw_flags INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(hnsw_flags INTERFACE -fsanitize=address,undefined)
endif()

find_package(Threads REQUIRED)

enable_testing()
add_executable(test_hnsw tests/test_hnsw.cpp)
target_link_libraries(test_hnsw PRIVATE hnsw hnsw_flags Threads::Threads)
add_test(NAME test_hnsw COMMAND test_hnsw WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(quickstart examples/quickstart.cpp)
target_link_libraries(quickstart PRIVATE hnsw hnsw_flags)
add_test(NAME quickstart COMMAND quickstart WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

if(HNSW_BUILD_BENCH)
  add_executable(hnsw_bench bench/bench.cpp)
  target_link_libraries(hnsw_bench PRIVATE hnsw hnsw_flags)
endif()
