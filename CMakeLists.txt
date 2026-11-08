cmake_minimum_required(VERSION 3.20)
project(helix VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(CTest)
add_library(helix_cpu_reference cpp/runtime/rmsnorm.cpp)
target_include_directories(helix_cpu_reference PUBLIC cpp/runtime)
if(BUILD_TESTING)
  add_executable(helix_cpu_reference_test cpp/runtime/rmsnorm_test.cpp)
  target_link_libraries(helix_cpu_reference_test PRIVATE helix_cpu_reference)
  add_test(NAME rmsnorm_cpu COMMAND helix_cpu_reference_test)
endif()
# CUDA custom operators will use PyTorch extension tooling in Phase 2.
# No architecture flags are guessed and no CUDA compiler is required here.
