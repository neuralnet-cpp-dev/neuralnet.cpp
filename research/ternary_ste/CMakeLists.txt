# ══════════════════════════════════════════════════════════════════════════
#  research/ternary_ste — 两个 STE 探针的独立构建入口
#
#  与主仓构建图**解耦**：本目录是一个独立 project，不被仓库根 CMakeLists
#  引用；只在需要重跑探针时单独配置。
#
#      cmake -S research/ternary_ste -B build/research/ternary_ste
#      cmake --build build/research/ternary_ste
#      ./build/research/ternary_ste/poc_ternary_ste
#      ./build/research/ternary_ste/poc_binary_ste
#
#  形态 = 消费方：探针只 include 抽象层 MIT 头 + 引擎工厂，链
#  neuralnet::nn（include/选项/线程）与引擎 .so（nn_cpu）。
# ══════════════════════════════════════════════════════════════════════════
cmake_minimum_required(VERSION 3.30)
project(nn_research_ternary_ste LANGUAGES CXX)

# 单配置生成器（Ninja/Make）默认无构建类型 → 补 Release，与主仓口径一致
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(NEURALNET_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH
    "Path to the neuralnet.cpp repository")
add_subdirectory("${NEURALNET_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/nnlib")

foreach(probe poc_ternary_ste poc_binary_ste)
    add_executable(${probe} ${probe}.cpp)
    target_link_libraries(${probe} PRIVATE neuralnet::nn nn_cpu)
endforeach()
