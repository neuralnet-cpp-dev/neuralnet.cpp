# ══════════════════════════════════════════════════════════════════════════
#  research/f16_weight_decay — decay_probe 的独立构建入口
#
#  与主仓构建图**解耦**：本目录是一个独立 project，不被仓库根 CMakeLists
#  引用；只在需要重跑探针时单独配置。
#
#      cmake -S research/f16_weight_decay -B build/research/f16_weight_decay
#      cmake --build build/research/f16_weight_decay
#      ./build/research/f16_weight_decay/decay_probe --gpu
#
#  形态 = 消费方：探针只 include 抽象层 MIT 头 + 引擎工厂，链
#  neuralnet::nn（include/选项/线程）与引擎 .so（nn_cpu / nn_gpu）。
# ══════════════════════════════════════════════════════════════════════════
cmake_minimum_required(VERSION 3.30)
project(nn_research_f16_weight_decay LANGUAGES CXX)

# 单配置生成器（Ninja/Make）默认无构建类型 → 补 Release，与主仓口径一致
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(NEURALNET_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH
    "Path to the neuralnet.cpp repository")
add_subdirectory("${NEURALNET_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/nnlib")

add_executable(decay_probe decay_probe.cpp)
target_link_libraries(decay_probe PRIVATE neuralnet::nn nn_cpu)
if(TARGET nn_gpu)
    # GPU 场景才有意义（探针本体在无 GPU 引擎时返回 77 skip）
    target_link_libraries(decay_probe PRIVATE nn_gpu)
endif()
