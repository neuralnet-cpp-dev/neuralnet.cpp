# ══════════════════════════════════════════════════════════════════════════
#  cmake/downstream_smoke.cmake — examples/downstream 的 ctest 冒烟门禁
#
#  为什么存在：examples/downstream 是仓库里唯一"库外消费者"形态的验收样例
#  （第三方 add_subdirectory + target_link_libraries(app PRIVATE neuralnet::nn)），
#  也是接口先行 / 依赖注入承诺的对外证据。它不在主构建图里（独立 project），
#  没有门禁就会静默腐烂——本脚本让它在 ctest 里真的被配置和构建一次。
#
#  调用形态（由仓库根 CMakeLists.txt 的 NN_ENABLE_TESTS 块注册的 ctest 用例
#  以脚本模式执行，不参与主构建）：
#      cmake -P cmake/downstream_smoke.cmake  [-D<下表的键>=<值> …]
#
#  输入变量（全部由注册处从同一次 configure 传入，保证测的是同一套工具链）：
#      NN_DOWNSTREAM_SOURCE_DIR    仓库根
#      NN_DOWNSTREAM_BUILD_DIR     一次性构建目录（每次运行前清空）
#      NN_DOWNSTREAM_GENERATOR     生成器名（与主构建同）
#      NN_DOWNSTREAM_MAKE_PROGRAM  生成器对应的构建程序（Ninja 必须显式传）
#      NN_DOWNSTREAM_CXX_COMPILER  编译器（与主构建同）
#      NN_DOWNSTREAM_BUILD_TYPE    单配置生成器的构建类型
#      NN_DOWNSTREAM_CONFIG        多配置生成器的配置名（空 = 单配置）
#      NN_DOWNSTREAM_NATIVE        是否沿用主构建的 -march=native 口径
#
#  退出码语义：脚本模式没有 exit(77) 之类的通道，故"不支持的环境"一律在
#  **注册处**（configure 期）判定并打印 skip 消息，不注册本用例；本脚本只在
#  已被注册的前提下断言"配置 + 构建成功"，任何失败都 FATAL_ERROR（ctest FAILED）。
# ══════════════════════════════════════════════════════════════════════════

if(NOT NN_DOWNSTREAM_SOURCE_DIR)
    message(FATAL_ERROR "downstream_smoke: NN_DOWNSTREAM_SOURCE_DIR 未定义（应由 ctest 注册处传入）")
endif()
if(NOT NN_DOWNSTREAM_BUILD_DIR)
    message(FATAL_ERROR "downstream_smoke: NN_DOWNSTREAM_BUILD_DIR 未定义（应由 ctest 注册处传入）")
endif()

set(_src "${NN_DOWNSTREAM_SOURCE_DIR}/examples/downstream")
if(NOT EXISTS "${_src}/CMakeLists.txt")
    message(FATAL_ERROR "downstream_smoke: ${_src}/CMakeLists.txt 不存在")
endif()

# 一次性目录：样例会被反复配置构建，残留的 CMakeCache 会把编译器/生成器钉死
# 在上一次的取值上，导致后续运行报"幻想中的环境差异"而不是真正的回归。
file(REMOVE_RECURSE "${NN_DOWNSTREAM_BUILD_DIR}")

# 下游工程自己的编译门一律关到底：本用例只验证"库外能否消费"，不需要它
# 再编一遍测试程序，也不需要探针/GPU（纯 CPU 是最短且无 Vulkan 依赖的路径，
# 与 examples/downstream/CMakeLists.txt 文件头的口径一致）。
set(_configure_args
    -S "${_src}"
    -B "${NN_DOWNSTREAM_BUILD_DIR}"
    "--log-level=STATUS"
    "-DNEURALNET_CPP_DIR=${NN_DOWNSTREAM_SOURCE_DIR}"
    "-DNN_ENABLE_GPU=OFF"
    "-DNN_ENABLE_TESTS=OFF"
    "-DNN_ENABLE_PROBES=OFF")
if(NN_DOWNSTREAM_GENERATOR)
    list(APPEND _configure_args -G "${NN_DOWNSTREAM_GENERATOR}")
endif()
if(NN_DOWNSTREAM_MAKE_PROGRAM)
    list(APPEND _configure_args "-DCMAKE_MAKE_PROGRAM=${NN_DOWNSTREAM_MAKE_PROGRAM}")
endif()
if(NN_DOWNSTREAM_CXX_COMPILER)
    list(APPEND _configure_args "-DCMAKE_CXX_COMPILER=${NN_DOWNSTREAM_CXX_COMPILER}")
endif()
if(NN_DOWNSTREAM_BUILD_TYPE)
    list(APPEND _configure_args "-DCMAKE_BUILD_TYPE=${NN_DOWNSTREAM_BUILD_TYPE}")
endif()
if(NN_DOWNSTREAM_NATIVE)
    # 与主构建同口径：CI/分发用 OFF，本地默认 ON。
    list(APPEND _configure_args "-DNN_ENABLE_NATIVE=${NN_DOWNSTREAM_NATIVE}")
endif()

message(STATUS "downstream_smoke: configure → ${NN_DOWNSTREAM_BUILD_DIR}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" ${_configure_args}
    RESULT_VARIABLE _configure_rc
    OUTPUT_VARIABLE _configure_out
    ERROR_VARIABLE _configure_err)
if(NOT _configure_rc EQUAL 0)
    message(FATAL_ERROR "downstream_smoke: 配置失败（rc=${_configure_rc}）\n"
                        "── stdout ──\n${_configure_out}\n"
                        "── stderr ──\n${_configure_err}")
endif()

# 只构建样例目标本身（库目标由依赖自动带上），不让下游工程编出无关产物。
set(_build_args --build "${NN_DOWNSTREAM_BUILD_DIR}" --target downstream_demo)
if(NN_DOWNSTREAM_CONFIG)
    list(APPEND _build_args --config "${NN_DOWNSTREAM_CONFIG}")
endif()

message(STATUS "downstream_smoke: build --target downstream_demo")
execute_process(
    COMMAND "${CMAKE_COMMAND}" ${_build_args}
    RESULT_VARIABLE _build_rc
    OUTPUT_VARIABLE _build_out
    ERROR_VARIABLE _build_err)
if(NOT _build_rc EQUAL 0)
    message(FATAL_ERROR "downstream_smoke: 构建失败（rc=${_build_rc}）\n"
                        "── stdout ──\n${_build_out}\n"
                        "── stderr ──\n${_build_err}")
endif()

message(STATUS "downstream_smoke: OK（库外消费样例可配置、可构建）")
