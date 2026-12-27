# Run after cmake --install. Complete flat bin runtime closure.
cmake_minimum_required(VERSION 3.30)
if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()
if(NOT DEFINED STAGE_DIR OR NOT IS_DIRECTORY "${STAGE_DIR}/bin")
    message(FATAL_ERROR "Pass -DSTAGE_DIR=<fresh cmake --install prefix>")
endif()
set(bin "${STAGE_DIR}/bin")
set(exes "")
foreach(name IN ITEMS mnist_train mnist_infer text_train text_infer
                      tokenizer_train tokenizer_infer dataset_gen dataset_convert)
    if(NOT EXISTS "${bin}/${name}.exe")
        message(FATAL_ERROR "Missing installed application: ${name}")
    endif()
    list(APPEND exes "${bin}/${name}.exe")
endforeach()
set(libs "")
foreach(name IN ITEMS nn-cpu nn-gpu nn-kernelgen)
    if(NOT EXISTS "${bin}/${name}.dll")
        message(FATAL_ERROR "Missing installed engine runtime: ${name}.dll")
    endif()
    list(APPEND libs "${bin}/${name}.dll")
endforeach()
# kernelgen is loaded dynamically, not imported by the application. Scan
# it explicitly. Windows system/driver libraries are host prerequisites.
file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES ${exes}
    LIBRARIES ${libs}
    DIRECTORIES "${bin}" "$ENV{VULKAN_SDK}/Bin"
    PRE_EXCLUDE_REGEXES "^api-ms-win-" "^ext-ms-win-"
    POST_EXCLUDE_REGEXES "[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\]"
    RESOLVED_DEPENDENCIES_VAR deps
    UNRESOLVED_DEPENDENCIES_VAR unresolved
    CONFLICTING_DEPENDENCIES_PREFIX conflicts)
if(unresolved OR conflicts_FILENAMES)
    message(FATAL_ERROR "Missing: ${unresolved}; conflicting: ${conflicts_FILENAMES}")
endif()
foreach(dep IN LISTS deps)
    get_filename_component(parent "${dep}" DIRECTORY)
    if(NOT parent STREQUAL bin)
        file(INSTALL DESTINATION "${bin}" TYPE SHARED_LIBRARY FILES "${dep}")
    endif()
endforeach()
if(NOT EXISTS "${bin}/shaderc_shared.dll")
    message(FATAL_ERROR "JIT runtime shaderc_shared.dll absent from dependency closure")
endif()
message(STATUS "Windows release runtime dependency closure complete.")
