cmake_minimum_required(VERSION 3.20)

project(stereo.cpp VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)

# stereo.cpp deliberately keeps the inference engine independent from the
# model-conversion and UI projects.  The only runtime ABI we consume is ggml
# 0.22.0 (the ggml revision bundled with llama.cpp b10621 / 0.3.0).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(STEREO_BUILD_CLI "Build the stereo command-line client" ON)
option(STEREO_BUILD_SHARED "Build the engine as a shared library" OFF)
option(STEREO_BUILD_TESTS "Build smoke tests" OFF)
set(_prebuilt_default OFF)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/llama-b10621-bin-win-cpu-x64/ggml.dll" AND WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$" AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
    set(_prebuilt_default ON)
endif()
option(STEREO_USE_PREBUILT_GGML
       "Link against pre-built ggml DLLs/import libraries" ${_prebuilt_default})
option(STEREO_DEPLOY_GGML_BACKENDS
       "Deploy optional ggml backend DLLs discovered in the runtime directory" OFF)
option(STEREO_GGML_CUDA "Build ggml CUDA backend (source mode only)" OFF)
option(STEREO_GGML_METAL "Build ggml Metal backend (source mode only)" OFF)
option(STEREO_GGML_VULKAN "Build ggml Vulkan backend (source mode only)" OFF)
option(STEREO_GGML_BLAS "Build ggml BLAS overlay (source mode only)" OFF)
option(STEREO_GGML_WEBGPU "Build ggml WebGPU backend (source mode only)" OFF)
option(STEREO_GGML_OPENVINO "Build ggml OpenVINO backend (source mode only)" OFF)
option(STEREO_GGML_OPENCL "Build ggml OpenCL backend (source mode only)" OFF)

set(STEREO_GGML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ggml"
    CACHE PATH "ggml 0.22.0 source/header directory")
set(STEREO_GGML_BIN_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/llama-b10621-bin-win-cpu-x64"
    CACHE PATH "Directory containing pre-built ggml backend DLLs")
set(STEREO_GGML_LIB_DIR "" CACHE PATH
    "Directory containing ggml import libraries (.lib/.dll.a)")
set(STEREO_GGML_BACKEND_DLLS "" CACHE STRING
    "Optional backend DLLs to deploy (semicolon-separated; empty=auto-detect)")

if(STEREO_USE_PREBUILT_GGML)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/PrebuiltGGML.cmake)
else()
    set(STEREO_GGML_VERSION_STRING "0.22.0")
    if(NOT EXISTS "${STEREO_GGML_ROOT}/CMakeLists.txt")
        message(FATAL_ERROR "STEREO_GGML_ROOT does not contain a ggml source tree")
    endif()
    # Keep all ggml targets private to the engine.  Consumers only need the
    # public headers and the generated stereo target.
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA ${STEREO_GGML_CUDA} CACHE BOOL "" FORCE)
    set(GGML_METAL ${STEREO_GGML_METAL} CACHE BOOL "" FORCE)
    set(GGML_VULKAN ${STEREO_GGML_VULKAN} CACHE BOOL "" FORCE)
    set(GGML_BLAS ${STEREO_GGML_BLAS} CACHE BOOL "" FORCE)
    set(GGML_WEBGPU ${STEREO_GGML_WEBGPU} CACHE BOOL "" FORCE)
    set(GGML_OPENVINO ${STEREO_GGML_OPENVINO} CACHE BOOL "" FORCE)
    set(GGML_OPENCL ${STEREO_GGML_OPENCL} CACHE BOOL "" FORCE)
    add_subdirectory("${STEREO_GGML_ROOT}" "${CMAKE_BINARY_DIR}/ggml")
    set(STEREO_GGML_TARGET ggml)
    set(STEREO_GGML_INCLUDE_DIR "${STEREO_GGML_ROOT}/include")
endif()

set(STEREO_SOURCES
    src/model_loader.cpp
    src/backend.cpp
    src/image_io.cpp
    src/preprocess.cpp
    src/rope2d.cpp
    src/uv_posembed.cpp
    src/attention.cpp
    src/vit_block.cpp
    src/dino_backbone.cpp
    src/dpt_blocks.cpp
    src/winograd.cpp
    src/dpt_head.cpp
    src/gs_head.cpp
    src/gs_adapter.cpp
    src/ply_export.cpp
    src/reconstruct.cpp
    src/glb_export.cpp
    src/colmap_export.cpp
    src/cam_pose.cpp
    src/linalg.cpp
    src/sim3.cpp
    src/stream.cpp
    src/fuse.cpp
    src/tsdf.cpp
    src/icp.cpp
    src/posegraph.cpp
    src/ray_pose.cpp
    src/nested.cpp
    src/depth_export.cpp
    src/pose_export.cpp
    src/engine.cpp
    src/stereo_engine.cpp
    src/stereo_stereo.cpp
    src/stereo_geometry.cpp
    src/da_capi.cpp
    src/stereo_capi.cpp
    src/cli.cpp
    src/quantize.cpp
    src/model_registry.cpp
    src/models/las2/correlation.cpp
    src/models/las2/decode.cpp
    src/models/las2/model.cpp
    src/models/fast_foundation_stereo/ffs_ops.cpp
    src/models/fast_foundation_stereo/ffs_model.cpp
    src/models/fast_foundation_stereo/ffs_feature.cpp
)

if(STEREO_BUILD_SHARED)
    add_library(stereo_engine SHARED ${STEREO_SOURCES})
    if(WIN32)
        set_target_properties(stereo_engine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS TRUE)
    endif()
else()
    add_library(stereo_engine STATIC ${STEREO_SOURCES})
endif()
add_library(stereo ALIAS stereo_engine)
add_library(stereo::engine ALIAS stereo_engine)

target_include_directories(stereo_engine
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
            ${STEREO_GGML_INCLUDE_DIR})
target_link_libraries(stereo_engine PUBLIC ${STEREO_GGML_TARGET})

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(stereo_engine PUBLIC OpenMP::OpenMP_CXX)
endif()

if(STEREO_BUILD_CLI)
    add_subdirectory(examples/cli)
endif()

if(STEREO_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

install(TARGETS stereo_engine
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# The ggml runtime is intentionally supplied out-of-band (DLLs are selected at
# deployment time), so an export file would incorrectly bake build-tree import
# paths into downstream projects.  Consumers should use the documented runtime
# package and link the installed engine target directly.

message(STATUS "stereo.cpp configured (ggml ${STEREO_GGML_VERSION_STRING})")
