# Keep assertion-based tests effective in Release builds.
if(MSVC)
    add_compile_options(/UNDEBUG)
else()
    add_compile_options(-UNDEBUG)
endif()

add_executable(stereo-geometry-smoke geometry_smoke.cpp)
target_link_libraries(stereo-geometry-smoke PRIVATE stereo_engine)
add_test(NAME stereo-geometry-smoke COMMAND stereo-geometry-smoke)

add_executable(stereo-registry-smoke
    registry_smoke.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/model_registry.cpp)
target_include_directories(stereo-registry-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include)
add_test(NAME stereo-registry-smoke COMMAND stereo-registry-smoke)

add_executable(stereo-capi-header-smoke capi_header_smoke.c)
target_include_directories(stereo-capi-header-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include)
add_test(NAME stereo-capi-header-smoke COMMAND stereo-capi-header-smoke)

add_executable(stereo-stereo-api-smoke
    stereo_api_smoke.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/stereo_stereo.cpp)
target_include_directories(stereo-stereo-api-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include)
add_test(NAME stereo-stereo-api-smoke COMMAND stereo-stereo-api-smoke)

add_executable(stereo-cli-parse-smoke
    cli_parse_smoke.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cli.cpp)
target_include_directories(stereo-cli-parse-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
add_test(NAME stereo-cli-parse-smoke COMMAND stereo-cli-parse-smoke)

add_executable(stereo-ffs-ops-smoke
    ffs_ops_smoke.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/models/fast_foundation_stereo/ffs_ops.cpp)
target_include_directories(stereo-ffs-ops-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
add_test(NAME stereo-ffs-ops-smoke COMMAND stereo-ffs-ops-smoke)

set(STEREO_TEST_DEVICE "cpu" CACHE STRING "Explicit parity test device")
add_executable(stereo-las2-corr-smoke las2_corr_smoke.cpp)
target_include_directories(stereo-las2-corr-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(stereo-las2-corr-smoke PRIVATE stereo_engine)
add_test(NAME stereo-las2-corr-smoke COMMAND stereo-las2-corr-smoke "${STEREO_TEST_DEVICE}")
add_executable(stereo-da2-parity da2_parity.cpp)
target_link_libraries(stereo-da2-parity PRIVATE stereo_engine)
set(STEREO_DA2_MODEL "" CACHE FILEPATH "DA2-S relative GGUF")
set(STEREO_DA2_FIXTURE "" CACHE FILEPATH "DA2-S reference from da2_fixture.py")
set(STEREO_LAS2_FIXTURE "" CACHE FILEPATH "LAS2-S correlation reference")
add_executable(stereo-las2-decode-smoke las2_decode_smoke.cpp)
target_include_directories(stereo-las2-decode-smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(stereo-las2-decode-smoke PRIVATE stereo_engine)
add_test(NAME stereo-las2-decode-smoke COMMAND stereo-las2-decode-smoke "${STEREO_TEST_DEVICE}")
set(_engine_tests stereo-las2-corr-smoke stereo-geometry-smoke stereo-las2-decode-smoke)
set(STEREO_LAS2_DECODE "" CACHE FILEPATH "LAS2-S decode reference")
set(STEREO_LAS2_MODEL "" CACHE FILEPATH "LAS2-S v1 GGUF")
set(STEREO_LAS2_LEFT "" CACHE FILEPATH "Left image used for decode.bin")
set(STEREO_LAS2_RIGHT "" CACHE FILEPATH "Right image used for decode.bin")
add_executable(stereo-las2-parity las2_parity.cpp)
target_include_directories(stereo-las2-parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(stereo-las2-parity PRIVATE stereo_engine)
if(STEREO_LAS2_MODEL)
    if(NOT STEREO_LAS2_LEFT OR NOT STEREO_LAS2_RIGHT OR NOT STEREO_LAS2_DECODE)
        message(FATAL_ERROR "LAS2-S parity requires LEFT, RIGHT and DECODE paths")
    endif()
    add_test(NAME las2-full-parity COMMAND stereo-las2-parity
        "${STEREO_LAS2_MODEL}" "${STEREO_LAS2_LEFT}" "${STEREO_LAS2_RIGHT}"
        "${STEREO_LAS2_DECODE}" "${STEREO_TEST_DEVICE}")
    list(APPEND _engine_tests las2-full-parity)
endif()
if(STEREO_LAS2_DECODE)
    add_test(NAME las2-decode-parity COMMAND stereo-las2-decode-smoke "${STEREO_TEST_DEVICE}" "${STEREO_LAS2_DECODE}")
    list(APPEND _engine_tests las2-decode-parity)
endif()
set(STEREO_DA2_IMAGE "" CACHE FILEPATH "Source image for DA2 image2tensor reference")
set(STEREO_DA2_IMAGE_FIXTURE "" CACHE FILEPATH "DA2-S reference from da2_fixture.py --image")
if(STEREO_DA2_IMAGE OR STEREO_DA2_IMAGE_FIXTURE)
    if(NOT STEREO_DA2_IMAGE OR NOT STEREO_DA2_IMAGE_FIXTURE OR NOT STEREO_DA2_MODEL)
        message(FATAL_ERROR "DA2 image parity requires MODEL, IMAGE and IMAGE_FIXTURE")
    endif()
    add_test(NAME da2-image-parity COMMAND stereo-da2-parity
        "${STEREO_DA2_MODEL}" "${STEREO_DA2_IMAGE_FIXTURE}" "${STEREO_TEST_DEVICE}" "${STEREO_DA2_IMAGE}")
    list(APPEND _engine_tests da2-image-parity)
endif()
if(STEREO_DA2_MODEL AND STEREO_DA2_FIXTURE)
    foreach(mode IN ITEMS 0 1)
        add_test(NAME da2-parity-${mode} COMMAND stereo-da2-parity
            "${STEREO_DA2_MODEL}" "${STEREO_DA2_FIXTURE}" "${STEREO_TEST_DEVICE}")
        set_tests_properties(da2-parity-${mode} PROPERTIES ENVIRONMENT "DA_FUSED=${mode}")
        list(APPEND _engine_tests da2-parity-${mode})
    endforeach()
endif()
if(STEREO_LAS2_FIXTURE)
    add_test(NAME las2-parity COMMAND stereo-las2-corr-smoke "${STEREO_TEST_DEVICE}" "${STEREO_LAS2_FIXTURE}")
    list(APPEND _engine_tests las2-parity)
endif()
if(WIN32)
    if(STEREO_USE_PREBUILT_GGML)
        set(_ggml_test_dir "${STEREO_GGML_BIN_DIR}")
    else()
        set(_ggml_test_dir "$<TARGET_FILE_DIR:ggml>")
    endif()
    string(REPLACE ";" "\\;" _env_path "$ENV{PATH}")
    set_property(TEST ${_engine_tests} APPEND PROPERTY ENVIRONMENT "PATH=${_ggml_test_dir}\;$<TARGET_FILE_DIR:stereo_engine>\;${_env_path}")
endif()

# Requires an external converted model path; kept as a build target so release
# CI can invoke it with each downloaded model variant.
add_executable(stereo-ffs-model-smoke
    ffs_model_smoke.cpp)
target_include_directories(stereo-ffs-model-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(stereo-ffs-model-smoke PRIVATE stereo_engine)

add_executable(stereo-ffs-feature-smoke
    ffs_feature_smoke.cpp)
target_include_directories(stereo-ffs-feature-smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(stereo-ffs-feature-smoke PRIVATE stereo_engine)
