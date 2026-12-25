add_executable(stereo-cli main.cpp)
target_link_libraries(stereo-cli PRIVATE stereo_engine)
target_include_directories(stereo-cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
set_target_properties(stereo-cli PROPERTIES OUTPUT_NAME stereo-cli)
install(TARGETS stereo-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(STEREO_BUILD_SHARED)
    add_custom_command(TARGET stereo-cli POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:stereo_engine>" "$<TARGET_FILE_DIR:stereo-cli>"
        COMMENT "Copying stereo_engine runtime")
endif()

if(STEREO_USE_PREBUILT_GGML AND WIN32)
    # Keep the executable self-contained when built from the repository bundle.
    # Users may replace this directory with a newer compatible llama.cpp/ggml
    # runtime without rebuilding the engine (see docs/runtime.md).
    foreach(_runtime_dll IN LISTS STEREO_GGML_RUNTIME_DLLS)
        add_custom_command(TARGET stereo-cli POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_runtime_dll}" "$<TARGET_FILE_DIR:stereo-cli>"
            COMMENT "Copying ${_runtime_dll}"
            VERBATIM)
        install(FILES "${_runtime_dll}" DESTINATION ${CMAKE_INSTALL_BINDIR})
    endforeach()
endif()
