# Import the split ggml runtime shipped by llama.cpp b10621.  The official
# Windows archive contains DLLs but no import libraries, so we generate small
# MinGW import libraries at configure time when gendef/dlltool are available.
# Nothing from ggml is compiled as part of the stereo.cpp build in this mode.

set(STEREO_GGML_VERSION_STRING "0.22.0")
if(NOT EXISTS "${STEREO_GGML_BIN_DIR}")
    message(FATAL_ERROR
        "STEREO_GGML_BIN_DIR does not exist: ${STEREO_GGML_BIN_DIR}\n"
        "Pass -DSTEREO_GGML_BIN_DIR=<llama.cpp runtime directory>.")
endif()
if(NOT EXISTS "${STEREO_GGML_ROOT}/include/ggml.h")
    message(FATAL_ERROR "ggml headers not found below ${STEREO_GGML_ROOT}")
endif()
set(STEREO_GGML_INCLUDE_DIR "${STEREO_GGML_ROOT}/include")

if(WIN32)
    set(_ggml_base_dll "${STEREO_GGML_BIN_DIR}/ggml-base.dll")
    set(_ggml_loader_dll "${STEREO_GGML_BIN_DIR}/ggml.dll")
    file(GLOB _ggml_cpu_candidates "${STEREO_GGML_BIN_DIR}/ggml-cpu*.dll")
    list(SORT _ggml_cpu_candidates)
    list(LENGTH _ggml_cpu_candidates _ggml_cpu_count)
    if(_ggml_cpu_count EQUAL 0)
        message(FATAL_ERROR "No ggml-cpu*.dll found in ${STEREO_GGML_BIN_DIR}")
    endif()
    # Prefer the portable runtime.  ISA-specialized DLLs are opt-in because a
    # binary built on a newer CPU must still start on older x86 machines.
    if(EXISTS "${STEREO_GGML_BIN_DIR}/ggml-cpu-x64.dll")
        set(_ggml_cpu_dll "${STEREO_GGML_BIN_DIR}/ggml-cpu-x64.dll")
    else()
        list(GET _ggml_cpu_candidates 0 _ggml_cpu_dll)
    endif()
    set(STEREO_GGML_RUNTIME_DLLS "${_ggml_base_dll};${_ggml_loader_dll};${_ggml_cpu_dll}")
    if(EXISTS "${STEREO_GGML_BIN_DIR}/libomp.dll")
        list(APPEND STEREO_GGML_RUNTIME_DLLS "${STEREO_GGML_BIN_DIR}/libomp.dll")
    endif()
    # CPU is the verified baseline. Optional backend DLLs are deployed only
    # when explicitly enabled, preventing a normal build from silently
    # advertising unverified GPU paths.
    if(NOT STEREO_GGML_BACKEND_DLLS AND STEREO_DEPLOY_GGML_BACKENDS)
        file(GLOB STEREO_GGML_BACKEND_DLLS
            "${STEREO_GGML_BIN_DIR}/ggml-cuda*.dll"
            "${STEREO_GGML_BIN_DIR}/ggml-vulkan*.dll"
            "${STEREO_GGML_BIN_DIR}/ggml-metal*.dll"
            "${STEREO_GGML_BIN_DIR}/ggml-opencl*.dll"
            "${STEREO_GGML_BIN_DIR}/ggml-sycl*.dll")
    endif()
    # Accept either absolute paths or filenames relative to the runtime dir.
    set(_backend_dlls)
    foreach(_backend IN LISTS STEREO_GGML_BACKEND_DLLS)
        if(IS_ABSOLUTE "${_backend}")
            set(_candidate "${_backend}")
        else()
            set(_candidate "${STEREO_GGML_BIN_DIR}/${_backend}")
        endif()
        if(EXISTS "${_candidate}")
            list(APPEND _backend_dlls "${_candidate}")
        else()
            message(WARNING "Requested ggml backend DLL does not exist: ${_candidate}")
        endif()
    endforeach()
    set(STEREO_GGML_BACKEND_DLLS "${_backend_dlls}")
    list(APPEND STEREO_GGML_RUNTIME_DLLS ${_backend_dlls})
    foreach(_dll IN ITEMS "${_ggml_base_dll}" "${_ggml_loader_dll}" "${_ggml_cpu_dll}")
        if(NOT EXISTS "${_dll}")
            message(FATAL_ERROR "Required ggml runtime DLL is missing: ${_dll}")
        endif()
    endforeach()

    # Prefer import libraries supplied by a vendor package.  Otherwise generate
    # them in the build tree; this keeps the source checkout free of generated
    # binary files and also works with both Ninja/MinGW and Visual Studio tools.
    set(_import_root "${STEREO_GGML_LIB_DIR}")
    if(NOT _import_root)
        set(_import_root "${CMAKE_BINARY_DIR}/stereo-ggml-imports")
    endif()
    file(MAKE_DIRECTORY "${_import_root}")
    find_program(STEREO_GENDEF_EXECUTABLE NAMES gendef gendef.exe)
    find_program(STEREO_DLLTOOL_EXECUTABLE NAMES dlltool dlltool.exe llvm-dlltool)

    add_library(stereo_ggml_base UNKNOWN IMPORTED GLOBAL)
    add_library(stereo_ggml_loader UNKNOWN IMPORTED GLOBAL)
    add_library(stereo_ggml_cpu UNKNOWN IMPORTED GLOBAL)
    set(_import_targets stereo_ggml_base stereo_ggml_loader stereo_ggml_cpu)
    set(_dlls "${_ggml_base_dll}" "${_ggml_loader_dll}" "${_ggml_cpu_dll}")
    list(LENGTH _dlls _dll_count)
    math(EXPR _last "${_dll_count} - 1")
    foreach(_i RANGE 0 ${_last})
        list(GET _import_targets ${_i} _target)
        list(GET _dlls ${_i} _dll)
        get_filename_component(_stem "${_dll}" NAME_WE)
        set(_implib "${_import_root}/${_stem}.dll.a")
        set(_def "${_import_root}/${_stem}.def")
        if(NOT EXISTS "${_implib}")
            unset(_provided_implib CACHE)
            unset(_provided_implib)
            find_file(_provided_implib NAMES "${_stem}.dll.a" "${_stem}.lib"
                      PATHS "${STEREO_GGML_LIB_DIR}" NO_DEFAULT_PATH)
            if(_provided_implib)
                set(_implib "${_provided_implib}")
            elseif(STEREO_GENDEF_EXECUTABLE AND STEREO_DLLTOOL_EXECUTABLE)
                add_custom_command(OUTPUT "${_implib}"
                    COMMAND "${STEREO_GENDEF_EXECUTABLE}" "${_dll}"
                    COMMAND "${STEREO_DLLTOOL_EXECUTABLE}" -d "${_def}"
                            -l "${_implib}" -k
                    WORKING_DIRECTORY "${_import_root}"
                    DEPENDS "${_dll}"
                    COMMENT "Generating import library for ${_stem}.dll"
                    VERBATIM)
                set(_generated_imports ${_generated_imports} "${_implib}")
            else()
                message(FATAL_ERROR
                    "No import library for ${_stem}.dll and gendef/dlltool were not found.\n"
                    "Install MinGW binutils or pass -DSTEREO_GGML_LIB_DIR=<imports>.")
            endif()
        endif()
        set_target_properties(${_target} PROPERTIES
            IMPORTED_LOCATION "${_dll}"
            IMPORTED_IMPLIB "${_implib}"
            INTERFACE_INCLUDE_DIRECTORIES "${STEREO_GGML_INCLUDE_DIR}")
    endforeach()
    if(_generated_imports)
        add_custom_target(stereo_ggml_imports DEPENDS ${_generated_imports})
        add_dependencies(stereo_ggml_base stereo_ggml_imports)
        add_dependencies(stereo_ggml_loader stereo_ggml_imports)
        add_dependencies(stereo_ggml_cpu stereo_ggml_imports)
    endif()
    add_library(stereo_ggml INTERFACE)
    target_link_libraries(stereo_ggml INTERFACE
        stereo_ggml_base stereo_ggml_loader stereo_ggml_cpu)
    set(STEREO_GGML_TARGET stereo_ggml)
else()
    # Linux/macOS distributions generally ship ELF/Mach-O shared libraries and
    # their link metadata together, so no import-library generation is needed.
    find_library(_ggml_base NAMES ggml-base PATHS "${STEREO_GGML_BIN_DIR}" NO_DEFAULT_PATH)
    find_library(_ggml_loader NAMES ggml PATHS "${STEREO_GGML_BIN_DIR}" NO_DEFAULT_PATH)
    file(GLOB _ggml_cpu_candidates "${STEREO_GGML_BIN_DIR}/libggml-cpu*.so*"
                                   "${STEREO_GGML_BIN_DIR}/ggml-cpu*.dylib")
    list(SORT _ggml_cpu_candidates)
    if(NOT _ggml_base OR NOT _ggml_loader OR NOT _ggml_cpu_candidates)
        message(FATAL_ERROR "Pre-built ggml runtime is incomplete in ${STEREO_GGML_BIN_DIR}")
    endif()
    list(GET _ggml_cpu_candidates 0 _ggml_cpu)
    add_library(stereo_ggml INTERFACE)
    target_link_libraries(stereo_ggml INTERFACE "${_ggml_base}" "${_ggml_loader}" "${_ggml_cpu}")
    set(STEREO_GGML_TARGET stereo_ggml)
endif()
