# E7470SDKConfig.cmake
# CMake package configuration for the E7470 Hardware-Aware SDK
#
# Usage in any CMakeLists.txt:
#   find_package(E7470SDK REQUIRED)
#   target_link_libraries(my_app PRIVATE E7470SDK::cpu)
#
# This file is auto-located by CMake via:
#   - The E7470_SDK_ROOT environment variable
#   - The Windows registry key written by install.ps1
#   - Or CMAKE_PREFIX_PATH pointing to C:\E7470SDK

cmake_minimum_required(VERSION 3.18)

# Determine install root from this file's location
get_filename_component(E7470SDK_CMAKE_DIR "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)
get_filename_component(E7470SDK_ROOT      "${E7470SDK_CMAKE_DIR}/.."   ABSOLUTE)

set(E7470SDK_INCLUDE_DIR "${E7470SDK_ROOT}/include")
set(E7470SDK_LIB_DIR     "${E7470SDK_ROOT}/lib")
set(E7470SDK_VERSION     "1.0.0")

# Validate the install looks intact
if(NOT EXISTS "${E7470SDK_INCLUDE_DIR}/e7470.h")
    message(FATAL_ERROR
        "E7470SDK: Cannot find e7470.h in ${E7470SDK_INCLUDE_DIR}.\n"
        "Re-run install.ps1 to reinstall the SDK.")
endif()

# ---- Imported target: E7470SDK::cpu (Release + Debug configs) ---- #
if(NOT TARGET E7470SDK::cpu)
    add_library(E7470SDK::cpu STATIC IMPORTED GLOBAL)

    set_target_properties(E7470SDK::cpu PROPERTIES
        # Public include directory — propagated to any target that links this
        INTERFACE_INCLUDE_DIRECTORIES "${E7470SDK_INCLUDE_DIR}"

        # Release configuration
        IMPORTED_LOCATION_RELEASE    "${E7470SDK_LIB_DIR}/e7470_cpu.lib"
        IMPORTED_LOCATION            "${E7470SDK_LIB_DIR}/e7470_cpu.lib"

        # Debug configuration
        IMPORTED_LOCATION_DEBUG      "${E7470SDK_LIB_DIR}/e7470_cpud.lib"

        # Required compile flags for AVX2 + FMA on Skylake-U
        INTERFACE_COMPILE_OPTIONS
            "$<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2>"
            "$<$<C_COMPILER_ID:MSVC>:/arch:AVX2>"
            "$<$<CXX_COMPILER_ID:Clang>:-mavx2;-mfma>"
            "$<$<C_COMPILER_ID:Clang>:-mavx2;-mfma>"

        # Preprocessor flag so code can check SDK presence
        INTERFACE_COMPILE_DEFINITIONS "E7470_SDK_AVAILABLE=1"
    )

    # Windows system libraries needed by e7470_thread.c
    set_property(TARGET E7470SDK::cpu APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES kernel32 user32)
endif()

# ---- SYCL target (optional — only if DPC++ 2021.2.1 is present) -- #
set(E7470SDK_DPCPP_ROOT
    "C:/Program Files (x86)/Intel/oneAPI/compiler/2021.2.1/windows")

if(EXISTS "${E7470SDK_DPCPP_ROOT}/bin/dpcpp.exe"
   AND NOT TARGET E7470SDK::sycl)

    add_library(E7470SDK::sycl INTERFACE IMPORTED GLOBAL)

    set_target_properties(E7470SDK::sycl PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES
            "${E7470SDK_INCLUDE_DIR};${E7470SDK_DPCPP_ROOT}/include;${E7470SDK_DPCPP_ROOT}/include/sycl"
        INTERFACE_LINK_DIRECTORIES
            "${E7470SDK_DPCPP_ROOT}/lib"
        INTERFACE_LINK_LIBRARIES
            "$<IF:$<CONFIG:Debug>,sycld,sycl>;OpenCL;E7470SDK::cpu"
        INTERFACE_COMPILE_OPTIONS
            "/std:c++17;-fsycl;-fsycl-targets=spir64"
        INTERFACE_COMPILE_DEFINITIONS
            "E7470_SDK_AVAILABLE=1;E7470_SYCL_AVAILABLE=1"
    )
    set(E7470SDK_SYCL_FOUND TRUE)
else()
    set(E7470SDK_SYCL_FOUND FALSE)
endif()

# ---- Status report ----------------------------------------- #
if(NOT E7470SDK_FIND_QUIETLY)
    message(STATUS "Found E7470SDK ${E7470SDK_VERSION} at ${E7470SDK_ROOT}")
    message(STATUS "  E7470SDK::cpu  → ${E7470SDK_LIB_DIR}/e7470_cpu.lib")
    if(E7470SDK_SYCL_FOUND)
        message(STATUS "  E7470SDK::sycl → DPC++ 2021.2.1 (iGPU support enabled)")
    else()
        message(STATUS "  E7470SDK::sycl → NOT available (DPC++ not found)")
    endif()
endif()

set(E7470SDK_FOUND TRUE)
