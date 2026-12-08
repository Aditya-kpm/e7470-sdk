cmake_minimum_required(VERSION 3.18)
project(e7470-sdk VERSION 1.0.0 LANGUAGES C CXX)

# ================================================================
# E7470 Hardware-Aware SDK — CMakeLists.txt
# Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
#
# Compiler requirements:
#   CPU-only (C):     MSVC 2019+ or ICX (Intel DPC++ 2021.2.1)
#   SYCL / iGPU:     DPC++ from C:\Program Files (x86)\Intel\oneAPI\
#                    compiler\2021.2.1\windows\bin\dpcpp.exe
#
# NO MKL DEPENDENCY. All compute is hand-coded AVX2 / SYCL.
#
# Build:
#   -- CPU-only library (always built):
#      cmake -B build -G "NMake Makefiles"
#      cmake --build build
#
#   -- With SYCL/iGPU support:
#      cmake -B build -G "NMake Makefiles" -DE7470_SYCL=ON
#      cmake --build build
#
#   -- Debug build (sentinel checks, affinity diagnostics):
#      cmake -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Debug
#      cmake --build build
# ================================================================

# ---- Build type defaults ----------------------------------- #
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type: Debug or Release" FORCE)
endif()

message(STATUS "E7470 SDK build type: ${CMAKE_BUILD_TYPE}")

# ---- SYCL / iGPU option ----------------------------------- #
option(E7470_SYCL "Build the SYCL iGPU scheduler (requires DPC++ 2021.2.1)" OFF)

# ================================================================
# PART 1 — CPU-Only Static Library: e7470_cpu
# Compiled with MSVC or ICX. Always built.
# ================================================================

set(E7470_CPU_SOURCES
    src/e7470_alloc.c
    src/e7470_thread.c
)

set(E7470_HEADERS
    include/e7470.h
    include/e7470_power.h
    include/e7470_alloc.h
    include/e7470_simd.h
    include/e7470_thread.h
)

add_library(e7470_cpu STATIC ${E7470_CPU_SOURCES} ${E7470_HEADERS})

target_include_directories(e7470_cpu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# ---- Compiler flags: AVX2 + FMA + OpenMP (Rules 4-9, 19) --- #
if(MSVC)
    target_compile_options(e7470_cpu PRIVATE
        $<$<NOT:$<CONFIG:Debug>>:/O2> # maximum speed for Release/RelWithDebInfo
        $<$<CONFIG:Debug>:/Od>         # compatible with /RTC1 in Debug
        /arch:AVX2      # enable AVX2 + FMA (Rule 4: _mm256_fmadd_ps available)
        /openmp         # flat OpenMP (Rule 19)
        /W3             # reasonable warnings
        /wd4996         # silence deprecated C runtime warnings
    )
    # Release: no debug info, no NDEBUG override
    target_compile_definitions(e7470_cpu PRIVATE
        $<$<CONFIG:Release>:NDEBUG>
        $<$<CONFIG:Debug>:_DEBUG>
    )
else()
    # ICX or Clang-cl (from oneAPI DPC++ 2021.2.1)
    target_compile_options(e7470_cpu PRIVATE
        -O2
        -mavx2          # AVX2
        -mfma           # FMA (Rule 4)
        -fopenmp        # flat OpenMP (Rule 19)
        -Wall
    )
    target_compile_definitions(e7470_cpu PRIVATE
        $<$<CONFIG:Release>:NDEBUG>
    )
endif()

# Link user32 and kernel32 for Win32 thread affinity APIs (Rule 20)
target_link_libraries(e7470_cpu PUBLIC kernel32 user32)

# ================================================================
# PART 2 — SYCL Library: e7470_sycl (optional, DPC++ required)
# ================================================================

if(E7470_SYCL)
    # Locate DPC++ installation
    set(DPCPP_ROOT
        "C:/Program Files (x86)/Intel/oneAPI/compiler/2021.2.1/windows"
        CACHE PATH "Root of the DPC++ 2021.2.1 Windows installation")

    set(DPCPP_BIN     "${DPCPP_ROOT}/bin/dpcpp.exe")
    set(DPCPP_INCLUDE "${DPCPP_ROOT}/include")
    set(DPCPP_LIB     "${DPCPP_ROOT}/lib")

    if(NOT EXISTS "${DPCPP_BIN}")
        message(FATAL_ERROR
            "DPC++ not found at ${DPCPP_BIN}.\n"
            "Set -DE7470_SYCL=OFF to build CPU-only, or set DPCPP_ROOT "
            "to the correct oneAPI compiler 2021.2.1 path.")
    endif()

    message(STATUS "DPC++ found: ${DPCPP_BIN}")

    # The SYCL SDK header is header-only (e7470_sycl.hpp).
    # Create an INTERFACE library that exposes the header and links sycl.lib.
    add_library(e7470_sycl INTERFACE)

    target_include_directories(e7470_sycl INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        "${DPCPP_INCLUDE}"
        "${DPCPP_INCLUDE}/sycl"
    )

    target_link_directories(e7470_sycl INTERFACE
        "${DPCPP_LIB}"
    )

    # Link sycl.lib (release) or sycld.lib (debug)
    target_link_libraries(e7470_sycl INTERFACE
        $<IF:$<CONFIG:Debug>,sycld,sycl>
        OpenCL
    )

    # DPC++ requires /std:c++17 and -fsycl flag
    # These must be set on any target that #includes e7470_sycl.hpp
    target_compile_options(e7470_sycl INTERFACE
        /std:c++17
        -fsycl
        -fsycl-targets=spir64   # HD 520 uses OpenCL SPIR-V backend
    )

    # Tell consumers that SYCL is available
    target_compile_definitions(e7470_sycl INTERFACE E7470_SYCL_AVAILABLE=1)

    message(STATUS "E7470 SYCL library configured (HD Graphics 520, SYCL 1.2.1)")
else()
    message(STATUS "E7470 SYCL disabled (CPU-only build). "
                   "Use -DE7470_SYCL=ON to enable iGPU support.")
endif()

# ================================================================
# PART 3 — Install Rules
# ================================================================

include(GNUInstallDirs)

install(TARGETS e7470_cpu
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${E7470_HEADERS}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/e7470
)

if(E7470_SYCL)
    install(FILES include/e7470_sycl.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/e7470
    )
endif()

# ================================================================
# PART 4 — Status Summary
# ================================================================

message(STATUS "")
message(STATUS "=== E7470 SDK v${PROJECT_VERSION} ===")
message(STATUS "  Build type:  ${CMAKE_BUILD_TYPE}")
message(STATUS "  SYCL/iGPU:  ${E7470_SYCL}")
message(STATUS "  Compiler:   ${CMAKE_C_COMPILER_ID}")
message(STATUS "  AVX2 + FMA: YES (i5-6300U Skylake-U)")
message(STATUS "  No MKL:     YES (hand-coded Skylake-tuned paths)")
message(STATUS "=========================")
message(STATUS "")
