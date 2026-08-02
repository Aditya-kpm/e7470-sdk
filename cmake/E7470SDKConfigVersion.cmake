# E7470SDKConfigVersion.cmake
# CMake version compatibility file for the E7470 Hardware-Aware SDK

set(PACKAGE_VERSION "1.0.0")

# Version compatibility check
if(PACKAGE_FIND_VERSION VERSION_GREATER PACKAGE_VERSION)
    set(PACKAGE_VERSION_COMPATIBLE FALSE)
else()
    set(PACKAGE_VERSION_COMPATIBLE TRUE)
    if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)
        set(PACKAGE_VERSION_EXACT TRUE)
    endif()
endif()
