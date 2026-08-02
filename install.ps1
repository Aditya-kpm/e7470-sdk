# install.ps1 — E7470 Hardware-Aware SDK System Installer
# Dell Latitude E7470 / Intel Core i5-6300U
#
# Run once to install the SDK system-wide:
#   powershell -ExecutionPolicy Bypass -File install.ps1
#
# After install, any new project can use the SDK via:
#   CMake:          find_package(E7470SDK REQUIRED)
#   Visual Studio:  Import props\E7470SDK.props
#   Manual:         Use %E7470_SDK_ROOT% env var

$ErrorActionPreference = "Stop"
$SDK_SOURCE = $PSScriptRoot
$SDK_INSTALL = "C:\E7470SDK"

Write-Host ""
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "  E7470 Hardware-Aware SDK v1.0.0 - System Installer" -ForegroundColor Cyan
Write-Host "  Dell Latitude E7470 / i5-6300U Skylake-U" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Source:  $SDK_SOURCE" -ForegroundColor Gray
Write-Host "Install: $SDK_INSTALL" -ForegroundColor Gray
Write-Host ""

# ================================================================
# STEP 1 — Create directory structure
# ================================================================
Write-Host "[1/6] Creating SDK directories..." -ForegroundColor Yellow
$dirs = @(
    "$SDK_INSTALL\include",
    "$SDK_INSTALL\lib",
    "$SDK_INSTALL\cmake",
    "$SDK_INSTALL\props",
    "$SDK_INSTALL\doc"
)
foreach ($d in $dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
        Write-Host "      Created: $d" -ForegroundColor Gray
    } else {
        Write-Host "      Exists:  $d" -ForegroundColor DarkGray
    }
}

# ================================================================
# STEP 2 — Copy headers
# ================================================================
Write-Host "[2/6] Installing headers to $SDK_INSTALL\include..." -ForegroundColor Yellow
$headers = @(
    "e7470.h",
    "e7470_power.h",
    "e7470_alloc.h",
    "e7470_simd.h",
    "e7470_thread.h",
    "e7470_sycl.hpp"
)
foreach ($h in $headers) {
    $src  = Join-Path "$SDK_SOURCE\include" $h
    $dest = Join-Path "$SDK_INSTALL\include" $h
    if (-not (Test-Path $src)) {
        Write-Host "      MISSING: $src" -ForegroundColor Red
        Write-Host "      Run build_all.bat first." -ForegroundColor Red
        exit 1
    }
    Copy-Item $src $dest -Force
    Write-Host "      $h" -ForegroundColor Gray
}

# ================================================================
# STEP 3 — Copy compiled libraries (Release + Debug)
# ================================================================
Write-Host "[3/6] Installing compiled libraries..." -ForegroundColor Yellow

$release_lib = "$SDK_SOURCE\build_release\e7470_cpu.lib"
$debug_lib   = "$SDK_SOURCE\build_debug\e7470_cpud.lib"

if (-not (Test-Path $release_lib)) {
    Write-Host "      ERROR: $release_lib not found." -ForegroundColor Red
    Write-Host "      Run build_all.bat first." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $debug_lib)) {
    Write-Host "      ERROR: $debug_lib not found." -ForegroundColor Red
    Write-Host "      Run build_all.bat first." -ForegroundColor Red
    exit 1
}

Copy-Item $release_lib "$SDK_INSTALL\lib\e7470_cpu.lib"  -Force
Write-Host "      e7470_cpu.lib  (Release, /O2 /arch:AVX2)" -ForegroundColor Gray
Copy-Item $debug_lib   "$SDK_INSTALL\lib\e7470_cpud.lib" -Force
Write-Host "      e7470_cpud.lib (Debug,   /Od /arch:AVX2 /RTC1)" -ForegroundColor Gray

# ================================================================
# STEP 4 — Copy CMake package config
# ================================================================
Write-Host "[4/6] Installing CMake package config..." -ForegroundColor Yellow
Copy-Item "$SDK_SOURCE\cmake\E7470SDKConfig.cmake"        "$SDK_INSTALL\cmake\" -Force
Copy-Item "$SDK_SOURCE\cmake\E7470SDKConfigVersion.cmake" "$SDK_INSTALL\cmake\" -Force
Write-Host "      E7470SDKConfig.cmake" -ForegroundColor Gray
Write-Host "      E7470SDKConfigVersion.cmake" -ForegroundColor Gray

# Register the SDK with CMake's Windows package registry so
# find_package(E7470SDK) works WITHOUT setting CMAKE_PREFIX_PATH.
# CMake checks: HKCU\Software\Kitware\CMake\Packages\<PackageName>
$reg_key = "HKCU:\Software\Kitware\CMake\Packages\E7470SDK"
if (-not (Test-Path $reg_key)) {
    New-Item -Path $reg_key -Force | Out-Null
}
Set-ItemProperty -Path $reg_key -Name "E7470SDK_1_0_0" -Value "$SDK_INSTALL\cmake" -Type String
Write-Host "      CMake registry: $reg_key" -ForegroundColor Gray
Write-Host "      -> find_package(E7470SDK REQUIRED) now works globally" -ForegroundColor Green

# ================================================================
# STEP 5 — Copy Visual Studio property sheet
# ================================================================
Write-Host "[5/6] Installing Visual Studio property sheet..." -ForegroundColor Yellow
Copy-Item "$SDK_SOURCE\props\E7470SDK.props" "$SDK_INSTALL\props\" -Force
Write-Host "      E7470SDK.props" -ForegroundColor Gray
Write-Host "      -> Import in VS via: View > Property Manager > Add Existing Property Sheet" -ForegroundColor Green

# Copy README
Copy-Item "$SDK_SOURCE\README.md" "$SDK_INSTALL\doc\README.md" -Force

# ================================================================
# STEP 6 — Set environment variables (User scope, no admin needed)
# ================================================================
Write-Host "[6/6] Setting environment variables (User scope)..." -ForegroundColor Yellow

# E7470_SDK_ROOT — the primary discovery variable
[System.Environment]::SetEnvironmentVariable(
    "E7470_SDK_ROOT", $SDK_INSTALL,
    [System.EnvironmentVariableTarget]::User)
Write-Host "      E7470_SDK_ROOT = $SDK_INSTALL" -ForegroundColor Green

# CMAKE_PREFIX_PATH — used by CMake to search for packages
# Append C:\E7470SDK to existing value (don't overwrite other SDKs)
$existing_cmake_path = [System.Environment]::GetEnvironmentVariable(
    "CMAKE_PREFIX_PATH", [System.EnvironmentVariableTarget]::User)
if ($existing_cmake_path -notlike "*E7470SDK*") {
    $new_cmake_path = if ($existing_cmake_path) {
        "$SDK_INSTALL;$existing_cmake_path"
    } else {
        $SDK_INSTALL
    }
    [System.Environment]::SetEnvironmentVariable(
        "CMAKE_PREFIX_PATH", $new_cmake_path,
        [System.EnvironmentVariableTarget]::User)
    Write-Host "      CMAKE_PREFIX_PATH += $SDK_INSTALL" -ForegroundColor Green
} else {
    Write-Host "      CMAKE_PREFIX_PATH already contains E7470SDK" -ForegroundColor DarkGray
}

# Also set for the CURRENT PowerShell session so it's immediately usable
$env:E7470_SDK_ROOT     = $SDK_INSTALL
$env:CMAKE_PREFIX_PATH  = "$SDK_INSTALL;$env:CMAKE_PREFIX_PATH"

# ================================================================
# DONE — Print usage summary
# ================================================================
Write-Host ""
Write-Host "=======================================================" -ForegroundColor Green
Write-Host "  INSTALL COMPLETE" -ForegroundColor Green
Write-Host "=======================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  SDK Root:  $SDK_INSTALL" -ForegroundColor White
Write-Host ""
Write-Host "  HOW TO USE IN NEW PROJECTS:" -ForegroundColor Cyan
Write-Host ""
Write-Host "  [CMake]" -ForegroundColor Yellow
Write-Host "    find_package(E7470SDK REQUIRED)" -ForegroundColor White
Write-Host "    target_link_libraries(my_app PRIVATE E7470SDK::cpu)" -ForegroundColor White
Write-Host "    # For iGPU/SYCL:"  -ForegroundColor Gray
Write-Host "    target_link_libraries(my_app PRIVATE E7470SDK::sycl)" -ForegroundColor White
Write-Host ""
Write-Host "  [Visual Studio]" -ForegroundColor Yellow
Write-Host "    View > Property Manager > Add Existing Property Sheet" -ForegroundColor White
Write-Host "    -> $SDK_INSTALL\props\E7470SDK.props" -ForegroundColor White
Write-Host ""
Write-Host "  [Manual / any compiler]" -ForegroundColor Yellow
Write-Host "    Include: %E7470_SDK_ROOT%\include" -ForegroundColor White
Write-Host "    Lib:     %E7470_SDK_ROOT%\lib\e7470_cpu.lib" -ForegroundColor White
Write-Host "    Flags:   /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang)" -ForegroundColor White
Write-Host ""
Write-Host "  [In C/C++ code]" -ForegroundColor Yellow
Write-Host "    #include `"e7470.h`"         // CPU rules (all apps)" -ForegroundColor White
Write-Host "    #include `"e7470_sycl.hpp`"  // iGPU rules (SYCL apps)" -ForegroundColor White
Write-Host ""
Write-Host "  Note: Restart Visual Studio / terminal for env vars to take effect." -ForegroundColor DarkYellow
Write-Host ""
