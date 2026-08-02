@echo off
REM Build BOTH Release and Debug static libraries for system-wide install
setlocal

call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul 2>&1

if not exist build_release mkdir build_release
if not exist build_debug   mkdir build_debug

echo === Building RELEASE (e7470_cpu.lib) ===
cl /O2 /arch:AVX2 /W3 /nologo /DNDEBUG /I include ^
   src\e7470_alloc.c src\e7470_thread.c ^
   /c /Fo:build_release\
if %errorlevel% neq 0 (echo FAILED: Release compile && exit /b 1)

lib /nologo /OUT:build_release\e7470_cpu.lib ^
    build_release\e7470_alloc.obj ^
    build_release\e7470_thread.obj
if %errorlevel% neq 0 (echo FAILED: Release lib && exit /b 1)
echo     OK: build_release\e7470_cpu.lib

echo === Building DEBUG (e7470_cpud.lib) ===
cl /Od /arch:AVX2 /W3 /nologo /D_DEBUG /Zi /RTC1 /I include ^
   src\e7470_alloc.c src\e7470_thread.c ^
   /c /Fo:build_debug\
if %errorlevel% neq 0 (echo FAILED: Debug compile && exit /b 1)

lib /nologo /OUT:build_debug\e7470_cpud.lib ^
    build_debug\e7470_alloc.obj ^
    build_debug\e7470_thread.obj
if %errorlevel% neq 0 (echo FAILED: Debug lib && exit /b 1)
echo     OK: build_debug\e7470_cpud.lib

echo.
echo === BOTH LIBS BUILT ===
endlocal
