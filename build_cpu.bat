@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" >nul 2>&1

if not exist build_test mkdir build_test

echo === Compiling e7470_alloc.c ===
cl /O2 /arch:AVX2 /W3 /nologo /I include src\e7470_alloc.c /c /Fo:build_test\e7470_alloc.obj
if %errorlevel% neq 0 (echo FAILED: e7470_alloc.c && exit /b 1)

echo === Compiling e7470_thread.c ===
cl /O2 /arch:AVX2 /W3 /nologo /I include src\e7470_thread.c /c /Fo:build_test\e7470_thread.obj
if %errorlevel% neq 0 (echo FAILED: e7470_thread.c && exit /b 1)

echo === Linking static library ===
lib /nologo /OUT:build_test\e7470_cpu.lib build_test\e7470_alloc.obj build_test\e7470_thread.obj
if %errorlevel% neq 0 (echo FAILED: lib && exit /b 1)

echo.
echo === BUILD SUCCESS: build_test\e7470_cpu.lib ===
