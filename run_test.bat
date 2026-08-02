@echo off
REM Test that the SDK works from a completely separate directory
REM using ONLY the E7470_SDK_ROOT environment variable — no hardcoded paths.
setlocal

call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" >nul 2>&1

set SDK=%E7470_SDK_ROOT%
if "%SDK%"=="" (
    echo ERROR: E7470_SDK_ROOT is not set. Run install.ps1 first and restart this terminal.
    exit /b 1
)

echo === E7470 SDK Smoke Test ===
echo SDK root: %SDK%
echo.

echo Compiling sdk_test.c using %%E7470_SDK_ROOT%%...
cl /O2 /arch:AVX2 /nologo ^
   /I "%SDK%\include" ^
   sdk_test.c ^
   "%SDK%\lib\e7470_cpu.lib" ^
   /Fe:sdk_test.exe /link /subsystem:console

if %errorlevel% neq 0 (
    echo COMPILE FAILED
    exit /b 1
)

echo.
echo Running sdk_test.exe...
echo ----------------------------------------
sdk_test.exe
echo ----------------------------------------
echo.
if %errorlevel% equ 0 (
    echo TEST PASSED - SDK is correctly installed and callable system-wide.
) else (
    echo TEST FAILED - exit code %errorlevel%
)
endlocal
