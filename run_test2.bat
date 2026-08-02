@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" >nul 2>&1
echo Compiling with system-installed E7470SDK...
cl /O2 /arch:AVX2 /nologo /I C:\E7470SDK\include sdk_test.c C:\E7470SDK\lib\e7470_cpu.lib /Fe:sdk_test.exe
if %errorlevel% neq 0 exit /b 1
echo.
echo Running sdk_test.exe:
echo ----------------------------------------
sdk_test.exe
echo ----------------------------------------
echo TEST result: %errorlevel%
