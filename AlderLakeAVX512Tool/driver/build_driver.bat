@echo off
rem Build AldAvx512Drv.sys with VS2022 BuildTools + WDK 10.0.26100.0 (direct cl/link, no .vcxproj).
setlocal
set VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools
set WDK=C:\Program Files (x86)\Windows Kits\10
set WDKVER=10.0.26100.0
call "%VS%\VC\Auxiliary\Build\vcvars64.bat"
if %errorlevel% neq 0 goto :eof
cd /d "%~dp0"
cl /nologo /c /kernel /W4 /Zl /GS /Zc:wchar_t- /D_AMD64_ /D_WIN64 ^
  /I"%WDK%\Include\%WDKVER%\km" /I"%WDK%\Include\%WDKVER%\shared" ^
  AldAvx512Drv.c /Fo AldAvx512Drv.obj
if %errorlevel% neq 0 goto :eof
ml64 /nologo /c /Fo zmm_probe.obj zmm_probe.asm
if %errorlevel% neq 0 goto :eof
link /nologo /DRIVER /NODEFAULTLIB /ENTRY:DriverEntry /SUBSYSTEM:NATIVE /MACHINE:X64 ^
  /LIBPATH:"%WDK%\Lib\%WDKVER%\km\x64" ^
  /OUT:AldAvx512Drv.sys AldAvx512Drv.obj zmm_probe.obj ntoskrnl.lib hal.lib BufferOverflowFastFailK.lib
if %errorlevel% neq 0 goto :eof
echo BUILT: AldAvx512Drv.sys
signtool verify /v /kp AldAvx512Drv.sys 2>nul || echo (unsigned as expected; run Sign-And-Install.ps1 elevated)
