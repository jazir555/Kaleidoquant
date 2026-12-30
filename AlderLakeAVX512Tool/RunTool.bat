@echo off
rem Alder Lake AVX-512 Tool launcher (GUI). CLI:  py avx512_tool.py doctor
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py "%~dp0avx512_tool.py" gui
) else (
  python "%~dp0avx512_tool.py" gui
)
if errorlevel 1 pause
