@echo off
setlocal
cd /d "%~dp0"
"runtime\python.exe" -B -X utf8 "enable_cuda.py"
if errorlevel 1 (
    echo CUDA setup failed. See README.txt.
    pause
    exit /b 1
)
pause
