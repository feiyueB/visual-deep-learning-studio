@echo off
setlocal
cd /d "%~dp0"
"runtime\python.exe" -B -X utf8 "launch.py" %*
if errorlevel 1 (
    echo Please see README.txt for troubleshooting.
    pause
    exit /b 1
)
