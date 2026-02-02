@echo off
REM Histone Archiver - GPU Test Runner
REM This sets up the CUDA environment and runs the GPU test

echo ============================================
echo    HISTONE ARCHIVER - GPU TEST
echo    Compression is in its genes!
echo ============================================
echo.

REM Set CUDA paths
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\nvvm\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\libnvvp;%PATH%"

REM Run the GPU test
cd /d "%~dp0"
call venv\Scripts\python gpu_test.py

echo.
echo ============================================
pause
