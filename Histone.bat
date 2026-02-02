@echo off
REM Histone Archiver - GUI Launcher
REM CUDA DLLs are now registered in Python directly

echo Starting Histone Archiver...

REM Run the GUI (CUDA paths are registered in Python via os.add_dll_directory)
cd /d "%~dp0"
start "" venv\Scripts\pythonw src\gui\main_window.py
