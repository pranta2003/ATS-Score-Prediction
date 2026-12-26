@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0\.."

if not exist "build\hf_space\app.py" (
    echo [1/3] Building HF Space bundle...
    python scripts\build_space.py
    if errorlevel 1 exit /b 1
)

if not exist ".venv_app\Scripts\python.exe" (
    echo [2/3] Creating .venv_app and installing runtime dependencies...
    python -m venv .venv_app
    if errorlevel 1 exit /b 1
    .venv_app\Scripts\python.exe -m pip install --upgrade pip
    .venv_app\Scripts\python.exe -m pip install -r build\hf_space\requirements-space.txt
    if errorlevel 1 exit /b 1
)

echo [3/3] Launching ATS Score Prediction at http://127.0.0.1:7860/
.venv_app\Scripts\python.exe build\hf_space\app.py
