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

echo [2.5/3] Verifying pinned Starlette version (^>= 1.11.2)...
.venv_app\Scripts\python.exe -c "import importlib.metadata, sys; v = importlib.metadata.version('starlette'); parts = tuple(int(x) for x in v.split('.')[:3]); sys.exit(0 if parts >= (1, 11, 2) else 1)"
if errorlevel 1 (
    echo [ERROR] starlette version in .venv_app is below the pinned 1.11.2 required by gradio==6.26.0.
    echo [ERROR] Recreate .venv_app or run: .venv_app\Scripts\python.exe -m pip install starlette==1.11.2
    exit /b 1
)

echo [3/3] Launching ATS Score Prediction at http://127.0.0.1:7860/
.venv_app\Scripts\python.exe build\hf_space\app.py
