@echo off
setlocal
cd /d "%~dp0\.."
git config core.hooksPath .githooks
if errorlevel 1 (
    echo [ERROR] Failed to configure core.hooksPath=.githooks
    exit /b 1
)
echo [OK] Configured git core.hooksPath=.githooks
git config --get core.hooksPath
