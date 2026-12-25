@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "GRADIO_ANALYTICS_ENABLED=False"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_XET=1"
".venv-local\Scripts\python.exe" -u -m bankchat_ai.app.local %*
