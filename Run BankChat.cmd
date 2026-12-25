@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    uv sync --locked || goto failed
)
".venv\Scripts\python.exe" scripts\local_chat.py
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
