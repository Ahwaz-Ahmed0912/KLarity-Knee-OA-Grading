@echo off
REM Double-click to start the KLarity dashboard (uses the project .venv)
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python dashboard\server.py
pause
