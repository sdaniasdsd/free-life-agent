@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -X utf8 -m pfc_agent --demo --web
:fail
pause
