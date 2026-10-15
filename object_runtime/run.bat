@echo off
setlocal

rem Run Object runtime main.py directly and forward all command-line arguments.
rem Examples: run.bat --dry-run --headless  or  run.bat --target cup
rem Persistent settings are in object_runtime\config.json; COCO classes are in
rem object_runtime\datasets\coco80.json.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" main.py %*
pause
