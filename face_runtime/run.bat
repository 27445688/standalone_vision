@echo off
setlocal

rem Run Face runtime main.py directly and forward all command-line arguments.
rem Examples: run.bat --self-test  or  run.bat --headless
rem Select the backend and configure Face preview/parameters in config.json.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" main.py %*
pause
