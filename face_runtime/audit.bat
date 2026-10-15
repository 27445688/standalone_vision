@echo off
setlocal

rem Audit the configured face library and print consistency information.
rem Additional command-line arguments are forwarded to main.py.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" main.py --audit %*
pause
