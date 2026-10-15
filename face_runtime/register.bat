@echo off
setlocal

rem Interactive local face registration. Prompts for a person name and forwards
rem any additional arguments to main.py. The Face stream must be online.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
set /p FACE_NAME=Enter person name:
if "%FACE_NAME%"=="" exit /b 1
"%PYTHON%" main.py --register "%FACE_NAME%" %*
pause
