@echo off
setlocal EnableExtensions

rem Stop every vision service on this PC: dev, stream and supervised modes, including
rem the supervisor that would otherwise restart it.
rem   stop_windows.bat        vision services only
rem   stop_windows.bat all    also the camera sender

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ARGS="
if /I "%~1"=="all" set "ARGS=--all"
"%PYTHON%" -m vision_service.ops.stop %ARGS%
