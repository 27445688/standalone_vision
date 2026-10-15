@echo off
setlocal EnableExtensions

rem Unattended mode: one supervisor keeps the vision service (and the camera
rem sender unless ENABLE_CAMERA=0) running; logs go to runtime_state\logs.
rem   start_supervised_windows.bat [robot]

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ARGS="
if not "%~1"=="" set "ARGS=--robot %~1"
if not "%ENABLE_CAMERA%"=="0" set "ARGS=%ARGS% --with-camera"
"%PYTHON%" -m vision_service.ops.supervisor %ARGS%
