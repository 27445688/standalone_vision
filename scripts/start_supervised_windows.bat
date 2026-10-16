@echo off
setlocal EnableExtensions

rem Unattended production: a supervisor keeps the vision service (LiveKit stream,
rem no window) running and restarts it on exit or hang. Logs go to
rem runtime_state\<robot>\logs.
rem   start_supervised_windows.bat [robot]
rem   set WITH_CAMERA_SENDER=1         also run the camera sender on this PC

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ARGS="
if not "%~1"=="" set "ARGS=--robot %~1"
if "%WITH_CAMERA_SENDER%"=="1" set "ARGS=%ARGS% --with-camera"
"%PYTHON%" -m vision_service.ops.supervisor %ARGS%
