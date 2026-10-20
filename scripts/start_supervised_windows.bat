@echo off
setlocal EnableExtensions

rem Unattended production: a supervisor keeps the vision service (LiveKit stream)
rem running and restarts it on exit or hang. Logs go to runtime_state\<robot>\logs;
rem this console prints status changes (e.g. no video yet). A preview window shows
rem a waiting screen until the video arrives; closing it (q/Esc) stops everything.
rem   start_supervised_windows.bat [robot]
rem   set WITH_CAMERA_SENDER=1         also run the camera sender on this PC
rem   set PREVIEW=0                    no window (headless machines)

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
if not "%PREVIEW%"=="0" set "ARGS=%ARGS% --preview"
"%PYTHON%" -m vision_service.ops.supervisor %ARGS%
