@echo off
setlocal EnableExtensions

rem Development: read THIS PC's camera directly (no LiveKit, no camera sender) and
rem open a preview window; press q or Esc in the window to stop.
rem   start_camera_dev.bat [robot]     robot id from config\deployment.json
rem Results are still published to that robot's Room. Camera index, resolution
rem and fps come from "camera" in config\deployment.json.

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ROBOT_ARGS="
if not "%~1"=="" set "ROBOT_ARGS=--robot %~1"

"%PYTHON%" -m vision_service.ops.download_models --download
if errorlevel 1 (
  echo [ERROR] Model files are missing; copy them into models\ or check the network.
  exit /b 1
)
"%PYTHON%" -m vision_service --check %ROBOT_ARGS%
if errorlevel 1 (
  echo [ERROR] Check failed; nothing started.
  exit /b 1
)
"%PYTHON%" -m vision_service %ROBOT_ARGS% --source camera --preview
