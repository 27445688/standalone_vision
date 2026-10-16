@echo off
setlocal EnableExtensions

rem Development: read THIS PC's camera directly (no LiveKit, no camera sender) and
rem open a preview window; press q or Esc in the window to stop.
rem   start_camera_dev.bat [robot]     robot id from config\deployment.json
rem Results are still published to that robot's Room. The camera index comes from
rem "camera.device_index" in config\deployment.json; resolution defaults to
rem 1280x720 at 30 fps here. Override before running, e.g.:
rem   set CAMERA_WIDTH=1920 & set CAMERA_HEIGHT=1080 & set CAMERA_FPS=30

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ROBOT_ARGS="
if not "%~1"=="" set "ROBOT_ARGS=--robot %~1"
if "%CAMERA_WIDTH%"=="" set "CAMERA_WIDTH=1280"
if "%CAMERA_HEIGHT%"=="" set "CAMERA_HEIGHT=720"
if "%CAMERA_FPS%"=="" set "CAMERA_FPS=30"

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
echo [START] local camera %CAMERA_WIDTH%x%CAMERA_HEIGHT%@%CAMERA_FPS%
"%PYTHON%" -m vision_service %ROBOT_ARGS% --source camera --preview --width %CAMERA_WIDTH% --height %CAMERA_HEIGHT% --fps %CAMERA_FPS%
