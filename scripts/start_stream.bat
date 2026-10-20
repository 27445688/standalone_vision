@echo off
setlocal EnableExtensions

rem Production: no local camera. Subscribe to the robot's camera stream on LiveKit
rem (livekit.* and robots.<id>.camera_identity in config\deployment.json), process
rem it and publish to that robot's Room. A preview window shows a waiting screen
rem until the video arrives, then the processed picture; q/Esc or Ctrl+C to stop.
rem   start_stream.bat [robot]         robot id from config\deployment.json
rem   set PREVIEW=0                    run without the window

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ROBOT_ARGS="
if not "%~1"=="" set "ROBOT_ARGS=--robot %~1"
set "VIEW=--preview"
if "%PREVIEW%"=="0" set "VIEW=--headless"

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
"%PYTHON%" -m vision_service %ROBOT_ARGS% --source livekit %VIEW%
