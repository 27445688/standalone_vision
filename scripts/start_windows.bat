@echo off
setlocal EnableExtensions

rem Start the camera sender and the vision service in two windows.
rem   start_windows.bat [robot]        robot id from config\deployment.json (default: its "robot")
rem   set ENABLE_CAMERA=0              when another machine publishes the camera
rem All addresses, rooms and ports come from config\deployment.json.

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ROBOT_ARGS="
if not "%~1"=="" set "ROBOT_ARGS=--robot %~1"
if "%ENABLE_CAMERA%"=="" set "ENABLE_CAMERA=1"

"%PYTHON%" -m vision_service --check %ROBOT_ARGS%
if errorlevel 1 (
  echo [ERROR] Check failed; nothing started.
  exit /b 1
)
if "%ENABLE_CAMERA%"=="1" start "Camera Sender" /D "%ROOT%" cmd /k ""%PYTHON%" -m camera_sender %ROBOT_ARGS%"
start "Vision Service" /D "%ROOT%" cmd /k ""%PYTHON%" -m vision_service %ROBOT_ARGS%"
echo [STARTED] camera=%ENABLE_CAMERA% vision=1
