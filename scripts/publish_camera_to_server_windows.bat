@echo off
setlocal EnableExtensions

rem Shared command construction lives in camera_launch.py for all launch modes.
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv-camera\Scripts\python.exe"
if not exist "%ROOT%\deployment\vision_server.env.bat" exit /b 1
if not exist "%ROOT%\deployment\windows_camera_sender.env.bat" exit /b 1
call "%ROOT%\deployment\vision_server.env.bat"
call "%ROOT%\deployment\windows_camera_sender.env.bat"

rem The read-only check uses any available runtime interpreter and never sets up.
if /I "%~1"=="--check" (
  if not exist "%PYTHON%" set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
  goto :run
)
if not "%~1"=="" if /I not "%~1"=="list" if /I not "%~1"=="test" if /I not "%~1"=="once" (
  echo Usage: %~nx0 [list^|test^|once^|--check]
  exit /b 2
)
call :ensure_python
if errorlevel 1 exit /b 1

:run
if not exist "%PYTHON%" (
  echo [ERROR] Camera or runtime Python is missing. Run the setup scripts first.
  exit /b 1
)
"%PYTHON%" "%~dp0camera_launch.py" %*
set "PUBLISH_EXIT=%ERRORLEVEL%"
if /I "%~1"=="list" pause
if /I "%~1"=="test" pause
exit /b %PUBLISH_EXIT%

:ensure_python
if not exist "%PYTHON%" (
  call "%~dp0setup_camera_windows.bat"
  if errorlevel 1 exit /b 1
)
"%PYTHON%" -c "import cv2,struct,sys; from livekit import api,rtc; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
if errorlevel 1 (
  call "%~dp0setup_camera_windows.bat"
  if errorlevel 1 exit /b 1
)
exit /b 0
