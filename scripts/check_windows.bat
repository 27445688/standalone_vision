@echo off
setlocal EnableExtensions

rem Check config, model files, model loading and LM Studio. Opens no camera and
rem publishes nothing. Optional first argument: robot id from config\deployment.json.

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Run scripts\setup_windows.bat first.
  exit /b 1
)
set "ROBOT_ARGS="
if not "%~1"=="" set "ROBOT_ARGS=--robot %~1"

"%PYTHON%" -m vision_service.ops.download_models || exit /b 1
"%PYTHON%" -m vision_service --check %ROBOT_ARGS% || exit /b 1
where ffmpeg >nul 2>nul || echo [WARN] ffmpeg not on PATH; set camera.ffmpeg_exe in config\deployment.json for the camera sender.
echo [OK] Checks passed.
