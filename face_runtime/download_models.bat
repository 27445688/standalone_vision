@echo off
setlocal EnableExtensions

rem Download or verify the Face backend selected in face_runtime\config.json.
rem Optional arguments are forwarded to download_models.py.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" download_models.py %*
if errorlevel 1 (
  echo.
  echo [ERROR] Selected Face backend download/check failed.
  echo Run scripts\setup_windows.bat face for the selected backend, then retry.
  pause
  exit /b 1
)
echo.
echo [OK] Selected Face backend model is ready.
pause
