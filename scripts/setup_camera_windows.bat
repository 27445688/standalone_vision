@echo off
setlocal EnableExtensions

rem Install the lightweight Windows camera publisher environment
rem (.venv-camera). It installs OpenCV and LiveKit sender dependencies.
rem Optional override: set PYTHON_EXE=C:\path\to\python.exe before running.
rem Compatible interpreters are 64-bit Python 3.10, 3.11, or 3.12.

set "ROOT=%~dp0.."
cd /d "%ROOT%"

set "VENV_PYTHON=.venv-camera\Scripts\python.exe"
set "PYTHON_CMD="
set "PYTHON_ARGS="

if not "%PYTHON_EXE%"=="" (
  "%PYTHON_EXE%" -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=%PYTHON_EXE%"
)

if "%PYTHON_CMD%"=="" (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3.12 -c "import struct,sys; raise SystemExit(0 if struct.calcsize('P') == 8 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PYTHON_CMD=py"
      set "PYTHON_ARGS=-3.12"
    )
  )
)

if "%PYTHON_CMD%"=="" (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3.11 -c "import struct,sys; raise SystemExit(0 if struct.calcsize('P') == 8 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PYTHON_CMD=py"
      set "PYTHON_ARGS=-3.11"
    )
  )
)

if "%PYTHON_CMD%"=="" (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3.10 -c "import struct,sys; raise SystemExit(0 if struct.calcsize('P') == 8 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PYTHON_CMD=py"
      set "PYTHON_ARGS=-3.10"
    )
  )
)

if "%PYTHON_CMD%"=="" (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
  )
)

if "%PYTHON_CMD%"=="" (
  where python3 >nul 2>nul
  if not errorlevel 1 (
    python3 -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python3"
  )
)

if "%PYTHON_CMD%"=="" (
  echo [ERROR] No usable 64-bit Python 3.10-3.12 interpreter was found.
  echo Install Python 3.10, 3.11, or 3.12 x64, or set PYTHON_EXE to its python.exe.
  exit /b 1
)

echo [SETUP_CAMERA] Using Python executable: "%PYTHON_CMD%" %PYTHON_ARGS%
"%PYTHON_CMD%" %PYTHON_ARGS% -c "import sys; print('[SETUP_CAMERA] Python ' + sys.version.split()[0] + ' at ' + sys.executable)"
if errorlevel 1 exit /b 1

if exist "%VENV_PYTHON%" (
  "%VENV_PYTHON%" -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
  if errorlevel 1 (
    echo [SETUP_CAMERA] Existing .venv-camera is not usable Python 3.10-3.12 x64; recreating...
    rmdir /s /q ".venv-camera"
  ) else (
    "%VENV_PYTHON%" -c "import sys; print('[SETUP_CAMERA] Existing venv Python ' + sys.version.split()[0] + ' at ' + sys.executable)"
  )
)

if not exist "%VENV_PYTHON%" (
  echo [SETUP_CAMERA] Creating lightweight camera virtual environment...
  "%PYTHON_CMD%" %PYTHON_ARGS% -m venv ".venv-camera"
  if errorlevel 1 (
    echo [ERROR] Failed to create .venv-camera.
    exit /b 1
  )
)

echo [SETUP_CAMERA] Installing camera sender packages...
"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%VENV_PYTHON%" -m pip install -r "requirements-camera.txt"
if errorlevel 1 exit /b 1

"%VENV_PYTHON%" -c "import cv2; from livekit import api, rtc"
if errorlevel 1 (
  echo [ERROR] Camera sender package verification failed.
  exit /b 1
)

echo.
echo [OK] Camera sender environment was installed and verified.
exit /b 0
