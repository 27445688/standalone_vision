@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Create .venv and install packages.
rem   setup_windows.bat            vision service + camera sender (default)
rem   setup_windows.bat camera     camera sender only (machine with the camera)
rem   setup_windows.bat insightface also install the optional InsightFace backend
rem Optional: set PYTHON_EXE=C:\path\to\python.exe (64-bit Python 3.10-3.12).

set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PROFILE=%~1"
if "%PROFILE%"=="" set "PROFILE=vision"
if /I not "%PROFILE%"=="vision" if /I not "%PROFILE%"=="camera" if /I not "%PROFILE%"=="insightface" (
  echo [ERROR] Usage: %~nx0 [vision^|camera^|insightface]
  exit /b 2
)

set "CHECK=import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)"
set "PYTHON_CMD="
set "PYTHON_ARGS="
if not "%PYTHON_EXE%"=="" (
  "%PYTHON_EXE%" -c "%CHECK%" >nul 2>nul && set "PYTHON_CMD=%PYTHON_EXE%"
)
for %%V in (3.12 3.11 3.10) do (
  if "!PYTHON_CMD!"=="" (
    py -%%V -c "%CHECK%" >nul 2>nul && (set "PYTHON_CMD=py" & set "PYTHON_ARGS=-%%V")
  )
)
if "%PYTHON_CMD%"=="" (
  python -c "%CHECK%" >nul 2>nul && set "PYTHON_CMD=python"
)
if "%PYTHON_CMD%"=="" (
  echo [ERROR] No 64-bit Python 3.10-3.12 found. Install one or set PYTHON_EXE.
  exit /b 1
)

set "VENV_PYTHON=.venv\Scripts\python.exe"
if exist "%VENV_PYTHON%" (
  "%VENV_PYTHON%" -c "%CHECK%" >nul 2>nul || (echo [SETUP] Recreating unusable .venv & rmdir /s /q .venv)
)
if not exist "%VENV_PYTHON%" (
  echo [SETUP] Creating .venv with %PYTHON_CMD% %PYTHON_ARGS%
  "%PYTHON_CMD%" %PYTHON_ARGS% -m venv .venv || exit /b 1
)
"%VENV_PYTHON%" -m pip install --upgrade pip || exit /b 1

if /I "%PROFILE%"=="camera" (
  "%VENV_PYTHON%" -m pip install -r requirements-camera.txt || exit /b 1
  "%VENV_PYTHON%" -c "import cv2, numpy; from livekit import api, rtc" || exit /b 1
  echo [OK] Camera sender packages installed.
  exit /b 0
)

echo [SETUP] Installing CUDA 12.6 PyTorch...
"%VENV_PYTHON%" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0+cu126 torchvision==0.28.0+cu126 || exit /b 1
rem CPU and GPU ONNX Runtime share one module; remove both before the pinned GPU build.
"%VENV_PYTHON%" -m pip uninstall -y onnxruntime onnxruntime-gpu >nul 2>nul
"%VENV_PYTHON%" -m pip install -r requirements.txt || exit /b 1
if /I "%PROFILE%"=="insightface" (
  "%VENV_PYTHON%" -m pip install -r requirements-insightface.txt || exit /b 1
)
"%VENV_PYTHON%" -c "import cv2, websockets, mediapipe, onnxruntime, ultralytics, lap, torch; from livekit import api, rtc; assert hasattr(cv2, 'FaceDetectorYN_create'); print('[SETUP] torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'ORT', onnxruntime.get_available_providers())" || exit /b 1
echo [SETUP] Downloading missing model files...
"%VENV_PYTHON%" -m vision_service.ops.download_models --download
if errorlevel 1 (
  echo [WARN] Some model files could not be downloaded. Copy them into models\ and run:
  echo     .venv\Scripts\python.exe -m vision_service.ops.download_models
)
echo [OK] Vision packages installed.
exit /b 0
