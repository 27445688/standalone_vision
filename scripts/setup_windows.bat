@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Install the shared Windows algorithm environment (.venv).
rem Usage: setup_windows.bat [all] [unified] [face] [object] [attention]
rem Multiple profiles may be supplied. With no arguments, all are installed.
rem Optional override: set PYTHON_EXE=C:\path\to\python.exe before running.
rem Compatible interpreters are 64-bit Python 3.10, 3.11, or 3.12.

set "ROOT=%~dp0.."
cd /d "%ROOT%"

set "INSTALL_FACE=0"
set "INSTALL_OBJECT=0"
set "INSTALL_ATTENTION=0"
set "INSTALL_FULL=0"
set "INSTALL_LIVEKIT=0"

if "%~1"=="" (
  set "INSTALL_FACE=1"
  set "INSTALL_OBJECT=1"
  set "INSTALL_ATTENTION=1"
  set "INSTALL_FULL=1"
  set "INSTALL_LIVEKIT=1"
  goto :profiles_done
)

:parse_profiles
if "%~1"=="" goto :profiles_done
if /I "%~1"=="all" (
  set "INSTALL_FACE=1"
  set "INSTALL_OBJECT=1"
  set "INSTALL_ATTENTION=1"
  set "INSTALL_FULL=1"
  set "INSTALL_LIVEKIT=1"
) else if /I "%~1"=="unified" (
  set "INSTALL_FACE=1"
  set "INSTALL_OBJECT=1"
  set "INSTALL_LIVEKIT=1"
) else if /I "%~1"=="face" (
  set "INSTALL_FACE=1"
) else if /I "%~1"=="object" (
  set "INSTALL_OBJECT=1"
) else if /I "%~1"=="attention" (
  set "INSTALL_ATTENTION=1"
) else (
  echo [ERROR] Unknown setup profile: %~1
  echo Usage: %~nx0 [all] [unified] [face] [object] [attention]
  exit /b 2
)
shift
goto :parse_profiles

:profiles_done
set "VENV_PYTHON=.venv\Scripts\python.exe"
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

echo [SETUP] Using Python executable: "%PYTHON_CMD%" %PYTHON_ARGS%
"%PYTHON_CMD%" %PYTHON_ARGS% -c "import sys; print('[SETUP] Python ' + sys.version.split()[0] + ' at ' + sys.executable)"
if errorlevel 1 exit /b 1

set "FACE_MODEL_BACKEND=insightface"
if "%INSTALL_FACE%"=="1" (
  set "FACE_MODEL_BACKEND="
  for /f "usebackq delims=" %%V in (`""%PYTHON_CMD%" %PYTHON_ARGS% "%~dp0read_shared_config.py" model_backend --config "%ROOT%\face_runtime\config.json""`) do set "FACE_MODEL_BACKEND=%%V"
  if not "!FACE_MODEL_BACKEND!"=="insightface" if not "!FACE_MODEL_BACKEND!"=="opencv_sface" (
    echo [ERROR] face_runtime\config.json model_backend must be insightface or opencv_sface.
    exit /b 1
  )
  echo [SETUP] Selected Face backend: !FACE_MODEL_BACKEND!
)

if exist "%VENV_PYTHON%" (
  "%VENV_PYTHON%" -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
  if errorlevel 1 (
    echo [SETUP] Existing .venv is not usable Python 3.10-3.12 x64; recreating...
    rmdir /s /q ".venv"
  ) else (
    "%VENV_PYTHON%" -c "import sys; print('[SETUP] Existing venv Python ' + sys.version.split()[0] + ' at ' + sys.executable)"
  )
)

if not exist "%VENV_PYTHON%" (
  echo [SETUP] Creating Python virtual environment...
  "%PYTHON_CMD%" %PYTHON_ARGS% -m venv ".venv"
  if errorlevel 1 (
    echo [ERROR] Failed to create .venv.
    exit /b 1
  )
)

"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1

if "%INSTALL_OBJECT%"=="1" (
  echo [SETUP] Installing CUDA 12.6 PyTorch for Object inference...
  "%VENV_PYTHON%" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0+cu126 torchvision==0.28.0+cu126
  if errorlevel 1 exit /b 1
)

if "%INSTALL_FACE%"=="1" (
  rem CPU and GPU ONNX Runtime distributions install the same Python module.
  rem Remove both distribution records before reinstalling the pinned GPU build
  rem so stale CPU-owned files cannot shadow CUDAExecutionProvider. The SFace
  rem profile also needs ONNX Runtime for the EmotiEffLib expression model.
  "%VENV_PYTHON%" -m pip uninstall -y onnxruntime onnxruntime-gpu >nul 2>nul
)

if "%INSTALL_FULL%"=="1" (
  echo [SETUP] Installing all vision runtime packages...
  "%VENV_PYTHON%" -m pip install -r "requirements-windows.txt"
  if errorlevel 1 exit /b 1
) else (
  if "%INSTALL_FACE%"=="1" (
    echo [SETUP] Installing face runtime packages...
    if "%FACE_MODEL_BACKEND%"=="opencv_sface" (
      "%VENV_PYTHON%" -m pip install -r "face_runtime\requirements-opencv-sface.txt"
    ) else (
      "%VENV_PYTHON%" -m pip install -r "face_runtime\requirements.txt"
    )
    if errorlevel 1 exit /b 1
  )
  if "%INSTALL_OBJECT%"=="1" (
    echo [SETUP] Installing object runtime packages...
    "%VENV_PYTHON%" -m pip install -r "object_runtime\requirements.txt"
    if errorlevel 1 exit /b 1
  )
  if "%INSTALL_ATTENTION%"=="1" (
    echo [SETUP] Installing attention arbiter packages...
    "%VENV_PYTHON%" -m pip install -c "constraints-windows.txt" "websockets>=12,<16"
    if errorlevel 1 exit /b 1
  )
  if "%INSTALL_LIVEKIT%"=="1" (
    echo [SETUP] Installing LiveKit video transport packages...
    "%VENV_PYTHON%" -m pip install -c "constraints-windows.txt" "livekit>=1.1,<2" "livekit-api>=1.2,<2"
    if errorlevel 1 exit /b 1
  )
)

if "%INSTALL_FACE%"=="1" (
  "%VENV_PYTHON%" -c "import cv2, websockets, mediapipe, onnxruntime; assert hasattr(cv2, 'FaceDetectorYN_create') and hasattr(cv2, 'FaceRecognizerSF_create')"
  if errorlevel 1 (
    echo [ERROR] Face package verification failed after installation.
    exit /b 1
  )
  if "%FACE_MODEL_BACKEND%"=="insightface" (
    "%VENV_PYTHON%" -c "import insightface, onnxruntime; p=onnxruntime.get_available_providers(); print('[SETUP] ONNX Runtime providers: ' + ','.join(p)); raise SystemExit(0 if 'CUDAExecutionProvider' in p else 1)"
    if errorlevel 1 (
      echo [ERROR] onnxruntime-gpu installed without CUDAExecutionProvider.
      exit /b 1
    )
  )
)

if "%INSTALL_OBJECT%"=="1" (
  "%VENV_PYTHON%" -c "import cv2, websockets, ultralytics, mediapipe, clip, torch; print('[SETUP] PyTorch ' + torch.__version__ + ' CUDA=' + str(torch.cuda.is_available())); raise SystemExit(0 if torch.cuda.is_available() else 1)"
  if errorlevel 1 (
    echo [ERROR] Object package verification failed after installation.
    exit /b 1
  )
)

if "%INSTALL_ATTENTION%"=="1" (
  "%VENV_PYTHON%" -c "import websockets"
  if errorlevel 1 (
    echo [ERROR] Attention package verification failed after installation.
    exit /b 1
  )
)

if "%INSTALL_LIVEKIT%"=="1" (
  "%VENV_PYTHON%" -c "from livekit import api, rtc"
  if errorlevel 1 (
    echo [ERROR] LiveKit package verification failed after installation.
    exit /b 1
  )
)

echo.
echo [OK] Requested Windows runtime packages were installed and verified.
exit /b 0
