@echo off
setlocal EnableExtensions

rem Metadata check plus model initialization. Model initialization can train
rem missing indexes/download weights; use check_runtime_environment.py alone
rem for a strictly read-only environment inspection.

set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
set "SERVER_CONFIG=%ROOT%\deployment\vision_server.env.bat"

if not exist "%SERVER_CONFIG%" (
  echo [ERROR] Missing %SERVER_CONFIG%
  exit /b 1
)
call "%SERVER_CONFIG%"
if not exist "%ROOT%\deployment\windows_camera_sender.env.bat" exit /b 1
call "%ROOT%\deployment\windows_camera_sender.env.bat"

if not "%ENABLE_CAMERA_PUBLISHER%"=="0" if not "%ENABLE_CAMERA_PUBLISHER%"=="1" goto :invalid_flags
if not "%ENABLE_UNIFIED%"=="0" if not "%ENABLE_UNIFIED%"=="1" goto :invalid_flags
if not "%ENABLE_VISUAL_LLM%"=="0" if not "%ENABLE_VISUAL_LLM%"=="1" goto :invalid_flags
if not "%DISABLE_GESTURE%"=="0" if not "%DISABLE_GESTURE%"=="1" goto :invalid_flags
if not "%DISABLE_OPEN_VOCAB%"=="0" if not "%DISABLE_OPEN_VOCAB%"=="1" goto :invalid_flags

if not exist "%PYTHON%" (
  echo [ERROR] Shared runtime environment is missing.
  echo Run scripts\setup_windows.bat unified attention first.
  exit /b 1
)
"%PYTHON%" -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] .venv must use Python 3.10-3.12 x64.
  exit /b 1
)
if "%ENABLE_UNIFIED%%ENABLE_VISUAL_LLM%"=="00" goto :skip_livekit_runtime_check
  "%PYTHON%" -c "import cv2,websockets; from livekit import api,rtc" >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Shared LiveKit runtime packages are missing. Run scripts\setup_windows.bat unified attention.
    exit /b 1
  )
:skip_livekit_runtime_check

set "ENABLE_ATTENTION="
for /f "usebackq delims=" %%V in (`""%PYTHON%" "%~dp0read_shared_config.py" enabled --config "%ROOT%\attention_runtime\config.json" --boolean"`) do set "ENABLE_ATTENTION=%%V"
if not "%ENABLE_ATTENTION%"=="0" if not "%ENABLE_ATTENTION%"=="1" (
  echo [ERROR] attention_runtime\config.json enabled must be true or false.
  exit /b 2
)

echo [CONFIG] publisher=%ENABLE_CAMERA_PUBLISHER% unified=%ENABLE_UNIFIED% visualllm=%ENABLE_VISUAL_LLM% attention=%ENABLE_ATTENTION% gesture_disabled=%DISABLE_GESTURE% open_vocab_disabled=%DISABLE_OPEN_VOCAB%
echo [CONFIG] livekit=%LIVEKIT_URL% room=%LIVEKIT_ROOM% source=%LIVEKIT_SOURCE_IDENTITY%/%LIVEKIT_TRACK_NAME%
echo [CONFIG] publisher resolution comes from deployment\windows_camera_sender.env.bat

"%PYTHON%" -m compileall -q "%ROOT%\common" "%ROOT%\unified_runtime"
if errorlevel 1 (
  echo [FAILED] Python source compilation.
  exit /b 1
)

if "%ENABLE_UNIFIED%"=="1" "%PYTHON%" "%~dp0check_runtime_environment.py" --profile unified --warn-only
if "%ENABLE_ATTENTION%"=="1" "%PYTHON%" "%~dp0check_runtime_environment.py" --profile attention --warn-only
if "%ENABLE_CAMERA_PUBLISHER%"=="1" (
  "%PYTHON%" "%~dp0camera_launch.py" --check
  if errorlevel 1 exit /b 1
  if exist "%ROOT%\.venv-camera\Scripts\python.exe" "%ROOT%\.venv-camera\Scripts\python.exe" "%~dp0check_runtime_environment.py" --profile camera --warn-only
)

set "CHECK_ARGS=--check-models"
if "%DISABLE_GESTURE%"=="1" set "CHECK_ARGS=%CHECK_ARGS% --disable-gesture"
if "%DISABLE_OPEN_VOCAB%"=="1" set "CHECK_ARGS=%CHECK_ARGS% --disable-open-vocab"
if "%ENABLE_UNIFIED%"=="1" (
  echo [CHECK] Initializing Unified engines; optional lazy models are not exercised...
  "%PYTHON%" "%ROOT%\unified_runtime\main.py" --config "%ROOT%\unified_runtime\config.json" %CHECK_ARGS%
  if errorlevel 1 (
    echo [FAILED] Unified runtime model preflight.
    exit /b 1
  )
)

if "%ENABLE_VISUAL_LLM%"=="1" (
  echo [CHECK] Validating MiniCPM visual description runtime...
  "%PYTHON%" "%ROOT%\visual_llm_runtime\main.py" --config "%ROOT%\visual_llm_runtime\config.json" --check
  if errorlevel 1 exit /b 1
)

if "%ENABLE_ATTENTION%"=="1" (
  echo [CHECK] Validating Attention configuration...
  "%PYTHON%" "%ROOT%\common\attention_gaze_arbiter.py" --config "%ROOT%\attention_runtime\config.json" --check-config
  if errorlevel 1 exit /b 1
)

if "%ENABLE_CAMERA_PUBLISHER%"=="1" if not exist "%ROOT%\.venv-camera\Scripts\python.exe" (
  echo [WARN] Camera publisher environment is missing; the one-click launcher will create it on first start.
)

echo [OK] Single-camera production preflight passed.
exit /b 0

:invalid_flags
echo [ERROR] ENABLE_CAMERA_PUBLISHER, ENABLE_UNIFIED, ENABLE_VISUAL_LLM, DISABLE_GESTURE and DISABLE_OPEN_VOCAB must be 0 or 1.
exit /b 2
