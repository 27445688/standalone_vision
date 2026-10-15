@echo off
setlocal EnableExtensions

rem One-click local closed loop:
rem camera 0 -> LiveKit sender -> robot-test/camera-a/native-source -> Unified.
rem Face/Object/Gesture results and commands still use the 8090 room server.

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
  echo [SETUP] Shared runtime environment is missing.
  call "%~dp0setup_windows.bat" unified attention
  if errorlevel 1 exit /b 1
)
"%PYTHON%" -c "from livekit import api,rtc" >nul 2>nul
if errorlevel 1 (
  echo [SETUP] LiveKit runtime packages are missing.
  call "%~dp0setup_windows.bat" unified attention
  if errorlevel 1 exit /b 1
)

set "ENABLE_ATTENTION="
for /f "usebackq delims=" %%V in (`""%PYTHON%" "%~dp0read_shared_config.py" enabled --config "%ROOT%\attention_runtime\config.json" --boolean"`) do set "ENABLE_ATTENTION=%%V"
if not "%ENABLE_ATTENTION%"=="0" if not "%ENABLE_ATTENTION%"=="1" (
  echo [ERROR] attention_runtime\config.json enabled must be true or false.
  exit /b 2
)

if "%ENABLE_CAMERA_PUBLISHER%"=="1" (
  "%PYTHON%" "%~dp0camera_launch.py" --check
  if errorlevel 1 exit /b 1
)

set "CHECK_ARGS=--check-models"
if "%DISABLE_GESTURE%"=="1" set "CHECK_ARGS=%CHECK_ARGS% --disable-gesture"
if "%DISABLE_OPEN_VOCAB%"=="1" set "CHECK_ARGS=%CHECK_ARGS% --disable-open-vocab"
if "%ENABLE_UNIFIED%"=="1" (
  echo [CHECK] Loading Unified Face/Object/Gesture engines...
  "%PYTHON%" "%ROOT%\unified_runtime\main.py" --config "%ROOT%\unified_runtime\config.json" %CHECK_ARGS%
  if errorlevel 1 (
    echo [ERROR] Unified model preflight failed.
    exit /b 1
  )
)
if "%ENABLE_VISUAL_LLM%"=="1" (
  echo [CHECK] Validating MiniCPM visual description runtime...
  "%PYTHON%" "%ROOT%\visual_llm_runtime\main.py" --config "%ROOT%\visual_llm_runtime\config.json" --check
  if errorlevel 1 (
    echo [ERROR] Visual LLM preflight failed. Ensure LM Studio and minicpm-v-4.6 are loaded.
    exit /b 1
  )
)
if "%ENABLE_ATTENTION%"=="1" (
  "%PYTHON%" "%ROOT%\common\attention_gaze_arbiter.py" --config "%ROOT%\attention_runtime\config.json" --check-config
  if errorlevel 1 exit /b 1
)

echo [READY] livekit=%LIVEKIT_URL% room=%LIVEKIT_ROOM% source=%LIVEKIT_SOURCE_IDENTITY%/%LIVEKIT_TRACK_NAME%
echo [READY] mode=local-camera-publish-and-unified-subscribe
echo [READY] publisher_resolution is configured in deployment\windows_camera_sender.env.bat
echo [READY] runtime=unified face+object+gesture preview=single
echo [READY] output=%ROOM_OUTPUT_URL% command=%ROOM_COMMAND_URL% attention=%ENABLE_ATTENTION%
echo [READY] visualllm=%ROOM_VISUAL_LLM_URL% enabled=%ENABLE_VISUAL_LLM%

if "%ENABLE_CAMERA_PUBLISHER%"=="1" start "LiveKit Camera Publisher" cmd /k call "%~dp0publish_reb_vision_ws_windows.bat"
if "%ENABLE_UNIFIED%"=="1" start "Unified Vision Runtime" cmd /k call "%~dp0start_unified_windows.bat"
if "%ENABLE_VISUAL_LLM%"=="1" start "Visual LLM Runtime" cmd /k call "%~dp0start_visual_llm_windows.bat"
if "%ENABLE_ATTENTION%"=="1" start "Vision Attention Arbiter" cmd /k call "%~dp0start_attention_windows.bat"
echo [LAUNCHED] Production vision windows opened.
exit /b 0

:invalid_flags
echo [ERROR] ENABLE_CAMERA_PUBLISHER, ENABLE_UNIFIED, ENABLE_VISUAL_LLM, DISABLE_GESTURE and DISABLE_OPEN_VOCAB must be 0 or 1.
exit /b 2
