@echo off
setlocal EnableExtensions

set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if exist "%ROOT%\deployment\vision_server.env.bat" call "%ROOT%\deployment\vision_server.env.bat"
if "%LIVEKIT_URL%"=="" set "LIVEKIT_URL=ws://192.168.1.13:7880"
if "%LIVEKIT_ROOM%"=="" set "LIVEKIT_ROOM=robot-test"
if "%LIVEKIT_SOURCE_IDENTITY%"=="" set "LIVEKIT_SOURCE_IDENTITY=camera-a"
if "%LIVEKIT_TRACK_NAME%"=="" set "LIVEKIT_TRACK_NAME=native-source"
if "%ROOM_OUTPUT_URL%"=="" set "ROOM_OUTPUT_URL=ws://192.168.1.47:8090/robot/room/reb_visualdata"
if "%ROOM_COMMAND_URL%"=="" set "ROOM_COMMAND_URL=ws://192.168.1.47:8090/robot/room/reb_main"

if not exist "%PYTHON%" (
  echo [ERROR] Shared Windows environment is missing. Run scripts\setup_windows.bat unified attention.
  exit /b 1
)
"%PYTHON%" -c "from livekit import api,rtc" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] LiveKit packages are missing. Run scripts\setup_windows.bat unified attention.
  exit /b 1
)

set "EXTRA_ARGS="
if "%HEADLESS%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --headless"
if "%DISABLE_GESTURE%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --disable-gesture"
if "%DISABLE_OPEN_VOCAB%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --disable-open-vocab"

"%PYTHON%" "%ROOT%\unified_runtime\main.py" ^
  --config "%ROOT%\unified_runtime\config.json" ^
  --livekit-url "%LIVEKIT_URL%" ^
  --livekit-room "%LIVEKIT_ROOM%" ^
  --livekit-source-identity "%LIVEKIT_SOURCE_IDENTITY%" ^
  --livekit-track-name "%LIVEKIT_TRACK_NAME%" ^
  --livekit-receiver-identity "%LIVEKIT_RECEIVER_IDENTITY%" ^
  --room-output-url "%ROOM_OUTPUT_URL%" ^
  --room-command-url "%ROOM_COMMAND_URL%" ^
  %EXTRA_ARGS%
