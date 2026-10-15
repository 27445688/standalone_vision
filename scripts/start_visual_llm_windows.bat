@echo off
setlocal EnableExtensions

set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if exist "%ROOT%\deployment\vision_server.env.bat" call "%ROOT%\deployment\vision_server.env.bat"
if "%LIVEKIT_URL%"=="" set "LIVEKIT_URL=ws://192.168.1.13:7880"
if "%ROOM_VISUAL_LLM_URL%"=="" set "ROOM_VISUAL_LLM_URL=ws://192.168.1.47:8090/robot/room/reb_visualllm"

if not exist "%PYTHON%" (
  echo [ERROR] Shared Windows environment is missing. Run scripts\setup_windows.bat unified attention.
  exit /b 1
)
"%PYTHON%" -c "import cv2,websockets; from livekit import api,rtc" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Visual LLM dependencies are missing. Run scripts\setup_windows.bat unified attention.
  exit /b 1
)

"%PYTHON%" -u "%ROOT%\visual_llm_runtime\main.py" ^
  --config "%ROOT%\visual_llm_runtime\config.json" ^
  --livekit-url "%LIVEKIT_URL%" ^
  --room-output-url "%ROOM_VISUAL_LLM_URL%"
