@echo off
setlocal

rem Start only the cloud visual decision runtime (Attention/Gaze Arbiter).
rem Room URLs come from deployment\vision_server.env.bat. The process exits
rem without publishing when attention_runtime\config.json enabled is false.

set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if exist "%ROOT%\deployment\vision_server.env.bat" call "%ROOT%\deployment\vision_server.env.bat"
if "%ROOM_COMMAND_URL%"=="" set "ROOM_COMMAND_URL=ws://192.168.1.47:8090/robot/room/reb_main"
if "%ROOM_OUTPUT_URL%"=="" set "ROOM_OUTPUT_URL=ws://192.168.1.47:8090/robot/room/reb_visualdata"

if not exist "%PYTHON%" (
  echo [ERROR] Windows virtual environment not found.
  echo Run scripts\setup_windows.bat attention first.
  exit /b 1
)
"%PYTHON%" -c "import struct,sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Windows virtual environment must use Python 3.10-3.12 x64.
  echo Run scripts\setup_windows.bat attention to rebuild it.
  exit /b 1
)

set "ENABLE_ATTENTION="
for /f "usebackq delims=" %%V in (`""%PYTHON%" "%~dp0read_shared_config.py" enabled --config "%ROOT%\attention_runtime\config.json" --boolean"`) do set "ENABLE_ATTENTION=%%V"
if "%ENABLE_ATTENTION%"=="0" (
  echo [ATTENTION] cloud visual decision is disabled in attention_runtime\config.json; Face/Object perception remains available and no vision.execution decision will be published.
  exit /b 0
)
if not "%ENABLE_ATTENTION%"=="1" (
  echo [ERROR] attention_runtime\config.json enabled must be true or false.
  exit /b 2
)

echo [ATTENTION] command=%ROOM_COMMAND_URL%
echo [ATTENTION] perception=%ROOM_OUTPUT_URL%
echo [ATTENTION] cloud_decision=%ROOM_OUTPUT_URL%
echo [ATTENTION] vision.execution is a visual decision result for downstream consumers, not a servo command.
"%PYTHON%" "%ROOT%\common\attention_gaze_arbiter.py" ^
  --config "%ROOT%\attention_runtime\config.json" ^
  --command-url "%ROOM_COMMAND_URL%" ^
  --perception-url "%ROOM_OUTPUT_URL%" ^
  --output-url "%ROOM_OUTPUT_URL%"
