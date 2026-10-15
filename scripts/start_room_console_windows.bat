@echo off
setlocal EnableExtensions

rem Start the zero-dependency browser console for reb_main/reb_visualdata.
rem Optional settings before launch:
rem   set ROOM_CONSOLE_PORT=8765
rem   set ROOM_CONSOLE_BIND=127.0.0.1
rem   set PYTHON_EXE=C:\path\to\python.exe
rem Default 127.0.0.1 only allows this Windows machine to open the page.
rem To allow another device on the LAN to open it, run before this script:
rem   set ROOM_CONSOLE_BIND=0.0.0.0
rem Then open http://WINDOWS-LAN-IP:8765/vision_room_console.html
rem and allow the selected port through Windows Firewall when prompted.
rem This HTTP server only serves the local HTML file. The browser connects
rem directly to the configured WebSocket rooms without a backend proxy.

set "ROOT=%~dp0.."
set "WEB_ROOT=%ROOT%\web"
if "%ROOM_CONSOLE_PORT%"=="" set "ROOM_CONSOLE_PORT=8765"
if "%ROOM_CONSOLE_BIND%"=="" set "ROOM_CONSOLE_BIND=127.0.0.1"

if not exist "%WEB_ROOT%\vision_room_console.html" (
  echo [ERROR] Missing web\vision_room_console.html
  exit /b 1
)

set "PYTHON_CMD="
set "PYTHON_ARGS="

if exist "%ROOT%\.venv\Scripts\python.exe" (
  set "PYTHON_CMD=%ROOT%\.venv\Scripts\python.exe"
)

if "%PYTHON_CMD%"=="" if not "%PYTHON_EXE%"=="" (
  if exist "%PYTHON_EXE%" set "PYTHON_CMD=%PYTHON_EXE%"
)

if "%PYTHON_CMD%"=="" (
  where py >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_CMD=py"
    set "PYTHON_ARGS=-3"
  )
)

if "%PYTHON_CMD%"=="" (
  where python >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=python"
)

if "%PYTHON_CMD%"=="" (
  where python3 >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=python3"
)

if "%PYTHON_CMD%"=="" (
  echo [ERROR] Python 3 was not found.
  echo [INFO] You can still open web\vision_room_console.html directly with a browser.
  exit /b 1
)

"%PYTHON_CMD%" %PYTHON_ARGS% -c "import sys; raise SystemExit(0 if sys.version_info.major == 3 else 1)" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] The selected interpreter is not Python 3.
  exit /b 1
)

set "CONSOLE_URL=http://%ROOM_CONSOLE_BIND%:%ROOM_CONSOLE_PORT%/vision_room_console.html"
echo ============================================================
echo [ROOM_CONSOLE] url=%CONSOLE_URL%
echo [ROOM_CONSOLE] web_root=%WEB_ROOT%
echo [ROOM_CONSOLE] Press Ctrl+C to stop the local file server.
echo ============================================================

start "" "%CONSOLE_URL%"
"%PYTHON_CMD%" %PYTHON_ARGS% -m http.server %ROOM_CONSOLE_PORT% --bind "%ROOM_CONSOLE_BIND%" --directory "%WEB_ROOT%"
