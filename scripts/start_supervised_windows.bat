@echo off
setlocal EnableExtensions
set "ROOT=%~dp0.."
if not exist "%ROOT%\deployment\vision_server.env.bat" exit /b 1
if not exist "%ROOT%\deployment\windows_camera_sender.env.bat" exit /b 1
call "%ROOT%\deployment\vision_server.env.bat"
call "%ROOT%\deployment\windows_camera_sender.env.bat"
"%ROOT%\.venv\Scripts\python.exe" -u "%~dp0supervise_vision.py" %*
