@echo off
setlocal EnableExtensions

rem Start the local camera sender using the shared LiveKit configuration.
call "%~dp0publish_camera_to_server_windows.bat" %*
exit /b %ERRORLEVEL%
