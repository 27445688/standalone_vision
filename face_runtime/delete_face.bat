@echo off
setlocal

rem Interactively delete one person from the face library and rebuild the
rem index. Deletion requires typing YES at the confirmation prompt.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
set /p FACE_NAME=Enter person name to delete:
if "%FACE_NAME%"=="" exit /b 1
echo.
echo This will delete "%FACE_NAME%" and retrain the face library.
set /p CONFIRM=Type YES to confirm:
if /I not "%CONFIRM%"=="YES" (
    echo Cancelled.
    pause
    exit /b 0
)
"%PYTHON%" main.py --delete "%FACE_NAME%" %*
pause
