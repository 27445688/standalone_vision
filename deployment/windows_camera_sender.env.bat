@echo off

rem ============================================================
rem LiveKit Windows camera sender configuration
rem ============================================================
rem FFmpeg/DirectShow negotiates the camera's native MJPEG mode, then sender.py
rem decodes only the newest JPEG to RGB24 for LiveKit. Requested camera values
rem are not fabricated; the sender logs capture and publish rates.

if "%CAMERA_INDEX%"=="" set "CAMERA_INDEX=0"
if "%VISION_CAMERA_INDEX%"=="" set "VISION_CAMERA_INDEX=%CAMERA_INDEX%"
if "%VISION_CAMERA_NAME%"=="" set "VISION_CAMERA_NAME="

if "%WIDTH%"=="" set "WIDTH=1920"
if "%HEIGHT%"=="" set "HEIGHT=1080"
if "%FPS%"=="" set "FPS=30"
if "%VISION_WIDTH%"=="" set "VISION_WIDTH=%WIDTH%"
if "%VISION_HEIGHT%"=="" set "VISION_HEIGHT=%HEIGHT%"
if "%VISION_FPS%"=="" set "VISION_FPS=%FPS%"

rem FFmpeg explicitly negotiates the camera's native MJPEG mode. LiveKit still
rem receives decoded RGB24 frames; FFmpeg replaces only the camera capture path.
if "%CAPTURE_MODE%"=="" set "CAPTURE_MODE=ffmpeg_mjpeg"
if "%VISION_CAPTURE_MODE%"=="" set "VISION_CAPTURE_MODE=%CAPTURE_MODE%"
if "%FFMPEG_EXE%"=="" set "FFMPEG_EXE=ffmpeg"
if "%FFMPEG_RTBUFSIZE%"=="" set "FFMPEG_RTBUFSIZE=8M"

if "%LIVEKIT_MAX_BITRATE%"=="" set "LIVEKIT_MAX_BITRATE=20"
if "%LIVEKIT_SENDER_PREVIEW%"=="" set "LIVEKIT_SENDER_PREVIEW=0"
if "%RECONNECT_DELAY_S%"=="" set "RECONNECT_DELAY_S=2"
