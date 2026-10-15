@echo off

rem ============================================================
rem Windows vision runtime configuration
rem ============================================================
rem Unified Face/Object/Gesture runtime reads one LiveKit video track.
rem Values set in the current CMD take priority over these defaults.
rem Camera capture/encoding settings are configured separately in:
rem   deployment\windows_camera_sender.env.bat
rem The single preview is configured in unified_runtime\config.json.
rem Cloud visual decision ownership and policy are
rem configured in attention_runtime\config.json. avoidance.json contains only
rem Face/Object avoidance thresholds.

rem The WebSocket room server remains responsible only for commands/results.
rem LiveKit signaling and media use an independent URL and must not change the
rem 8090 command/output address.
if "%ROOM_SERVER_HOST%"=="" if not "%SERVER_HOST%"=="" set "ROOM_SERVER_HOST=%SERVER_HOST%"
if "%ROOM_SERVER_WS_PORT%"=="" if not "%ROOM_WS_PORT%"=="" set "ROOM_SERVER_WS_PORT=%ROOM_WS_PORT%"
if "%ROOM_SERVER_HOST%"=="" set "ROOM_SERVER_HOST=192.168.1.47"
if "%ROOM_SERVER_WS_PORT%"=="" set "ROOM_SERVER_WS_PORT=8090"
if "%LIVEKIT_URL%"=="" set "LIVEKIT_URL=ws://192.168.1.13:7880"
if "%LIVEKIT_ROOM%"=="" set "LIVEKIT_ROOM=robot-test"
if "%LIVEKIT_SOURCE_IDENTITY%"=="" set "LIVEKIT_SOURCE_IDENTITY=camera-a"
if "%LIVEKIT_TRACK_NAME%"=="" set "LIVEKIT_TRACK_NAME=native-source"
if "%LIVEKIT_RECEIVER_IDENTITY%"=="" set "LIVEKIT_RECEIVER_IDENTITY="
if "%LIVEKIT_API_KEY%"=="" set "LIVEKIT_API_KEY=devkey"
if "%LIVEKIT_API_SECRET%"=="" set "LIVEKIT_API_SECRET=secret"
rem reb_main carries ASR/vision.command. reb_visualdata always carries raw
rem vision.perception and, when enabled, the single cloud visual decision
rem result named vision.execution. vision.execution is not a servo command;
rem downstream embedded software still maps the decision to device actions.
if "%ROOM_COMMAND_PATH%"=="" set "ROOM_COMMAND_PATH=reb_main"
if "%ROOM_OUTPUT_PATH%"=="" set "ROOM_OUTPUT_PATH=reb_visualdata"
if "%ROOM_VISUAL_LLM_PATH%"=="" set "ROOM_VISUAL_LLM_PATH=reb_visualllm"
if "%ROOM_COMMAND_URL%"=="" set "ROOM_COMMAND_URL=ws://%ROOM_SERVER_HOST%:%ROOM_SERVER_WS_PORT%/robot/room/%ROOM_COMMAND_PATH%"
if "%ROOM_OUTPUT_URL%"=="" set "ROOM_OUTPUT_URL=ws://%ROOM_SERVER_HOST%:%ROOM_SERVER_WS_PORT%/robot/room/%ROOM_OUTPUT_PATH%"
if "%ROOM_VISUAL_LLM_URL%"=="" set "ROOM_VISUAL_LLM_URL=ws://%ROOM_SERVER_HOST%:%ROOM_SERVER_WS_PORT%/robot/room/%ROOM_VISUAL_LLM_PATH%"
rem Runtime switches: one publisher + one unified runtime + optional Attention.
if "%ENABLE_CAMERA_PUBLISHER%"=="" set "ENABLE_CAMERA_PUBLISHER=1"
if "%ENABLE_UNIFIED%"=="" set "ENABLE_UNIFIED=1"
if "%ENABLE_VISUAL_LLM%"=="" set "ENABLE_VISUAL_LLM=1"
rem Attention launch is attention_runtime\config.json -> enabled.
rem ENABLE_ATTENTION is an internal launcher alias derived by the start/check scripts.

rem Optional algorithm switches: 1=disable, 0=enable. HEADLESS=1 suppresses
rem OpenCV windows and preview-only drawing, but does not stop inference or
rem room publishing.
if "%DISABLE_GESTURE%"=="" set "DISABLE_GESTURE=0"
if "%DISABLE_OPEN_VOCAB%"=="" set "DISABLE_OPEN_VOCAB=0"
if "%HEADLESS%"=="" set "HEADLESS=0"
