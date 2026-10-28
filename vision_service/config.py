"""Typed, strict configuration.

Two files only:

* ``config/deployment.json`` - every address, room, identity and port.  Changing
  a room or server means editing this file and nothing else.
* ``config/vision.json`` - algorithm parameters.

Unknown keys are rejected so a typo never silently falls back to a default.
Backend-specific blocks that the ported model code parses itself stay plain
dictionaries.
"""

from __future__ import annotations

import json
import os
import types
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOYMENT = PROJECT_ROOT / "config" / "deployment.json"
DEFAULT_VISION = PROJECT_ROOT / "config" / "vision.json"


class ConfigError(ValueError):
    pass


def _convert(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        options = [item for item in typing.get_args(hint) if item is not type(None)]
        if value is None:
            return None
        return _convert(value, options[0], where)
    if is_dataclass(hint):
        return build(hint, value, where)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} must be a list")
        (item_hint,) = typing.get_args(hint)
        return [_convert(item, item_hint, f"{where}[{index}]") for index, item in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where} must be an object")
        _key_hint, item_hint = typing.get_args(hint)
        return {str(key): _convert(item, item_hint, f"{where}.{key}") for key, item in value.items()}
    if hint is Any:
        return value
    if hint is bool:
        if type(value) is not bool:
            raise ConfigError(f"{where} must be true or false")
        return value
    if hint is int:
        if type(value) is not int:
            raise ConfigError(f"{where} must be an integer")
        return value
    if hint is float:
        if type(value) not in (int, float):
            raise ConfigError(f"{where} must be a number")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string")
        return value
    raise ConfigError(f"{where}: unsupported type {hint!r}")


def build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where} must be an object")
    hints = typing.get_type_hints(cls)
    names = {item.name for item in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}")
    values = {}
    for item in fields(cls):
        path = f"{where}.{item.name}"
        if item.name in data:
            values[item.name] = _convert(data[item.name], hints[item.name], path)
        elif item.default is MISSING and item.default_factory is MISSING:
            raise ConfigError(f"{path} is required")
    return cls(**values)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return value


# --------------------------------------------------------------- deployment
@dataclass(frozen=True)
class CameraConfig:
    device_index: int = 0
    device_name: str = ""
    width: int = 1920
    height: int = 1080
    fps: int = 30
    capture_mode: str = "ffmpeg_mjpeg"
    ffmpeg_exe: str = "ffmpeg"
    ffmpeg_rtbufsize: str = "8M"
    max_bitrate_mbps: int = 20


@dataclass(frozen=True)
class RobotProfile:
    room: str
    camera_identity: str
    http_port: int = 8766
    camera: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoomServerConfig:
    url: str


@dataclass(frozen=True)
class LiveKitConfig:
    url: str
    room: str
    track_name: str = "native-source"
    api_key_env: str = "LIVEKIT_API_KEY"
    api_secret_env: str = "LIVEKIT_API_SECRET"


@dataclass(frozen=True)
class LMStudioConfig:
    url: str
    model: str
    api_token_env: str = "LM_STUDIO_API_TOKEN"


@dataclass(frozen=True)
class CloudVLMConfig:
    """Alibaba Cloud Model Studio (百炼), OpenAI-compatible; the key only ever comes from the environment."""

    url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    model: str = "qwen3.8-flash"
    api_key_env: str = "DASHSCOPE_API_KEY"


@dataclass(frozen=True)
class HttpConfig:
    host: str = "0.0.0.0"


@dataclass(frozen=True)
class DeploymentFile:
    robot: str
    room_server: RoomServerConfig
    channels: dict[str, str]
    robots: dict[str, RobotProfile]
    livekit: LiveKitConfig
    lm_studio: LMStudioConfig
    cloud_vlm: CloudVLMConfig = field(default_factory=CloudVLMConfig)
    http: HttpConfig = field(default_factory=HttpConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)


@dataclass(frozen=True)
class Deployment:
    """Deployment resolved for one robot; the only source of addresses."""

    robot_id: str
    robot: RobotProfile
    room_server_url: str
    channels: dict[str, str]
    livekit: LiveKitConfig
    lm_studio: LMStudioConfig
    http: HttpConfig
    camera: CameraConfig
    cloud_vlm: CloudVLMConfig = field(default_factory=CloudVLMConfig)

    def room_url(self, channel: str) -> str:
        if channel not in self.channels:
            raise ConfigError(f"deployment.channels has no {channel!r}")
        return f"{self.room_server_url.rstrip('/')}/{self.robot.room}/{self.channels[channel]}"

    def secret(self, env_name: str, default: str = "") -> str:
        return os.environ.get(env_name, default).strip()


REQUIRED_CHANNELS = ("perception", "description")


def load_deployment(path: Path | str = DEFAULT_DEPLOYMENT, robot_id: str | None = None) -> Deployment:
    path = Path(path)
    data = build(DeploymentFile, _read_json(path), path.name)
    missing = [name for name in REQUIRED_CHANNELS if name not in data.channels]
    if missing:
        raise ConfigError(f"{path.name}.channels is missing {missing}")
    selected = robot_id or os.environ.get("VISION_ROBOT") or data.robot
    if selected not in data.robots:
        raise ConfigError(f"robot {selected!r} is not defined in {path.name}.robots {sorted(data.robots)}")
    profile = data.robots[selected]
    camera_values = {**_dataclass_dict(data.camera), **profile.camera}
    camera = build(CameraConfig, camera_values, f"{path.name}.robots.{selected}.camera")
    for name, url in (("room_server.url", data.room_server.url), ("livekit.url", data.livekit.url)):
        if not url.lower().startswith(("ws://", "wss://")):
            raise ConfigError(f"{path.name}.{name} must start with ws:// or wss://")
    for name, url in (("lm_studio.url", data.lm_studio.url), ("cloud_vlm.url", data.cloud_vlm.url)):
        if not url.lower().startswith(("http://", "https://")):
            raise ConfigError(f"{path.name}.{name} must start with http:// or https://")
    return Deployment(selected, profile, data.room_server.url, dict(data.channels), data.livekit,
                      data.lm_studio, data.http, camera, data.cloud_vlm)


def _dataclass_dict(value: Any) -> dict[str, Any]:
    return {item.name: getattr(value, item.name) for item in fields(value)}


# ------------------------------------------------------------------ vision
@dataclass(frozen=True)
class AnalysisConfig:
    max_width: int = 1280
    max_height: int = 720


@dataclass(frozen=True)
class PersonDetectorConfig:
    model: str = "models/yolo26s.pt"  # n at 640 missed people turned away or far back; s at 960 finds them
    device: str = "auto"
    confidence: float = 0.4  # s at 960: people score >= 0.44, false hits <= 0.33 on the office frames
    image_size: int = 960
    tracker: str = "bytetrack.yaml"
    object_classes: list[str] = field(default_factory=list)
    object_min_confidence: float = 0.4


@dataclass(frozen=True)
class RoiConfig:
    upper_body_ratio: float = 0.52
    expand_x_ratio: float = 0.1
    expand_top_ratio: float = 0.06
    max_people: int = 6
    min_crop_px: int = 32


@dataclass(frozen=True)
class FaceConfig:
    backend: str = "opencv_sface"
    every_n_frames: int = 1
    full_scan_interval_ms: int = 1000
    roi: RoiConfig = field(default_factory=RoiConfig)
    opencv_sface: dict[str, Any] = field(default_factory=dict)
    insightface: dict[str, Any] = field(default_factory=dict)
    recognition: dict[str, Any] = field(default_factory=dict)
    tracking: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FusionConfig:
    minimum_score: float = 0.58
    ambiguity_margin: float = 0.08
    upper_body_limit: float = 0.62
    identity_hold_ms: int = 3000
    entity_rebind_iou: float = 0.35
    entity_rebind_margin: float = 0.08
    identity_track_hold_ms: int = 600000  # a turned-away person keeps the name while the body is tracked alone
    crowd_iou: float = 0.3                # bodies overlapping this much fall back to identity_hold_ms


@dataclass(frozen=True)
class GazeConfig:
    lost_timeout_ms: int = 5000


@dataclass(frozen=True)
class GestureConfig:
    enabled: bool = True
    model: str = "models/gesture_recognizer.task"
    max_fps: float = 15.0
    num_hands: int = 2
    smoothing_window: int = 5
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    hand_state_max_missed: int = 8
    single_finger: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DescriptionConfig:
    enabled: bool = True
    interval_ms: int = 1000
    publish_interval_ms: int = 1000
    stale_after_ms: int = 3000
    max_people: int = 4
    max_objects: int = 6
    image_max_edge: int = 768
    crop_max_edge: int = 448
    jpeg_quality: int = 80
    request_timeout_s: float = 8.0
    max_description_chars: int = 240
    include_identity: bool = False
    mention_names: bool = True  # label recognised people by name in the description and observations
    environment_prompt: str = '不要管人。用不超过20个字的名词短语说说这是什么地方、有哪些的东西，并且东西的方位分别都是哪里，不要写完整句子。'
    person_prompt: str = '看这个人，只回答三行：\n在做：（不超过12个字）\n拿着：（手里的东西和颜色；看不到手或没拿东西写“无”）\n穿着：（衣服的颜色和款式，不超过12个字）'


INTENT_SYSTEM_PROMPT = "你是机器人的视觉描述模块。根据摄像头画面和用户的问题，写一段交给另一个模型的画面事实。"
INTENT_PROMPT = (
    "用户问：“{question}”\n"
    "{context}"
    "要求：\n"
    "1. 围绕问题写：问方向或周围，就写那片画面里主要的人和物，写清颜色、数量、相对位置（左中右、远近）和看得清的文字；"
    "问手里拿的东西，就重点写手里的东西。\n"
    "2. 只写看得见的，看不清就写看不清，不猜不编。\n"
    "3. 不判断身份，不推测情绪、意图、职业和隐私。\n"
    "4. 不用第一人称，不写“我看到”，不加建议或评论。\n"
    "5. 一段话，60到150字。")
INTENT_MARKS_PROMPT = (
    "6. 画面里有些人被紫色方框和数字标出，方框和数字是后加的标注，不是画面内容，不要描述它们。"
    "写到被标出的人时，在第一次提到他的地方后面紧跟【编号】，例如“穿黑衣服的男子【1】”；没被标出的人照常写，不加编号。")
INTENT_LOCAL_PROMPT = ("用户问：“{question}”\n{context}"
                       "用一段话回答画面里有什么：主要的人和东西、颜色、位置。只写看得见的，不猜，不用“我”，不超过80个字。")


@dataclass(frozen=True)
class IntentCloudConfig:
    image_max_edge: int = 1280
    jpeg_quality: int = 85
    max_tokens: int = 300
    temperature: float = 0.2


@dataclass(frozen=True)
class IntentLocalConfig:
    image_max_edge: int = 768
    max_tokens: int = 60


@dataclass(frozen=True)
class IntentConfig:
    """Answers to the brain's ``vision.intent`` on ``reb_main`` (see ``vision_service.intent``)."""

    enabled: bool = True
    latest_frame_max_age_ms: int = 500  # fresh_frame=false: newest frame, at most this old
    fresh_frame_delay_ms: int = 0       # fresh_frame=true: frame received at least this long after the request
    frame_wait_reserve_ms: int = 1000   # stop waiting for a frame this long before the deadline
    cloud_first_token_ms: int = 1500    # no first word from the cloud by then: give up on it
    local_fallback_min_ms: int = 2500   # try the local model after a cloud failure only with this much time left
    send_margin_ms: int = 150           # answer this long before deadline_ms
    mention_names: bool = True          # bind recognised people's names into the description
    max_marks: int = 6
    max_description_chars: int = 300
    cloud: IntentCloudConfig = field(default_factory=IntentCloudConfig)
    local: IntentLocalConfig = field(default_factory=IntentLocalConfig)
    system_prompt: str = INTENT_SYSTEM_PROMPT
    prompt: str = INTENT_PROMPT
    marks_prompt: str = INTENT_MARKS_PROMPT
    local_prompt: str = INTENT_LOCAL_PROMPT


@dataclass(frozen=True)
class RegistrationConfig:
    samples: int = 18
    sample_gap_s: float = 0.35
    min_face_width: int = 90
    min_blur: float = 45.0
    timeout_ms: int = 120000
    idle_timeout_ms: int = 30000


@dataclass(frozen=True)
class GalleryConfig:
    root: str = "data/face_db"
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)


@dataclass(frozen=True)
class OutputConfig:
    people_ttl_ms: int = 500
    legacy_face: bool = True
    stream_loss_grace_ms: int = 3000


@dataclass(frozen=True)
class PreviewConfig:
    enabled: bool = False
    max_width: int = 1280


@dataclass(frozen=True)
class RuntimeConfig:
    state_dir: str = "runtime_state"
    read_timeout_s: float = 1.0
    log_interval_s: float = 5.0


@dataclass(frozen=True)
class VisionConfig:
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    person_detector: PersonDetectorConfig = field(default_factory=PersonDetectorConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    expression: dict[str, Any] = field(default_factory=dict)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    description: DescriptionConfig = field(default_factory=DescriptionConfig)
    intent: IntentConfig = field(default_factory=IntentConfig)
    gallery: GalleryConfig = field(default_factory=GalleryConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def load_vision(path: Path | str = DEFAULT_VISION) -> VisionConfig:
    path = Path(path)
    config = build(VisionConfig, _read_json(path), path.name)
    if config.face.backend not in {"opencv_sface", "insightface"}:
        raise ConfigError(f"{path.name}.face.backend must be opencv_sface or insightface")
    return config


def project_path(value: str | Path) -> Path:
    """Resolve a configured path relative to the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
