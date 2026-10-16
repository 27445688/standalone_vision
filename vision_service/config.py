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
    if not data.lm_studio.url.lower().startswith(("http://", "https://")):
        raise ConfigError(f"{path.name}.lm_studio.url must start with http:// or https://")
    return Deployment(selected, profile, data.room_server.url, dict(data.channels), data.livekit,
                      data.lm_studio, data.http, camera)


def _dataclass_dict(value: Any) -> dict[str, Any]:
    return {item.name: getattr(value, item.name) for item in fields(value)}


# ------------------------------------------------------------------ vision
@dataclass(frozen=True)
class AnalysisConfig:
    max_width: int = 1280
    max_height: int = 720


@dataclass(frozen=True)
class PersonDetectorConfig:
    model: str = "models/yolo26n.pt"
    device: str = "auto"
    confidence: float = 0.35
    image_size: int = 640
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
    mention_names: bool = True  # say recognised people's names in the spoken description
    scene_prompt: str = '你是服务机器人，这张图是你的眼睛此刻看到的画面，图中用黄色框和数字标出了人：{people}。请以“我看到”开头，用第一人称、自然的口语陈述句，不超过80个字，说出你看到了什么：按从左到右的顺序，每个人都要说出他在哪边、穿着什么、正在做什么，提到人时直接用上面的称呼（不认识的人说“一位朋友”，有好几位就说“另一位朋友”），最后用半句话带一下周围环境。只陈述看到的内容，不要提问、不要打招呼；不要提框、编号、图片或摄像头；不要猜年龄、情绪和意图，看不清的不说。'
    empty_scene_prompt: str = '你是服务机器人，这张图是你的眼睛此刻看到的画面，现在没有人。请以“我看到”开头，用第一人称口语陈述句，一句话、不超过40个字，说出你看到的环境和主要物品。不要提问，不要提图片或摄像头，看不清的不说。'
    person_prompt: str = "用不超过15个字描述这个人正在做的动作。"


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
