"""Camera or video file -> LiveKit.

Every default comes from config/deployment.json (LiveKit address, room, this
robot's camera identity and capture settings); command-line flags only override
them for debugging.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import datetime
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from camera_sender.ffmpeg_mjpeg import (
    FFmpegMJPEGReader,
    list_mjpeg_modes,
    resolve_device_name,
    resolve_ffmpeg,
    select_mjpeg_mode,
)


class FFmpegDecodedCapture:
    """Decode the latest native DirectShow MJPEG packet for LiveKit RGB input."""

    def __init__(self, args: argparse.Namespace) -> None:
        ffmpeg = resolve_ffmpeg(args.ffmpeg_exe)
        device_name = resolve_device_name(ffmpeg, args.camera_name, args.camera)
        modes = list_mjpeg_modes(ffmpeg, device_name)
        mode = select_mjpeg_mode(modes, args.width or 1920, args.height or 1080, args.fps or 30)
        self.reader = FFmpegMJPEGReader(
            ffmpeg,
            device_name,
            mode,
            rtbufsize=args.ffmpeg_rtbufsize,
        )
        self.mode = mode
        self.device_name = device_name
        self.capture_fps = float(mode.fps)
        self.publish_fps = min(self.capture_fps, float(args.fps or self.capture_fps))
        try:
            self.first_frame = self._decode(self.reader.read_frame())
        except Exception:
            self.reader.close()
            raise

    @staticmethod
    def _decode(jpeg: bytes):
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("FFmpeg输出了无法解码的MJPEG帧")
        return frame

    def read(self):
        return True, self._decode(self.reader.read_frame())

    def release(self) -> None:
        self.reader.close()

    @property
    def label(self) -> str:
        return (
            f"ffmpeg_dshow_mjpeg:{self.device_name}:"
            f"{self.mode.width}x{self.mode.height}@{self.capture_fps:g}"
        )


def access_token(args: argparse.Namespace) -> str:
    from livekit import api

    return (
        api.AccessToken(args.api_key, args.api_secret)
        .with_identity(args.identity)
        .with_ttl(datetime.timedelta(hours=24))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=args.room,
                can_publish=True,
                can_subscribe=False,
            )
        )
        .to_jwt()
    )


def open_capture(args: argparse.Namespace):
    if args.file:
        capture = cv2.VideoCapture(str(Path(args.file).expanduser()))
    elif args.capture_mode == "ffmpeg_mjpeg":
        capture = FFmpegDecodedCapture(args)
        return capture, capture.first_frame, capture.publish_fps, capture.label
    else:
        capture = cv2.VideoCapture(
            args.camera,
            cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY,
        )
        if not capture.isOpened() and os.name == "nt":
            capture.release()
            capture = cv2.VideoCapture(args.camera)
        if capture.isOpened() and args.width and args.height:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if capture.isOpened() and args.fps:
            capture.set(cv2.CAP_PROP_FPS, args.fps)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("无法打开视频源")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not (math.isfinite(fps) and 0 < fps <= 240):
        fps = float(args.fps or 30)
        print(f"[LIVEKIT_SENDER] 视频源无法报告 FPS，按 {fps:g} FPS 发送。")
    ok, first = capture.read()
    if not ok or first is None:
        capture.release()
        raise RuntimeError("视频源无法读取第一帧")
    label = "file" if args.file else "opencv_dshow"
    return capture, first, fps, label


async def publish(args: argparse.Namespace) -> None:
    from livekit import rtc

    capture, first, fps, capture_label = open_capture(args)
    height, width = first.shape[:2]
    print(
        f"[LIVEKIT_SENDER] source={width}x{height}@{fps:g} "
        f"capture={capture_label} "
        f"server={args.url} room={args.room} identity={args.identity} "
        f"track={args.track_name} "
        "(不缩放、不转 JPEG)",
        flush=True,
    )
    if args.probe_only:
        capture.release()
        return

    room = rtc.Room()
    video_source = None
    preview = bool(args.preview)
    try:
        await room.connect(args.url, access_token(args))
        video_source = rtc.VideoSource(width, height)
        track = rtc.LocalVideoTrack.create_video_track(args.track_name, video_source)
        publication = await room.local_participant.publish_track(
            track,
            rtc.TrackPublishOptions(
                source=rtc.TrackSource.SOURCE_CAMERA,
                simulcast=False,
                video_encoding=rtc.VideoEncoding(
                    max_framerate=fps,
                    max_bitrate=args.max_bitrate * 1_000_000,
                ),
            ),
        )
        print(f"[LIVEKIT_SENDER] published sid={publication.sid}", flush=True)
        period = 1.0 / fps
        target = time.monotonic()
        current = first
        frames = 0
        sampled_at = time.monotonic()
        while room.isconnected():
            frame_height, frame_width = current.shape[:2]
            if (frame_height, frame_width) != (height, width):
                raise RuntimeError(
                    f"源分辨率发生改变：{width}x{height} -> "
                    f"{frame_width}x{frame_height}；请重启以重建视频轨道"
                )
            rgb = cv2.cvtColor(current, cv2.COLOR_BGR2RGB)
            video_source.capture_frame(
                rtc.VideoFrame(
                    frame_width,
                    frame_height,
                    rtc.VideoBufferType.RGB24,
                    rgb.tobytes(),
                )
            )
            frames += 1
            now = time.monotonic()
            if now - sampled_at >= 5.0:
                print(
                    f"[LIVEKIT_SENDER] published_fps={frames / (now - sampled_at):.1f} "
                    f"resolution={width}x{height}",
                    flush=True,
                )
                frames = 0
                sampled_at = now
            if preview:
                cv2.imshow("LiveKit local source (Q closes preview)", current)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    cv2.destroyAllWindows()
                    preview = False
            target += period
            wait = target - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            ok, next_frame = await asyncio.to_thread(capture.read)
            if not ok and args.file:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, next_frame = await asyncio.to_thread(capture.read)
            if not ok or next_frame is None:
                raise RuntimeError("读取视频源失败或视频文件不可循环播放")
            current = next_frame
            if time.monotonic() - target > period:
                target = time.monotonic()
        raise RuntimeError("LiveKit 已断开")
    finally:
        capture.release()
        if args.preview:
            cv2.destroyAllWindows()
        with suppress(Exception):
            await room.disconnect()
        if video_source is not None:
            with suppress(Exception):
                await video_source.aclose()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from vision_service.config import DEFAULT_DEPLOYMENT, load_deployment

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--robot")
    pre.add_argument("--deployment", default=str(DEFAULT_DEPLOYMENT))
    known, _rest = pre.parse_known_args(argv)
    deployment = load_deployment(known.deployment, known.robot)
    kit, camera = deployment.livekit, deployment.camera

    parser = argparse.ArgumentParser(description="摄像头或视频文件发布到 LiveKit（默认值来自 deployment.json）",
                                     parents=[pre])
    parser.add_argument("--url", default=kit.url)
    parser.add_argument("--room", default=kit.room)
    parser.add_argument("--identity", default=deployment.robot.camera_identity)
    parser.add_argument("--track-name", default=kit.track_name)
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--camera", type=int, default=camera.device_index)
    media.add_argument("--file", help="本地视频路径；循环播放，只发布视频")
    parser.add_argument("--camera-name", default=camera.device_name)
    parser.add_argument("--width", type=int, default=camera.width)
    parser.add_argument("--height", type=int, default=camera.height)
    parser.add_argument("--fps", type=float, default=float(camera.fps))
    parser.add_argument("--capture-mode", choices=("ffmpeg_mjpeg", "opencv"), default=camera.capture_mode)
    parser.add_argument("--ffmpeg-exe", default=camera.ffmpeg_exe)
    parser.add_argument("--ffmpeg-rtbufsize", default=camera.ffmpeg_rtbufsize)
    parser.add_argument("--max-bitrate", type=int, default=camera.max_bitrate_mbps, help="WebRTC 编码上限 Mbps")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--probe-only", action="store_true", help="读取一帧并报告实际采集参数")
    parser.add_argument("--once", action="store_true", help="断开后不自动重连")
    parser.add_argument("--retry-delay", type=float, default=2.0)
    args = parser.parse_args(argv)
    args.api_key = deployment.secret(kit.api_key_env, "devkey")
    args.api_secret = deployment.secret(kit.api_secret_env, "secret")
    if (args.width is None) != (args.height is None):
        parser.error("--width 和 --height 必须同时指定")
    if any(value is not None and value <= 0 for value in (args.width, args.height, args.fps)):
        parser.error("宽、高和 FPS 必须大于 0")
    if args.max_bitrate <= 0:
        parser.error("码率必须大于 0")
    if not args.room.strip() or not args.identity.strip() or not args.track_name.strip():
        parser.error("room、identity 和 track-name 不能为空")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    while True:
        try:
            asyncio.run(publish(args))
            if args.once or args.probe_only:
                return 0
        except KeyboardInterrupt:
            print("\n[LIVEKIT_SENDER] 已退出")
            return 0
        except Exception as exc:
            print(f"[LIVEKIT_SENDER] ERROR: {exc}", flush=True)
            if args.once or args.probe_only:
                return 1
        print(f"[LIVEKIT_SENDER] {args.retry_delay:g}s 后重连", flush=True)
        time.sleep(max(0.1, args.retry_delay))


if __name__ == "__main__":
    raise SystemExit(main())
