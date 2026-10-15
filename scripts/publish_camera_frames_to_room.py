"""Publish a Windows camera as typed JPEG frames.

User-facing defaults live in deployment/windows_camera_sender.env.bat. Camera
backend, pixel format and capture profile are negotiated adaptively.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.room_binary_protocol import VIDEO_FRAME_TYPE, pack_typed_binary_frame, pack_video_frame
import uuid
from scripts.camera_compat import frame_is_usable, open_compatible_camera
from scripts.ffmpeg_mjpeg_source import (
    FFmpegMJPEGReader,
    list_mjpeg_modes,
    resolve_device_name,
    resolve_ffmpeg,
    select_mjpeg_mode,
)


class NativeCaptureUnavailable(RuntimeError):
    """Auto mode could enumerate MJPEG but could not read a real frame."""


def video_wire(args, jpeg: bytes, *, session_id: str, frame_id: int, captured_at_ms: int) -> bytes:
    if not getattr(args, "video_metadata", False):
        return pack_typed_binary_frame(jpeg, args.message_type)
    return pack_video_frame(jpeg, {"session_id": session_id, "frame_id": frame_id,
                                   "captured_at_ms": captured_at_ms, "timestamp_kind": "publisher_receive"})


def endpoint_label(address) -> str:
    if isinstance(address, tuple) and len(address) >= 2:
        host, port = address[0], address[1]
        host_text = f"[{host}]" if ":" in str(host) else str(host)
        return f"{host_text}:{port}"
    return str(address or "unknown")


async def drain_camera_server_messages(websocket) -> None:
    """Keep the receive side flowing so room control traffic cannot block pings."""

    try:
        async for message in websocket:
            if not isinstance(message, str):
                continue
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            message_type = str(payload.get("type") or "").upper()
            if message_type == "WELCOME":
                print(
                    "[WS_CAMERA_SERVER] type=WELCOME "
                    f"client_id={payload.get('clientId')} "
                    f"robot_id={payload.get('robotId')} "
                    f"room={payload.get('room')}",
                    flush=True,
                )
            elif message_type == "ERROR":
                data = payload.get("data")
                reason = data.get("reason") if isinstance(data, dict) else data
                print(
                    f"[WS_CAMERA_SERVER] type=ERROR reason={reason!r}",
                    flush=True,
                )
    except Exception:
        pass


async def publish_camera_frames(args: argparse.Namespace) -> None:
    import cv2
    from websockets.legacy.client import connect

    async def drain_incoming(websocket) -> None:
        last_error_log_at = 0.0
        suppressed_errors = 0
        try:
            async for message in websocket:
                if not isinstance(message, str):
                    continue
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                message_type = str(payload.get("type") or "").upper()
                if message_type == "WELCOME":
                    print(
                        "[WS_CAMERA_SERVER] type=WELCOME "
                        f"client_id={payload.get('clientId')} "
                        f"robot_id={payload.get('robotId')} "
                        f"room={payload.get('room')}",
                        flush=True,
                    )
                elif message_type == "ERROR":
                    now = time.monotonic()
                    if last_error_log_at <= 0 or now - last_error_log_at >= 5.0:
                        data = payload.get("data")
                        reason = data.get("reason") if isinstance(data, dict) else data
                        print(
                            f"[WS_CAMERA_SERVER] type=ERROR reason={reason!r} "
                            f"suppressed={suppressed_errors}",
                            flush=True,
                        )
                        last_error_log_at = now
                        suppressed_errors = 0
                    else:
                        suppressed_errors += 1
                elif message_type in {"ACK", "PONG"}:
                    print(
                        f"[WS_CAMERA_SERVER] type={message_type}",
                        flush=True,
                    )
        except Exception:
            pass

    camera_source: int | str
    camera_source = int(args.camera_index) if args.camera_name == "" else args.camera_name

    def open_capture():
        return open_compatible_camera(
            cv2,
            camera_source,
            width=args.width,
            height=args.height,
            fps=args.fps,
            backend=args.camera_backend,
            fourcc=args.camera_fourcc,
            warmup_frames=args.warmup_frames,
            minimum_mean=args.minimum_frame_mean,
            minimum_std=args.minimum_frame_std,
            minimum_maximum=args.minimum_frame_maximum,
            minimum_bright_fraction=args.minimum_bright_fraction,
        )

    frame_interval_s = 1.0 / max(1.0, float(args.fps))
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)]
    max_read_failures = max(1, int(args.max_consecutive_read_failures))
    max_black_frames = max(1, int(args.max_consecutive_black_frames))
    capture = None
    selected = None
    primed_frame = None
    video_session, video_sequence, primed_captured_at = uuid.uuid4().hex, 0, 0
    try:
        while True:
            try:
                if capture is None or not capture.isOpened():
                    if capture is not None:
                        capture.release()
                    selected = open_capture()
                    capture = selected.capture
                    primed_frame = selected.first_frame
                    primed_captured_at = int(time.time() * 1000)
                    video_session, video_sequence = uuid.uuid4().hex, 0
                    print(
                        f"[CAMERA_SELECT] source={camera_source!r} "
                        f"backend={selected.backend} "
                        f"fourcc={selected.actual_fourcc} "
                        f"requested_fourcc={selected.requested_fourcc} "
                        f"capture={selected.width}x{selected.height}@{selected.fps:g} "
                        f"quality={selected.quality.label} "
                        f"resolution_policy={args.resolution_policy}",
                        flush=True,
                    )
                async with connect(
                    args.room_url,
                    open_timeout=5,
                    close_timeout=2,
                    ping_interval=20,
                    ping_timeout=10,
                    max_queue=1,
                    max_size=8 * 1024 * 1024,
                ) as websocket:
                    drain_task = asyncio.create_task(drain_incoming(websocket))
                    try:
                        print(
                            f"[WS_CAMERA] connected room={args.room_url} "
                            f"local={endpoint_label(websocket.local_address)} "
                            f"remote={endpoint_label(websocket.remote_address)} "
                            f"camera={camera_source!r} "
                            f"requested={args.width}x{args.height}@{args.fps} "
                            f"capture={selected.width}x{selected.height}@{selected.fps:g}",
                            flush=True,
                        )
                        next_frame_at = time.monotonic()
                        sent_frames = 0
                        published_total = 0
                        consecutive_read_failures = 0
                        consecutive_black_frames = 0
                        last_log_at = time.monotonic()
                        while True:
                            if primed_frame is not None:
                                captured_at_ms = primed_captured_at
                                frame = primed_frame
                                primed_frame = None
                                ok = True
                            else:
                                ok, frame = capture.read()
                                captured_at_ms = int(time.time() * 1000)
                            if not ok or frame is None:
                                consecutive_read_failures += 1
                                if consecutive_read_failures >= max_read_failures:
                                    capture.release()
                                    capture = None
                                    raise RuntimeError(
                                        "camera read failed "
                                        f"{consecutive_read_failures} consecutive times; reopening"
                                    )
                                await asyncio.sleep(0.02)
                                continue
                            consecutive_read_failures = 0
                            usable, quality = frame_is_usable(
                                frame,
                                minimum_mean=args.minimum_frame_mean,
                                minimum_std=args.minimum_frame_std,
                                minimum_maximum=args.minimum_frame_maximum,
                                minimum_bright_fraction=args.minimum_bright_fraction,
                            )
                            if not usable:
                                consecutive_black_frames += 1
                                if consecutive_black_frames >= max_black_frames:
                                    capture.release()
                                    capture = None
                                    raise RuntimeError(
                                        "camera produced "
                                        f"{consecutive_black_frames} consecutive blank frames "
                                        f"({quality.label}); selecting another compatible mode"
                                    )
                                await asyncio.sleep(0.02)
                                continue
                            consecutive_black_frames = 0
                            if (
                                args.resolution_policy == "force"
                                and args.width > 0
                                and args.height > 0
                                and (frame.shape[1], frame.shape[0])
                                != (args.width, args.height)
                            ):
                                frame = cv2.resize(frame, (args.width, args.height))
                            ok, encoded = cv2.imencode(".jpg", frame, encode_params)
                            if not ok:
                                continue
                            video_sequence += 1
                            wire_frame = video_wire(args, encoded.tobytes(), session_id=video_session,
                                                    frame_id=video_sequence, captured_at_ms=captured_at_ms)
                            await websocket.send(wire_frame)
                            sent_frames += 1
                            published_total += 1
                            if (
                                args.max_published_frames > 0
                                and published_total >= args.max_published_frames
                            ):
                                print(
                                    f"[WS_CAMERA] completed published_total={published_total}",
                                    flush=True,
                                )
                                return
                            now = time.monotonic()
                            if now - last_log_at >= 5.0:
                                print(
                                    f"[WS_CAMERA] sent_frames={sent_frames} "
                                    f"room={args.room_url} "
                                    f"published={frame.shape[1]}x{frame.shape[0]} "
                                    f"payload=typed_binary_jpeg "
                                    f"type={args.message_type}",
                                    flush=True,
                                )
                                last_log_at = now
                            next_frame_at += frame_interval_s
                            await asyncio.sleep(
                                max(0.0, next_frame_at - time.monotonic())
                            )
                    finally:
                        drain_task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await drain_task
            except Exception as exc:
                print(
                    f"[WS_CAMERA] disconnected room={args.room_url}: {exc}; "
                    f"retry={args.reconnect_delay_s:.1f}s",
                    flush=True,
                )
                await asyncio.sleep(args.reconnect_delay_s)
    finally:
        if capture is not None:
            capture.release()


def _native_mjpeg_reader(args: argparse.Namespace) -> FFmpegMJPEGReader:
    ffmpeg = resolve_ffmpeg(args.ffmpeg_exe)
    device_name = resolve_device_name(ffmpeg, args.camera_name, args.camera_index)
    modes = list_mjpeg_modes(ffmpeg, device_name)
    mode = select_mjpeg_mode(modes, args.width, args.height, args.fps)
    print(
        f"[CAMERA_NATIVE_SELECT] backend=ffmpeg_dshow fourcc=MJPG "
        f"device={device_name!r} requested={args.width}x{args.height}@{args.fps:g} "
        f"capture={mode.width}x{mode.height}@{mode.fps:g}",
        flush=True,
    )
    return FFmpegMJPEGReader(
        ffmpeg,
        device_name,
        mode,
        rtbufsize=args.ffmpeg_rtbufsize,
    )


def _decode_quality(cv2, jpeg: bytes, args: argparse.Namespace):
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    usable, quality = frame_is_usable(
        frame,
        minimum_mean=args.minimum_frame_mean,
        minimum_std=args.minimum_frame_std,
        minimum_maximum=args.minimum_frame_maximum,
        minimum_bright_fraction=args.minimum_bright_fraction,
    )
    if frame is None:
        raise RuntimeError("native MJPEG frame could not be decoded")
    if not usable:
        raise RuntimeError(f"native MJPEG frame is blank ({quality.label})")
    return frame, quality


async def publish_native_mjpeg_frames(args: argparse.Namespace) -> None:
    import cv2
    from websockets.legacy.client import connect

    reader: FFmpegMJPEGReader | None = None
    drain_task: asyncio.Task | None = None
    native_ready = False
    while True:
        try:
            if reader is not None:
                reader.close()
            reader = _native_mjpeg_reader(args)
            video_session = uuid.uuid4().hex
            first_jpeg = await asyncio.to_thread(reader.read_frame)
            first_metadata = dict(reader.delivered_frame_metadata)
            first_frame, quality = _decode_quality(cv2, first_jpeg, args)
            native_ready = True
            publish_fps = min(max(1.0, float(args.fps)), max(1.0, reader.mode.fps))
            print(
                f"[CAMERA_NATIVE_READY] capture={reader.mode.width}x{reader.mode.height}@"
                f"{reader.mode.fps:g} publish_target={publish_fps:g}fps "
                f"published={first_frame.shape[1]}x{first_frame.shape[0]} "
                f"quality={quality.label} jpeg_kib={len(first_jpeg) / 1024.0:.1f}",
                flush=True,
            )
            async with connect(
                args.room_url,
                open_timeout=5,
                close_timeout=2,
                ping_interval=20,
                ping_timeout=10,
                max_queue=1,
                max_size=16 * 1024 * 1024,
            ) as websocket:
                drain_task = asyncio.create_task(
                    drain_camera_server_messages(websocket)
                )
                sent_frames = 0
                published_total = 0
                sent_bytes = 0
                measured_at = time.monotonic()
                measured_sequence = reader.latest_sequence
                measured_drops = reader.consumer_dropped_frames
                maximum_frame_age_ms = reader.latest_frame_age_ms
                pending = first_jpeg
                publish_interval_s = 1.0 / publish_fps
                next_publish_at = measured_at
                while True:
                    if pending is None:
                        await asyncio.sleep(
                            max(0.0, next_publish_at - time.monotonic())
                        )
                        # FFmpeg has continued draining in its dedicated
                        # thread; read_frame returns the newest JPEG and
                        # discards every superseded capture frame.
                        jpeg = await asyncio.to_thread(reader.read_frame)
                        video_metadata = dict(reader.delivered_frame_metadata)
                    else:
                        jpeg = pending
                        video_metadata = first_metadata
                    pending = None
                    maximum_frame_age_ms = max(
                        maximum_frame_age_ms,
                        reader.latest_frame_age_ms,
                    )
                    now = time.monotonic()
                    next_publish_at = max(
                        next_publish_at + publish_interval_s,
                        now + publish_interval_s * 0.25,
                    )
                    sent_frames += 1
                    sent_bytes += len(jpeg)
                    if (published_total + 1) % max(
                        1, int(args.native_quality_interval)
                    ) == 0:
                        _decode_quality(cv2, jpeg, args)
                    await websocket.send(
                        video_wire(args, jpeg, session_id=video_session, **video_metadata)
                    )
                    published_total += 1
                    if (
                        args.max_published_frames > 0
                        and published_total >= args.max_published_frames
                    ):
                        print(
                            f"[WS_CAMERA_NATIVE] completed published_total={published_total}",
                            flush=True,
                        )
                        drain_task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await drain_task
                        drain_task = None
                        reader.close()
                        return
                    now = time.monotonic()
                    if now - measured_at >= 5.0:
                        elapsed = max(0.001, now - measured_at)
                        latest_sequence = reader.latest_sequence
                        latest_drops = reader.consumer_dropped_frames
                        captured_frames = max(
                            0, latest_sequence - measured_sequence
                        )
                        stale_drops = max(0, latest_drops - measured_drops)
                        print(
                            f"[WS_CAMERA_NATIVE] captured_fps={captured_frames / elapsed:.2f} "
                            f"published_fps={sent_frames / elapsed:.2f} "
                            f"latest_only_dropped={stale_drops} "
                            f"publisher_frame_age_max_ms={maximum_frame_age_ms:.1f} "
                            f"rtbufsize={args.ffmpeg_rtbufsize} "
                            f"mjpeg_mbps={sent_bytes * 8.0 / elapsed / 1_000_000.0:.2f} "
                            f"room={args.room_url}",
                            flush=True,
                        )
                        sent_frames = 0
                        sent_bytes = 0
                        measured_sequence = latest_sequence
                        measured_drops = latest_drops
                        maximum_frame_age_ms = 0.0
                        measured_at = now
        except Exception as exc:
            print(
                f"[WS_CAMERA_NATIVE] stopped: {exc}; retry={args.reconnect_delay_s:.1f}s",
                flush=True,
            )
            if reader is not None:
                reader.close()
                reader = None
            if drain_task is not None:
                drain_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await drain_task
                drain_task = None
            if args.capture_mode == "auto" and not native_ready:
                # Capability enumeration alone is insufficient: some Windows
                # cameras advertise MJPEG modes that FFmpeg cannot actually
                # deliver. Auto mode must fall back after the first real-frame
                # failure instead of retrying the unusable mode forever.
                raise NativeCaptureUnavailable(str(exc)) from exc
            await asyncio.sleep(args.reconnect_delay_s)


def probe_camera(args: argparse.Namespace) -> None:
    import cv2

    if args.capture_mode != "opencv":
        reader: FFmpegMJPEGReader | None = None
        try:
            reader = _native_mjpeg_reader(args)
            jpeg = reader.read_frame()
            frame, quality = _decode_quality(cv2, jpeg, args)
            print(
                "[CAMERA_PROBE_OK] backend=ffmpeg_dshow fourcc=MJPG "
                f"capture={frame.shape[1]}x{frame.shape[0]} "
                f"quality={quality.label} jpeg_kib={len(jpeg) / 1024.0:.1f}",
                flush=True,
            )
            return
        except Exception as exc:
            if args.capture_mode == "ffmpeg_mjpeg":
                raise
            print(f"[CAMERA_PROBE] native MJPEG unavailable: {exc}; fallback=opencv", flush=True)
        finally:
            if reader is not None:
                reader.close()

    camera_source: int | str = (
        int(args.camera_index) if args.camera_name == "" else args.camera_name
    )
    selected = open_compatible_camera(
        cv2,
        camera_source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.camera_backend,
        fourcc=args.camera_fourcc,
        warmup_frames=args.warmup_frames,
        minimum_mean=args.minimum_frame_mean,
        minimum_std=args.minimum_frame_std,
        minimum_maximum=args.minimum_frame_maximum,
        minimum_bright_fraction=args.minimum_bright_fraction,
    )
    try:
        output_width = args.width if args.resolution_policy == "force" else selected.width
        output_height = args.height if args.resolution_policy == "force" else selected.height
        print(
            "[CAMERA_PROBE_OK] "
            f"source={camera_source!r} backend={selected.backend} "
            f"fourcc={selected.actual_fourcc} "
            f"capture={selected.width}x{selected.height}@{selected.fps:g} "
            f"published={output_width}x{output_height} "
            f"quality={selected.quality.label}",
            flush=True,
        )
    finally:
        selected.capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish camera JPEG frames to a robot room")
    parser.add_argument("--room-url", required=True)
    parser.add_argument("--camera-name", default="")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=1440)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument(
        "--capture-mode",
        choices=("auto", "ffmpeg_mjpeg", "opencv"),
        default="auto",
    )
    parser.add_argument("--ffmpeg-exe", default="ffmpeg")
    parser.add_argument("--ffmpeg-rtbufsize", default="8M")
    parser.add_argument("--native-quality-interval", type=int, default=90)
    parser.add_argument(
        "--camera-backend",
        choices=("auto", "dshow", "msmf", "any"),
        default="auto",
    )
    parser.add_argument("--camera-fourcc", default="auto")
    parser.add_argument(
        "--resolution-policy",
        choices=("adaptive", "force"),
        default="adaptive",
        help="adaptive publishes the negotiated camera size; force resizes to width/height",
    )
    parser.add_argument("--warmup-frames", type=int, default=12)
    parser.add_argument("--minimum-frame-mean", type=float, default=2.0)
    parser.add_argument("--minimum-frame-std", type=float, default=1.0)
    parser.add_argument("--minimum-frame-maximum", type=int, default=16)
    parser.add_argument("--minimum-bright-fraction", type=float, default=0.002)
    parser.add_argument("--max-consecutive-black-frames", type=int, default=30)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--message-type", default=VIDEO_FRAME_TYPE)
    parser.add_argument("--video-metadata", action="store_true",
                        help="Opt into VIDEO_FRAME_V2; requires compatible room forwarding and receivers")
    parser.add_argument("--reconnect-delay-s", type=float, default=2.0)
    parser.add_argument("--max-consecutive-read-failures", type=int, default=30)
    parser.add_argument("--max-published-frames", type=int, default=0)
    args = parser.parse_args()
    if args.probe_only:
        probe_camera(args)
    elif args.capture_mode == "opencv":
        asyncio.run(publish_camera_frames(args))
    else:
        try:
            # Resolve capabilities before entering the infinite native retry
            # loop. Auto mode falls back only when FFmpeg/MJPEG is genuinely
            # unavailable, not merely while the camera is temporarily busy.
            probe = _native_mjpeg_reader(args)
            probe.close()
        except Exception as exc:
            if args.capture_mode == "ffmpeg_mjpeg":
                raise
            print(f"[CAMERA_NATIVE] unavailable: {exc}; fallback=opencv", flush=True)
            asyncio.run(publish_camera_frames(args))
        else:
            try:
                asyncio.run(publish_native_mjpeg_frames(args))
            except NativeCaptureUnavailable as exc:
                if args.capture_mode == "ffmpeg_mjpeg":
                    raise
                print(
                    f"[CAMERA_NATIVE] first_frame_failed: {exc}; "
                    "fallback=opencv",
                    flush=True,
                )
                # DirectShow devices may stay busy briefly after FFmpeg exits.
                # Give the driver time to release before OpenCV opens it.
                time.sleep(
                    max(0.25, min(2.0, float(args.reconnect_delay_s)))
                )
                asyncio.run(publish_camera_frames(args))


if __name__ == "__main__":
    main()
