"""Native LiveKit/OpenCV receiver for manual two-PC stream verification."""

from __future__ import annotations

import argparse
import os
import time

import cv2

from common.livekit_video_source import LiveKitVideoSource


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="LiveKit Python 原生视频接收端")
    parser.add_argument("--url", default="ws://192.168.1.13:7880")
    parser.add_argument("--room", default="robot-test")
    parser.add_argument("--from", dest="source", default="camera-a")
    parser.add_argument("--track-name", default="native-source")
    parser.add_argument("--identity", default="")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--api-key", default=os.getenv("LIVEKIT_API_KEY", "devkey"))
    parser.add_argument("--api-secret", default=os.getenv("LIVEKIT_API_SECRET", "secret"))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    source = LiveKitVideoSource(
        cv2,
        args.url,
        args.room,
        args.source,
        track_name=args.track_name,
        receiver_identity=args.identity,
        api_key=args.api_key,
        api_secret=args.api_secret,
        read_timeout_s=1.0,
    )
    print(
        f"[LIVEKIT_RECEIVER] server={args.url} room={args.room} "
        f"source={args.source}; Ctrl+C 退出",
        flush=True,
    )
    last_log = 0.0
    try:
        while True:
            ok, frame = source.read()
            if not ok:
                continue
            now = time.monotonic()
            if now - last_log >= 5.0:
                metrics = source.metrics_snapshot()
                print(
                    f"[LIVEKIT_RECEIVER] resolution={frame.shape[1]}x{frame.shape[0]} "
                    f"fps={metrics['source_fps']:.1f} "
                    f"age_ms={metrics['latest_frame_age_ms']:.1f}",
                    flush=True,
                )
                last_log = now
            if not args.headless:
                cv2.imshow("LiveKit receiver (Q exits)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        source.release()
        if not args.headless:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
