"""Latency and face-binding spike for MiniCPM-V 4.6 on LM Studio (2026-10-15).

Builds a 1920x1080 test frame from public-domain sample photos (matplotlib's
Grace Hopper, scikit-image's astronaut, scikit-learn's china.jpg background),
runs the project's YuNet/SFace models on it, then calls LM Studio:

* native  POST /api/v1/chat        (the curl form: model/system_prompt/input)
* OpenAI  POST /v1/chat/completions (streaming, optional json_schema)

and a "set-of-mark" binding test: numbered face boxes are drawn on the image
and the prompt lists who each mark is; the model must answer JSON that refers
to those marks.  Nothing in the project runtime is modified.

    python -B docs/audit/bench_vlm_binding_2026_10_15.py \
        --api http://192.168.1.47:1234 --model minicpm-v-4.6@f16 \
        --report docs/audit/2026-10-15-vlm-binding-bench.json
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FACE_MODELS = ROOT / "face_runtime" / "model" / "opencv"


# --------------------------------------------------------------------------- frame
def build_frame() -> np.ndarray:
    from matplotlib import cbook
    from skimage import data as skdata
    from sklearn.datasets import load_sample_image

    background = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2BGR)
    frame = cv2.resize(background, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    hopper = cv2.imread(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    astronaut = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
    hopper = cv2.resize(hopper, (480, 562))
    astronaut = cv2.resize(astronaut, (420, 420))
    frame[380:942, 260:740] = hopper
    frame[520:940, 1240:1660] = astronaut
    return frame


# --------------------------------------------------------------------------- faces
def face_models() -> dict:
    detector = cv2.FaceDetectorYN.create(
        str(FACE_MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.85, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(
        str(FACE_MODELS / "face_recognition_sface_2021dec.onnx"), "")
    return {"detector": detector, "recognizer": recognizer}


def detect(models: dict, image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    models["detector"].setInputSize((w, h))
    _ok, faces = models["detector"].detect(image)
    return faces if faces is not None else np.zeros((0, 15), np.float32)


def time_ms(fn, repeat: int) -> dict:
    fn()  # warm-up
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return {"median_ms": round(statistics.median(samples), 2), "max_ms": round(max(samples), 2), "n": repeat}


def face_bench(frame: np.ndarray, repeat: int) -> tuple[dict, list[list[int]]]:
    models = face_models()
    analysis = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    faces = detect(models, frame)
    boxes = [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in faces[:, :4]]
    roi = frame[300:1000, 150:850]  # one upper-body sized ROI in source pixels
    result = {
        "faces_found_1080p": len(boxes),
        "yunet_1920x1080": time_ms(lambda: detect(models, frame), repeat),
        "yunet_1280x720": time_ms(lambda: detect(models, analysis), repeat),
        "yunet_roi_700x700": time_ms(lambda: detect(models, roi), repeat),
    }
    if len(faces):
        aligned = models["recognizer"].alignCrop(frame, faces[0])
        result["sface_align_plus_feature_per_face"] = time_ms(
            lambda: models["recognizer"].feature(models["recognizer"].alignCrop(frame, faces[0])), repeat)
        result["sface_feature_dim"] = int(models["recognizer"].feature(aligned).shape[1])
    return result, boxes


# --------------------------------------------------------------------------- vlm
def data_url(image: np.ndarray, max_edge: int, quality: int = 80) -> tuple[str, list[int]]:
    h, w = image.shape[:2]
    scale = min(1.0, max_edge / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode(), [image.shape[1], image.shape[0]]


def post(url: str, body: dict, timeout: float = 120.0) -> tuple[int, dict | str, float]:
    request = Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
            status = response.status
    except HTTPError as exc:
        raw, status = exc.read().decode(errors="replace"), exc.code
    elapsed = (time.perf_counter() - started) * 1000
    try:
        return status, json.loads(raw), elapsed
    except json.JSONDecodeError:
        return status, raw[:500], elapsed


def native(api: str, body: dict) -> dict:
    status, payload, elapsed = post(f"{api}/api/v1/chat", body)
    out = {"http": status, "wall_ms": round(elapsed, 1)}
    if isinstance(payload, dict) and status == 200:
        items = payload.get("output") or []
        out["message"] = next((i.get("content") for i in items if i.get("type") == "message"), None)
        out["has_reasoning"] = any(i.get("type") == "reasoning" for i in items)
        stats = payload.get("stats") or {}
        out.update({k: stats.get(k) for k in ("input_tokens", "total_output_tokens", "reasoning_output_tokens",
                                              "tokens_per_second", "time_to_first_token_seconds")})
    else:
        out["error"] = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)[:500]
    return out


def openai_stream(api: str, body: dict) -> dict:
    request = Request(f"{api}/v1/chat/completions", data=json.dumps({**body, "stream": True}, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    first = None
    chunks: list[str] = []
    usage = None
    try:
        with urlopen(request, timeout=120) as response:
            for line in response:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        first = first or time.perf_counter()
                        chunks.append(content)
    except HTTPError as exc:
        return {"http": exc.code, "error": exc.read().decode(errors="replace")[:500]}
    end = time.perf_counter()
    return {"http": 200, "ttft_ms": round((first - started) * 1000, 1) if first else None,
            "wall_ms": round((end - started) * 1000, 1), "message": "".join(chunks), "usage": usage}


def repeat_calls(fn, n: int) -> dict:
    runs = [fn() for _ in range(n)]
    ok = [r for r in runs if r.get("http") == 200]
    summary = {"n": n, "ok": len(ok), "last": runs[-1]}
    if ok:
        summary["wall_ms_median"] = round(statistics.median(r["wall_ms"] for r in ok), 1)
        ttft = [r.get("ttft_ms") or (r.get("time_to_first_token_seconds") or 0) * 1000 for r in ok]
        summary["ttft_ms_median"] = round(statistics.median(ttft), 1)
    return summary


def draw_marks(frame: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
    marked = frame.copy()
    for index, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 255), 6)
        cv2.rectangle(marked, (x1, y1 - 70), (x1 + 70, y1), (0, 255, 255), -1)
        cv2.putText(marked, str(index), (x1 + 14, y1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
    return marked


DESCRIBE = "只用一句简洁中文客观描述当前画面中的人、物体和主要动作，不要解释，不要猜测。"
SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "people": {"type": "array", "items": {"type": "object", "properties": {
            "mark": {"type": "integer"}, "name": {"type": "string"}, "action": {"type": "string"}},
            "required": ["mark", "name", "action"]}},
    },
    "required": ["description", "people"],
}


def binding_prompt(names: list[str]) -> str:
    roster = "；".join(f"{i}号框={name}" for i, name in enumerate(names, start=1))
    return ("画面中黄色数字框标出了已识别的人：" + roster + "。"
            "请输出JSON：description为一句中文画面描述，提到人时用其名字；"
            "people数组为每个数字框的人，字段mark、name、action（该人正在做什么）。只输出JSON。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://192.168.1.47:1234")
    parser.add_argument("--model", default="minicpm-v-4.6@f16")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--save-frames", type=Path)
    args = parser.parse_args()

    frame = build_frame()
    faces, boxes = face_bench(frame, 20)
    names = ["张三", "李四"][: len(boxes)]
    marked = draw_marks(frame, boxes)
    if args.save_frames:
        args.save_frames.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_frames / "bench_frame.jpg"), frame)
        cv2.imwrite(str(args.save_frames / "bench_frame_marked.jpg"), marked)

    report: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "host": sys.platform,
                    "model": args.model, "face_models_cpu_reference": faces, "face_boxes": boxes}
    model = args.model
    # 1. the user's curl form, reasoning default vs off
    text_body = {"model": model, "system_prompt": "You answer only in rhymes.",
                 "input": "What is your favorite color?", "store": False}
    report["native_text_default_reasoning"] = repeat_calls(lambda: native(args.api, text_body), args.repeat)
    report["native_text_reasoning_off"] = repeat_calls(
        lambda: native(args.api, {**text_body, "reasoning": "off"}), args.repeat)

    # 2. native image description at several sizes (reasoning off)
    sizes = {}
    for edge in (448, 768, 1024, 1344):
        url, size = data_url(frame, edge)
        body = {"model": model, "input": [{"type": "text", "content": DESCRIBE}, {"type": "image", "data_url": url}],
                "reasoning": "off", "store": False, "temperature": 0, "max_output_tokens": 192}
        sizes[str(edge)] = {"image_size": size, **repeat_calls(lambda: native(args.api, body), args.repeat)}
    report["native_image_by_edge"] = sizes
    url_768, _ = data_url(frame, 768)
    body = {"model": model, "input": [{"type": "text", "content": DESCRIBE}, {"type": "image", "data_url": url_768}],
            "store": False, "temperature": 0, "max_output_tokens": 512}
    report["native_image_768_default_reasoning"] = repeat_calls(lambda: native(args.api, body), args.repeat)

    # 3. OpenAI-compatible streaming: the flag client.py sends vs the one that works
    oa_body = {"model": model, "temperature": 0, "max_tokens": 192,
               "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url_768}},
                                                          {"type": "text", "text": DESCRIBE}]}]}
    report["openai_stream_image_768_enable_thinking_false"] = repeat_calls(
        lambda: openai_stream(args.api, {**oa_body, "enable_thinking": False}), args.repeat)
    report["openai_stream_image_768_reasoning_effort_none"] = repeat_calls(
        lambda: openai_stream(args.api, {**oa_body, "reasoning_effort": "none"}), args.repeat)

    # 4. set-of-mark binding: native free JSON, OpenAI json_schema
    marked_url, _ = data_url(marked, 1024)
    prompt = binding_prompt(names)
    native_bind = {"model": model, "input": [{"type": "text", "content": prompt},
                                             {"type": "image", "data_url": marked_url}],
                   "reasoning": "off", "store": False, "temperature": 0, "max_output_tokens": 256}
    report["binding_native_json_prompt"] = repeat_calls(lambda: native(args.api, native_bind), args.repeat)
    schema_body = {"model": model, "temperature": 0, "max_tokens": 400, "reasoning_effort": "none",
                   "response_format": {"type": "json_schema", "json_schema": {"name": "scene", "strict": True,
                                                                               "schema": SCHEMA}},
                   "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": marked_url}},
                                                              {"type": "text", "text": prompt}]}]}
    report["binding_openai_json_schema"] = repeat_calls(lambda: openai_stream(args.api, schema_body), args.repeat)
    report["binding_native_response_format_probe"] = native(args.api, {**native_bind, "response_format": {
        "type": "json_schema", "json_schema": {"name": "scene", "schema": SCHEMA}}})

    # 5. per-person crops (binding by construction) and server concurrency
    from concurrent.futures import ThreadPoolExecutor

    def crop_body(box: list[int]) -> dict:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        crop = frame[max(0, y1 - h): min(frame.shape[0], y2 + 3 * h), max(0, x1 - 2 * w): min(frame.shape[1], x2 + 2 * w)]
        crop_url, _ = data_url(crop, 448)
        return {"model": model, "input": [{"type": "text", "content": "用不超过15个字描述这个人的外观和动作。"},
                                          {"type": "image", "data_url": crop_url}],
                "reasoning": "off", "store": False, "temperature": 0, "max_output_tokens": 48}

    crops = [crop_body(box) for box in boxes]
    report["person_crop_single"] = repeat_calls(lambda: native(args.api, crops[0]), args.repeat)
    full_body = {"model": model, "input": [{"type": "text", "content": DESCRIBE}, {"type": "image", "data_url": url_768}],
                 "reasoning": "off", "store": False, "temperature": 0, "max_output_tokens": 192}

    def concurrent(bodies: list[dict]) -> dict:
        started = time.perf_counter()
        with ThreadPoolExecutor(len(bodies)) as pool:
            results = list(pool.map(lambda body: native(args.api, body), bodies))
        return {"requests": len(bodies), "wall_ms": round((time.perf_counter() - started) * 1000, 1),
                "per_request_wall_ms": [r["wall_ms"] for r in results],
                "messages": [r.get("message") for r in results]}

    report["concurrent_scene_plus_crops"] = concurrent([full_body, *crops])
    report["concurrent_4_scene"] = concurrent([full_body] * 4)

    # 6. M2 attribution: does each mark get the right person's attributes?
    #    Mark 1 is the astronaut (right), mark 2 the uniformed woman (left).
    def attribution(roster: list[str], temperature: float, runs: int) -> dict:
        rows = []
        for _ in range(runs):
            result = openai_stream(args.api, {**schema_body, "temperature": temperature, "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": marked_url}},
                                             {"type": "text", "text": binding_prompt(roster)}]}]})
            try:
                people = json.loads(result.get("message") or "").get("people") or []
            except (json.JSONDecodeError, AttributeError):
                rows.append({"valid": False})
                continue
            names_by_mark = {p.get("mark"): p.get("name") for p in people}
            actions = {p.get("mark"): str(p.get("action") or "") for p in people}
            rows.append({
                "valid": True, "wall_ms": result.get("wall_ms"),
                "names_ok": names_by_mark.get(1) == roster[0] and names_by_mark.get(2) == roster[1],
                "attributes_ok": any(k in actions.get(1, "") for k in ("宇航", "太空", "航天", "橙"))
                and any(k in actions.get(2, "") for k in ("制服", "军装", "军", "眼镜", "帽")),
                "actions": actions,
            })
        good = sum(1 for row in rows if row.get("names_ok") and row.get("attributes_ok"))
        return {"roster": roster, "temperature": temperature, "runs": runs, "correct": good, "rows": rows}

    if len(boxes) >= 2:
        report["binding_m2_attribution"] = [attribution(["张三", "李四"], 0, 5), attribution(["李四", "张三"], 0, 5),
                                            attribution(["张三", "李四"], 0.7, 3), attribution(["李四", "张三"], 0.7, 3)]

    for key in ("binding_native_json_prompt", "binding_openai_json_schema"):
        message = (report[key].get("last") or {}).get("message") or ""
        text = message.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            parsed = json.loads(text)
            people = parsed.get("people") or []
            report[key]["json_valid"] = True
            report[key]["marks_bound"] = sorted((p.get("mark"), p.get("name")) for p in people)
        except (json.JSONDecodeError, AttributeError):
            report[key]["json_valid"] = False

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
