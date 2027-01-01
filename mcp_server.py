from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

try:
    from mcp.server.fastmcp import FastMCP
except (ImportError, ModuleNotFoundError):
    from mcp.server.mcpserver import MCPServer as FastMCP

from birdcam.detector import BirdDetector
from birdcam.pipeline import apply_privacy_blur
from birdcam.sources import VideoSource

load_dotenv()

mcp = FastMCP("coral-birdcam")

DATA_DIR = os.getenv("DATA_DIR", "data")
DETECTIONS_JSONL = os.path.join(DATA_DIR, "detections.jsonl")
_DETECTOR: BirdDetector | None = None


def _resolve_model_path() -> str | None:
    env_model = os.getenv("MODEL_PATH")
    if env_model and os.path.isfile(env_model):
        return env_model
    for candidate in (
        "models/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
        "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _get_detector() -> BirdDetector:
    global _DETECTOR
    if _DETECTOR is None:
        model_path = _resolve_model_path()
        labels_path = os.getenv("LABELS_PATH", "models/coco_labels.txt")
        conf = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
        device = os.getenv("DEVICE", "auto")
        _DETECTOR = BirdDetector(
            model_path=model_path,
            confidence_threshold=conf,
            device=device,
            labels_path=labels_path,
            mock=model_path is None,
        )
    return _DETECTOR


def _load_image_from_source(image_source: str) -> np.ndarray:
    if image_source.startswith(("http://", "https://")):
        resp = requests.get(image_source, timeout=15)
        resp.raise_for_status()
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image from URL: {image_source}")
        return img

    img = cv2.imread(image_source)
    if img is None:
        raise FileNotFoundError(f"Could not read image file: {image_source}")
    return img


def _annotate_frame(frame: np.ndarray, detections: list[Any], apply_blur: bool) -> np.ndarray:
    out = frame.copy()
    person_class_id = int(os.getenv("PERSON_CLASS_ID", "0"))
    for det in detections:
        if apply_blur and det.class_id == person_class_id and det.confidence > 0.4:
            out = apply_privacy_blur(out, det.bbox_xyxy)
            continue
        x1, y1, x2, y2 = det.bbox_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out,
            f"{det.label}: {det.confidence:.1%}",
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
    return out


def _read_recent_events(minutes: int) -> list[dict[str, Any]]:
    if not os.path.isfile(DETECTIONS_JSONL):
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=max(1, minutes))
    events: list[dict[str, Any]] = []
    with open(DETECTIONS_JSONL, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts_str = ev.get("timestamp")
            if ts_str:
                try:
                    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if ts < cutoff:
                        continue
                except ValueError:
                    pass
            events.append(ev)
    return events


@mcp.tool()
def get_tpu_health() -> dict[str, Any]:
    """Return active EdgeTPU/CPU backend, model path, last frame timestamp, and recent average inference latency."""
    detector = _get_detector()
    events = _read_recent_events(minutes=60)
    latencies = [float(e["inference_ms"]) for e in events if "inference_ms" in e]
    last_ts = events[-1].get("timestamp") if events else None
    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else None

    return {
        "backend": detector.backend,
        "model_path": detector.model_path or "mock_detector",
        "layout": detector.layout,
        "last_frame_timestamp": last_ts,
        "recent_avg_latency_ms": avg_latency,
        "recent_event_count": len(events),
    }


@mcp.tool()
def detect_image(image_source: str, apply_privacy_blur: bool = True) -> dict[str, Any]:
    """Run single-frame object detection on a local image path or HTTP(S) image URL and save annotated output."""
    detector = _get_detector()
    frame = _load_image_from_source(image_source)
    result = detector.detect(frame)
    annotated = _annotate_frame(frame, result.detections, apply_blur=apply_privacy_blur)

    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "last_mcp_check.jpg")
    cv2.imwrite(out_path, annotated)

    return {
        "backend": result.backend,
        "inference_ms": result.inference_ms,
        "output_image": out_path,
        "detections": [d.to_dict() for d in result.detections],
    }


@mcp.tool()
def watch_stream(source: str, duration_sec: int = 10, target_label: str = "bird") -> dict[str, Any]:
    """Sample frames (~2 FPS) from a YouTube, RTSP, file, or synthetic source for up to 60s and return summary hits."""
    detector = _get_detector()
    capped_duration = max(1, min(60, int(duration_sec)))
    vs = VideoSource(source)

    os.makedirs(DATA_DIR, exist_ok=True)
    best_frame: np.ndarray | None = None
    best_conf = -1.0
    total_frames = 0
    total_hits = 0
    label_counts: dict[str, int] = {}
    backend_used = detector.backend

    start = time.monotonic()
    try:
        while (time.monotonic() - start) < capped_duration:
            t_loop = time.monotonic()
            frame = vs.get_frame()
            if frame is None:
                break
            total_frames += 1
            result = detector.detect(frame)
            backend_used = result.backend

            for det in result.detections:
                label_counts[det.label] = label_counts.get(det.label, 0) + 1
                if det.label.lower() == target_label.lower():
                    total_hits += 1
                    if det.confidence > best_conf:
                        best_conf = det.confidence
                        best_frame = _annotate_frame(frame, result.detections, apply_blur=True)

            elapsed = time.monotonic() - t_loop
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)
    finally:
        vs.release()

    snapshot_path: str | None = None
    if best_frame is not None:
        snapshot_path = os.path.join(DATA_DIR, "watch_stream_best.jpg")
        cv2.imwrite(snapshot_path, best_frame)

    return {
        "source": source,
        "duration_sec": capped_duration,
        "target_label": target_label,
        "frames_sampled": total_frames,
        "target_hits": total_hits,
        "peak_confidence": round(best_conf, 4) if best_conf >= 0.0 else 0.0,
        "label_counts": label_counts,
        "backend": backend_used,
        "snapshot_path": snapshot_path,
    }


@mcp.tool()
def get_recent_detections(minutes: int = 60, label_filter: str = "") -> dict[str, Any]:
    """Aggregate recent detection events from data/detections.jsonl within the given lookback window."""
    events = _read_recent_events(minutes=minutes)
    filt = label_filter.strip().lower()
    counts: dict[str, int] = {}
    matched_events: list[dict[str, Any]] = []

    for ev in events:
        dets = ev.get("detections", [])
        if filt:
            dets = [d for d in dets if str(d.get("label", "")).lower() == filt]
            if not dets:
                continue
        for d in dets:
            lbl = str(d.get("label", "unknown"))
            counts[lbl] = counts.get(lbl, 0) + 1
        matched_events.append(
            {
                "timestamp": ev.get("timestamp"),
                "backend": ev.get("backend"),
                "inference_ms": ev.get("inference_ms"),
                "detections": dets,
            }
        )

    return {
        "minutes": minutes,
        "label_filter": label_filter,
        "event_count": len(matched_events),
        "label_counts": counts,
        "events": matched_events[-25:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="coral-birdcam FastMCP server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.transport == "sse":
        if hasattr(mcp, "settings"):
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.run(transport="sse")
        else:
            mcp.run(transport="sse", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
