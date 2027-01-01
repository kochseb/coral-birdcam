from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv

try:
    from mcp.server.fastmcp import FastMCP
except (ImportError, ModuleNotFoundError):
    from mcp.server.mcpserver import MCPServer as FastMCP

from birdcam.detector import BirdDetector
from birdcam.mcp_inputs import load_image as _load_image_from_source
from birdcam.mcp_inputs import open_stream
from birdcam.pipeline import apply_privacy_blur
from birdcam.sources import redact_source_url

load_dotenv()

mcp = FastMCP("coral-birdcam")

DATA_DIR = os.getenv("DATA_DIR", "data")
DETECTIONS_JSONL = os.path.join(DATA_DIR, "detections.jsonl")
_DETECTOR: BirdDetector | None = None
_DETECTOR_LOCK = threading.Lock()


def _resolve_model_path() -> str | None:
    env_model = os.getenv("MODEL_PATH")
    if env_model:
        return env_model
    for candidate in (
        "models/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
        "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _get_detector() -> BirdDetector:
    with _DETECTOR_LOCK:
        return _initialize_detector()


def _initialize_detector() -> BirdDetector:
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
            mock=os.getenv("MOCK_DETECTOR", "false").lower() == "true",
            enable_privacy_blur=True,
            privacy_threshold=float(os.getenv("PRIVACY_THRESHOLD", ".55")),
        )
    return _DETECTOR


def _annotate_frame(frame: np.ndarray, detections: list[Any], apply_blur: bool) -> np.ndarray:
    out = frame.copy()
    privacy_threshold = float(os.getenv("PRIVACY_THRESHOLD", ".55"))
    for det in detections:
        if apply_blur and det.label.strip().lower() == "person" and det.confidence >= privacy_threshold:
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
    """Read the video process heartbeat, even when there have been no sightings."""
    try:
        with open(os.path.join(DATA_DIR, "runtime_status.json"), encoding="utf-8") as fh:
            health = json.load(fh)
        timestamp = datetime.fromisoformat(health["timestamp"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - timestamp).total_seconds() > 30:
            health.update(status="stale", ready=False)
        health["source"] = redact_source_url(health.get("source", ""))
        if health.get("backend") == "mock":
            health["ready"] = False
        return health
    except (OSError, ValueError, KeyError, TypeError):
        mock = os.getenv("MOCK_DETECTOR", "false").lower() == "true"
        return {"backend": "mock" if mock else "unknown", "ready": False, "status": "unavailable"}


@mcp.tool()
def detect_image(image_source: str, apply_privacy_blur: bool = True) -> dict[str, Any]:
    """Run single-frame object detection on a local image path or HTTP(S) image URL and save annotated output."""
    frame = _load_image_from_source(image_source)
    detector = _get_detector()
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
    vs = open_stream(source)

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
        "source": redact_source_url(source),
        "duration_sec": capped_duration,
        "target_label": redact_source_url(target_label),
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
                "event": ev.get("event"),
                "track_id": ev.get("track_id"),
                "backend": ev.get("backend"),
                "inference_ms": ev.get("inference_ms"),
                "detections": dets,
            }
        )

    return {
        "minutes": minutes,
        "label_filter": redact_source_url(label_filter),
        "event_count": len(matched_events),
        "label_counts": counts,
        "events": matched_events[-25:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="coral-birdcam FastMCP server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.transport == "sse":
        if hasattr(mcp, "settings") and hasattr(mcp.settings, "host"):
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.run(transport="sse")
        else:
            mcp.run(transport="sse", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
