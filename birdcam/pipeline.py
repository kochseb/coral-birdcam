from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .classifier import BirdSpeciesClassifier
from .detector import (
    BirdDetector,
    Detection,
    DetectionResult,
    _nms_detections,
    trackable,
)
from .discovery import Stream, StreamRegistry
from .metrics import InferenceMetrics
from .sources import STREAM_ERROR_HINTS, VideoSource, sanitize_url_for_display
from .tracking import SpeciesWorker, Track, TrackDisplay, Tracker
from .weather import Weather

logger = logging.getLogger(__name__)


def _detect_pass(
    detector: BirdDetector, frame: np.ndarray, metrics: InferenceMetrics | None
) -> DetectionResult:
    result = detector.detect(frame)
    if metrics is not None and "edgetpu" in result.backend:
        metrics.record_tpu(result.inference_ms)
    return result


def detect_tiled(
    detector: BirdDetector, frame: np.ndarray, frame_index: int, metrics: InferenceMetrics | None = None,
    tile_mode: str = "2x2",
) -> DetectionResult:
    """Run a full pass and one staggered set of overlapping tiles."""
    full = _detect_pass(detector, frame, metrics)
    detections = list(full.detections)
    latency = full.inference_ms
    h, w = frame.shape[:2]
    size, fraction = (3, 0.42) if tile_mode == "3x3" else (2, 0.6)
    tw, th = max(1, round(fraction * w)), max(1, round(fraction * h))
    for row in range(size):
        col = (row + frame_index) % size
        x = round(col * (w - tw) / (size - 1))
        y = round(row * (h - th) / (size - 1))
        result = _detect_pass(detector, frame[y : y + th, x : x + tw], metrics)
        latency += result.inference_ms
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            box = (x1 + x, y1 + y, x2 + x, y2 + y)
            detections.append(Detection(det.class_id, det.label, det.confidence, box))

    return DetectionResult(_nms_detections(detections), round(latency, 3), full.backend)


def _draw_detection_box(frame: np.ndarray, det: TrackDisplay) -> None:
    x1, y1, x2, y2 = det.bbox_xyxy
    color = (0, 255, 0) if det.class_label == "bird" else (0, 191, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    width = max(1, frame.shape[1] - 12)
    text = det.text
    lines = text.split(" | ") if cv2.getTextSize(text, font, scale, thickness)[0][0] > width else [text]
    longest = max(lines, key=lambda line: cv2.getTextSize(line, font, scale, thickness)[0][0])
    (tw, th), baseline = cv2.getTextSize(longest, font, scale, thickness)
    if tw > width:
        scale *= width / tw
        (tw, th), baseline = cv2.getTextSize(longest, font, scale, thickness)
    line_h = th + baseline + 8
    left = max(0, min(x1, frame.shape[1] - tw - 10))
    top = max(0, y1 - 2 - line_h * len(lines))
    cv2.rectangle(frame, (left, top), (left + tw + 10, top + line_h * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        origin = (left + 5, top + i * line_h + th + 4)
        cv2.putText(frame, line, origin, font, scale, color, thickness)


def apply_privacy_blur(frame: np.ndarray, box: tuple[int, int, int, int] | list[int]) -> np.ndarray:
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame

    roi_w, roi_h = x2 - x1, y2 - y1
    temp = cv2.resize(roi, (max(1, roi_w // 15), max(1, roi_h // 15)), interpolation=cv2.INTER_NEAREST)
    pixelated = cv2.resize(temp, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
    frame[y1:y2, x1:x2] = pixelated
    return frame


class SessionLog:
    """One mutable row per confirmed track. Track IDs survive camera changes."""

    fields = (
        "timestamp_utc", "source_url", "city", "track_id", "class_label", "det_confidence",
        "species", "species_confidence", "x1", "y1", "x2", "y2",
    )

    def __init__(self, limit: int = 10_000):
        self._rows: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._limit = limit

    def record(self, track: Track, source: str, city: str, species: tuple[str, float] | None):
        with self._lock:
            if not track.sighting_logged:
                x1, y1, x2, y2 = track.bbox_xyxy
                self._rows[track.track_id] = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "source_url": source, "city": city, "track_id": track.track_id,
                    "class_label": track.class_label, "det_confidence": track.peak_confidence,
                    "species": None, "species_confidence": None, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                }
                if len(self._rows) > self._limit:
                    self._rows.popitem(last=False)
            row = self._rows.get(track.track_id)
            if row is not None:
                row["det_confidence"] = track.peak_confidence
                if species and species[1] > (row["species_confidence"] or 0):
                    row["species"], row["species_confidence"] = species

    @staticmethod
    def _cell(value):
        # A city or custom label can otherwise be interpreted as a spreadsheet formula.
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    def csv_bytes(self) -> bytes:
        with self._lock:
            rows = [row.copy() for row in self._rows.values()]
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(self.fields)
        for row in rows:
            writer.writerow(self._cell(row[key]) for key in self.fields)
        return buffer.getvalue().encode("utf-8")


class CountWindow:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.started = datetime.now(timezone.utc).isoformat()
            self.start_time = time.monotonic()
            self.visits = {}
            self.groups = set()

    def observe(self, seen, displays):
        visible = {t.track_id for t in seen if t.hits >= 2 and t.class_label == "bird"}
        stamp = datetime.now(timezone.utc).isoformat()
        with self.lock:
            if len(visible) > 1:
                self.groups.add(frozenset(visible))
            for track, display in displays:
                key = track.track_id
                if key in visible:
                    row = self.visits.setdefault(key, [stamp, stamp, "Unclassified bird", 0.0])
                    row[1] = stamp
                    if row[2] == "Unclassified bird":
                        row[3] = max(row[3], track.det_confidence)
                if key in self.visits and track.class_label == "bird" and display.label != "bird":
                    row = self.visits[key]
                    if row[2] == "Unclassified bird" or display.confidence > row[3]:
                        row[2:] = [display.label, display.confidence]

    def report(self, streams, weather):
        with self.lock:
            started = self.started
            duration = round((time.monotonic() - self.start_time) / 60, 2)
            visits = {k: tuple(v) for k, v in self.visits.items()}
            groups = tuple(self.groups)
        rows = {}
        for first, last, label, score in visits.values():
            row = rows.setdefault(label, {
                "species_label": label, "peak_simultaneous_count": 1, "confirmed_tracks": 0,
                "max_confidence": 0.0, "first_seen_utc": first, "last_seen_utc": last,
            })
            row["confirmed_tracks"] += 1
            row["last_seen_utc"] = max(last, row["last_seen_utc"])
            row["max_confidence"] = max(score, row["max_confidence"])
        for group in groups:
            for label, count in Counter(visits[k][2] for k in group).items():
                row = rows[label]
                row["peak_simultaneous_count"] = max(count, row["peak_simultaneous_count"])
        return {
            "session_started_utc": started, "observation_duration_min": duration,
            **streams.observation_site(), "weather_summary": weather,
            "species": sorted(rows.values(), key=lambda r: (-r["peak_simultaneous_count"], r["species_label"])),
        }

    @staticmethod
    def csv_bytes(report):
        rows = report.pop("species")
        fields = ("species_label", "peak_simultaneous_count", "confirmed_tracks", "max_confidence",
                  "first_seen_utc", "last_seen_utc")
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow([*fields, *report])
        for row in rows:
            writer.writerow(SessionLog._cell(value) for value in [*(row[k] for k in fields), *report.values()])
        return buffer.getvalue().encode("utf-8")


class HUDManager:
    def __init__(self, backend: str):
        self.backend = backend
        self.bird_count = 0
        self.fps = 0.0
        self.tpu_latency = 0.0

    @staticmethod
    def _pill(frame: np.ndarray, text: str, bottom: int, right: bool = False) -> int:
        font = cv2.FONT_HERSHEY_SIMPLEX
        w = frame.shape[1]
        scale = 0.5
        width = cv2.getTextSize(text, font, scale, 1)[0][0] + 22
        # Some OpenCV builds round the font size to whole pixels.
        while width > w - 10 and scale > 0.02:
            scale *= min(0.95, (w - 32) / (width - 22))
            width = cv2.getTextSize(text, font, scale, 1)[0][0] + 22
        width = min(w - 10, max(28, width))
        x = w - width - 5 if right else 5
        roi = frame[bottom - 28:bottom, x:x + width]
        overlay = roi.copy()
        color = (15, 20, 17)
        cv2.rectangle(overlay, (13, 0), (width - 14, 27), color, -1)
        for center in (13, width - 14):
            cv2.circle(overlay, (center, 14), 13, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.76, roi, 0.24, 0, dst=roi)
        cv2.putText(roi, text, (11, 19), font, scale, (235, 245, 240), 1, cv2.LINE_AA)
        return width

    def draw(self, frame: np.ndarray, last: tuple[str, float] | None = None) -> None:
        h, w = frame.shape[:2]
        if h < 33 or w < 40:
            return
        text = (
            f"{self.fps:.1f} FPS | TPU {self.tpu_latency:.1f} ms | "
            f"{self.backend} | Sightings {self.bird_count}"
        )
        bottom = h - 5
        if last:
            label = f"Last: {last[0]} {last[1]:.0%}"
            right_width = self._pill(frame, label, bottom, right=True)
            left_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 22
            if left_width + right_width + 16 > w:
                if h < 66:
                    return
                bottom -= 33
        self._pill(frame, text, bottom)


class YouTubeStreamer:
    def __init__(
        self,
        youtube_url: str,
        width: int,
        height: int,
        fps: int,
        enable_audio: bool = False,
        camera_url: str | None = None,
    ) -> None:
        self.youtube_url = youtube_url
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_audio = enable_audio
        self.camera_url = camera_url
        self.process: subprocess.Popen[bytes] | None = None
        self._start_ffmpeg()

    def _start_ffmpeg(self) -> None:
        command = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
        ]
        if self.enable_audio and self.camera_url:
            command += ["-i", self.camera_url]

        command += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-b:v",
            "4000k",
            "-maxrate",
            "4000k",
            "-bufsize",
            "8000k",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(self.fps * 2),
        ]

        if self.enable_audio and self.camera_url:
            command += ["-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        else:
            command += ["-an"]

        command += ["-f", "flv", self.youtube_url]
        logger.info("Starting FFmpeg RTMP streamer (audio=%s)", self.enable_audio)
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def send_frame(self, frame: np.ndarray) -> None:
        if self.process and self.process.poll() is None and self.process.stdin is not None:
            try:
                self.process.stdin.write(frame.tobytes())
                return
            except OSError:
                logger.error("FFmpeg write failed")
        logger.warning("Restarting FFmpeg streamer...")
        self.release()
        self._start_ffmpeg()

    def release(self) -> None:
        if self.process:
            try:
                if self.process.stdin:
                    self.process.stdin.close()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()


_DISCONNECTS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)


class DashboardHTTPServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # Disconnects can also happen in socket setup or finish(), outside handle().
        if not isinstance(sys.exc_info()[1], _DISCONNECTS):
            super().handle_error(request, client_address)


class MJPEGServer:
    def __init__(
        self,
        streams: StreamRegistry,
        settings: Callable[..., dict],
        metrics: InferenceMetrics,
        host: str = "127.0.0.1",
        port: int = 8080,
        session: SessionLog | None = None,
        science: CountWindow | None = None,
    ) -> None:
        session = session or SessionLog()
        science = science or CountWindow()
        self.host = host
        self.port = port
        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._health: dict[str, Any] = {
            "status": "starting", "stream_error_kind": None, "stream_error_hint": "",
        }
        self._stopped = False

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            timeout = 5

            def handle(self):
                try:
                    super().handle()
                except _DISCONNECTS:
                    pass

            def _json(self, data: dict, status: int = 200) -> None:
                payload = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _state(self) -> dict:
                return {**streams.state(), **settings()}

            def do_DELETE(self) -> None:
                prefix = "/api/sources/"
                try:
                    removed = self.path.startswith(prefix) and streams.remove(self.path[len(prefix):])
                except OSError:
                    self._json({"error": "Could not update camera storage."}, 500)
                    return
                if removed:
                    self._json(self._state())
                else:
                    self._json({"error": "Unknown camera."}, 404)

            def do_POST(self) -> None:
                if self.path == "/api/citizen-science/reset":
                    science.reset()
                    self._json(science.report(streams, parent._health.get("weather", "")))
                    return
                if self.path == "/api/streams/refresh":
                    accepted = streams.refresh()
                    self._json(self._state(), 200 if accepted else 429)
                    return
                if self.path not in ("/api/source", "/api/settings", "/api/pause"):
                    self.send_error(404)
                    return
                if self.headers.get_content_type() != "application/json":
                    self._json({"error": "Expected JSON"}, 415)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 2048:
                        raise ValueError
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        raise TypeError
                    if self.path == "/api/settings":
                        updated = settings(body)
                        self._json({**streams.state(), **updated})
                        return
                    if self.path == "/api/pause":
                        accepted = streams.request_pause(body.get("paused"))
                    else:
                        accepted = streams.request_switch(
                            body.get("url", body.get("source")), body.get("city", ""), source_id=body.get("source_id"),
                            label=body.get("label", ""), source_mode=body.get("source_mode", "auto"),
                        )
                except OSError:
                    self._json({"error": "Could not save camera."}, 500)
                    return
                except (ValueError, TypeError, RecursionError, OverflowError):
                    error = {
                        "/api/settings": "Invalid settings",
                        "/api/pause": "Expected a paused boolean",
                        "/api/source": "Invalid camera address, file or source details.",
                    }[self.path]
                    self._json({"error": error}, 400)
                    return
                self._json(self._state(), 202 if accepted else 409)

            def do_GET(self) -> None:
                if self.path == "/":
                    html = Path(__file__).with_name("live.html").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/api/citizen-science":
                    self._json(science.report(streams, parent._health.get("weather", "")))
                elif self.path in ("/api/session.csv", "/api/citizen-science.csv"):
                    name = "session" if self.path == "/api/session.csv" else "citizen_science"
                    payload = session.csv_bytes() if name == "session" else science.csv_bytes(
                        science.report(streams, parent._health.get("weather", ""))
                    )
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="coral_birdcam_{name}_{stamp}.csv"')
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/api/streams":
                    self._json(self._state())
                elif self.path == "/health.json":
                    with parent._cond:
                        health = parent._health
                    # The capture thread may be blocked reconnecting. Age out
                    # completed passes even when no new frame arrives.
                    current = {**health, **settings()}
                    if not health.get("paused"):
                        current.update(metrics.snapshot())
                    pending = streams.pending is not None
                    if pending:
                        current.update(stream_error_kind=None, stream_error_hint="")
                    if pending or not current["species_enabled"]:
                        current.update(last_top_species=None, last_top_species_conf=None)
                    self._json(current)
                elif self.path.partition("?")[0] == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    self.wfile.write(b"--frame\r\n")
                    last_seq = -1
                    try:
                        while not parent._stopped:
                            with parent._cond:
                                parent._cond.wait_for(
                                    lambda last_seq=last_seq: (
                                        parent._stopped
                                        or (parent._latest_jpeg is not None and parent._frame_seq != last_seq)
                                    ),
                                    timeout=1.0,
                                )
                                if parent._stopped:
                                    break
                                jpg = parent._latest_jpeg
                                last_seq = parent._frame_seq
                            if jpg is None:
                                continue
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpg)))
                            self.end_headers()
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n--frame\r\n")
                    except _DISCONNECTS:
                        return
                else:
                    self.send_error(404)

        self._server = DashboardHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("MJPEG server listening on http://%s:%d", self.host, self.port)

    def update_health(self, health):
        with self._cond:
            self._health = dict(health)
            if health["status"] == "switching":
                self._latest_jpeg = None

    def update(self, frame: np.ndarray, health: dict[str, Any]) -> None:
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            return
        with self._cond:
            self._latest_jpeg = encoded.tobytes()
            self._frame_seq += 1
            self._health = dict(health)
            self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()


def _atomic_write_jpeg(path: str, frame: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG for {path}")
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as fh:
        fh.write(encoded.tobytes())
    os.replace(tmp_path, path)


class BirdcamPipeline:
    def __init__(
        self,
        source: VideoSource,
        detector: BirdDetector,
        output_mode: str = "headless",
        port: int = 8080,
        snapshot_threshold: float = 0.5,
        enable_privacy_blur: bool = True,
        enable_hud: bool = True,
        enable_audio: bool = False,
        youtube_stream_key: str | None = None,
        city_name: str | None = None,
        data_dir: str = "data",
        snapshots_dir: str = "snapshots",
        log_interval_sec: float = 5.0,
        box_hold_sec: float = 0.65,
        draw_all_classes: bool = False,
        host: str = "127.0.0.1",
        privacy_threshold: float = 0.55,
        classifier: BirdSpeciesClassifier | None = None,
        species_threshold: float = 0.30,
        max_snapshots: int = 200,
        tile_mode: str = "auto",
        class_mode: str = "birds",
    ) -> None:
        self.source = source
        self.detector = detector
        self.output_mode = output_mode
        self.port = port
        self.snapshot_threshold = snapshot_threshold
        self.enable_privacy_blur = enable_privacy_blur
        self.enable_hud = enable_hud
        self.enable_audio = enable_audio
        self.youtube_stream_key = youtube_stream_key or ""
        self.data_dir = data_dir
        self.snapshots_dir = snapshots_dir
        self.log_interval_sec = log_interval_sec
        self.class_mode = "all" if draw_all_classes else class_mode
        if self.class_mode not in ("birds", "wildlife", "all"):
            raise ValueError("Invalid class mode")
        self.host = host
        self.privacy_threshold = privacy_threshold
        detector.enable_privacy_blur = enable_privacy_blur
        detector.privacy_threshold = privacy_threshold
        self.max_snapshots = max(0, max_snapshots)
        self.species_threshold = species_threshold
        self._settings_lock = threading.Lock()
        self.metrics = InferenceMetrics()
        self.worker = SpeciesWorker(classifier, self.metrics) if classifier and classifier.enabled else None
        self.species_enabled = self.worker is not None
        self.tracker = Tracker(box_hold_sec)
        self.hud = HUDManager(detector.backend)
        self.tile_mode = tile_mode
        self._frame_index = 0
        self.streams = (
            StreamRegistry(
                source.raw_source, city_name, source.youtube_info, data_dir=Path(data_dir),
                blocked=source.last_stream_error_kind == "youtube_bot_block", source_mode=source.source_mode,
            ) if output_mode == "mjpeg" else None
        )
        self.source.loop = self.streams is not None
        self.city = self.streams.state()["city"] if self.streams else city_name or ""
        self.session = SessionLog()
        self.science = CountWindow()
        self.width = self.height = self.blurred = 0
        self.stage1 = deque(maxlen=60)
        self.stream_start = time.monotonic()
        self.effective_mode = "off"
        self._storage = {"platform_tag": f"{platform.system()} {platform.machine()}",
                         "python_version": platform.python_version()}
        self._next_storage = -float("inf")
        self.weather: Weather | None = None
        self._last_status = -float("inf")
        self._last_state = None
        self.status_path = Path(data_dir) / "runtime_status.json"
        self.safe_source = sanitize_url_for_display(source.raw_source)

        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.snapshots_dir, exist_ok=True)

        self.jsonl_path = os.path.join(self.data_dir, "detections.jsonl")
        self.latest_frame_path = os.path.join(self.data_dir, "latest_annotated.jpg")

        self._mjpeg: MJPEGServer | None = None
        self._youtube: YouTubeStreamer | None = None

    def _init_output(self, width: int, height: int, fps: int) -> None:
        if self.output_mode == "mjpeg":
            self._mjpeg = MJPEGServer(
                self.streams, self.settings, self.metrics, host=self.host, port=self.port,
                session=self.session, science=self.science,
            )
            if self.source.last_stream_error_kind != "youtube_bot_block":
                self._set_weather(self.city)
        elif self.output_mode == "youtube":
            if not self.youtube_stream_key:
                raise ValueError("YOUTUBE_STREAM_KEY is required for youtube output mode.")
            youtube_url = f"rtmp://a.rtmp.youtube.com/live2/{self.youtube_stream_key}"
            self._youtube = YouTubeStreamer(
                youtube_url=youtube_url,
                width=width,
                height=height,
                fps=fps,
                enable_audio=self.enable_audio,
                camera_url=self.source.raw_source,
            )

    def _set_weather(self, city: str) -> None:
        if self.weather:
            self.weather.close()
        self.weather = Weather(city) if city else None
        if self.weather:
            self.weather.thread.start()

    def _switch_source(self, stream: Stream) -> np.ndarray | None:
        """Only called on the capture thread. Keep the first decoded frame."""
        with self._settings_lock:
            if self.worker:
                self.worker.reset()
            self.tracker.tracks.clear()
        self._frame_index = 0
        if self._mjpeg:
            self._mjpeg.update_health(self._heartbeat("switching"))
        # release() leaves the original VideoSource able to reconnect on its
        # next get_frame(), including a fresh yt-dlp resolution on rollback.
        self.source.release()
        candidate = None
        try:
            candidate = VideoSource(stream.url, source_mode=stream.source_mode)
            candidate.loop = True
            frame = candidate.get_frame(wait_on_error=False)
            blocked = candidate.last_stream_error_kind == "youtube_bot_block"
            if frame is None and not blocked:
                raise RuntimeError("No decodable frame")
        except (OSError, RuntimeError, ValueError, cv2.error):
            if candidate is not None:
                candidate.release()
            logger.warning("Cannot switch to %s, restoring previous source", sanitize_url_for_display(stream.url))
            kind = candidate.last_stream_error_kind if candidate else None
            self.streams.complete(None, hint=STREAM_ERROR_HINTS.get(kind, ""))
            return None
        self.stream_start = time.monotonic()
        self.stage1.clear()
        self.width = self.height = 0
        self.effective_mode = "off"
        self.source = candidate
        self.safe_source = sanitize_url_for_display(stream.url)
        self.city = stream.city
        if not blocked:
            self._set_weather(self.city)
        self.streams.complete(stream, candidate.youtube_info, blocked=blocked)
        return frame

    def settings(self, changes: dict | None = None) -> dict:
        """Validate the entire request before applying it between inference frames."""
        with self._settings_lock:
            if changes is not None:
                allowed = {"class_mode", "confidence", "tile_mode", "species_enabled", "species_threshold"}
                if not changes or changes.keys() - allowed:
                    raise ValueError("Invalid settings")
                class_mode = changes.get("class_mode", self.class_mode)
                if class_mode not in ("birds", "wildlife", "all"):
                    raise ValueError("Invalid class mode")
                mode = changes.get("tile_mode", self.tile_mode)
                if mode not in ("auto", "off", "2x2", "3x3"):
                    raise ValueError("Invalid tile mode")
                enabled = changes.get("species_enabled", self.species_enabled)
                if not isinstance(enabled, bool) or (enabled and self.worker is None):
                    raise ValueError("Invalid or unavailable species setting")
                for key in ("confidence", "species_threshold"):
                    if key in changes:
                        value = changes[key]
                        if type(value) not in (int, float) or not math.isfinite(value):
                            raise ValueError(f"Expected finite {key}")

                if "confidence" in changes:
                    self.detector.confidence_threshold = max(0.15, min(0.85, float(changes["confidence"])))
                if "species_threshold" in changes:
                    self.species_threshold = max(0.10, min(0.90, float(changes["species_threshold"])))
                if self.species_enabled and not enabled:
                    self.worker.reset()
                    for track in self.tracker.tracks.values():
                        track.votes.clear()
                        track.last_job = -float("inf")
                self.species_enabled = enabled
                if class_mode != self.class_mode:
                    self.class_mode = class_mode
                    self.tracker.tracks = {
                        k: t for k, t in self.tracker.tracks.items() if trackable(t.class_label, class_mode)
                    }
                self.tile_mode = mode
            active = self.worker if self.species_enabled else None
            return {
                "confidence": self.detector.confidence_threshold,
                "species_available": self.worker is not None,
                "species_enabled": self.species_enabled,
                "species_threshold": self.species_threshold,
                "species_backend": active.backend if active else "disabled",
                "species_ms": active.last_ms if active else 0.0,
                "tile_mode": self.tile_mode,
                "class_mode": self.class_mode,
                "privacy_blur": self.enable_privacy_blur,
            }

    def _telemetry(self):
        now = time.monotonic()
        if now >= self._next_storage:
            self._next_storage = now + 5
            try:
                self._storage["detections_log_bytes"] = os.path.getsize(self.jsonl_path)
            except OSError:
                self._storage["detections_log_bytes"] = 0
            try:
                self._storage["snapshots_count"] = sum(
                    p.is_file() and not p.name.startswith(".") for p in Path(self.snapshots_dir).iterdir()
                )
            except OSError:
                self._storage["snapshots_count"] = 0
            try:
                self._storage["disk_free_gb"] = round(shutil.disk_usage(self.data_dir).free / 1e9, 1)
            except OSError:
                self._storage["disk_free_gb"] = None
        return {
            **self._storage, "frame_width": self.width, "frame_height": self.height,
            "source_kind": self.source.source_kind, "reconnect_count": self.source.reconnect_count,
            "stream_uptime_sec": int(now - self.stream_start),
            "stage1_ms": round(sum(self.stage1) / max(1, len(self.stage1)), 3),
            "tile_mode_effective": self.effective_mode,
            "passes_per_frame": {"off": 1, "2x2": 3, "3x3": 4}[self.effective_mode],
            "privacy_blur_active": self.enable_privacy_blur, "privacy_blurred_frames": self.blurred,
            "session_confirmed_sightings": self.hud.bird_count,
        }

    def _health(self, status: str) -> dict[str, Any]:
        settings = self.settings()
        top = self.worker.last_top if settings["species_enabled"] else None
        paused = status in ("paused", "paused_on_error")
        kind = self.source.last_stream_error_kind if status in ("reconnecting", "paused_on_error") else None
        metrics = self.metrics.snapshot()
        if paused:
            metrics.update(tpu_load_pct=0.0, tpu_passes_per_sec=0, per_pass_ms=0.0, cpu_species_ms=0.0)
        return {
            **settings,
            **metrics,
            **self._telemetry(),
            "paused": paused,
            "last_top_species": top[0] if top else None,
            "last_top_species_conf": top[1] if top else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "stream_error_kind": kind,
            "stream_error_hint": STREAM_ERROR_HINTS.get(kind, ""),
            "backend": self.detector.backend,
            "ready": self.detector.ready and status == "live",
            "source": self.safe_source,
            "fps": round(self.hud.fps, 2),
            "inference_ms": self.hud.tpu_latency,
            "bird_count": self.hud.bird_count,
            "active_tracks": len(self.tracker.tracks),
        }

    def _heartbeat(self, status: str) -> dict[str, Any]:
        health = self._health(status)
        now = time.monotonic()
        state = (status, health["stream_error_kind"])
        if state != self._last_state or now - self._last_status >= self.log_interval_sec:
            tmp = self.status_path.with_suffix(f".{os.getpid()}.tmp")
            try:
                tmp.write_text(json.dumps(health), encoding="utf-8")
                os.replace(tmp, self.status_path)
            except OSError:
                logger.warning("Cannot publish runtime status")
            self._last_status = now
            self._last_state = state
        if self.weather:
            health["weather"] = self.weather.text
        return health

    def _log_track(self, track: Track, display: Detection):
        if track.hits < 2:
            return
        species = None
        if track.class_label == "bird" and display.label != "bird":
            species = display.label, display.confidence
        self.session.record(track, self.safe_source, self.city, species)
        if not track.sighting_logged:
            self.hud.bird_count += 1
            track.sighting_logged = True
            kind = "sighting"
        elif species and not track.species_logged:
            kind = "species"
        else:
            return
        det = Detection(track.class_id, track.class_label, track.det_confidence, track.bbox_xyxy).to_dict()
        if species:
            track.species_logged = True
            det.update(species=display.label, species_confidence=display.confidence)
        event = dict(self._health("live"), event=kind, track_id=track.track_id, detections=[det])
        line = (json.dumps(event) + "\n").encode()
        path = Path(self.jsonl_path)
        if path.exists() and path.stat().st_size + len(line) > 10 * 1024**2:
            path.replace(self.jsonl_path + ".1")
        with path.open("ab") as fh:
            fh.write(line)

    def _prune_snapshots(self):
        files = sorted(Path(self.snapshots_dir).glob("*.jpg"), key=lambda p: (p.stat().st_mtime_ns, p.name))
        for path in files[: max(0, len(files) - self.max_snapshots)]:
            path.unlink(missing_ok=True)

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, DetectionResult]:
        with self._settings_lock:
            self.height, self.width = frame.shape[:2]
            mode = self.tile_mode
            if mode == "auto":
                mode = "2x2" if self.width >= 960 and "edgetpu" in self.detector.backend else "off"
            self.effective_mode = mode
            start = time.perf_counter()
            confidence = self.detector.confidence_threshold
            if mode != "off":
                result = detect_tiled(self.detector, frame, self._frame_index, self.metrics, mode)
            else:
                full = _detect_pass(self.detector, frame, self.metrics)
                result = DetectionResult(_nms_detections(full.detections), full.inference_ms, full.backend)
            self.stage1.append((time.perf_counter() - start) * 1000)
            self._frame_index += 1
            self.hud.tpu_latency = result.inference_ms
            now = time.monotonic()
            visible = [
                d for d in result.detections if d.confidence >= confidence and trackable(d.label, self.class_mode)
            ]
            seen = self.tracker.update(visible, now)
            expired = []
            last_hit = None
            if self.species_enabled:
                expired = self.worker.update(frame, self.tracker.tracks, seen, now, self.species_threshold)
                for track in expired:
                    display = track.display(self.species_threshold)
                    if display.label != "bird":
                        self.session.record(track, self.safe_source, self.city, (display.label, display.confidence))
                last_hit = self.worker.last_hit
            displays = [
                (track, track.display(self.species_threshold, self.species_enabled))
                for track in self.tracker.tracks.values()
            ]

            self.science.observe(seen, displays + [(t, t.display(self.species_threshold)) for t in expired])

        annotated = frame.copy()
        blurred = False
        for det in result.detections:
            if (
                self.enable_privacy_blur
                and det.label.strip().lower() == "person"
                and det.confidence >= self.privacy_threshold
            ):
                apply_privacy_blur(annotated, det.bbox_xyxy)
                blurred = True
        self.blurred += int(blurred)
        for track, display in displays:
            self._log_track(track, display)
            _draw_detection_box(annotated, display)

        for track in seen:
            if (
                track.class_label == "bird"
                and self.max_snapshots
                and track.det_confidence < self.snapshot_threshold
                and now - track.last_snapshot >= 5
            ):
                name = f"bird_lowconf_{time.time_ns()}_{track.track_id}.jpg"
                _atomic_write_jpeg(os.path.join(self.snapshots_dir, name), annotated)
                track.last_snapshot = now
                self._prune_snapshots()
        if self.enable_hud:
            self.hud.draw(annotated, last_hit)
        return annotated, result

    def _pause_capture(self, status: str) -> None:
        self.source.release()
        self._set_weather("")
        with self._settings_lock:
            self.tracker.tracks.clear()
            if self.worker:
                self.worker.reset()
        self._frame_index = 0
        self.hud.fps = self.hud.tpu_latency = 0.0
        health = self._heartbeat(status)
        if self._mjpeg:
            placeholder = np.full((360, 640, 3), (18, 24, 21), np.uint8)
            for text, y, scale in (("Stream paused", 172, 1.0), ("Select a camera or tap Resume", 214, 0.6)):
                width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
                cv2.putText(placeholder, text, ((640 - width) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, (205, 225, 209), 1, cv2.LINE_AA)
            self._mjpeg.update(placeholder, health)

    def _wait_for_retry(self) -> None:
        # Keep servicing Windows shutdown signals while reconnecting.
        remaining = self.source.retry_delay
        while remaining > 0:
            interval = min(remaining, 0.5)
            if self.streams:
                if self.streams.switch_event.wait(interval):
                    break
            else:
                time.sleep(interval)
            remaining -= interval

    def run(self, max_frames: int | None = None) -> int:
        frames_processed = 0
        paused = None
        try:
            self._init_output(*self.source.get_dimensions())
            self._prune_snapshots()
            last_time = time.monotonic()
            while max_frames is None or frames_processed < max_frames:
                frame_start = time.monotonic()
                pending, pause = self.streams.control() if self.streams else (None, None)
                if pending:
                    frame = self._switch_source(pending)
                    paused = None
                    if frame is None:
                        # Keep a paused or blocked camera paused on rollback.
                        continue
                elif pause:
                    if paused != pause:
                        self._pause_capture(pause)
                        paused = pause
                    elif time.monotonic() - self._last_status >= self.log_interval_sec:
                        self._mjpeg.update_health(self._heartbeat(pause))
                    self.streams.switch_event.wait(0.5)
                    continue
                else:
                    if paused:
                        self.source.resume()
                        last_time = time.monotonic()
                        paused = None
                    frame = self.source.get_frame(wait_on_error=False)
                if frame is None:
                    if self.source.last_stream_error_kind == "youtube_bot_block" or (
                        self.streams and self.source.eof and self.source.last_stream_error_kind
                    ):
                        if self.streams:
                            self.streams.block()
                            continue
                        paused = "paused_on_error"
                        self._pause_capture(paused)
                        break
                    if self.source.eof:
                        break
                    with self._settings_lock:
                        self.tracker.update([], time.monotonic())
                    health = self._heartbeat("reconnecting")
                    if self._mjpeg:
                        self._mjpeg.update_health(health)
                    self._wait_for_retry()
                    continue

                if self.streams and self.city and not self.weather:
                    self._set_weather(self.city)
                annotated, _ = self.process_frame(frame)
                frames_processed += 1
                now = time.monotonic()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    self.hud.fps = 0.9 * self.hud.fps + 0.1 / dt
                health = self._heartbeat("live")
                if self.output_mode == "headless":
                    _atomic_write_jpeg(self.latest_frame_path, annotated)
                elif self._mjpeg:
                    self._mjpeg.update(annotated, health)
                    if not self.source.live and not self.source.eof and self.source.cap is not None:
                        # Pace local video at its recorded frame rate without delaying controls.
                        fps = self.source.get_dimensions()[2]
                        self.streams.switch_event.wait(max(0, 1 / fps - (time.monotonic() - frame_start)))
                elif self.output_mode == "window":
                    cv2.imshow("coral-birdcam", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                elif self._youtube:
                    self._youtube.send_frame(annotated)
        except KeyboardInterrupt:
            logger.info("Pipeline interrupted.")
        finally:
            if self.worker:
                self.worker.close()
            if self.weather:
                self.weather.close()
            if self.streams or paused != "paused_on_error":
                self._heartbeat("stopped")
            self.source.release()
            if self._mjpeg:
                self._mjpeg.release()
            if self._youtube:
                self._youtube.release()
            if self.output_mode == "window":
                cv2.destroyAllWindows()
        return frames_processed
