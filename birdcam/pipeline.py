from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .classifier import BirdSpeciesClassifier
from .detector import BirdDetector, Detection, DetectionResult
from .sources import VideoSource, redact_source_url
from .tracking import SpeciesWorker, Track, Tracker
from .weather import Weather

logger = logging.getLogger(__name__)


def _draw_detection_box(frame: np.ndarray, det: Detection) -> None:
    x1, y1, x2, y2 = det.bbox_xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    label_text = f"{det.label} {det.confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
    pill_h = th + baseline + 8
    pill_y2 = max(pill_h, y1 - 2)
    pill_y1 = max(0, pill_y2 - pill_h)
    pill_x2 = min(frame.shape[1], x1 + tw + 10)
    cv2.rectangle(frame, (x1, pill_y1), (pill_x2, pill_y2), (0, 0, 0), -1)
    cv2.putText(
        frame,
        label_text,
        (x1 + 5, pill_y2 - baseline - 4),
        font,
        font_scale,
        (0, 255, 0),
        thickness,
    )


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


class HUDManager:
    def __init__(self, backend: str):
        self.backend = backend
        self.bird_count = 0
        self.fps = 0.0
        self.tpu_latency = 0.0

    def draw(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        text = (
            f"{self.fps:.1f} FPS | TPU {self.tpu_latency:.1f} ms | "
            f"{self.backend} | Sightings {self.bird_count}"
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        width = cv2.getTextSize(text, font, 0.5, 1)[0][0]
        scale = 0.5 * min(1, max(1, w - 24) / width)
        cv2.rectangle(frame, (5, h - 33), (min(width + 19, w - 5), h - 5), (15, 20, 17), -1)
        cv2.putText(frame, text, (12, h - 14), font, scale, (235, 245, 240), 1, cv2.LINE_AA)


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


class MJPEGServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8080) -> None:
        self.host = host
        self.port = port
        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._health: dict[str, Any] = {"status": "starting"}
        self._stopped = False

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            timeout = 5

            def handle(self):
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass

            def do_GET(self) -> None:
                if self.path == "/":
                    html = Path(__file__).with_name("live.html").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/health.json":
                    with parent._cond:
                        payload = json.dumps(parent._health).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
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
                            self.wfile.write(b"--frame\r\n")
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpg)))
                            self.end_headers()
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        return
                else:
                    self.send_error(404)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("MJPEG server listening on http://%s:%d", self.host, self.port)

    def update_health(self, health):
        with self._cond:
            self._health = dict(health)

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
        enable_privacy_blur: bool = False,
        enable_hud: bool = True,
        enable_audio: bool = False,
        youtube_stream_key: str | None = None,
        city_name: str = "Halle (Saale)",
        data_dir: str = "data",
        snapshots_dir: str = "snapshots",
        log_interval_sec: float = 5.0,
        box_hold_sec: float = 0.65,
        draw_all_classes: bool = False,
        host: str = "127.0.0.1",
        privacy_threshold: float = 0.55,
        classifier: BirdSpeciesClassifier | None = None,
        species_threshold: float = 0.70,
        max_snapshots: int = 200,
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
        self.draw_all_classes = draw_all_classes
        self.host = host
        self.privacy_threshold = privacy_threshold
        detector.enable_privacy_blur = enable_privacy_blur
        detector.privacy_threshold = privacy_threshold
        self.max_snapshots = max(0, max_snapshots)
        self.species_threshold = species_threshold
        self.worker = SpeciesWorker(classifier) if classifier and classifier.enabled else None
        self.tracker = Tracker(box_hold_sec)
        self.hud = HUDManager(detector.backend)
        self.weather = Weather(city_name) if output_mode == "mjpeg" else None
        self._last_status = -float("inf")
        self._last_state = None
        self.status_path = Path(data_dir) / "runtime_status.json"
        self.safe_source = redact_source_url(source.raw_source)

        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.snapshots_dir, exist_ok=True)

        self.jsonl_path = os.path.join(self.data_dir, "detections.jsonl")
        self.latest_frame_path = os.path.join(self.data_dir, "latest_annotated.jpg")

        self._mjpeg: MJPEGServer | None = None
        self._youtube: YouTubeStreamer | None = None

    def _init_output(self, width: int, height: int, fps: int) -> None:
        if self.output_mode == "mjpeg":
            self._mjpeg = MJPEGServer(host=self.host, port=self.port)
            self.weather.thread.start()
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

    def _health(self, status: str) -> dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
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
        if status != self._last_state or now - self._last_status >= self.log_interval_sec:
            tmp = self.status_path.with_suffix(f".{os.getpid()}.tmp")
            try:
                tmp.write_text(json.dumps(health), encoding="utf-8")
                os.replace(tmp, self.status_path)
            except OSError:
                logger.warning("Cannot publish runtime status")
            self._last_status = now
            self._last_state = status
        if self.weather:
            health["weather"] = self.weather.text
        return health

    def _log_track(self, track: Track, display: Detection):
        if track.hits < 2:
            return
        if not track.sighting_logged:
            self.hud.bird_count += 1
            track.sighting_logged = True
            kind = "sighting"
        elif display.label != "bird" and not track.species_logged:
            kind = "species"
        else:
            return
        det = Detection(track.class_id, "bird", track.det_confidence, track.bbox_xyxy).to_dict()
        if display.label != "bird":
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

    @staticmethod
    def _is_bird(det: Detection) -> bool:
        return det.label.strip().lower() == "bird"

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, DetectionResult]:
        result = self.detector.detect(frame)
        self.hud.tpu_latency = result.inference_ms
        now = time.monotonic()
        birds = [
            d
            for d in result.detections
            if self._is_bird(d) and d.confidence >= self.detector.confidence_threshold
        ]
        seen = self.tracker.update(birds, now)
        if self.worker:
            self.worker.update(frame, self.tracker.tracks, seen, now)

        annotated = frame.copy()
        for det in result.detections:
            if det.label.strip().lower() == "person":
                if self.enable_privacy_blur and det.confidence >= self.privacy_threshold:
                    apply_privacy_blur(annotated, det.bbox_xyxy)
            elif self.draw_all_classes and not self._is_bird(det):
                _draw_detection_box(annotated, det)
        for track in self.tracker.tracks.values():
            display = track.display(self.species_threshold)
            self._log_track(track, display)
            _draw_detection_box(annotated, display)

        for track in seen:
            if (
                self.max_snapshots
                and track.det_confidence < self.snapshot_threshold
                and now - track.last_snapshot >= 5
            ):
                name = f"bird_lowconf_{time.time_ns()}_{track.track_id}.jpg"
                _atomic_write_jpeg(os.path.join(self.snapshots_dir, name), annotated)
                track.last_snapshot = now
                self._prune_snapshots()
        if self.enable_hud:
            self.hud.draw(annotated)
        return annotated, result

    def run(self, max_frames: int | None = None) -> int:
        frames_processed = 0
        try:
            self._init_output(*self.source.get_dimensions())
            self._prune_snapshots()
            last_time = time.monotonic()
            while max_frames is None or frames_processed < max_frames:
                frame = self.source.get_frame()
                if frame is None:
                    if self.source.eof:
                        break
                    self.tracker.update([], time.monotonic())
                    health = self._heartbeat("reconnecting")
                    if self._mjpeg:
                        self._mjpeg.update_health(health)
                    continue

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
            self._heartbeat("stopped")
            self.source.release()
            if self._mjpeg:
                self._mjpeg.release()
            if self._youtube:
                self._youtube.release()
            if self.output_mode == "window":
                cv2.destroyAllWindows()
        return frames_processed
