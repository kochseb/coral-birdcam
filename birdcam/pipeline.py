from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np
import requests

from .detector import BirdDetector, Detection, DetectionResult
from .sources import VideoSource

logger = logging.getLogger(__name__)


def _compute_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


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
    def __init__(self, city_name: str, api_key: str | None, enable_privacy_blur: bool) -> None:
        self.city_name = city_name
        self.api_key = api_key or ""
        self.enable_privacy_blur = enable_privacy_blur
        self.weather_data = "Weather: Loading..."
        self.last_weather_update = 0.0
        self.bird_count = 0
        self.fps = 0.0
        self.tpu_latency = 0.0

    def update_weather(self) -> None:
        if time.time() - self.last_weather_update <= 900:
            return
        if not self.api_key or "your_" in self.api_key:
            self.weather_data = f"Weather in {self.city_name}: 18C, Clear"
        else:
            try:
                url = (
                    f"http://api.openweathermap.org/data/2.5/weather"
                    f"?q={self.city_name}&appid={self.api_key}&units=metric"
                )
                response = requests.get(url, timeout=5).json()
                temp = response["main"]["temp"]
                desc = response["weather"][0]["description"]
                self.weather_data = f"Weather: {temp}C, {desc.capitalize()}"
            except Exception:
                self.weather_data = "Weather: Unavailable"
        self.last_weather_update = time.time()

    def draw(self, frame: np.ndarray) -> None:
        self.update_weather()
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        padding = 10
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, self.weather_data, (padding, 25), font, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Birds sighted: {self.bird_count}", (w // 3, 25), font, 0.5, (0, 255, 255), 1)

        privacy_text = f"Privacy Filter: {'Active' if self.enable_privacy_blur else 'Off'}"
        p_color = (0, 255, 0) if self.enable_privacy_blur else (0, 0, 255)
        cv2.putText(frame, privacy_text, (2 * w // 3, 25), font, 0.5, p_color, 1)

        cv2.rectangle(frame, (0, h - 25), (260, h), (0, 0, 0), -1)
        sys_info = f"FPS: {self.fps:.1f} | TPU: {self.tpu_latency:.1f}ms"
        cv2.putText(frame, sys_info, (padding, h - 8), font, 0.4, (200, 200, 200), 1)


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
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def send_frame(self, frame: np.ndarray) -> None:
        if self.process and self.process.poll() is None and self.process.stdin is not None:
            try:
                self.process.stdin.write(frame.tobytes())
                return
            except Exception as exc:
                logger.error("FFmpeg write failed: %s", exc)
        logger.warning("Restarting FFmpeg streamer...")
        self._start_ffmpeg()

    def release(self) -> None:
        if self.process:
            if self.process.stdin:
                self.process.stdin.close()
            self.process.wait()


class MJPEGServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8080) -> None:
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

            def do_GET(self) -> None:
                if self.path == "/":
                    html = (
                        "<!doctype html><html><head><title>coral-birdcam</title></head>"
                        "<body style='font-family:sans-serif;background:#111;color:#eee;margin:2rem'>"
                        "<h2>coral-birdcam Live</h2>"
                        "<p><a href='/health.json' style='color:#6cf'>/health.json</a></p>"
                        "<img src='/stream.mjpg' style='max-width:100%;border:1px solid #333'/>"
                        "</body></html>"
                    ).encode("utf-8")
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
                                    lambda: parent._stopped or (parent._latest_jpeg is not None and parent._frame_seq != last_seq),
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
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_error(404)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("MJPEG server listening on http://%s:%d", self.host, self.port)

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
        bird_class_id: int = 14,
        person_class_id: int = 0,
        snapshot_threshold: float = 0.5,
        enable_privacy_blur: bool = False,
        enable_hud: bool = True,
        enable_audio: bool = False,
        youtube_stream_key: str | None = None,
        weather_api_key: str | None = None,
        city_name: str = "Halle (Saale)",
        data_dir: str = "data",
        snapshots_dir: str = "snapshots",
        log_interval_sec: float = 5.0,
        box_hold_sec: float = 0.65,
        draw_all_classes: bool = False,
        sighting_cooldown_sec: float = 5.0,
    ) -> None:
        self.source = source
        self.detector = detector
        self.output_mode = output_mode
        self.port = port
        self.bird_class_id = bird_class_id
        self.person_class_id = person_class_id
        self.snapshot_threshold = snapshot_threshold
        self.enable_privacy_blur = enable_privacy_blur
        self.enable_hud = enable_hud
        self.enable_audio = enable_audio
        self.youtube_stream_key = youtube_stream_key or ""
        self.data_dir = data_dir
        self.snapshots_dir = snapshots_dir
        self.log_interval_sec = log_interval_sec
        self.box_hold_sec = box_hold_sec
        self.draw_all_classes = draw_all_classes
        self.sighting_cooldown_sec = sighting_cooldown_sec

        self.hud = HUDManager(city_name, weather_api_key, enable_privacy_blur)
        self._last_log_time = 0.0
        self._last_logged_labels: tuple[str, ...] | None = None
        self._held_boxes: list[tuple[float, Detection]] = []
        self._last_bird_sighting_time = -1e9

        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.snapshots_dir, exist_ok=True)

        self.jsonl_path = os.path.join(self.data_dir, "detections.jsonl")
        self.latest_frame_path = os.path.join(self.data_dir, "latest_annotated.jpg")

        self._mjpeg: MJPEGServer | None = None
        self._youtube: YouTubeStreamer | None = None

    def _init_output(self, width: int, height: int, fps: int) -> None:
        if self.output_mode == "mjpeg":
            self._mjpeg = MJPEGServer(port=self.port)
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

    def _maybe_log_event(self, result: DetectionResult) -> None:
        now = time.time()
        labels_key = tuple(sorted(d.label for d in result.detections))
        if (
            self._last_log_time > 0.0
            and (now - self._last_log_time) < self.log_interval_sec
            and labels_key == self._last_logged_labels
        ):
            return

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": self.source.raw_source,
            "backend": result.backend,
            "inference_ms": result.inference_ms,
            "detections": [d.to_dict() for d in result.detections],
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")
        self._last_log_time = now
        self._last_logged_labels = labels_key

    def _is_bird(self, det: Detection) -> bool:
        return det.label.lower() == "bird" or det.class_id == self.bird_class_id

    def _upsert_held_box(self, det: Detection, expires_at: float) -> None:
        for idx, (_, existing) in enumerate(self._held_boxes):
            if existing.class_id == det.class_id and _compute_iou(existing.bbox_xyxy, det.bbox_xyxy) > 0.3:
                self._held_boxes[idx] = (expires_at, det)
                return
        self._held_boxes.append((expires_at, det))

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, DetectionResult]:
        annotated = frame.copy()
        result = self.detector.detect(annotated)
        self.hud.tpu_latency = result.inference_ms

        now = time.monotonic()
        self._held_boxes = [(exp, d) for exp, d in self._held_boxes if exp > now]
        had_active_bird = any(self._is_bird(d) for _, d in self._held_boxes)

        bird_detected = False
        snapshot_candidates: list[Detection] = []
        for det in result.detections:
            if self.enable_privacy_blur and det.class_id == self.person_class_id and det.confidence > 0.4:
                annotated = apply_privacy_blur(annotated, det.bbox_xyxy)
                continue

            is_bird = self._is_bird(det)
            if is_bird:
                bird_detected = True
                if det.confidence < self.snapshot_threshold:
                    snapshot_candidates.append(det)

            if is_bird or (self.draw_all_classes and det.class_id != self.person_class_id):
                self._upsert_held_box(det, now + self.box_hold_sec)

        for _, held_det in self._held_boxes:
            _draw_detection_box(annotated, held_det)

        for _ in snapshot_candidates:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            snap_path = os.path.join(self.snapshots_dir, f"bird_lowconf_{ts}.jpg")
            cv2.imwrite(snap_path, annotated)

        if bird_detected and (
            not had_active_bird or (now - self._last_bird_sighting_time) >= self.sighting_cooldown_sec
        ):
            self.hud.bird_count += 1
            self._last_bird_sighting_time = now

        if self.enable_hud:
            self.hud.draw(annotated)

        return annotated, result

    def run(self, max_frames: int | None = None) -> int:
        width, height, fps = self.source.get_dimensions()
        self._init_output(width, height, fps)

        frames_processed = 0
        last_time = time.time()
        try:
            while max_frames is None or frames_processed < max_frames:
                frame = self.source.get_frame()
                if frame is None:
                    if max_frames is not None:
                        break
                    continue

                annotated, result = self.process_frame(frame)
                frames_processed += 1

                now = time.time()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    self.hud.fps = 0.9 * self.hud.fps + 0.1 * (1.0 / dt)

                self._maybe_log_event(result)

                if self.output_mode == "headless":
                    _atomic_write_jpeg(self.latest_frame_path, annotated)
                elif self.output_mode == "mjpeg" and self._mjpeg is not None:
                    self._mjpeg.update(
                        annotated,
                        {
                            "status": "ok",
                            "backend": result.backend,
                            "source": self.source.raw_source,
                            "fps": round(self.hud.fps, 2),
                            "inference_ms": result.inference_ms,
                            "bird_count": self.hud.bird_count,
                            "last_frame_timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                elif self.output_mode == "window":
                    cv2.imshow("coral-birdcam", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                elif self.output_mode == "youtube" and self._youtube is not None:
                    self._youtube.send_frame(annotated)
        except KeyboardInterrupt:
            logger.info("Pipeline interrupted.")
        finally:
            self.source.release()
            if self._mjpeg is not None:
                self._mjpeg.release()
            if self._youtube is not None:
                self._youtube.release()
            if self.output_mode == "window":
                cv2.destroyAllWindows()

        return frames_processed
