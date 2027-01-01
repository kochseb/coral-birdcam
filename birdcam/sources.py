from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
_YTDLP_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "twitch.tv", "www.twitch.tv")


def redact_source_url(source: str) -> str:
    return re.sub(r"(?i)([a-z][a-z0-9+.-]*://)[^/?#\s]*@", r"\1", source)


def is_web_stream_url(source: str) -> bool:
    if not source.startswith(("http://", "https://")):
        return False
    parsed = urlparse(source)
    host = (parsed.hostname or "").lower()
    if any(host == h or host.endswith(f".{h}") for h in _YTDLP_HOSTS):
        return True
    return parsed.path.lower().endswith(".m3u8")


def _find_yt_dlp_binary() -> str | None:
    candidates = [
        os.path.join(".venv", "Scripts", "yt-dlp.exe"),
        os.path.join(".venv", "bin", "yt-dlp"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("yt-dlp")


def resolve_stream_url(source: str) -> str:
    if not is_web_stream_url(source):
        return source

    yt_dlp_bin = _find_yt_dlp_binary()
    command = [yt_dlp_bin] if yt_dlp_bin else [sys.executable, "-m", "yt_dlp"]
    try:
        proc = subprocess.run(
            command + ["-f", "best[height<=720]/best", "-g", "--", source],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        for line in proc.stdout.splitlines():
            if line.strip():
                return line.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    raise RuntimeError("yt-dlp could not resolve video stream") from None


class VideoSource:
    def __init__(
        self,
        source: str | int | None = None,
        reconnect_backoff: float = 1.0,
        max_backoff: float = 10.0,
    ) -> None:
        self.raw_source = "synthetic" if source is None or str(source).strip() == "" else str(source).strip()
        self.reconnect_backoff = reconnect_backoff
        self.max_backoff = max_backoff
        self._current_backoff = reconnect_backoff

        self.cap: cv2.VideoCapture | None = None
        self._static_frame: np.ndarray | None = None
        self._is_synthetic = self.raw_source.lower() == "synthetic"
        self.live = self.raw_source.isdigit() or "://" in self.raw_source
        self.eof = False
        self._web = is_web_stream_url(self.raw_source)
        self._resolved_at = 0.0
        self._resolved_source: str | int = self.raw_source
        self._frame_idx = 0

        self._connect()
        self._pending_failure = self.cap is None

    def _connect(self) -> None:
        if self._is_synthetic:
            return

        if not self.live and os.path.isfile(self.raw_source):
            ext = os.path.splitext(self.raw_source)[1].lower()
            if ext in _IMAGE_EXTENSIONS:
                img = cv2.imread(self.raw_source)
                if img is None:
                    raise RuntimeError(f"Failed to read image file: {self.raw_source}")
                self._static_frame = img
                return

        if self.raw_source.isdigit():
            self._resolved_source = int(self.raw_source)
        elif self._web:
            try:
                self._resolved_source = resolve_stream_url(self.raw_source)
                self._resolved_at = time.monotonic()
            except RuntimeError:
                logger.warning("Cannot resolve %s", redact_source_url(self.raw_source))
                return
        else:
            self._resolved_source = self.raw_source

        logger.info("Opening video source: %s", redact_source_url(self.raw_source))
        # Native FFmpeg diagnostics can include the original credentials.
        if self.live and not self.raw_source.isdigit():
            os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
            self.cap = cv2.VideoCapture(
                self._resolved_source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    10000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    10000,
                ],
            )
        else:
            self.cap = cv2.VideoCapture(self._resolved_source)
        if not self.cap.isOpened():
            logger.error("Failed to open video source: %s", redact_source_url(self.raw_source))
            if not self.live:
                self.release()
                raise FileNotFoundError("Cannot open local video")

    def _generate_synthetic_frame(self) -> np.ndarray:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (34, 48, 30)
        x_offset = (self._frame_idx * 24) % 400
        cv2.circle(frame, (120 + x_offset, 220), 28, (90, 140, 200), -1)
        self._frame_idx += 1
        return frame

    def get_frame(self) -> np.ndarray | None:
        if self._is_synthetic:
            return self._generate_synthetic_frame()

        if self.eof:
            return None
        if self._static_frame is not None:
            self.eof = True
            return self._static_frame.copy()

        if self.cap is not None and self._web and time.monotonic() - self._resolved_at >= 14400:
            self.release()
        if self.cap is None and not self._pending_failure:
            self._connect()
        self._pending_failure = False
        if self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
            if ok:
                self._current_backoff = self.reconnect_backoff
                return frame
        self.release()
        if not self.live:
            self.eof = True
            return None
        time.sleep(self._current_backoff)
        self._current_backoff = min(self.max_backoff, self._current_backoff * 2)
        return None

    def get_dimensions(self) -> tuple[int, int, int]:
        if self._is_synthetic:
            return 640, 480, 25
        if self._static_frame is not None:
            h, w = self._static_frame.shape[:2]
            return w, h, 25
        if self.cap is None:
            return 640, 480, 25
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 25
        return width, height, fps

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
