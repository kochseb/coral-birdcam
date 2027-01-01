from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from urllib.parse import urlparse

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
_YTDLP_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "twitch.tv", "www.twitch.tv")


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
    if yt_dlp_bin:
        try:
            proc = subprocess.run(
                [yt_dlp_bin, "-f", "best[height<=720]/best", "-g", source],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in proc.stdout.splitlines():
                url = line.strip()
                if url:
                    return url
        except Exception as exc:
            logger.warning("yt-dlp binary (%s) failed, falling back to Python module: %s", yt_dlp_bin, exc)

    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise ImportError("yt-dlp is required to resolve YouTube/web stream URLs.") from exc

    ydl_opts = {"format": "best[height<=1080]/best", "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(source, download=False)
        if isinstance(info, dict):
            if "url" in info and info["url"]:
                return str(info["url"])
            entries = info.get("entries") or []
            if entries and isinstance(entries[0], dict) and entries[0].get("url"):
                return str(entries[0]["url"])
    raise RuntimeError(f"Could not resolve playable stream URL from: {source}")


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
        self._is_rtsp = self.raw_source.lower().startswith("rtsp://")
        self._resolved_source: str | int = self.raw_source
        self._frame_idx = 0

        self._connect()

    def _connect(self) -> None:
        if self._is_synthetic:
            return

        if os.path.isfile(self.raw_source):
            ext = os.path.splitext(self.raw_source)[1].lower()
            if ext in _IMAGE_EXTENSIONS:
                img = cv2.imread(self.raw_source)
                if img is None:
                    raise RuntimeError(f"Failed to read image file: {self.raw_source}")
                self._static_frame = img
                return

        if self.raw_source.isdigit():
            self._resolved_source = int(self.raw_source)
        elif is_web_stream_url(self.raw_source):
            logger.info("Resolving web stream URL via yt-dlp: %s", self.raw_source)
            self._resolved_source = resolve_stream_url(self.raw_source)
        else:
            self._resolved_source = self.raw_source

        logger.info("Opening video source: %s", self.raw_source)
        self.cap = cv2.VideoCapture(self._resolved_source)
        if not self.cap.isOpened():
            logger.error("Failed to open video source: %s", self.raw_source)
        else:
            self._current_backoff = self.reconnect_backoff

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

        if self._static_frame is not None:
            return self._static_frame.copy()

        if self.cap is None or not self.cap.isOpened():
            self._connect()
            if self.cap is None or not self.cap.isOpened():
                time.sleep(self._current_backoff)
                self._current_backoff = min(self.max_backoff, self._current_backoff * 2.0)
                return None

        ret, frame = self.cap.read()
        if not ret:
            if self._is_rtsp or is_web_stream_url(self.raw_source):
                logger.warning("Stream read failed; reconnecting in %.1fs...", self._current_backoff)
                self.cap.release()
                self.cap = None
                time.sleep(self._current_backoff)
                self._current_backoff = min(self.max_backoff, self._current_backoff * 2.0)
            else:
                logger.info("End of video source reached.")
            return None

        self._current_backoff = self.reconnect_backoff
        return frame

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
