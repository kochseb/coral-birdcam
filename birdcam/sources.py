from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlsplit

# Windows OpenCV may cache the native FFmpeg level at import time.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "32" if "--verbose-ffmpeg" in sys.argv else "8")

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_CAPTURE_LOCK = threading.Lock()
_HTTP_OPTIONS = "http_persistent;0|multiple_requests;0|reconnect;1|reconnect_streamed;1|reconnect_delay_max;5"

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
_YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be")
_YTDLP_HOSTS = (*_YOUTUBE_HOSTS, "twitch.tv", "www.twitch.tv")
WATCH_URL = "https://www.youtube.com/watch?v="
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_YOUTUBE_FORMAT = (
    "best[vcodec^=avc1][height<=720]/bestvideo[vcodec^=avc1][height<=720]/"
    "best[ext=mp4][height<=720]/best[height<=720]/best"
)


def normalize_youtube_url(url: str) -> str | None:
    """Rebuild from the ID alone. Never forward a pasted authority, query or fragment."""
    if not isinstance(url, str) or not url.isprintable() or re.search(r"[\s\\]", url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    # Compare the entire authority so credentials, ports and host suffixes fail closed.
    host = parts.netloc.lower()
    if parts.scheme != "https" or host not in _YOUTUBE_HOSTS:
        return None
    if host == "youtu.be":
        video_id = parts.path.removeprefix("/")
    elif parts.path == "/watch":
        ids = parse_qs(parts.query, keep_blank_values=True).get("v", [])
        if len(ids) != 1:
            return None
        video_id = ids[0]
    elif parts.path.startswith("/live/"):
        video_id = parts.path.removeprefix("/live/")
    else:
        return None
    return WATCH_URL + video_id if VIDEO_ID.fullmatch(video_id) else None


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


def configure_ffmpeg_logging(source: str, verbose: bool = False) -> None:
    # Native errors can contain credentials. An explicit setting takes precedence.
    level = "-8" if redact_source_url(source) != source else "8"
    configured = os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "32" if verbose else level)
    if verbose or configured not in ("-8", "8") or "OPENCV_LOG_LEVEL" in os.environ:
        return
    api = getattr(getattr(cv2, "utils", None), "logging", cv2)
    setter = getattr(cv2, "setLogLevel", None) or getattr(api, "setLogLevel", None)
    if setter:
        try:
            setter(getattr(api, "LOG_LEVEL_ERROR", 2))
        except (cv2.error, TypeError):
            logger.debug("OpenCV log level unavailable")


def _open_network_capture(url: str) -> cv2.VideoCapture:
    # The FFmpeg backend reads process-wide options during open. Scope our
    # key;value pairs to HTTP so a subsequent RTSP rollback keeps its defaults.
    key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    with _CAPTURE_LOCK:
        temporary = url.lower().startswith(("http://", "https://")) and key not in os.environ
        if temporary:
            os.environ[key] = _HTTP_OPTIONS
        try:
            return cv2.VideoCapture(
                url, cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000],
            )
        except (AttributeError, TypeError, cv2.error):
            # Older bindings may lack the timeout properties or params overload.
            return cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        finally:
            if temporary:
                os.environ.pop(key, None)


def resolve_ytdlp_command() -> list[str]:
    override = os.getenv("YTDLP_BIN")
    if override:
        return [override]
    prefix = Path(sys.prefix)
    for root in (
        prefix.parent / ".venv",
        Path(__file__).resolve().parents[1] / ".venv",
        prefix,
    ):
        for relative in ("Scripts/yt-dlp.exe", "bin/yt-dlp"):
            candidate = root / relative
            if candidate.is_file():
                return [str(candidate)]
    binary = shutil.which("yt-dlp")
    return [binary] if binary else [sys.executable, "-m", "yt_dlp"]


def resolve_stream_url(source: str, metadata: dict | None = None) -> str:
    canonical = normalize_youtube_url(source)
    if not canonical and not is_web_stream_url(source):
        return source

    command = resolve_ytdlp_command()
    if canonical:
        source = canonical
        command += ["--no-playlist", "-f", _YOUTUBE_FORMAT]
        if metadata is not None:
            # Get the metadata during the same bounded extraction as the media URL.
            command += ["--print", "birdcam:%(.{title,channel,uploader,is_live,live_status})j"]
    else:
        command += ["-f", "best[height<=720]/best"]
    try:
        proc = subprocess.run(
            command + ["-g", "--", source],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=15,
        )
        video = None
        for line in proc.stdout.splitlines():
            line = line.strip()
            if metadata is not None and line.startswith("birdcam:"):
                try:
                    info = json.loads(line.removeprefix("birdcam:"))
                except ValueError:
                    continue
                if isinstance(info, dict):
                    metadata.update(info)
            elif video is None and re.fullmatch(r"https?://[^/\s]+(?:/\S*)?", line):
                video = line
        if video:
            return video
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
        self.raw_source = normalize_youtube_url(self.raw_source) or self.raw_source
        self.youtube_info: dict = {}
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
                self._resolved_source = resolve_stream_url(self.raw_source, self.youtube_info)
                self._resolved_at = time.monotonic()
            except RuntimeError:
                logger.warning("Cannot resolve %s", redact_source_url(self.raw_source))
                return
        else:
            self._resolved_source = self.raw_source

        logger.info("Opening video source: %s", redact_source_url(self.raw_source))
        if self.live and not self.raw_source.isdigit():
            configure_ffmpeg_logging(self.raw_source)
            self.cap = _open_network_capture(self._resolved_source)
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
        logger.warning(
            "Lost stream %s, reconnecting in %.1f s", redact_source_url(self.raw_source), self._current_backoff
        )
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
