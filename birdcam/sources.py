from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse, urlsplit

# Windows OpenCV may cache the native FFmpeg level at import time.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "32" if "--verbose-ffmpeg" in sys.argv else "8")

import cv2
import numpy as np

from scripts.runtime_support import resolve_ytdlp_command, ytdlp_options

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


STREAM_ERROR_HINTS = {
    "youtube_bot_block": (
        "YouTube blocked anonymous live extraction (bot check). Switch to a non-live video/local RTSP "
        "stream, install deno + nightly yt-dlp, or place cookies in data/cookies.txt."
    ),
    "youtube_missing_js_runtime": (
        "YouTube needs a JavaScript runtime. Install Deno or Node.js and update yt-dlp[default]. "
        "Run python scripts/doctor.py for setup commands."
    ),
    "stream_offline": "This stream is offline or unavailable. Choose another camera or try again later.",
    "network_error": "Cannot open the stream. Check the connection, source URL and yt-dlp installation.",
}
_BOT_BACKOFF = (30, 60, 120, 300)


class StreamResolutionError(RuntimeError):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.hint = STREAM_ERROR_HINTS[kind]
        super().__init__(f"yt-dlp could not resolve video stream ({kind}). {self.hint}")


def _error_kind(stderr: str | bytes | None) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    message = (stderr or "").lower().replace("’", "'")
    # yt-dlp can emit a JS warning before a more specific terminal error.
    if "sign in to confirm you're not a bot" in message:
        return "youtube_bot_block"
    if any(text in message for text in (
        "is offline", "stream offline", "live_stream_offline", "not currently live",
        "live event will begin", "live stream recording is not available",
        "video unavailable", "premieres in", "live stream has ended", "livestream has ended",
    )):
        return "stream_offline"
    if re.search(
        r"(?:no (?:supported |usable )?|missing )(?:javascript|js) runtime"
        r"|(?:javascript|js) runtime (?:not found|is required)"
        r"|(?:deno|node): command not found",
        message,
    ):
        return "youtube_missing_js_runtime"
    return "network_error"


def _parse_video(stdout: str, metadata: dict | None) -> str | None:
    video = None
    for line in stdout.splitlines():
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
    return video


def resolve_stream_url(source: str, metadata: dict | None = None) -> str:
    canonical = normalize_youtube_url(source)
    if not canonical and not is_web_stream_url(source):
        return source

    options, env = ytdlp_options(youtube=bool(canonical))
    command = resolve_ytdlp_command() + options
    if canonical:
        source = canonical
        command += ["--no-playlist", "-f", _YOUTUBE_FORMAT]
        if metadata is not None:
            # Get the metadata during the same bounded extraction as the media URL.
            command += ["--print", "birdcam:%(.{title,channel,uploader,is_live,live_status})j"]
    else:
        command += ["-f", "best[height<=720]/best"]

    anonymous = canonical and "--cookies" not in options and "--cookies-from-browser" not in options
    fallback = ["--extractor-args", "youtube:player_client=ios,mweb,web_embedded"]
    for client in ([], fallback):
        try:
            proc = subprocess.run(
                command + client + ["-g", "--", source],
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=True,
            )
            video = _parse_video(proc.stdout, metadata)
            if video:
                return video
            kind = _error_kind(proc.stderr)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            kind = _error_kind(exc.stderr)
        except (OSError, subprocess.SubprocessError):
            kind = "network_error"
        # Only an anonymous bot check permits a second attempt. Preserve the
        # cooldown even if the alternate clients fail for a different reason.
        if not client and (not anonymous or kind != "youtube_bot_block"):
            raise StreamResolutionError(kind)
    raise StreamResolutionError("youtube_bot_block")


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
        self.reset_backoff()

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

    def reset_backoff(self) -> None:
        self.last_stream_error_kind: str | None = None
        self.retry_delay = 0.0
        self._current_backoff = self.reconnect_backoff
        self._bot_step = 0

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
            except StreamResolutionError as exc:
                self.last_stream_error_kind = exc.kind
                logger.warning("Cannot resolve %s: %s", redact_source_url(self.raw_source), exc.kind)
                return
        else:
            self._resolved_source = self.raw_source

        self.last_stream_error_kind = None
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

    def get_frame(self, *, wait_on_error: bool = True) -> np.ndarray | None:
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
                self.reset_backoff()
                return frame
        self.release()
        if not self.live:
            self.eof = True
            return None
        if self.last_stream_error_kind == "youtube_bot_block":
            self.retry_delay = _BOT_BACKOFF[self._bot_step]
            self._bot_step = min(self._bot_step + 1, len(_BOT_BACKOFF) - 1)
        else:
            self.last_stream_error_kind = self.last_stream_error_kind or "network_error"
            self.retry_delay = self._current_backoff
            self._current_backoff = min(self.max_backoff, self._current_backoff * 2)
        logger.warning(
            "Lost stream %s, reconnecting in %.1f s", redact_source_url(self.raw_source), self.retry_delay
        )
        # The dashboard publishes the error before its interruptible wait.
        if wait_on_error:
            time.sleep(self.retry_delay)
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
