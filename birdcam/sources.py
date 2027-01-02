from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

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


MEDIA_DIR = Path(__file__).resolve().parents[1] / "media"
_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi"}
_DIRECT_EXTENSIONS = (*_VIDEO_EXTENSIONS, ".m3u8", ".ts", ".mjpg", ".mjpeg")
SOURCE_MODES = ("auto", "direct", "web")


def sanitize_url_for_display(url: str) -> str:
    """Mask URL userinfo, including percent-encoded passwords and IPv6 hosts."""
    return re.sub(r"(?i)([a-z][a-z0-9+.-]*://)[^/?#\s]*@", r"\1***@", url)


redact_source_url = sanitize_url_for_display  # Also used by the MCP server.


def media_path(source: str) -> Path:
    name = source.removeprefix("media/")
    if (
        not source.startswith("media/") or not name.isprintable() or ".." in name
        or re.search(r'[/\\:*?"<>|]', name) or Path(name).suffix.lower() not in _VIDEO_EXTENSIONS
    ):
        raise ValueError("Invalid media filename")
    path = MEDIA_DIR / name
    try:
        if MEDIA_DIR.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Not a local video")
        resolved = path.resolve(strict=True)
        if resolved.parent != MEDIA_DIR:
            raise ValueError("Video outside media directory")
    except (OSError, RuntimeError):
        raise ValueError("Cannot open media file") from None
    return resolved


def list_media() -> list[str]:
    try:
        if MEDIA_DIR.is_symlink():
            return []
        names = sorted((p.name for p in MEDIA_DIR.iterdir()), key=str.casefold)
    except OSError:
        return []
    videos = []
    for name in names:
        source = f"media/{name}"
        try:
            media_path(source)
        except ValueError:
            continue
        videos.append(source)
    return videos


def _check_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast:
        raise ValueError("Disallowed camera address")
    return not ip.is_global


def validate_network_url(url: str) -> bool:
    """Check every address. Return True for LAN/CGNAT cameras without probing HTTP."""
    if not url.isprintable() or re.search(r"[\s\\]", url):
        raise ValueError("Invalid URL")
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".").lower()
    if (
        parts.scheme not in ("http", "https", "rtsp", "rtsps") or not host or parts.port == 0
        or host in ("localhost", "metadata.google.internal") or host.endswith(".localhost")
        or "%" in host or parts.netloc.count("@") > 1 or parts.username == "***"
    ):
        raise ValueError("Invalid camera address")
    if ":" in host or re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", host):
        return _check_address(host)
    if not re.fullmatch(r"[a-z0-9_.-]+", host):
        raise ValueError("Invalid host")
    try:
        addresses = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise ValueError("Unresolved camera host") from None
    if not addresses:
        raise ValueError("Unresolved camera host")
    # Do not short circuit: even one forbidden answer must reject the entire name.
    local = [_check_address(address[4][0]) for address in addresses]
    return any(local)


def validate_dashboard_source(url: str) -> str:
    if not isinstance(url, str) or not url or len(url) > 2048:
        raise ValueError("Invalid source")
    if url == "synthetic":
        return url
    if url.startswith("media/"):
        media_path(url)
        return url
    canonical = normalize_youtube_url(url)
    if canonical:
        return canonical
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    if host in _YOUTUBE_HOSTS or host.startswith(tuple(h + "." for h in _YOUTUBE_HOSTS)):
        raise ValueError("Invalid YouTube video URL")
    validate_network_url(url)
    return url


def is_web_stream_url(source: str, source_mode: str = "auto") -> bool:
    if source_mode == "direct" or not source.lower().startswith(("http://", "https://")):
        return False
    parsed = urlsplit(source)
    path = unquote(parsed.path).lower().rstrip("/")
    if path.endswith(_DIRECT_EXTENSIONS) or re.match(r"^/(?:video|mjpeg|stream|videofeed|axis-cgi)(?:/|$)", path):
        return False
    # Keep authenticated cameras out of subprocess command lines.
    return parsed.username is None


def configure_ffmpeg_logging(source: str, verbose: bool = False) -> None:
    private = sanitize_url_for_display(source) != source
    if private:
        os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    configured = os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "32" if verbose else "8")
    if not private and (verbose or configured not in ("-8", "8") or "OPENCV_LOG_LEVEL" in os.environ):
        return
    api = getattr(getattr(cv2, "utils", None), "logging", cv2)
    setter = getattr(cv2, "setLogLevel", None) or getattr(api, "setLogLevel", None)
    if setter:
        try:
            setter(0 if private else getattr(api, "LOG_LEVEL_ERROR", 2))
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
        "YouTube requested sign-in (bot check). Automatic retries are paused. "
        "Select another source or tap Resume when authorized to retry."
    ),
    "youtube_missing_js_runtime": (
        "YouTube needs a JavaScript runtime. Install Deno or Node.js and update yt-dlp[default]. "
        "Run python scripts/doctor.py for setup commands."
    ),
    "stream_offline": "This stream is offline or unavailable. Choose another camera or try again later.",
    "network_error": "Cannot open the stream. Check the connection, source URL and yt-dlp installation.",
}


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


def resolve_stream_url(source: str, metadata: dict | None = None, source_mode: str = "auto") -> str:
    canonical = normalize_youtube_url(source)
    if not is_web_stream_url(source, source_mode):
        return source
    # Generic extractors may issue HEAD requests. Never probe a private camera.
    if not canonical and validate_network_url(source):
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

    try:
        proc = subprocess.run(
            command + ["-g", "--", source], env=env, capture_output=True,
            encoding="utf-8", errors="replace", timeout=15, check=True,
        )
        video = _parse_video(proc.stdout, metadata)
        if video:
            validate_network_url(video)
            return video
        kind = _error_kind(proc.stderr)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        kind = _error_kind(exc.stderr)
    except (ValueError, OSError, subprocess.SubprocessError):
        kind = "network_error"
    runtime = options[1] if "--js-runtimes" in options else "none"
    logger.warning(
        "Resolver failed: yt-dlp=%s js_runtime=%s cookies_present=%s kind=%s",
        sanitize_url_for_display(command[0]), sanitize_url_for_display(runtime),
        "--cookies" in options or "--cookies-from-browser" in options, kind,
    )
    raise StreamResolutionError(kind)


class VideoSource:
    def __init__(
        self,
        source: str | int | None = None,
        reconnect_backoff: float = 1.0,
        max_backoff: float = 10.0,
        source_mode: str = "auto",
    ) -> None:
        self.raw_source = "synthetic" if source is None or str(source).strip() == "" else str(source).strip()
        self.raw_source = normalize_youtube_url(self.raw_source) or self.raw_source
        if re.match(r"(?i)^[a-z][a-z0-9+.-]+:", self.raw_source) and not re.match(
            r"(?i)^rtsps?://|^https?://", self.raw_source
        ):
            raise ValueError("Unsupported camera protocol")
        if source_mode not in SOURCE_MODES:
            raise ValueError("Invalid source mode")
        self.source_mode = source_mode
        self.loop = False
        self.youtube_info: dict = {}
        self.reconnect_backoff = reconnect_backoff
        self.max_backoff = max_backoff
        self.reset_backoff()

        self.cap: cv2.VideoCapture | None = None
        self._static_frame: np.ndarray | None = None
        self._is_synthetic = self.raw_source.lower() == "synthetic"
        self.live = self.raw_source.isdigit() or "://" in self.raw_source
        self.eof = False
        self._web = is_web_stream_url(self.raw_source, source_mode)
        self._resolved_at = 0.0
        self._resolved_source: str | int = self.raw_source
        self.reconnect_count = 0
        self._frame_idx = 0

        self._connect()
        self._pending_failure = self.cap is None

    @property
    def source_kind(self) -> str:
        if self._is_synthetic:
            return "synthetic"
        if self._web:
            return "yt_dlp"
        return "direct" if self.live else "local_file"

    def reset_backoff(self) -> None:
        self.last_stream_error_kind: str | None = None
        self.retry_delay = 0.0
        self._current_backoff = self.reconnect_backoff

    def resume(self) -> None:
        self.reset_backoff()
        self._pending_failure = False
        self.eof = False

    def _connect(self) -> None:
        if self._is_synthetic:
            return

        if self.raw_source.startswith("media/"):
            self._resolved_source = str(media_path(self.raw_source))
        elif not self.live and os.path.isfile(self.raw_source):
            ext = os.path.splitext(self.raw_source)[1].lower()
            if ext in _IMAGE_EXTENSIONS:
                img = cv2.imread(self.raw_source)
                if img is None:
                    raise RuntimeError(f"Failed to read image file: {self.raw_source}")
                self._static_frame = img
                return

        if self.live and not self.raw_source.isdigit() and not self._web:
            validate_network_url(self.raw_source)
        if self.raw_source.isdigit():
            self._resolved_source = int(self.raw_source)
        elif self._web:
            try:
                self._resolved_source = resolve_stream_url(self.raw_source, self.youtube_info)
                self._resolved_at = time.monotonic()
                self._web = self._resolved_source != self.raw_source
            except StreamResolutionError as exc:
                self.last_stream_error_kind = exc.kind
                logger.warning("Cannot resolve %s: %s", redact_source_url(self.raw_source), exc.kind)
                return

        self.last_stream_error_kind = None
        logger.info("Opening video source: %s", redact_source_url(self.raw_source))
        if self.live and not self.raw_source.isdigit():
            configure_ffmpeg_logging(self._resolved_source)
            try:
                self.cap = _open_network_capture(self._resolved_source)
            except (OSError, cv2.error):
                self.last_stream_error_kind = "network_error"
                logger.warning("Cannot open %s", sanitize_url_for_display(self.raw_source))
                return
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

        if self.eof or self.last_stream_error_kind == "youtube_bot_block":
            return None
        if self._static_frame is not None:
            self.eof = True
            return self._static_frame.copy()

        if self.cap is not None and self._web and time.monotonic() - self._resolved_at >= 14400:
            self.release()
        if self.cap is None and not self._pending_failure:
            if self.live and self.last_stream_error_kind:
                self.reconnect_count += 1
            try:
                self._connect()
            except (ValueError, OSError, cv2.error):
                self.last_stream_error_kind = "network_error"
        self._pending_failure = False
        if self.cap is not None and self.cap.isOpened():
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                ok, frame = False, None
            if not ok and self.loop and not self.live:
                try:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                    if not ok:
                        # Some backends cannot seek. Reopen at most once per EOF.
                        self.release()
                        self._connect()
                        ok, frame = self.cap.read()
                except (OSError, ValueError, cv2.error):
                    ok = False
            if ok:
                self.reset_backoff()
                return frame
        self.release()
        if not self.live:
            self.eof = True
            if self.loop:
                self.last_stream_error_kind = "stream_offline"
            return None
        if self.last_stream_error_kind == "youtube_bot_block":
            return None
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
