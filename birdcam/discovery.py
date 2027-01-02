"""Camera control and optional public demo discovery for the MJPEG dashboard."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

import requests

from scripts.runtime_support import resolve_ytdlp_command, ytdlp_options

from .cameras import CameraStore
from .sources import (
    SOURCE_MODES,
    VIDEO_ID,
    WATCH_URL,
    list_media,
    normalize_youtube_url,
    sanitize_url_for_display,
    validate_dashboard_source,
)

logger = logging.getLogger(__name__)
SEARCH_URL = "https://www.youtube.com/results?search_query=live+bird+feeder+cam&sp=EgJAAQ%253D%253D"
OEMBED_URL = "https://www.youtube.com/oembed"
CUSTOM_TITLE = "YouTube video"
MAX_STREAMS = 15


@dataclass(frozen=True)
class Stream:
    url: str = field(repr=False)
    title: str
    channel: str = ""
    city: str = ""
    is_live: bool | None = None
    source_id: str | None = None
    source_mode: str = "auto"

    def public(self) -> dict:
        return {
            "url": sanitize_url_for_display(self.url), "title": sanitize_url_for_display(self.title),
            "channel": sanitize_url_for_display(self.channel), "city": sanitize_url_for_display(self.city),
            "is_live": self.is_live,
        }


PRESETS = (
    Stream(WATCH_URL + "x10vL6_47Dw", "FeederWatch Ithaca", "Cornell Lab", "Ithaca", is_live=True),
    Stream(
        WATCH_URL + "WtoxxHADnGk",
        "Panama Fruit Feeder",
        "Cornell Lab",
        "El Valle de Anton",
        is_live=True,
    ),
    Stream(WATCH_URL + "0xFARCdZ3vA", "Panama Hummingbirds", "Cornell Lab", "Panama City", is_live=True),
    Stream(WATCH_URL + "y9t1g8Ike6g", "Gettysburg Bird Feeder Cam", city="Gettysburg", is_live=True),
    Stream(WATCH_URL + "JtRWAKUmd2U", "Allen BirdCam South Africa", city="Pretoria", is_live=True),
)


def _with_metadata(stream: Stream, data: dict) -> Stream:
    title = data.get("title")
    if isinstance(title, str):
        title = re.sub(r"^(?:🔴\ufe0f?\s*)+", "", title.strip()).strip()
        if title == stream.url.removeprefix(WATCH_URL):
            title = None
    channel = data.get("channel") or data.get("author_name") or data.get("uploader")
    live = data.get("is_live")
    if not isinstance(live, bool):
        status = data.get("live_status")
        live = status == "is_live" if status else stream.is_live
    return replace(
        stream,
        title=title[:160] if isinstance(title, str) and title else stream.title,
        channel=channel.strip()[:80] if isinstance(channel, str) and channel.strip() else stream.channel,
        is_live=live,
    )


def discover_streams() -> list[Stream]:
    options, env = ytdlp_options()
    proc = subprocess.run(
        resolve_ytdlp_command() + options
        + ["--flat-playlist", "--dump-single-json", "--no-warnings", "--", SEARCH_URL],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=12,
        check=True,
    )
    data = json.loads(proc.stdout)
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise TypeError("Invalid yt-dlp search results")
    streams = {s.url: s for s in PRESETS}
    for item in data["entries"]:
        if not isinstance(item, dict):
            continue
        video_id, title = item.get("id"), item.get("title")
        if not isinstance(video_id, str) or not VIDEO_ID.fullmatch(video_id):
            continue
        if not isinstance(title, str) or not re.search("bird|feeder|wildlife", title, re.IGNORECASE):
            continue
        if item.get("is_live") is False or item.get("live_status") not in (
            None,
            "is_live",
        ):
            continue
        url = WATCH_URL + video_id
        streams.setdefault(url, _with_metadata(Stream(url, CUSTOM_TITLE, is_live=True), item))
        if len(streams) >= MAX_STREAMS:
            break
    return list(streams.values())


class StreamRegistry:
    """Serialize dashboard requests. Only the capture loop completes a switch."""

    def __init__(
        self, source: str, city: str | None, metadata: dict | None = None, *,
        data_dir: Path = Path("data"), blocked: bool = False, source_mode: str = "auto",
    ):
        self._lock = threading.Lock()
        self.cameras = CameraStore(Path(data_dir))
        self._streams = list(PRESETS)
        canonical = normalize_youtube_url(source)
        self._active = replace(self._lookup(canonical or source, city), source_mode=source_mode)
        self._pause = "paused_on_error" if blocked else None
        self.switch_event = threading.Event()
        self._pending: Stream | None = None
        self._error = ""
        self._discovering = False
        self._last_search = -float("inf")

        if canonical and not blocked:
            self._enrich(metadata)

    def _lookup(self, url: str, city: str | None) -> Stream:
        title = CUSTOM_TITLE if normalize_youtube_url(url) else sanitize_url_for_display(url)
        entry = next((s for s in self._streams if s.url == url), Stream(url, title))
        return replace(entry, city=city or entry.city)

    def _enrich(self, metadata: dict | None) -> None:
        # Keep curated names for presets. The resolver already has metadata in
        # most cases, so only missing custom titles/channels need another request.
        if not normalize_youtube_url(self._active.url) or self._active.source_mode == "direct":
            return
        custom = self._active.title == CUSTOM_TITLE
        if isinstance(metadata, dict):
            info = _with_metadata(self._active, metadata)
            self._active = info if custom else replace(self._active, is_live=info.is_live)
        if custom and (self._active.title == CUSTOM_TITLE or not self._active.channel):
            threading.Thread(target=self._oembed, args=(self._active,), daemon=True).start()

    def _oembed(self, stream: Stream) -> None:
        try:
            response = requests.get(
                OEMBED_URL, params={"url": stream.url, "format": "json"}, timeout=3, allow_redirects=False
            )
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict):
                with self._lock:
                    # An earlier request must never rename a different camera.
                    if self._active is stream:
                        self._active = _with_metadata(stream, data)
        except (requests.RequestException, OSError, ValueError):
            logger.info("YouTube metadata unavailable for %s", stream.url)

    def observation_site(self) -> dict:
        with self._lock:
            active = self._active
            label = active.title
            if "://" in label:
                label = urlsplit(active.url).hostname or "Camera"
            elif active.url == "synthetic":
                label = "Synthetic Test Stream (Offline)"
            elif label == active.url:
                label = Path(label).name
            return {"city": sanitize_url_for_display(active.city), "source_label": label}

    def state(self) -> dict:
        files = list_media()
        with self._lock:
            active = self._active
            streams = [active] + [s for s in self._streams if s.url != active.url]
            return {
                "source": sanitize_url_for_display(active.url),
                "source_id": active.source_id,
                "paused": self._pause is not None,
                "custom_sources": self.cameras.public(),
                "local_files": files,
                "built_in": {"url": "synthetic", "group": "Built-in Test Source",
                             "label": "Synthetic Test Stream (Offline)"},
                "demos": [s.public() for s in self._streams],
                "city": active.city,
                "switching": self._pending is not None,
                "discovering": self._discovering,
                "error": self._error,
                "streams": [s.public() for s in streams[:MAX_STREAMS]],
            }

    def refresh(self, background: bool = False) -> bool:
        with self._lock:
            now = time.monotonic()
            if self._pause or self._discovering or now - self._last_search < 10:
                return False
            self._discovering = True
            self._last_search = now
        if background:
            threading.Thread(target=self._search, daemon=True).start()
        else:
            self._search()
        return True

    def _search(self) -> None:
        try:
            streams = discover_streams()
            with self._lock:
                self._streams = streams
                active = self._active
                if active.title == CUSTOM_TITLE and any(s.url == active.url for s in streams):
                    info = self._lookup(active.url, active.city)
                    self._active = replace(active, title=info.title, channel=info.channel, is_live=info.is_live)
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            logger.warning("Stream discovery failed, retaining previous streams: %s", type(exc).__name__)
        finally:
            with self._lock:
                self._discovering = False

    def request_switch(
        self, url: str | None = None, city: str = "", *, source_id: str | None = None,
        label: str = "", source_mode: str = "auto",
    ) -> bool:
        if source_id is not None:
            if url is not None or not isinstance(source_id, str):
                raise ValueError("Invalid source selection")
            with self._lock:
                row = self.cameras.entries.get(source_id)
            if row is None:
                raise ValueError("Unknown camera")
            url, city, label, source_mode = row["raw_url"], row["city"], row["label"], row["source_mode"]
            if label == sanitize_url_for_display(url):
                label = ""
        if source_mode not in SOURCE_MODES or not all(
            isinstance(value, str) and len(value) <= 100 and value.isprintable()
            for value in (city, label)
        ):
            raise ValueError("Invalid camera details")
        # DNS and filesystem checks must not hold the control lock.
        url = validate_dashboard_source(url)
        city = sanitize_url_for_display(city.strip())
        label = sanitize_url_for_display(label.strip())
        with self._lock:
            if self._pending is not None:
                return False
            if source_id and self.cameras.entries.get(source_id) is not row:
                raise ValueError("Camera changed")
            entry = self._lookup(url, city)
            demo = any(s.url == url for s in self._streams)
            if url == "synthetic":
                entry = Stream(url, "Synthetic Test Stream (Offline)")
            elif not source_id and not url.startswith("media/") and (not demo or label or source_mode != "auto"):
                source_id = self.cameras.save(url, label, city, source_mode)
            if label and label != sanitize_url_for_display(url):
                entry = replace(entry, title=label)
            self._pending = replace(entry, source_id=source_id, source_mode=source_mode)
            self.switch_event.set()
            self._error = ""
            return True

    def remove(self, key: str) -> bool:
        with self._lock:
            if not self.cameras.remove(key):
                return False
            if self._active.source_id == key:
                self._active = replace(self._active, source_id=None)
            if self._pending and self._pending.source_id == key:
                self._pending = replace(self._pending, source_id=None)
            return True

    def request_pause(self, paused: bool) -> bool:
        if not isinstance(paused, bool):
            raise TypeError("Expected paused boolean")
        with self._lock:
            if self._pending:
                return False
            self._pause = (self._pause or "paused") if paused else None
            self.switch_event.set()
            return True

    def block(self) -> None:
        with self._lock:
            self._pause = "paused_on_error"
            self.switch_event.set()

    def control(self) -> tuple[Stream | None, str | None]:
        with self._lock:
            self.switch_event.clear()
            return self._pending, self._pause

    @property
    def pending(self) -> Stream | None:
        with self._lock:
            return self._pending

    def complete(
        self, stream: Stream | None, metadata: dict | None = None, *, hint: str = "", blocked: bool = False
    ) -> None:
        with self._lock:
            if stream:
                self._active = self._pending or stream
                self._pause = "paused_on_error" if blocked else None
                if not blocked:
                    self._enrich(metadata)
            else:
                self._error = hint or "Could not open stream. Restoring previous camera."
            self._pending = None
            self.switch_event.clear()
