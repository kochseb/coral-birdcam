"""Public YouTube streams for the MJPEG dashboard."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass

from .sources import redact_source_url, resolve_ytdlp_command

logger = logging.getLogger(__name__)
SEARCH_URL = "https://www.youtube.com/results?search_query=live+bird+feeder+cam&sp=EgJAAQ%253D%253D"
WATCH_URL = "https://www.youtube.com/watch?v="
WATCH_PATTERN = re.compile(r"https://(?:www\.)?youtube\.com/watch\?v=([A-Za-z0-9_-]{11})")
MAX_STREAMS = 15


@dataclass(frozen=True)
class Stream:
    url: str
    title: str
    channel: str = ""
    city: str = ""


PRESETS = (
    Stream(WATCH_URL + "x10vL6_47Dw", "FeederWatch Ithaca", "Cornell Lab", "Ithaca"),
    Stream(
        WATCH_URL + "WtoxxHADnGk",
        "Panama Fruit Feeder",
        "Cornell Lab",
        "El Valle de Anton",
    ),
    Stream(WATCH_URL + "0xFARCdZ3vA", "Panama Hummingbirds", "Cornell Lab", "Panama City"),
    Stream(WATCH_URL + "y9t1g8Ike6g", "Gettysburg Bird Feeder Cam", city="Gettysburg"),
    Stream(WATCH_URL + "JtRWAKUmd2U", "Allen BirdCam South Africa", city="Pretoria"),
)


def discover_streams() -> list[Stream]:
    proc = subprocess.run(
        resolve_ytdlp_command()
        + ["--flat-playlist", "--dump-single-json", "--no-warnings", "--", SEARCH_URL],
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
        if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            continue
        if not isinstance(title, str) or not re.search("bird|feeder|wildlife", title, re.IGNORECASE):
            continue
        if item.get("is_live") is False or item.get("live_status") not in (
            None,
            "is_live",
        ):
            continue
        url = WATCH_URL + video_id
        channel = item.get("channel") or item.get("uploader") or ""
        streams.setdefault(url, Stream(url, title.strip()[:160], str(channel)[:80]))
        if len(streams) >= MAX_STREAMS:
            break
    return list(streams.values())


class StreamRegistry:
    """Serialize dashboard requests. Only the capture loop completes a switch."""

    def __init__(self, source: str, city: str | None):
        self._lock = threading.Lock()
        self._streams = list(PRESETS)
        self._active = self._lookup(redact_source_url(source), city)
        self._pending: Stream | None = None
        self._error = ""
        self._discovering = False
        self._last_search = -float("inf")

    def _lookup(self, url: str, city: str | None) -> Stream:
        match = WATCH_PATTERN.fullmatch(url)
        if not match:
            # CLI-only sources may be displayed but never added to the allowlist.
            return Stream(url, url, city=city if city is not None else "Halle (Saale)")
        canonical = WATCH_URL + match[1]
        entry = next(
            (s for s in self._streams if s.url == canonical),
            Stream(canonical, match[1]),
        )
        return Stream(url, entry.title, entry.channel, city or entry.city)

    def state(self) -> dict:
        with self._lock:
            active = self._active
            match = WATCH_PATTERN.fullmatch(active.url)
            canonical = WATCH_URL + match[1] if match else active.url
            streams = [active] + [s for s in self._streams if s.url != canonical]
            return {
                "source": active.url,
                "city": active.city,
                "switching": self._pending is not None,
                "discovering": self._discovering,
                "error": self._error,
                "streams": [asdict(s) for s in streams[:MAX_STREAMS]],
            }

    def refresh(self, background: bool = False) -> bool:
        with self._lock:
            now = time.monotonic()
            if self._discovering or now - self._last_search < 10:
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
                if any(s.url == active.url for s in streams):
                    self._active = self._lookup(active.url, active.city)
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            logger.warning("Stream discovery failed, retaining previous streams: %s", exc)
        finally:
            with self._lock:
                self._discovering = False

    def request_switch(self, url: str, city: str = "") -> bool:
        # All registry URLs are constructed from validated IDs. Apply the same
        # exact grammar to every POST, even if a CLI source appears on screen.
        if not isinstance(url, str) or not WATCH_PATTERN.fullmatch(url):
            raise ValueError("Expected a public YouTube watch URL")
        if not isinstance(city, str) or len(city) > 100 or not city.isprintable():
            raise ValueError("Invalid city")
        with self._lock:
            if self._pending is not None:
                return False
            self._pending = self._lookup(url, city.strip())
            self._error = ""
            return True

    @property
    def pending(self) -> Stream | None:
        with self._lock:
            return self._pending

    def complete(self, stream: Stream | None) -> None:
        with self._lock:
            if stream:
                self._active = stream
            else:
                self._error = "Could not open stream. Restoring previous camera."
            self._pending = None
