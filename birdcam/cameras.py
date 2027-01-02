"""Private, per-dashboard camera catalog. The stream registry serializes writes."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

from .sources import sanitize_url_for_display

logger = logging.getLogger(__name__)


class CameraStore:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "custom_sources.json"
        self.entries: dict[str, dict] = {}
        self.read_only = False
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = {row["id"]: row for row in rows}
            for row in rows:
                if not all(isinstance(row[k], str) for k in ("id", "raw_url", "label", "city", "source_mode")):
                    raise ValueError
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Cannot read custom_sources.json. Refusing to overwrite it.")
            self.entries.clear()
            self.read_only = True

    def _write(self, entries: dict[str, dict]) -> None:
        if self.read_only:
            raise OSError("Camera catalog unavailable")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # mkstemp uses owner-only permissions on POSIX. Replace atomically on Windows too.
        fd, name = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(list(entries.values()), file, indent=2)
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)
        self.entries = entries

    def public(self) -> list[dict]:
        return [
            {
                "id": row["id"], "label": sanitize_url_for_display(row["label"]),
                "masked_url": sanitize_url_for_display(row["raw_url"]),
                "city": sanitize_url_for_display(row["city"]), "source_mode": row["source_mode"],
            }
            for row in self.entries.values()
        ]

    def save(self, url: str, label: str, city: str, mode: str) -> str:
        key = next((k for k, row in self.entries.items() if row["raw_url"] == url), None) or uuid.uuid4().hex
        masked = sanitize_url_for_display(url)
        row = {
            "id": key, "label": label or masked, "raw_url": url, "masked_url": masked,
            "city": city, "source_mode": mode,
        }
        self._write({**self.entries, key: row})
        return key

    def remove(self, key: str) -> bool:
        if key not in self.entries:
            return False
        self._write({k: row for k, row in self.entries.items() if k != key})
        return True
