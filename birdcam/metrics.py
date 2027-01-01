"""Inference duty cycle estimated from completed invocations, independent of FPS."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path


def apex_temperature() -> float | None:
    if sys.platform.startswith("linux"):
        try:
            return int(Path("/sys/class/apex/apex_0/temp").read_text().strip()) / 1000
        except (OSError, ValueError):
            pass
    return None


class InferenceMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: deque[tuple[float, float]] = deque()
        self._cpu_species_ms = 0.0
        self._temperature: float | None = None
        self._next_probe = -float("inf")

    def record_tpu(self, elapsed_ms: float) -> None:
        with self._lock:
            self._samples.append((time.monotonic(), elapsed_ms))

    def record_cpu_species(self, elapsed_ms: float) -> None:
        with self._lock:
            self._cpu_species_ms = elapsed_ms

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            while self._samples and self._samples[0][0] <= now - 1.0:
                self._samples.popleft()
            total_ms = sum(ms for _, ms in self._samples)
            passes = len(self._samples)
            if now >= self._next_probe:
                self._temperature = apex_temperature()
                self._next_probe = now + 1.0
            return {
                "tpu_load_pct": round(max(0.0, min(100.0, total_ms / 10)), 2),
                "tpu_passes_per_sec": passes,
                "per_pass_ms": round(total_ms / passes, 3) if passes else 0.0,
                "cpu_species_ms": round(self._cpu_species_ms, 3),
                "tpu_temp_c": self._temperature,
            }
