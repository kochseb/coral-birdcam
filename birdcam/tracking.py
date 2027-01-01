from __future__ import annotations

import logging
import queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .classifier import BirdSpeciesClassifier, crop_bird
from .detector import Detection, box_overlap
from .metrics import InferenceMetrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackDisplay(Detection):
    # Keep tentative names out of confirmed species events.
    candidate: tuple[str, float] | None = None

    @property
    def text(self) -> str:
        if self.candidate:
            name, confidence = self.candidate
            return f"{super().text} | {name}? {confidence:.0%}"
        return super().text


@dataclass
class Track:
    track_id: int
    bbox_xyxy: tuple[int, int, int, int]
    det_confidence: float
    class_id: int
    last_seen_mono: float
    expires_at_mono: float
    hits: int = 1
    sighting_logged: bool = False
    species_logged: bool = False
    last_snapshot: float = -float("inf")
    last_job: float = -float("inf")
    votes: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=5))

    def display(self, threshold: float) -> TrackDisplay:
        candidate = None
        scores = Counter()
        for name, score in self.votes:
            scores[name] += score
        if scores:
            name, total = scores.most_common(1)[0]
            confidence = total / len(self.votes)
            if confidence >= threshold:
                return TrackDisplay(self.class_id, name, confidence, self.bbox_xyxy)
            if confidence >= 0.15:
                candidate = name, confidence
        return TrackDisplay(self.class_id, "bird", self.det_confidence, self.bbox_xyxy, candidate)


class Tracker:
    def __init__(self, hold: float):
        self.hold = hold
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, birds: list[Detection], now: float) -> list[Track]:
        self.tracks = {k: t for k, t in self.tracks.items() if t.expires_at_mono > now}
        pairs = [
            (*box_overlap(t.bbox_xyxy, d.bbox_xyxy), k, i)
            for k, t in self.tracks.items()
            for i, d in enumerate(birds)
        ]
        seen = []
        used, matched = set(), set()
        for iou, io_min, k, i in sorted(pairs, reverse=True):
            # A tile can see only the head in one frame and the whole bird next.
            if iou <= 0.3 and io_min < 0.65:
                continue
            if k in used or i in matched:
                continue
            used.add(k)
            matched.add(i)
            track = self.tracks[k]
            track.bbox_xyxy = birds[i].bbox_xyxy
            track.det_confidence = birds[i].confidence
            track.last_seen_mono = now
            track.expires_at_mono = now + self.hold
            track.hits += 1
            seen.append(track)
        for i, bird in enumerate(birds):
            if i in matched or any(box_overlap(t.bbox_xyxy, bird.bbox_xyxy)[1] >= 0.65 for t in seen):
                continue
            track = Track(self.next_id, bird.bbox_xyxy, bird.confidence, bird.class_id, now, now + self.hold)
            self.tracks[self.next_id] = track
            self.next_id += 1
            seen.append(track)
        return seen


class SpeciesWorker:
    def __init__(self, classifier: BirdSpeciesClassifier, metrics: InferenceMetrics):
        self.metrics = metrics
        self.classifier = classifier
        self.last_top: tuple[str, float] | None = None
        self.jobs = queue.Queue(maxsize=2)
        self.results = queue.SimpleQueue()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                key, crop = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                start = time.perf_counter()
                vote = self.classifier.classify_crop(crop)
                if getattr(self.classifier, "backend", "cpu") == "edgetpu":
                    # The classifier times inside the shared lock, excluding waits.
                    self.metrics.record_tpu(self.classifier.last_inference_ms)
                else:
                    self.metrics.record_cpu_species((time.perf_counter() - start) * 1000)
                self.results.put((key, vote))
            except Exception as exc:  # noqa: BLE001 - keep the worker alive across native runtime errors
                logger.warning("Species classification failed: %s", exc)
            finally:
                self.jobs.task_done()

    def update(self, frame: np.ndarray, tracks: dict[int, Track], seen: list[Track], now: float):
        while not self.results.empty():
            key, vote = self.results.get_nowait()
            if key in tracks and vote:
                tracks[key].votes.append(vote)
                self.last_top = vote
        # Prioritize the longest waiting tracks and defer excess crops to later frames.
        submitted = 0
        for track in sorted(seen, key=lambda t: t.last_job):
            if submitted == 2 or self.jobs.full() or now - track.last_job < 0.5:
                break
            crop = crop_bird(frame, track.bbox_xyxy)
            if crop is None:
                continue
            if not self.thread.is_alive():
                self.thread.start()
            self.jobs.put_nowait((track.track_id, crop))
            track.last_job = now
            submitted += 1

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1)
