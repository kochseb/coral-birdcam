from __future__ import annotations

import logging
import queue
import threading
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .classifier import BirdSpeciesClassifier, crop_bird
from .detector import Detection

logger = logging.getLogger(__name__)


def _compute_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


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

    def display(self, threshold: float) -> Detection:
        scores = Counter()
        for name, score in self.votes:
            scores[name] += score
        if scores:
            name, total = scores.most_common(1)[0]
            confidence = total / len(self.votes)
            if confidence >= threshold:
                return Detection(self.class_id, name, confidence, self.bbox_xyxy)
        return Detection(self.class_id, "bird", self.det_confidence, self.bbox_xyxy)


class Tracker:
    def __init__(self, hold: float):
        self.hold = hold
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, birds: list[Detection], now: float) -> list[Track]:
        self.tracks = {k: t for k, t in self.tracks.items() if t.expires_at_mono > now}
        pairs = [
            (_compute_iou(t.bbox_xyxy, d.bbox_xyxy), k, i)
            for k, t in self.tracks.items()
            for i, d in enumerate(birds)
        ]
        seen = []
        used, matched = set(), set()
        for iou, k, i in sorted(pairs, reverse=True):
            if iou <= 0.3:
                break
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
            if i not in matched:
                track = Track(
                    self.next_id, bird.bbox_xyxy, bird.confidence, bird.class_id, now, now + self.hold
                )
                self.tracks[self.next_id] = track
                self.next_id += 1
                seen.append(track)
        return seen


class SpeciesWorker:
    def __init__(self, classifier: BirdSpeciesClassifier):
        self.classifier = classifier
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
                vote = self.classifier.classify_crop(crop)
                self.results.put((key, vote))
            except Exception:  # noqa: BLE001 - keep the optional worker alive across runtime failures
                logger.warning("Species classification failed")
            finally:
                self.jobs.task_done()

    def update(self, frame: np.ndarray, tracks: dict[int, Track], seen: list[Track], now: float):
        while not self.results.empty():
            key, vote = self.results.get_nowait()
            if key in tracks and vote:
                tracks[key].votes.append(vote)
        # Prioritize the longest waiting tracks and defer excess crops to later frames.
        submitted = 0
        for track in sorted(seen, key=lambda t: t.last_job):
            if submitted == 2 or now - track.last_job < 0.5:
                break
            crop = crop_bird(frame, track.bbox_xyxy)
            if crop is None:
                continue
            if not self.thread.is_alive():
                self.thread.start()
            if self.jobs.full():
                try:
                    self.jobs.get_nowait()
                    self.jobs.task_done()
                except queue.Empty:
                    pass
            self.jobs.put_nowait((track.track_id, crop))
            track.last_job = now
            submitted += 1

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1)
