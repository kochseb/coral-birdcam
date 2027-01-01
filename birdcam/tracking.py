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


def candidate_floor(threshold: float) -> float:
    return max(0.10, min(0.15, threshold * 0.5))


@dataclass(frozen=True)
class TrackDisplay(Detection):
    # Keep tentative names out of confirmed species events.
    candidate: tuple[str, float] | None = None
    class_label: str = "bird"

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
    class_label: str = "bird"
    peak_confidence: float = field(init=False)

    def __post_init__(self):
        self.peak_confidence = self.det_confidence

    def matches_class(self, det: Detection) -> bool:
        return self.class_id == det.class_id and self.class_label == det.label.strip().lower()

    def display(self, threshold: float, species_enabled: bool = True) -> TrackDisplay:
        if self.class_label != "bird" or not species_enabled or not self.votes:
            return TrackDisplay(
                self.class_id, self.class_label, self.det_confidence, self.bbox_xyxy, class_label=self.class_label
            )
        candidate = None
        scores = Counter()
        for name, score in self.votes:
            scores[name] += score
        name, total = scores.most_common(1)[0]
        confidence = total / len(self.votes)
        if confidence >= threshold:
            return TrackDisplay(self.class_id, name, confidence, self.bbox_xyxy)
        if confidence >= candidate_floor(threshold):
            candidate = name, confidence
        return TrackDisplay(self.class_id, "bird", self.det_confidence, self.bbox_xyxy, candidate)


class Tracker:
    def __init__(self, hold: float):
        self.hold = hold
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: list[Detection], now: float) -> list[Track]:
        self.tracks = {k: t for k, t in self.tracks.items() if t.expires_at_mono > now}
        pairs = [
            (*box_overlap(t.bbox_xyxy, d.bbox_xyxy), k, i)
            for k, t in self.tracks.items()
            for i, d in enumerate(detections)
            if t.matches_class(d)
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
            track.bbox_xyxy = detections[i].bbox_xyxy
            track.det_confidence = detections[i].confidence
            track.peak_confidence = max(track.peak_confidence, track.det_confidence)
            track.last_seen_mono = now
            track.expires_at_mono = now + self.hold
            track.hits += 1
            seen.append(track)
        for i, det in enumerate(detections):
            if i in matched or any(
                t.matches_class(det) and box_overlap(t.bbox_xyxy, det.bbox_xyxy)[1] >= 0.65
                for t in seen
            ):
                continue
            track = Track(
                self.next_id, det.bbox_xyxy, det.confidence, det.class_id, now, now + self.hold,
                class_label=det.label.strip().lower(),
            )
            self.tracks[self.next_id] = track
            self.next_id += 1
            seen.append(track)
        return seen


def _spatial_match(
    bbox: tuple[int, int, int, int], tracks: dict[int, Track]
) -> Track | None:
    """Recover a re-identified bird, preferring tight overlap over containment."""
    best = None
    best_score = (0.0, 0.0)
    for track in tracks.values():
        if track.class_label != "bird":
            continue
        iou, io_min = box_overlap(bbox, track.bbox_xyxy)
        if (iou >= 0.30 or io_min >= 0.45) and (iou, io_min) > best_score:
            best, best_score = track, (iou, io_min)
    return best


class SpeciesWorker:
    def __init__(self, classifier: BirdSpeciesClassifier, metrics: InferenceMetrics):
        self.metrics = metrics
        self.classifier = classifier
        self.backend = "edgetpu" if getattr(classifier, "backend", "cpu") == "edgetpu" else "cpu"
        self._generation = 0
        self._pending: dict[int, Track] = {}
        self._last_timing = (0, 0.0)
        self.last_top: tuple[str, float] | None = None
        self.last_hit: tuple[str, float] | None = None
        self.jobs = queue.Queue(maxsize=2)
        self.results = queue.SimpleQueue()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    @property
    def last_ms(self) -> float:
        generation, elapsed = self._last_timing
        return elapsed if generation == self._generation else 0.0

    def reset(self) -> None:
        # A running invoke cannot be cancelled. Tag results so a spatial match
        # can never transfer a vote across cameras or a pause/resume boundary.
        self._generation += 1
        self.last_top = None
        self.last_hit = None
        self._pending.clear()
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
            self.jobs.task_done()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                generation, key, box, crop = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            vote = None
            try:
                if generation != self._generation:
                    continue
                start = time.perf_counter()
                vote = self.classifier.classify_crop(crop)
                if self.backend == "edgetpu":
                    # The classifier times inside the shared lock, excluding waits.
                    elapsed = self.classifier.last_inference_ms
                    self.metrics.record_tpu(elapsed)
                else:
                    elapsed = (time.perf_counter() - start) * 1000
                    self.metrics.record_cpu_species(elapsed)
                self._last_timing = generation, round(elapsed, 3)
            except Exception as exc:  # noqa: BLE001 - keep the worker alive across native runtime errors
                logger.warning("Species classification failed: %s", exc)
            finally:
                self.results.put((generation, key, box, vote))
                self.jobs.task_done()

    def update(
        self, frame: np.ndarray, tracks: dict[int, Track], seen: list[Track], now: float, threshold: float
    ) -> list[Track]:
        """Return confirmed tracks that expired while their final crop was in flight."""
        expired = []
        while not self.results.empty():
            generation, key, box, vote = self.results.get_nowait()
            if generation != self._generation:
                continue
            original = self._pending.pop(key, None)
            if vote:
                self.last_top = vote
                if vote[1] >= candidate_floor(threshold):
                    self.last_hit = vote
                if key not in tracks and original is not None and original.sighting_logged:
                    original.votes.append(vote)
                    expired.append(original)
                target = tracks.get(key) or _spatial_match(box, tracks)
                if target is not None and target.class_label == "bird":
                    target.votes.append(vote)
        # Prioritize the longest waiting tracks and defer excess crops to later frames.
        submitted = 0
        birds = (t for t in seen if t.class_label == "bird")
        for track in sorted(birds, key=lambda t: t.last_job):
            if submitted == 2 or self.jobs.full() or now - track.last_job < 0.5:
                break
            if track.track_id in self._pending:
                continue
            crop = crop_bird(frame, track.bbox_xyxy)
            if crop is None:
                continue
            if not self.thread.is_alive():
                self.thread.start()
            self.jobs.put_nowait((self._generation, track.track_id, track.bbox_xyxy, crop))
            self._pending[track.track_id] = track
            track.last_job = now
            submitted += 1
        return expired

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1)
