from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detector import _dequantize_tensor, _resolve_interpreter_api

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "models/mobilenet_v2_1.0_224_inat_bird_quant.tflite"
DEFAULT_LABELS = "models/inat_bird_labels.txt"


def load_species_labels(path: str) -> dict[int, str]:
    labels = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        name = parts[1].strip()
        match = re.search(r"\(([^()]+)\)", name)
        if match:
            name = match[1].strip()
        if name and name.lower() != "background":
            labels[int(parts[0])] = name
    return labels


def crop_bird(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x, y, right, bottom = bbox
    x, y, right, bottom = max(x, 0), max(y, 0), min(right, w), min(bottom, h)
    if min(right - x, bottom - y) < 48:
        return None
    dx, dy = round((right - x) * 0.15), round((bottom - y) * 0.15)
    return frame[max(0, y - dy) : bottom + dy, max(0, x - dx) : right + dx].copy()


class BirdSpeciesClassifier:
    def __init__(
        self,
        model_path: str | None = None,
        labels_path: str = DEFAULT_LABELS,
        device: str = "auto",
        delegate: Any = None,
        tpu_lock: threading.Lock | None = None,
    ):
        self.enabled = False
        self.tpu_lock = tpu_lock or threading.Lock()
        self.delegate = None
        if device not in ("auto", "edgetpu", "cpu"):
            raise ValueError("Invalid species device")
        path = str(model_path or DEFAULT_MODEL)
        cpu = path.removesuffix("_edgetpu.tflite") + ".tflite" if path.endswith("_edgetpu.tflite") else path
        tpu = cpu.removesuffix(".tflite") + "_edgetpu.tflite"
        if model_path and device == "edgetpu":
            tpu = path
        if not Path(labels_path).is_file():
            logger.info("Species labels missing, Stage-2 disabled")
            return
        self.labels = load_species_labels(labels_path)
        for use_tpu, model in [(True, tpu), (False, cpu)]:
            if device != "auto" and use_tpu != (device == "edgetpu"):
                continue
            if not Path(model).is_file() or not self.labels:
                continue
            try:
                interpreter, load = _resolve_interpreter_api()
                kwargs = {}
                if use_tpu:
                    if delegate is None:
                        if load is None:
                            continue
                        delegate = load("edgetpu.dll" if os.name == "nt" else "libedgetpu.so.1")
                    kwargs["experimental_delegates"] = [delegate]
                with self.tpu_lock:
                    engine = interpreter(model_path=model, **kwargs)
                    engine.allocate_tensors()
                self.input = engine.get_input_details()[0]
                self.output = engine.get_output_details()[0]
                self.interpreter = engine
                self.delegate = delegate if use_tpu else None
                self._lock = self.tpu_lock if use_tpu else threading.Lock()
                self.enabled = True
                return
            except (
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                IndexError,
                KeyError,
                AttributeError,
            ):
                logger.warning("Species model initialization failed on %s", "EdgeTPU" if use_tpu else "CPU")
        logger.info("No usable species model, Stage-2 disabled")

    def classify_crop(self, crop: np.ndarray) -> tuple[str, float] | None:
        if not self.enabled or min(crop.shape[:2]) < 48:
            return None
        h, w = crop.shape[:2]
        side = max(h, w)
        square = np.full((side, side, 3), 128, np.uint8)
        y, x = (side - h) // 2, (side - w) // 2
        square[y : y + h, x : x + w] = crop
        rgb = cv2.cvtColor(cv2.resize(square, (224, 224)), cv2.COLOR_BGR2RGB)
        if self.input["dtype"] == np.int8:
            rgb = (rgb.astype(np.int16) - 128).astype(np.int8)
        with self._lock:
            self.interpreter.set_tensor(self.input["index"], rgb[None])
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output["index"])
        scores = _dequantize_tensor(output, self.output).ravel()
        idx = int(scores.argmax())
        if idx in self.labels:
            return self.labels[idx], float(scores[idx])
        return None
