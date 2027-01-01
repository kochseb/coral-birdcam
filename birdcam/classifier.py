from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detector import (
    _dequantize_tensor,
    _resolve_interpreter_api,
    edgetpu_library,
)

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "models/mobilenet_v2_1.0_224_inat_bird_quant.tflite"
DEFAULT_LABELS = "models/inat_bird_labels.txt"


def load_species_labels(path: str) -> dict[int, str]:
    labels = {}
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines()):
        parts = line.split(maxsplit=1)
        # Coral's inat_bird file uses implicit line indices, including background.
        if len(parts) == 2 and parts[0].isdigit():
            idx, name = int(parts[0]), parts[1].strip()
        else:
            name = line.strip()
        match = re.search(r"\(([^()]+)\)", name)
        if match:
            name = match[1].strip()
        if name and name.lower() != "background":
            labels[idx] = name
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
        self.backend = "disabled"
        self.last_inference_ms = 0.0
        self.tpu_lock = tpu_lock or threading.Lock()
        self.delegate = None
        if device not in ("auto", "edgetpu", "cpu"):
            raise ValueError("Invalid species device")
        path = str(model_path or DEFAULT_MODEL)
        cpu = path.removesuffix("_edgetpu.tflite") + ".tflite" if path.endswith("_edgetpu.tflite") else path
        tpu = cpu.removesuffix(".tflite") + "_edgetpu.tflite"
        attempts = [("edgetpu", tpu), ("cpu", cpu)]
        if device == "cpu":
            attempts = [("cpu", cpu)]
        elif device == "edgetpu" and model_path and not Path(tpu).is_file():
            attempts[0] = ("edgetpu", path)
        self.labels = {}
        for backend, model in attempts:
            try:
                if not Path(model).is_file():
                    raise FileNotFoundError(model)
                self.labels = load_species_labels(labels_path)
                if not self.labels:
                    raise ValueError(f"No species labels in {labels_path}")
                interpreter, load = _resolve_interpreter_api()
                kwargs = {}
                use_tpu = backend == "edgetpu"
                if use_tpu:
                    if delegate is None:
                        if load is None:
                            raise RuntimeError("Interpreter has no EdgeTPU delegate loader")
                        delegate = load(edgetpu_library())
                    kwargs["experimental_delegates"] = [delegate]
                self._lock = self.tpu_lock if use_tpu else threading.Lock()
                with self._lock:
                    engine = interpreter(model_path=model, **kwargs)
                    engine.allocate_tensors()
                    input_detail = engine.get_input_details()[0]
                    output_detail = engine.get_output_details()[0]
                    if use_tpu:
                        # Some delegate failures surface only on the first invocation.
                        shape = input_detail.get("shape", (1, 224, 224, 3))
                        dtype = input_detail["dtype"]
                        probe = np.full(shape, 128 if dtype == np.uint8 else 0, dtype=dtype)
                        engine.set_tensor(input_detail["index"], probe)
                        engine.invoke()
                self.input = input_detail
                self.output = output_detail
                self.interpreter = engine
                self.delegate = delegate if use_tpu else None
                self.backend = backend
                self.enabled = True
                logger.info("Stage-2 enabled backend=%s model=%s", backend, model)
                return
            except Exception as exc:  # noqa: BLE001 - optional native runtimes raise backend-specific errors
                logger.warning(
                    "Stage-2 load failed backend=%s model=%s: %s%s",
                    backend, model, exc, " (falling back to CPU)" if backend == "edgetpu" else "",
                )
        logger.info("No usable species model, Stage-2 disabled")

    def classify_crop(self, crop: np.ndarray) -> tuple[str, float] | None:
        if not self.enabled or min(crop.shape[:2]) < 48:
            return None
        h, w = crop.shape[:2]
        side = max(h, w)
        square = np.full((side, side, 3), 128, np.uint8)
        y, x = (side - h) // 2, (side - w) // 2
        square[y : y + h, x : x + w] = crop
        shape = self.input.get("shape", (1, 224, 224, 3))
        rgb = cv2.cvtColor(cv2.resize(square, (int(shape[2]), int(shape[1]))), cv2.COLOR_BGR2RGB)
        dtype = self.input["dtype"]
        # Coral uint8 models take the RGB bytes directly, independent of
        # quantization metadata. Only signed and float models need conversion.
        if dtype == np.int8:
            rgb = (rgb.astype(np.int16) - 128).astype(np.int8)
        elif dtype == np.float32:
            rgb = rgb.astype(np.float32) / 127.5 - 1.0
        with self._lock:
            start = time.perf_counter()
            self.interpreter.set_tensor(self.input["index"], rgb[None])
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output["index"])
            self.last_inference_ms = (time.perf_counter() - start) * 1000
        scores = _dequantize_tensor(output, self.output).ravel()
        idx = int(scores.argmax())
        label = self.labels.get(idx)
        if label and label.lower() != "background":
            return label, float(scores[idx])
        return None
