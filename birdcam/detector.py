from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_COCO_80_LABELS: dict[int, str] = {
    0: "person",
    14: "bird",
    15: "cat",
    16: "dog",
}

DEFAULT_COCO_90_LABELS: dict[int, str] = {
    0: "person",
    15: "bird",
    16: "cat",
    17: "dog",
}


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox_xyxy"] = list(self.bbox_xyxy)
        return data


@dataclass(frozen=True)
class DetectionResult:
    detections: list[Detection]
    inference_ms: float
    backend: str


def load_labels(labels_path: str | None, layout: str = "yolo") -> dict[int, str]:
    fallback = dict(DEFAULT_COCO_90_LABELS if layout == "ssd" else DEFAULT_COCO_80_LABELS)
    if not labels_path or not os.path.isfile(labels_path):
        return fallback

    parsed: dict[int, str] = {}
    with open(labels_path, "r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                parsed[int(parts[0])] = parts[1].strip()
            else:
                parsed[idx] = line
    return parsed or fallback


def _resolve_interpreter_api() -> tuple[Any, Callable[[str], Any] | None]:
    # Lookup order: ai_edge_litert -> tflite_runtime -> tensorflow.lite
    try:
        from ai_edge_litert import interpreter as litert_interp  # type: ignore

        return litert_interp.Interpreter, getattr(litert_interp, "load_delegate", None)
    except ImportError:
        pass

    try:
        import tflite_runtime.interpreter as tflite_interp  # type: ignore

        return tflite_interp.Interpreter, getattr(tflite_interp, "load_delegate", None)
    except ImportError:
        pass

    try:
        import tensorflow as tf  # type: ignore

        return tf.lite.Interpreter, getattr(tf.lite, "experimental", None) and getattr(
            tf.lite.experimental, "load_delegate", None
        )
    except ImportError as exc:
        raise ImportError(
            "No TFLite interpreter found. Install ai-edge-litert, tflite-runtime, or tensorflow."
        ) from exc


def _dequantize_tensor(tensor: np.ndarray, detail: dict[str, Any] | None) -> np.ndarray:
    arr = np.asarray(tensor)
    if detail is None or arr.dtype not in (np.uint8, np.int8):
        return arr.astype(np.float32, copy=False)

    quant = detail.get("quantization")
    if not quant:
        q_params = detail.get("quantization_parameters") or {}
        scales = q_params.get("scales")
        zero_points = q_params.get("zero_points")
        if scales is not None and len(scales) > 0:
            scale = float(scales[0])
            zp = int(zero_points[0]) if zero_points is not None and len(zero_points) > 0 else 0
            if scale != 0.0:
                return (arr.astype(np.float32) - zp) * scale
        return arr.astype(np.float32)

    scale, zero_point = float(quant[0]), int(quant[1])
    if scale == 0.0:
        return arr.astype(np.float32)
    return (arr.astype(np.float32) - zero_point) * scale


def _clamp_box(
    x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    cx1 = max(0, min(frame_w, int(round(x1))))
    cy1 = max(0, min(frame_h, int(round(y1))))
    cx2 = max(0, min(frame_w, int(round(x2))))
    cy2 = max(0, min(frame_h, int(round(y2))))
    return (cx1, cy1, cx2, cy2)


def parse_ssd_outputs(
    tensors: list[np.ndarray],
    frame_w: int,
    frame_h: int,
    confidence_threshold: float,
    labels: dict[int, str],
    output_details: list[dict[str, Any]] | None = None,
) -> list[Detection]:
    if len(tensors) < 4:
        raise ValueError(f"Expected 4 SSD output tensors, got {len(tensors)}")

    dequantized = [
        _dequantize_tensor(t, output_details[i] if output_details else None)
        for i, t in enumerate(tensors[:4])
    ]

    # Standard Coral/TFLite SSD postprocess order: boxes [1,N,4], classes [1,N], scores [1,N], count [1]
    boxes = np.squeeze(dequantized[0], axis=0)
    classes = np.squeeze(dequantized[1], axis=0)
    scores = np.squeeze(dequantized[2], axis=0)
    count_arr = np.ravel(dequantized[3])
    count = int(min(len(scores), max(0, round(float(count_arr[0]))))) if count_arr.size else len(scores)

    detections: list[Detection] = []
    for i in range(count):
        score = float(scores[i])
        if score < confidence_threshold:
            continue
        ymin, xmin, ymax, xmax = boxes[i]
        bbox = _clamp_box(xmin * frame_w, ymin * frame_h, xmax * frame_w, ymax * frame_h, frame_w, frame_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        class_id = int(round(float(classes[i])))
        detections.append(
            Detection(
                class_id=class_id,
                label=labels.get(class_id, str(class_id)),
                confidence=score,
                bbox_xyxy=bbox,
            )
        )
    return detections


def parse_yolo_output(
    tensor: np.ndarray,
    frame_w: int,
    frame_h: int,
    input_w: int,
    input_h: int,
    confidence_threshold: float,
    labels: dict[int, str],
    output_detail: dict[str, Any] | None = None,
    nms_threshold: float = 0.45,
) -> list[Detection]:
    arr = _dequantize_tensor(tensor, output_detail)
    if arr.ndim == 3:
        arr = np.squeeze(arr, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D/3D YOLO output tensor, got shape {tensor.shape}")

    # Normalize [C+4, N] layout to [N, C+4]
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T

    if arr.shape[1] <= 4:
        return []

    coords = arr[:, :4]
    class_scores = arr[:, 4:]
    max_coord = float(np.max(coords)) if coords.size else 0.0
    is_normalized = max_coord <= 1.5
    scale_x = float(frame_w) if is_normalized else float(frame_w) / max(1, input_w)
    scale_y = float(frame_h) if is_normalized else float(frame_h) / max(1, input_h)

    boxes_xywh: list[list[float]] = []
    confidences: list[float] = []
    class_ids: list[int] = []

    best_classes = np.argmax(class_scores, axis=1)
    best_scores = class_scores[np.arange(len(arr)), best_classes]
    keep_mask = best_scores >= confidence_threshold

    for row_idx in np.where(keep_mask)[0]:
        cx, cy, w, h = coords[row_idx]
        conf = float(best_scores[row_idx])
        cls_id = int(best_classes[row_idx])
        x = (float(cx) - float(w) / 2.0) * scale_x
        y = (float(cy) - float(h) / 2.0) * scale_y
        bw = float(w) * scale_x
        bh = float(h) * scale_y
        boxes_xywh.append([x, y, bw, bh])
        confidences.append(conf)
        class_ids.append(cls_id)

    if not boxes_xywh:
        return []

    indices = cv2.dnn.NMSBoxes(boxes_xywh, confidences, confidence_threshold, nms_threshold)
    if len(indices) == 0:
        return []

    detections: list[Detection] = []
    for raw_idx in np.ravel(indices):
        idx = int(raw_idx)
        x, y, bw, bh = boxes_xywh[idx]
        bbox = _clamp_box(x, y, x + bw, y + bh, frame_w, frame_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        cls_id = class_ids[idx]
        detections.append(
            Detection(
                class_id=cls_id,
                label=labels.get(cls_id, str(cls_id)),
                confidence=confidences[idx],
                bbox_xyxy=bbox,
            )
        )
    return detections


class BirdDetector:
    def __init__(
        self,
        model_path: str | None = None,
        confidence_threshold: float = 0.30,
        device: str = "auto",
        labels_path: str | None = None,
        mock: bool = False,
        nms_threshold: float = 0.45,
    ) -> None:
        self.model_path = model_path or ""
        self.confidence_threshold = confidence_threshold
        self.device = device.lower()
        self.labels_path = labels_path
        self.nms_threshold = nms_threshold
        self.mock = mock
        self.labels = load_labels(labels_path, layout="yolo")

        self.interpreter: Any = None
        self.input_details: list[dict[str, Any]] = []
        self.output_details: list[dict[str, Any]] = []
        self.backend = "cpu_tflite"
        self.layout = "mock" if mock else "unknown"

        if not self.mock:
            self._load_model()

    def _load_model(self) -> None:
        if not self.model_path or not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")

        InterpreterCls, load_delegate = _resolve_interpreter_api()

        # Platform-specific Coral EdgeTPU shared library resolution
        if self.device != "cpu" and load_delegate is not None:
            delegate_name = "edgetpu.dll" if os.name == "nt" else "libedgetpu.so.1"
            backend_name = "coral_edgetpu_win" if os.name == "nt" else "coral_edgetpu_linux"
            try:
                delegate = load_delegate(delegate_name)
                self.interpreter = InterpreterCls(
                    model_path=self.model_path,
                    experimental_delegates=[delegate],
                )
                self.backend = backend_name
            except Exception as exc:
                logger.warning("EdgeTPU delegate (%s) unavailable, falling back to CPU: %s", delegate_name, exc)
                self.interpreter = None

        if self.interpreter is None:
            self.interpreter = InterpreterCls(model_path=self.model_path)
            self.backend = "cpu_tflite"

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.layout = "ssd" if len(self.output_details) >= 4 else "yolo"
        self.labels = load_labels(self.labels_path, layout=self.layout)
        logger.info("Loaded model %s on backend=%s layout=%s", self.model_path, self.backend, self.layout)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        input_detail = self.input_details[0]
        input_shape = input_detail["shape"]
        input_h, input_w = int(input_shape[1]), int(input_shape[2])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (input_w, input_h))
        batched = np.expand_dims(resized, axis=0)

        dtype = input_detail["dtype"]
        if dtype == np.uint8:
            return batched.astype(np.uint8), input_w, input_h
        if dtype == np.int8:
            quant = input_detail.get("quantization", (1.0 / 255.0, -128))
            scale = float(quant[0]) if quant and quant[0] else (1.0 / 255.0)
            zp = int(quant[1]) if quant and len(quant) > 1 else -128
            norm = batched.astype(np.float32) / 255.0
            quantized = np.clip(np.round(norm / scale + zp), -128, 127).astype(np.int8)
            return quantized, input_w, input_h
        return (batched.astype(np.float32) / 255.0), input_w, input_h

    def _mock_detect(self, frame: np.ndarray) -> DetectionResult:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        bbox = (max(0, w // 4), max(0, h // 4), max(1, (3 * w) // 4), max(1, (3 * h) // 4))
        det = Detection(
            class_id=14,
            label=self.labels.get(14, "bird"),
            confidence=0.88,
            bbox_xyxy=bbox,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(detections=[det], inference_ms=round(elapsed_ms, 3), backend="cpu_tflite")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        if self.mock:
            return self._mock_detect(frame)

        frame_h, frame_w = frame.shape[:2]
        input_data, input_w, input_h = self._preprocess(frame)

        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        tensors = [self.interpreter.get_tensor(d["index"]) for d in self.output_details]
        if len(tensors) >= 4:
            detections = parse_ssd_outputs(
                tensors=tensors,
                frame_w=frame_w,
                frame_h=frame_h,
                confidence_threshold=self.confidence_threshold,
                labels=self.labels,
                output_details=self.output_details,
            )
        else:
            detections = parse_yolo_output(
                tensor=tensors[0],
                frame_w=frame_w,
                frame_h=frame_h,
                input_w=input_w,
                input_h=input_h,
                confidence_threshold=self.confidence_threshold,
                labels=self.labels,
                output_detail=self.output_details[0],
                nms_threshold=self.nms_threshold,
            )

        return DetectionResult(
            detections=detections,
            inference_ms=round(inference_ms, 3),
            backend=self.backend,
        )
