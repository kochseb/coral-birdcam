from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import mcp_server
from birdcam.detector import (
    BirdDetector,
    Detection,
    DetectionResult,
    load_labels,
    parse_ssd_outputs,
    parse_yolo_output,
)
from birdcam.pipeline import BirdcamPipeline, apply_privacy_blur
from birdcam.sources import VideoSource


def test_parse_ssd_outputs() -> None:
    boxes = np.array([[[0.1, 0.2, 0.5, 0.6], [0.0, 0.0, 0.2, 0.2]]], dtype=np.float32)
    classes = np.array([[14.0, 0.0]], dtype=np.float32)
    scores = np.array([[0.85, 0.30]], dtype=np.float32)
    count = np.array([2.0], dtype=np.float32)

    dets = parse_ssd_outputs(
        tensors=[boxes, classes, scores, count],
        frame_w=640,
        frame_h=480,
        confidence_threshold=0.5,
        labels={0: "person", 14: "bird"},
    )
    assert len(dets) == 1
    assert dets[0].class_id == 14
    assert dets[0].label == "bird"
    assert dets[0].bbox_xyxy == (128, 48, 384, 240)


def test_parse_yolo_output_layouts_and_dequant() -> None:
    # [1, C+4, N] float32 normalized layout
    tensor_cn = np.zeros((1, 6, 10), dtype=np.float32)
    tensor_cn[0, :, 0] = [0.5, 0.5, 0.2, 0.4, 0.1, 0.9]
    dets = parse_yolo_output(
        tensor=tensor_cn,
        frame_w=640,
        frame_h=480,
        input_w=640,
        input_h=640,
        confidence_threshold=0.5,
        labels={0: "person", 1: "bird"},
    )
    assert len(dets) == 1
    assert dets[0].class_id == 1
    assert dets[0].label == "bird"
    assert dets[0].bbox_xyxy == (256, 144, 384, 336)

    # [1, N, C+4] uint8 quantized layout (scale=0.01, zero_point=0 -> 90 == 0.90)
    tensor_nc_u8 = np.zeros((1, 10, 6), dtype=np.uint8)
    tensor_nc_u8[0, 0] = [50, 50, 20, 40, 10, 90]
    dets_q = parse_yolo_output(
        tensor=tensor_nc_u8,
        frame_w=100,
        frame_h=100,
        input_w=100,
        input_h=100,
        confidence_threshold=0.5,
        labels={0: "person", 1: "bird"},
        output_detail={"quantization": (0.01, 0)},
    )
    assert len(dets_q) == 1
    assert dets_q[0].class_id == 1
    assert round(dets_q[0].confidence, 2) == 0.90


def test_privacy_blur_pixelation() -> None:
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    for y in range(20, 100):
        for x in range(20, 100):
            frame[y, x] = ((x * 7) % 255, (y * 11) % 255, ((x + y) * 5) % 255)

    original_roi = frame[20:100, 20:100].copy()
    blurred = apply_privacy_blur(frame.copy(), (20, 20, 100, 100))
    assert not np.array_equal(original_roi, blurred[20:100, 20:100])
    # Adjacent pixels inside a 15x15 block should be identical after INTER_NEAREST pixelation
    assert np.array_equal(blurred[21, 21], blurred[22, 22])


def test_headless_pipeline_3_frames(tmp_path) -> None:
    data_dir = tmp_path / "data"
    snaps_dir = tmp_path / "snapshots"
    detector = BirdDetector(mock=True)
    source = VideoSource("synthetic")
    pipeline = BirdcamPipeline(
        source=source,
        detector=detector,
        output_mode="headless",
        enable_privacy_blur=True,
        enable_hud=True,
        data_dir=str(data_dir),
        snapshots_dir=str(snaps_dir),
        log_interval_sec=0.0,
    )
    count = pipeline.run(max_frames=3)
    assert count == 3

    latest_img = data_dir / "latest_annotated.jpg"
    jsonl = data_dir / "detections.jsonl"
    assert latest_img.is_file() and latest_img.stat().st_size > 0
    assert jsonl.is_file()
    lines = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["detections"][0]["label"] == "bird"


def test_mcp_server_tools(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "detections.jsonl"

    monkeypatch.setattr(mcp_server, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(mcp_server, "DETECTIONS_JSONL", str(jsonl_path))
    monkeypatch.setattr(mcp_server, "_DETECTOR", BirdDetector(mock=True))

    img_path = tmp_path / "sample.jpg"
    sample = np.full((240, 320, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    det_res = mcp_server.detect_image(str(img_path), apply_privacy_blur=True)
    assert det_res["backend"] == "cpu_tflite"
    assert len(det_res["detections"]) == 1
    assert os.path.isfile(det_res["output_image"])

    # Write a synthetic detection event for get_recent_detections & get_tpu_health
    from datetime import datetime, timezone

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "synthetic",
        "backend": "cpu_tflite",
        "inference_ms": 4.2,
        "detections": [Detection(14, "bird", 0.91, (10, 10, 100, 100)).to_dict()],
    }
    jsonl_path.write_text(json.dumps(event) + "\n", encoding="utf-8")

    health = mcp_server.get_tpu_health()
    assert health["backend"] == "cpu_tflite"
    assert health["recent_avg_latency_ms"] == 4.2

    recent = mcp_server.get_recent_detections(minutes=60, label_filter="bird")
    assert recent["event_count"] == 1
    assert recent["label_counts"]["bird"] == 1


def test_coral_coco_labels_parsing(tmp_path) -> None:
    labels_file = tmp_path / "coco_labels.txt"
    labels_file.write_text("0  person\n15  bird\n36  sports ball\n", encoding="utf-8")

    parsed = load_labels(str(labels_file), layout="ssd")
    assert parsed[0] == "person"
    assert parsed[15] == "bird"
    assert parsed[36] == "sports ball"

    assert load_labels(None, layout="ssd")[15] == "bird"
    assert load_labels(None, layout="yolo")[14] == "bird"


def test_box_hold_buffer_renders_subsequent_empty_frame(tmp_path) -> None:
    class SequenceDetector(BirdDetector):
        def __init__(self) -> None:
            super().__init__(mock=True)
            self.calls = 0

        def detect(self, frame: np.ndarray) -> DetectionResult:
            self.calls += 1
            if self.calls == 1:
                dets = [Detection(15, "bird", 0.42, (100, 100, 220, 200))]
            else:
                dets = []
            return DetectionResult(detections=dets, inference_ms=2.0, backend="cpu_tflite")

    pipeline = BirdcamPipeline(
        source=VideoSource("synthetic"),
        detector=SequenceDetector(),
        output_mode="headless",
        enable_hud=False,
        data_dir=str(tmp_path / "data"),
        snapshots_dir=str(tmp_path / "snaps"),
        box_hold_sec=0.65,
    )

    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    frame1, _ = pipeline.process_frame(blank)
    frame2, _ = pipeline.process_frame(blank)

    # Green (0, 255, 0) border at (100, 100) must persist on frame2 despite empty detections
    assert tuple(int(c) for c in frame1[100, 150]) == (0, 255, 0)
    assert tuple(int(c) for c in frame2[100, 150]) == (0, 255, 0)
    assert pipeline.hud.bird_count == 1
