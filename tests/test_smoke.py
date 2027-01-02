from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import runpy
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import mcp_server
from birdcam.classifier import (
    DEFAULT_LABELS,
    DEFAULT_MODEL,
    BirdSpeciesClassifier,
    crop_bird,
    load_species_labels,
)
from birdcam.detector import (
    BirdDetector,
    Detection,
    DetectionResult,
    _nms_detections,
    _resolve_interpreter_api,
    edgetpu_library,
    load_labels,
    parse_ssd_outputs,
    parse_yolo_output,
)
from birdcam.discovery import (
    PRESETS,
    SEARCH_URL,
    WATCH_URL,
    StreamRegistry,
    discover_streams,
)
from birdcam.mcp_inputs import open_stream
from birdcam.metrics import InferenceMetrics
from birdcam.pipeline import (
    BirdcamPipeline,
    DashboardHTTPServer,
    MJPEGServer,
    SessionLog,
    apply_privacy_blur,
)
from birdcam.sources import (
    StreamResolutionError,
    VideoSource,
    normalize_youtube_url,
    redact_source_url,
    resolve_stream_url,
    resolve_ytdlp_command,
    validate_dashboard_source,
)
from birdcam.tracking import Track, Tracker, _spatial_match
from birdcam.weather import Weather, wmo_label
from main import build_parser
from scripts import birdcam_ctl, doctor, tpu_top


def test_parse_ssd_outputs() -> None:
    boxes = np.array([[[0.1, 0.2, 0.5, 0.6], [0.0, 0.0, 0.2, 0.2]]], dtype=np.float32)
    classes = np.array([[15.0, 0.0]], dtype=np.float32)
    scores = np.array([[0.85, 0.30]], dtype=np.float32)
    count = np.array([2.0], dtype=np.float32)

    dets = parse_ssd_outputs(
        tensors=[boxes, classes, scores, count],
        frame_w=640,
        frame_h=480,
        confidence_threshold=0.5,
        labels=load_labels(None, "ssd"),
    )
    assert len(dets) == 1
    assert dets[0].class_id == 15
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
    assert len(lines) == 1
    assert lines[0]["detections"][0]["label"] == "bird"


def test_mcp_server_tools(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "detections.jsonl"

    monkeypatch.setenv("MCP_ALLOWED_ROOT", str(tmp_path))
    monkeypatch.setattr(mcp_server, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(mcp_server, "DETECTIONS_JSONL", str(jsonl_path))
    monkeypatch.setattr(mcp_server, "_DETECTOR", BirdDetector(mock=True))

    img_path = tmp_path / "sample.jpg"
    sample = np.full((240, 320, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    det_res = mcp_server.detect_image(str(img_path), apply_privacy_blur=True)
    assert det_res["backend"] == "mock"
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

    (data_dir / "runtime_status.json").write_text(json.dumps(dict(event, inference_ms=3.1, ready=True)))
    health = mcp_server.get_tpu_health()
    assert health["backend"] == "cpu_tflite"
    assert health["inference_ms"] == 3.1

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
    assert pipeline.hud.bird_count == 0


def pipeline_for(tmp_path, detector, **kwargs):
    return BirdcamPipeline(
        VideoSource("synthetic"),
        detector,
        data_dir=tmp_path,
        snapshots_dir=tmp_path / "shots",
        enable_hud=False,
        **kwargs,
    )


def test_missing_model_and_mock_status(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.py.*--mock-detector"):
        BirdDetector(str(tmp_path / "absent.tflite"))
    detector = BirdDetector(mock=True)
    assert detector.backend == "mock" and detector.ready is False
    pipeline = pipeline_for(tmp_path, detector)
    pipeline.run(1)
    status = json.loads(pipeline.status_path.read_text())
    assert status["backend"] == "mock" and status["ready"] is False
    assert status["status"] == "stopped"
    assert not (tmp_path / "detections.jsonl").exists()


@pytest.mark.parametrize("protocol", ["rtsp", "rtsps", "http", "https"])
def test_redaction(protocol):
    assert redact_source_url(f"{protocol}://user:p%40ss@host:554/a") == f"{protocol}://***@host:554/a"


def test_privacy_threshold_and_canonical_labels(tmp_path):
    detector = BirdDetector(mock=True, confidence_threshold=0.85)
    detector.mock = False
    detector.labels = {14: "bench", 15: " Bird ", 1: " PERSON "}
    detector.interpreter = Mock()
    detector.input_details = [{"shape": [1, 64, 64, 3], "index": 0, "dtype": np.uint8}]
    detector.output_details = [{"index": i} for i in range(4)]
    outputs = [
        np.array([[[0, 0, 1, 1]] * 3]),
        np.array([[14, 15, 1]]),
        np.array([[0.99, 0.6, 0.6]]),
        np.array([3]),
    ]
    detector.interpreter.get_tensor.side_effect = outputs.__getitem__
    pipeline = pipeline_for(tmp_path, detector, enable_privacy_blur=True)
    frame = np.arange(90 * 90 * 3, dtype=np.uint8).reshape(90, 90, 3)
    for _ in range(2):
        out, result = pipeline.process_frame(frame)
        assert [d.class_id for d in result.detections] == [14, 1]
        assert np.array_equal(out, apply_privacy_blur(frame.copy(), (0, 0, 90, 90)))
    assert not pipeline.tracker.tracks
    assert not (tmp_path / "detections.jsonl").exists()


@pytest.mark.parametrize("dtype,zp", [(np.uint8, 0), (np.int8, -128)])
@pytest.mark.parametrize("device", ["auto", "edgetpu"])
def test_species_contract(tmp_path, monkeypatch, dtype, zp, caplog, device):
    labels = tmp_path / "labels"
    labels.write_text("0  background\n1  Parus major (Great Tit)\n")
    assert load_species_labels(labels) == {1: "Great Tit"}
    cpu = tmp_path / "test.tflite"
    tpu = tmp_path / "test_edgetpu.tflite"
    assert not BirdSpeciesClassifier(str(cpu), str(labels)).enabled
    cpu.touch()
    tpu.touch()
    lock = threading.Lock()
    delegate = object()
    engine = Mock()
    engine.get_input_details.return_value = [{"index": 1, "dtype": np.uint8}]
    engine.get_output_details.return_value = [
        {
            "index": 2,
            "quantization_parameters": {"scales": np.array([1 / 256]), "zero_points": np.array([zp])},
        }
    ]
    scores = np.full((1, 965), zp, dtype=dtype)
    scores[0, 1] = zp + 224
    engine.get_tensor.return_value = scores
    locks = []
    engine.allocate_tensors.side_effect = lambda: locks.append(lock.locked())
    engine.invoke.side_effect = lambda: locks.append(lock.locked())
    factory = Mock(return_value=engine)
    monkeypatch.setattr("birdcam.classifier._resolve_interpreter_api", lambda: (factory, None))
    classifier = BirdSpeciesClassifier(str(cpu), str(labels), device, delegate, lock)
    factory.assert_called_once_with(model_path=str(tpu), experimental_delegates=[delegate])
    assert classifier.backend == "edgetpu" and classifier.delegate is delegate
    assert classifier.tpu_lock is lock and locks == [True, True]
    engine.invoke.assert_called_once()  # Warmup before the classifier is advertised as ready.
    frame = np.full((100, 120, 3), (10, 30, 50), np.uint8)
    assert crop_bird(frame, (0, 0, 47, 80)) is None
    crop = crop_bird(frame, (0, 0, 100, 60))
    assert crop.shape == (69, 115, 3)
    assert classifier.classify_crop(crop) == ("Great Tit", 0.875)
    assert locks == [True, True, True]
    pixels = engine.set_tensor.call_args.args[1]
    assert pixels.shape == (1, 224, 224, 3)
    assert tuple(pixels[0, 0, 0]) == (128, 128, 128)
    assert tuple(pixels[0, 112, 112]) == (50, 30, 10)
    for method in ("allocate_tensors", "invoke"):
        failed = Mock()
        failed.get_input_details.return_value = engine.get_input_details.return_value
        failed.get_output_details.return_value = engine.get_output_details.return_value
        getattr(failed, method).side_effect = RuntimeError(f"{method} failed")
        factory.side_effect = [failed, engine]
        fallback = BirdSpeciesClassifier(str(cpu), str(labels), device, delegate, lock)
        assert fallback.enabled and fallback.backend == "cpu" and fallback.delegate is None
        assert f"backend=edgetpu model={tpu}: {method} failed" in caplog.text
        factory.assert_called_with(model_path=str(cpu))
        assert fallback.classify_crop(crop) == ("Great Tit", 0.875)


def test_track_votes_events_and_hold(tmp_path, monkeypatch):
    detector = BirdDetector(mock=True)
    pipeline = pipeline_for(tmp_path, detector, classifier=Mock(enabled=True, backend="cpu"))
    monkeypatch.setattr(pipeline.worker, "update", Mock(return_value=[]))
    frame = np.zeros((200, 200, 3), np.uint8)
    pipeline.process_frame(frame)
    pipeline.process_frame(frame)
    track = pipeline.tracker.tracks[1]
    track.votes.extend([("Finch", 0.62), ("Finch", 0.90)])
    detector.detect = lambda _: DetectionResult([], 0, "mock")
    draw = Mock()
    monkeypatch.setattr("birdcam.pipeline._draw_detection_box", draw)
    for _ in range(3):
        pipeline.process_frame(frame)
        det = draw.call_args.args[1]
        assert det.label == "Finch" and det.confidence == pytest.approx(0.76)
    events = [json.loads(line) for line in (tmp_path / "detections.jsonl").read_text().splitlines()]
    assert [ev["event"] for ev in events] == ["sighting", "species"]
    assert events[1]["detections"][0]["species"] == "Finch"
    assert pipeline.hud.bird_count == 1


def test_snapshot_cap_and_one_to_one(tmp_path):
    detector = BirdDetector(mock=True)
    pipeline = pipeline_for(tmp_path, detector, max_snapshots=2)
    shots = tmp_path / "shots"
    old = shots / "old.jpg"
    old.touch()
    os.utime(old, (1, 1))
    birds = [Detection(15, "bird", 0.4, (i, 10, i + 80, 90)) for i in (0, 48)]
    detector.detect = lambda _: DetectionResult(birds, 0, "mock")
    frame = np.zeros((100, 140, 3), np.uint8)
    pipeline.process_frame(frame)
    files = set(shots.glob("*.jpg"))
    assert len(files) == 2 and old not in files
    pipeline.process_frame(frame)
    assert set(shots.glob("*.jpg")) == files
    assert pipeline.hud.bird_count == 2


def test_weather(monkeypatch):
    get = Mock()
    get.return_value.json.side_effect = [
        {"results": [{"latitude": 51, "longitude": 12}]},
        {"current": {"temperature_2m": 8, "weather_code": 61}},
        {"current": {"temperature_2m": 7, "weather_code": 95}},
    ]
    monkeypatch.setattr("birdcam.weather.requests.get", get)
    service = Weather("Halle")
    assert service.text == "Halle: weather unavailable"
    service.refresh()
    assert service.text == "Halle: 8°C, Rain"
    service.refresh()
    assert service.text.endswith("Thunderstorm")
    assert get.call_count == 3 and get.call_args.kwargs["timeout"] == 3
    assert [wmo_label(i) for i in (0, 2, 3, 45, 53, 71, 82)] == [
        "Clear",
        "Partly Cloudy",
        "Overcast",
        "Fog",
        "Drizzle",
        "Snow",
        "Showers",
    ]


def test_finite_video(tmp_path, monkeypatch):
    path = tmp_path / "clip.avi"
    path.touch()
    cap = Mock()
    cap.get.return_value = 30
    cap.read.side_effect = [(True, np.zeros((100, 100, 3), np.uint8)), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True))
    pipeline.source = VideoSource(str(path))
    assert pipeline.run() == 1
    assert pipeline.source.eof
    cap.release.assert_called_once()


def test_mcp_input_guards(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_ALLOWED_ROOT", str(tmp_path))
    monkeypatch.delenv("MCP_ALLOW_PRIVATE_URLS", raising=False)
    (tmp_path / "notes.txt").touch()
    with (tmp_path / "large.png").open("wb") as file:
        file.truncate(15 * 1024**2 + 1)
    for source in ("../sample.png", "notes.txt", "large.png", "file:///tmp/x.png", "ftp://example.org"):
        with pytest.raises(ValueError):
            mcp_server._load_image_from_source(source)
    for fn in (mcp_server._load_image_from_source, open_stream):
        with pytest.raises(ValueError, match="Private"):
            fn("http://127.0.0.1/image.jpg")


def test_worker_bounded_raw_crops_and_shutdown(tmp_path):
    started = threading.Event()
    release = threading.Event()
    crops = []

    def classify(crop):
        crops.append(crop)
        started.set()
        release.wait(3)
        return ("Robin", 0.92)

    detector = BirdDetector(mock=True)
    classifier = Mock(enabled=True, classify_crop=classify)
    pipeline = pipeline_for(tmp_path, detector, classifier=classifier, enable_privacy_blur=True)
    birds = [Detection(15, "bird", 0.9, (x, 0, x + 60, 60)) for x in range(0, 420, 60)]
    detector.detect = lambda _: DetectionResult(
        birds + [Detection(0, "person", 0.6, (0, 0, 420, 100))], 0, "mock"
    )
    frame = np.arange(100 * 420 * 3, dtype=np.uint8).reshape(100, 420, 3)
    worker = pipeline.worker
    try:
        out, _ = pipeline.process_frame(frame)
        assert started.wait(1)
        assert np.array_equal(crops[0], frame[:69, :69])
        assert not np.array_equal(out[20, 20], frame[20, 20])
        for _ in range(4):
            pipeline.process_frame(frame)
        assert worker.jobs.qsize() == 2 and len(crops) == 1
        release.set()
        worker.jobs.join()
        pipeline.process_frame(frame)
        assert pipeline.tracker.tracks[1].display(0.7).label == "Robin"
    finally:
        release.set()
        worker.close()
    assert not worker.thread.is_alive()


def test_heartbeat_redacted_rotation(tmp_path, monkeypatch):
    source = VideoSource("synthetic")
    source.raw_source = "rtsp://user:secret@camera/live"
    pipeline = BirdcamPipeline(
        source, BirdDetector(mock=True), data_dir=tmp_path, snapshots_dir=tmp_path / "shots"
    )
    path = tmp_path / "detections.jsonl"
    with path.open("wb") as file:
        file.truncate(10 * 1024**2)
    assert pipeline.run(4) == 4
    assert (tmp_path / "detections.jsonl.1").exists()
    assert json.loads(path.read_text())["source"] == "rtsp://***@camera/live"
    monkeypatch.setattr(mcp_server, "DATA_DIR", str(tmp_path))
    status = mcp_server.get_tpu_health()
    assert status["source"] == "rtsp://***@camera/live"
    assert status["bird_count"] == status["active_tracks"] == 1
    assert not status["ready"] and status["backend"] == "mock"


def test_reconnect_and_refresh(monkeypatch, caplog, public_dns):
    now = [0.0]
    monkeypatch.setattr("birdcam.sources.time.monotonic", lambda: now[0])
    sleep = Mock()
    monkeypatch.setattr("birdcam.sources.time.sleep", sleep)
    proc = Mock(return_value=Mock(stdout="https://video.example/live"))
    monkeypatch.setattr("birdcam.sources.subprocess.run", proc)
    cap = Mock()
    cap.read.side_effect = [(True, 1), (True, 2), (False, None), (False, None), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    source = VideoSource("https://example.com/watch", max_backoff=2)
    assert source.get_frame() == 1
    now[0] = 14401
    assert source.get_frame() == 2
    assert proc.call_count == 2 and proc.call_args.kwargs["timeout"] == 15
    for _ in range(3):
        assert source.get_frame() is None and not source.eof
    assert [c.args[0] for c in sleep.call_args_list] == [1, 2, 2]
    assert "secret" not in caplog.text and "reconnecting" in caplog.text


def test_ffmpeg_options_and_overrides(monkeypatch, public_dns):
    options = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    level = "OPENCV_FFMPEG_LOGLEVEL"
    for name in (options, level, "OPENCV_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    setter = Mock()
    monkeypatch.setattr(cv2, "setLogLevel", setter, raising=False)
    opened = []

    def capture(url, backend, *args):
        opened.append((backend, os.environ[options], os.environ[level]))
        if args:
            raise TypeError("old OpenCV")
        return Mock()

    monkeypatch.setattr(cv2, "VideoCapture", capture)
    VideoSource("https://example.org/camera", source_mode="direct").release()
    assert opened[-1][0] == cv2.CAP_FFMPEG and opened[-1][2] == "8"
    parsed = dict(pair.split(";") for pair in opened[-1][1].split("|"))
    assert parsed["http_persistent"] == "0" and parsed["reconnect"] == "1"
    assert setter.called and options not in os.environ
    monkeypatch.setenv(options, "timeout;123")
    monkeypatch.setenv(level, "48")
    VideoSource("https://example.org/custom", source_mode="direct").release()
    assert opened[-1][1:] == ("timeout;123", "48")


def test_ytdlp_dual_venv(tmp_path, monkeypatch):
    monkeypatch.delenv("YTDLP_BIN", raising=False)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv-tpu"))
    monkeypatch.setattr("scripts.runtime_support.__file__", str(tmp_path / "scripts" / "runtime_support.py"))
    which = Mock(return_value="system-yt-dlp")
    monkeypatch.setattr("scripts.runtime_support.shutil.which", which)
    assert resolve_ytdlp_command() == ["system-yt-dlp"]
    which.return_value = None
    assert resolve_ytdlp_command() == [sys.executable, "-m", "yt_dlp"]
    for path in (
        tmp_path / ".venv-tpu/bin/yt-dlp",
        tmp_path / ".venv/Scripts/yt-dlp.exe",
    ):
        path.parent.mkdir(parents=True)
        path.touch()
        assert resolve_ytdlp_command() == [str(path)]
    monkeypatch.setenv("YTDLP_BIN", "my tools/yt-dlp.exe")
    assert resolve_ytdlp_command() == ["my tools/yt-dlp.exe"]


@pytest.mark.parametrize(
    "system,lib",
    [
        ("Windows", "edgetpu.dll"),
        ("Darwin", "libedgetpu.1.dylib"),
        ("Linux", "libedgetpu.so.1"),
    ],
)
def test_delegate_library(monkeypatch, system, lib):
    monkeypatch.setattr("platform.system", lambda: system)
    assert edgetpu_library() == lib


def test_legacy_interpreter_api(monkeypatch):
    from types import ModuleType

    package = ModuleType("tflite_runtime")
    interpreter = ModuleType("tflite_runtime.interpreter")
    interpreter.Interpreter = Mock()
    interpreter.load_delegate = Mock()
    package.interpreter = interpreter
    monkeypatch.setitem(sys.modules, "ai_edge_litert", None)
    monkeypatch.setitem(sys.modules, "tflite_runtime", package)
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", interpreter)
    assert _resolve_interpreter_api() == (interpreter.Interpreter, interpreter.load_delegate)


def test_species_auto_cpu_legacy_quantization(tmp_path, monkeypatch, caplog):
    labels = tmp_path / "labels"
    labels.write_text("".join(f"Bird {i}\n" for i in range(964)) + "background\n")
    model = tmp_path / "birds.tflite"
    model.touch()
    # The CPU model is the only one available in this installation.
    engine = Mock()
    engine.get_input_details.return_value = [{"index": 0, "dtype": np.uint8, "quantization": (1 / 64, 128)}]
    engine.get_output_details.return_value = [
        {
            "index": 1,
            "shape": [1, 965],
            "quantization": (1 / 256, 2),
            "quantization_parameters": {
                "scales": np.array([]),
                "zero_points": np.array([]),
            },
        }
    ]
    scores = np.zeros((1, 965), dtype=np.uint8)
    scores[0, 963] = 226
    engine.get_tensor.return_value = scores
    factory = Mock(return_value=engine)
    monkeypatch.setattr("birdcam.classifier._resolve_interpreter_api", lambda: (factory, None))
    lock = threading.Lock()
    with caplog.at_level(logging.INFO):
        classifier = BirdSpeciesClassifier(str(model), str(labels), "auto", object(), lock)
    assert f"backend=cpu model={model}" in caplog.text
    factory.assert_called_once_with(model_path=str(model))
    assert classifier.delegate is None and len(classifier.labels) == 964
    crop = np.full((64, 64, 3), 64, np.uint8)
    assert classifier.classify_crop(crop) == ("Bird 963", 0.875)
    assert np.all(engine.set_tensor.call_args.args[1] == 64)
    scores[0, 964] = 255
    assert classifier.classify_crop(crop) is None


def test_real_species_cpu_if_installed():
    if not all(Path(p).is_file() for p in (DEFAULT_MODEL, DEFAULT_LABELS)):
        pytest.skip("Optional inat_bird model files missing")
    try:
        _resolve_interpreter_api()
    except ImportError:
        pytest.skip("Optional TFLite runtime missing")
    classifier = BirdSpeciesClassifier(device="cpu")
    assert classifier.enabled and classifier.backend == "cpu"
    assert len(classifier.labels) == 964 and tuple(classifier.output["shape"]) == (
        1,
        965,
    )
    assert classifier.input["dtype"] == np.uint8
    crop = np.random.default_rng(42).integers(0, 256, (150, 150, 3), dtype=np.uint8)
    result = classifier.classify_crop(crop)
    pixels = classifier.interpreter.get_tensor(classifier.input["index"])[0]
    assert np.array_equal(pixels, cv2.resize(crop, (224, 224))[:, :, ::-1])
    output = classifier.interpreter.get_tensor(classifier.output["index"]).ravel()
    idx = int(output.argmax())
    assert output.max() / 256 > 0.02 and output.max() > 10 * output.mean()
    if idx in classifier.labels:
        assert result == (classifier.labels[idx], float(output[idx]) / 256)
    else:
        assert result is None


def test_rotating_tiles_and_classwise_nms(tmp_path):
    detector = BirdDetector(mock=True)
    detector.backend = "coral_edgetpu_win"
    frame = np.zeros((500, 1000, 3), np.uint8)
    frame[0, 400] = 1
    frame[200, 0] = 2
    frame[200, 400] = 3
    calls = []

    def detect(image):
        calls.append((image.shape[:2], int(image[0, 0, 0])))
        if image.shape == frame.shape:
            dets = [Detection(15, "bird", 0.50, (420, 220, 480, 280))]
        elif image[0, 0, 0] == 3:
            dets = [Detection(i, name, 0.9, (21, 21, 81, 81)) for i, name in [(15, "bird"), (0, "person")]]
        else:
            dets = [Detection(15, "bird", 0.60, (10, 10, 70, 70))]
        return DetectionResult(dets, 6.7, detector.backend)

    detector.detect = detect
    pipeline = pipeline_for(tmp_path, detector, enable_privacy_blur=True)
    _, even = pipeline.process_frame(frame)
    _, odd = pipeline.process_frame(frame)
    assert calls == [
        ((500, 1000), 0),
        ((300, 600), 0),
        ((300, 600), 3),
        ((500, 1000), 0),
        ((300, 600), 1),
        ((300, 600), 2),
    ]
    assert even.inference_ms == 20.1
    assert pipeline._health("live")["tpu_passes_per_sec"] == 6
    assert [(d.class_id, d.bbox_xyxy) for d in even.detections] == [
        (15, (421, 221, 481, 281)),
        (0, (421, 221, 481, 281)),
        (15, (10, 10, 70, 70)),
    ]
    assert [d.bbox_xyxy for d in odd.detections[:2]] == [
        (410, 10, 470, 70),
        (10, 210, 70, 270),
    ]


@pytest.mark.parametrize(
    "mode,backend,width,count",
    [
        ("auto", "cpu_tflite", 1280, 1),
        ("auto", "mock", 1280, 1),
        ("auto", "coral_edgetpu_win", 959, 1),
        ("auto", "coral_edgetpu_linux", 960, 3),
        ("off", "coral_edgetpu_win", 1280, 1),
        ("2x2", "mock", 640, 3),
    ],
)
def test_tile_policy(tmp_path, mode, backend, width, count):
    detector = BirdDetector(mock=True)
    detector.backend = backend
    detector.detect = Mock(return_value=DetectionResult([], 1, backend))
    pipeline_for(tmp_path, detector, tile_mode=mode).process_frame(np.zeros((64, width, 3), np.uint8))
    assert detector.detect.call_count == count


def test_low_threshold_nonconsecutive_sighting(tmp_path, monkeypatch):
    monkeypatch.delenv("CONFIDENCE_THRESHOLD", raising=False)
    assert build_parser().parse_args([]).confidence == 0.28
    args = build_parser().parse_args(["--confidence", "0.22"])
    detector = BirdDetector(mock=True, confidence_threshold=args.confidence)
    pipeline = pipeline_for(tmp_path, detector, enable_privacy_blur=True, max_snapshots=0)
    frame = np.zeros((200, 200, 3), np.uint8)
    birds = parse_ssd_outputs(
        [
            np.array([[[0.25, 0.25, 0.75, 0.75]] * 3]),
            np.array([[14, 15, 15]]),
            np.array([[0.8, 0.23, 0.21]]),
            np.array([3]),
        ],
        200,
        200,
        args.confidence,
        load_labels("models/coco_labels.txt", "ssd"),
    )
    assert [d.label for d in birds] == ["bench", "bird"]
    detector.detect = Mock(side_effect=[DetectionResult(d, 1, "mock") for d in (birds, [], birds, birds, [])])
    now = [0.0]
    monkeypatch.setattr("birdcam.pipeline.time.monotonic", lambda: now[0])
    for t, count in [(0, 0), (0.32, 0), (0.6, 1), (0.7, 1), (1.36, 1)]:
        now[0] = t
        out, _ = pipeline.process_frame(frame)
        assert tuple(out[50, 80]) == ((0, 255, 0) if t < 1.36 else (0, 0, 0))
        assert pipeline.hud.bird_count == count
    assert json.loads((tmp_path / "detections.jsonl").read_text())["event"] == "sighting"


def test_discovery_validates_live_results_and_preserves_presets(monkeypatch):
    entries = [
        {"id": "x10vL6_47Dw", "title": "Bird duplicate"},
        {"id": "0a_bc-DEFG1", "title": " 🔴 🔴️ Live hummingbirds", "channel": "Bird Lab"},
        {"id": "0a_bc-DEFG1", "title": "Wildlife duplicate"},
        {"id": "0123456789!", "title": "Bad bird ID"},
        {"id": "01234567890", "title": "Traffic"},
        {"id": "01234567891", "title": "Birds", "live_status": "was_live"},
        {"id": "01234567892", "title": "Feeder", "is_live": False},
        None,
    ]
    run = Mock(return_value=Mock(stdout=json.dumps({"entries": entries})))
    monkeypatch.setattr("birdcam.discovery.subprocess.run", run)
    monkeypatch.setenv("YTDLP_BIN", "my-tools/yt-dlp")
    result = discover_streams()
    assert result[:5] == list(PRESETS) and len(result) == 6
    assert result[-1].title == "Live hummingbirds" and result[-1].is_live
    assert result[-1].url == WATCH_URL + "0a_bc-DEFG1" and result[-1].channel == "Bird Lab"
    assert run.call_args.args[0][0] == "my-tools/yt-dlp"
    assert run.call_args.args[0][-5:] == [
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
        "--",
        SEARCH_URL,
    ]
    assert run.call_args.kwargs["timeout"] == 12


def dashboard_client(server):
    handler = server.call_args.args[1]

    def request(method, path, body=None):
        data = json.dumps(body).encode()
        headers = (
            f"{method} {path} HTTP/1.0\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n\r\n"
        )
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(headers.encode() + data)
        handler(sock, ("127.0.0.1", 1), server)
        response = b"".join(call.args[0] for call in sock.sendall.call_args_list)
        head, payload = response.split(b"\r\n\r\n", 1)
        if path == "/" or path.endswith(".csv"):
            return int(head.split()[1]), payload.decode("utf-8")
        return int(head.split()[1]), json.loads(payload)

    return request


def test_dashboard_api_offline(monkeypatch, tmp_path):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.DashboardHTTPServer", server)
    monkeypatch.setattr("birdcam.discovery.discover_streams", lambda: list(PRESETS))
    registry = StreamRegistry("rtsp://user:secret@camera/live", "Berlin", data_dir=tmp_path)
    start = Mock()
    monkeypatch.setattr(registry, "refresh", start)
    detector = BirdDetector(mock=True, confidence_threshold=0.33)
    pipeline = pipeline_for(
        tmp_path, detector, enable_privacy_blur=True, classifier=Mock(enabled=True, backend="edgetpu")
    )
    mjpeg = MJPEGServer(registry, pipeline.settings, pipeline.metrics)
    mjpeg.update_health(pipeline._health("live"))
    start.assert_not_called()
    monkeypatch.delattr(registry, "refresh")
    request = dashboard_client(server)

    code, state = request("GET", "/api/streams")
    assert code == 200 and state["city"] == "Berlin"
    assert state["confidence"] == 0.33 and state["species_threshold"] == 0.30
    assert state["tile_mode"] == "auto"
    assert state["class_mode"] == "birds"
    for mode in ("wildlife", "all", "birds"):
        code, changed = request("POST", "/api/settings", {"class_mode": mode})
        assert code == 200 and changed["class_mode"] == mode
        for path in ("/api/streams", "/health.json"):
            assert request("GET", path)[1]["class_mode"] == mode
    assert request("POST", "/api/settings", {"class_mode": "person", "confidence": 0.6})[0] == 400
    assert pipeline.class_mode == "birds" and detector.confidence_threshold == 0.33
    assert state["species_available"] and state["species_enabled"]
    assert state["species_backend"] == "edgetpu"
    code, paused = request("POST", "/api/settings", {"species_enabled": False})
    assert code == 200 and not paused["species_enabled"] and paused["species_available"]
    assert paused["species_backend"] == "disabled"
    assert request("GET", "/health.json")[1]["species_ms"] == 0
    for invalid in [
        {"species_enabled": 1},
        {"species_enabled": "true"},
        {"species_threshold": False},
        {"species_threshold": float("inf"), "species_enabled": True, "confidence": 0.65},
    ]:
        assert request("POST", "/api/settings", invalid)[0] == 400
    assert not pipeline.species_enabled and detector.confidence_threshold == 0.33
    for value, expected in [(0, 0.10), (1, 0.90), (0.18, 0.18)]:
        code, updated = request("POST", "/api/settings", {"species_enabled": True, "species_threshold": value})
        assert code == 200 and updated["species_enabled"] and updated["species_backend"] == "edgetpu"
        assert updated["species_threshold"] == pipeline.species_threshold == expected
    code, updated = request("POST", "/api/settings", {"confidence": 0.42, "tile_mode": "off"})
    assert code == 200 and updated["confidence"] == detector.confidence_threshold == 0.42
    assert updated["tile_mode"] == pipeline.tile_mode == "off"
    for bad in [
        {}, {"privacy_threshold": 0.2}, {"confidence": "0.5"}, {"confidence": True},
        {"confidence": float("nan")}, {"confidence": 0.7, "tile_mode": "bad"},
    ]:
        assert request("POST", "/api/settings", bad)[0] == 400
    assert detector.confidence_threshold == 0.42 and pipeline.tile_mode == "off"
    for value, expected in [(0, 0.15), (10, 0.85)]:
        assert request("POST", "/api/settings", {"confidence": value})[1]["confidence"] == expected
        for path in ("/health.json", "/api/streams"):
            current = request("GET", path)[1]
            assert current["confidence"] == expected and current["tile_mode"] == "off"
            assert current["species_threshold"] == 0.18 and current["species_enabled"]
    assert detector.privacy_threshold == pipeline.privacy_threshold == 0.55
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(b"GET /stream.mjpg HTTP/1.0\r\n\r\n")
    sock.sendall.side_effect = ConnectionAbortedError(10053, "disconnected")
    handler = server.call_args.args[1]
    handler(sock, ("127.0.0.1", 1), server)
    assert sock.sendall.called
    assert "secret" not in str(state) and state["streams"][0]["url"] == state["source"]
    assert request("POST", "/api/streams/refresh")[0] == 200
    assert request("POST", "/api/streams/refresh")[0] == 429
    for url in [
        state["source"],
        "file:///etc/passwd",
        "C:\\cam.mp4",
        "0",
        "http://localhost/",
        "https://youtube.com.evil/watch?v=x10vL6_47Dw",
        "https://youtube.com@127.0.0.1/",
        PRESETS[0].url + "\n",
        PRESETS[0].url + "&v=EdDdTrahHjI",
        WATCH_URL + "short",
        None,
        [],
    ]:
        assert request("POST", "/api/source", {"url": url})[0] == 400
        assert registry.pending is None
    pipeline.worker.last_top = ("Finch", 0.45)
    mjpeg.update_health(pipeline._health("live"))
    assert request("GET", "/health.json")[1]["last_top_species"] == "Finch"
    code, state = request("POST", "/api/source", {"url": PRESETS[0].url})
    assert code == 202 and state["switching"] and registry.pending.city == "Ithaca"
    pending = request("GET", "/health.json")[1]
    assert pending["last_top_species"] is pending["last_top_species_conf"] is None
    assert request("POST", "/api/source", {"url": PRESETS[1].url})[0] == 409
    registry.complete(registry.pending)
    assert request("GET", "/api/streams")[1]["streams"][0]["city"] == "Ithaca"
    assert request("POST", "/api/source", {"url": "https://youtu.be/01234567890?si=abc"})[0] == 202
    assert registry.pending.url == WATCH_URL + "01234567890"
    registry.complete(registry.pending, {"title": "🔴 Katmai", "channel": "Bear Cam", "is_live": False})
    active = request("GET", "/api/streams")[1]["streams"][0]
    assert active["title"] == "Katmai" and active["channel"] == "Bear Cam" and not active["is_live"]
    mjpeg.release()


@pytest.mark.parametrize("failure", [False, True])
def test_pipeline_hot_switch_and_rollback(tmp_path, monkeypatch, failure):
    detector = BirdDetector(mock=True)
    pipeline = pipeline_for(tmp_path, detector, output_mode="mjpeg", city_name="Berlin")
    old = pipeline.source
    old.release = Mock(wraps=old.release)
    pipeline.process_frame(old.get_frame())
    candidate = Mock(source_kind="yt_dlp", reconnect_count=0)
    candidate.get_frame.return_value = None if failure else old.get_frame()
    factory = Mock(return_value=candidate)
    monkeypatch.setattr("birdcam.pipeline.VideoSource", factory)
    monkeypatch.setattr("birdcam.pipeline.MJPEGServer", Mock())
    weather = Mock()
    weather.return_value.text = "Weather"
    monkeypatch.setattr("birdcam.pipeline.Weather", weather)
    assert pipeline.streams.request_switch(PRESETS[1].url)
    assert pipeline.run(max_frames=1) == 1
    factory.assert_called_once_with(PRESETS[1].url, source_mode="auto")
    assert old.release.called and candidate.release.called
    assert list(pipeline.tracker.tracks) == [2] and pipeline.hud.bird_count == 0
    state = pipeline.streams.state()
    assert not state["switching"]
    if failure:
        assert state["source"] == "synthetic" and state["error"] and pipeline.source is old
        weather.assert_called_once_with("Berlin")
    else:
        assert state["source"] == PRESETS[1].url and pipeline.source is candidate
        assert state["city"] == "El Valle de Anton"
        weather.assert_called_with("El Valle de Anton")
        assert not state["error"]


def test_unknown_camera_clears_weather(tmp_path, monkeypatch):
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), output_mode="mjpeg")
    old_weather = Mock()
    pipeline.weather = old_weather
    camera = VideoSource("synthetic")
    camera.youtube_info = {"title": "Clouds", "channel": "Weather", "is_live": True}
    monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url, **kw: camera)
    pipeline.streams.request_switch(WATCH_URL + "01234567890")
    pipeline._switch_source(pipeline.streams.pending)
    old_weather.close.assert_called_once()
    assert pipeline.weather is None and pipeline.streams.state()["city"] == ""


@pytest.mark.parametrize("dtype, expected", [
    (np.uint8, [255, 128, 0]), (np.int8, [127, 0, -128]), (np.float32, [1.0, 128 / 127.5 - 1, -1.0])
])
def test_species_pixel_contract(dtype, expected):
    classifier = BirdSpeciesClassifier.__new__(BirdSpeciesClassifier)
    classifier.enabled = True
    classifier.input = {"index": 0, "dtype": dtype, "quantization": (0.01, 128)}
    classifier.output = {"index": 1}
    classifier._lock = threading.Lock()
    classifier.labels = {0: "Finch"}
    classifier.interpreter = Mock()
    classifier.interpreter.get_tensor.return_value = np.array([[0.7]], np.float32)
    classifier.classify_crop(np.full((64, 64, 3), (0, 128, 255), np.uint8))
    pixels = classifier.interpreter.set_tensor.call_args.args[1]
    assert pixels.dtype == dtype
    np.testing.assert_allclose(pixels[0, 0, 0], expected, atol=1e-6)


@pytest.mark.parametrize("score,text", [
    (None, "bird 95%"), (0.149, "bird 95%"), (0.15, "bird 95% | Jacobin? 15%"),
    (0.24, "bird 95% | Jacobin? 24%"), (0.30, "Jacobin 30%"), (0.45, "Jacobin 45%"), (0.62, "Jacobin 62%"),
])
def test_species_label_tiers(score, text):
    track = Track(1, (20, 30, 80, 90), 0.95, 15, 0, 0.65)
    if score is not None:
        track.votes.append(("Jacobin", score))
    assert track.display(build_parser().parse_args([]).species_threshold).text == text


def test_candidate_worker_status_and_events(tmp_path):
    classifier = Mock(enabled=True, backend="cpu", classify_crop=Mock(return_value=("Jacobin", 0.24)))
    detector = BirdDetector(mock=True)
    bird = Detection(15, "bird", 0.95, (130, 40, 230, 100))
    detector.detect = lambda _: DetectionResult([bird], 1, "mock")
    pipeline = pipeline_for(tmp_path, detector, classifier=classifier, log_interval_sec=0)
    frame = np.arange(150 * 300 * 3, dtype=np.uint8).reshape((150, 300, 3))
    try:
        pipeline.process_frame(frame)
        pipeline.worker.jobs.join()
        pipeline.process_frame(frame)
        assert np.array_equal(classifier.classify_crop.call_args.args[0], frame[31:109, 115:245])
        track = pipeline.tracker.tracks[1]
        assert track.display(0.45).text == "bird 95% | Jacobin? 24%"
        health = pipeline._heartbeat("live")
        assert health == json.loads(pipeline.status_path.read_text())
        assert health["last_top_species"] == "Jacobin" and health["last_top_species_conf"] == 0.24
        assert health["tpu_load_pct"] == health["tpu_passes_per_sec"] == 0
        assert health["species_backend"] == "cpu"
        assert health["species_ms"] == health["cpu_species_ms"] > 0
        assert not track.species_logged
        assert "species" not in json.loads(Path(pipeline.jsonl_path).read_text())["detections"][0]
        track.votes.append(("Jacobin", 1.0))
        pipeline.process_frame(frame)
        assert track.species_logged and track.display(0.45).text == "Jacobin 62%"
    finally:
        pipeline.worker.close()


def test_containment_nms_and_tracking():
    body = Detection(15, "bird", 0.95, (0, 0, 100, 100))
    head = Detection(15, "bird", 0.86, (10, 10, 45, 50))
    other = Detection(15, "bird", 0.83, (120, 0, 220, 100))
    giant = Detection(15, "bird", 0.35, (0, 0, 240, 150))
    person = Detection(0, "person", 0.7, body.bbox_xyxy)
    partial = Detection(0, "person", 0.6, head.bbox_xyxy)
    # IoU 0.40, IoMin 0.57. Only the bird IoU threshold should suppress this.
    shifted = Detection(15, "bird", 0.78, (43, 0, 143, 100))
    assert _nms_detections([shifted, body]) == [body]
    assert _nms_detections([partial, giant, other, head, body, person]) == [body, other, person]
    boundary = Detection(15, "bird", 0.50, (87, 0, 107, 20))
    assert _nms_detections([boundary, body]) == [body]
    tracker = Tracker(0.65)
    tracker.update([body], 0)
    assert len(tracker.update([body, head], 0.1)) == 1
    assert len(tracker.update([head], 0.2)) == 1
    assert list(tracker.tracks) == [1] and tracker.tracks[1].hits == 3


def test_rolling_tpu_load_and_temperature(monkeypatch):
    now = [2.0]
    monkeypatch.setattr("birdcam.metrics.time.monotonic", lambda: now[0])
    probe = Mock(return_value=52.5)
    monkeypatch.setattr("birdcam.metrics.apex_temperature", probe)
    metrics = InferenceMetrics()
    for _ in range(41 * 3):
        metrics.record_tpu(6.2)
    metrics.record_cpu_species(11.4)
    state = metrics.snapshot()
    assert state["tpu_load_pct"] == 76.26 and state["tpu_passes_per_sec"] == 123
    assert state["per_pass_ms"] == 6.2 and state["cpu_species_ms"] == 11.4
    assert state["tpu_temp_c"] == 52.5
    now[0] = 2.5
    metrics.record_tpu(300)
    assert metrics.snapshot()["tpu_load_pct"] == 100
    assert probe.call_count == 1
    now[0] = 3.0
    assert metrics.snapshot()["tpu_load_pct"] == 30
    now[0] = 3.5
    assert metrics.snapshot()["per_pass_ms"] == 0


def test_shared_tpu_species_included_in_load(tmp_path, monkeypatch):
    monkeypatch.setattr("birdcam.metrics.time.monotonic", lambda: 10.0)
    detector = BirdDetector(mock=True)
    detector.backend = "coral_edgetpu_win"
    detector.detect = lambda _: DetectionResult([Detection(15, "bird", 0.9, (5, 5, 75, 75))], 6, detector.backend)
    classifier = Mock(enabled=True, backend="edgetpu", last_inference_ms=8.0)
    classifier.classify_crop.return_value = ("Robin", 0.6)
    pipeline = pipeline_for(tmp_path, detector, classifier=classifier)
    try:
        pipeline.process_frame(np.zeros((120, 120, 3), np.uint8))
        pipeline.worker.jobs.join()
        health = pipeline._health("live")
        assert health["tpu_load_pct"] == 1.4 and health["tpu_passes_per_sec"] == 2
        assert health["per_pass_ms"] == 7.0 and health["cpu_species_ms"] == 0.0
        assert health["species_backend"] == "edgetpu" and health["species_ms"] == 8.0
    finally:
        pipeline.worker.close()


def test_tpu_top_once(tmp_path, monkeypatch, capsys):
    path = tmp_path / "status.json"
    path.write_text(json.dumps({
        "tpu_load_pct": 76.4, "tpu_passes_per_sec": 123, "per_pass_ms": 6.1, "fps": 41.2,
        "cpu_species_ms": 11.4, "last_top_species": "Jacobin", "last_top_species_conf": 0.52,
        "bird_count": 45, "tpu_temp_c": 51.2,
    }))
    monkeypatch.setattr(sys, "argv", ["tpu_top.py", "--status-file", str(path), "--once"])
    monkeypatch.setattr(tpu_top, "urlopen", Mock(side_effect=AssertionError("unexpected network")))
    assert tpu_top.main() == 0
    line = capsys.readouterr().out
    assert "TPU Load [########--] 76.4%" in line and "6.1 ms/pass (123/s)" in line
    assert "Stage-2 CPU 11.4 ms" in line and "Top: Jacobin 52%" in line and "Sightings 45" in line
    assert "51.2 C" in line


def test_server_ignores_only_disconnects(monkeypatch):
    report = Mock()
    monkeypatch.setattr("http.server.ThreadingHTTPServer.handle_error", report)
    server = DashboardHTTPServer.__new__(DashboardHTTPServer)
    for exc in (ConnectionAbortedError(10053, "aborted"), ConnectionResetError(), BrokenPipeError(), TimeoutError()):
        try:
            raise exc
        except OSError:
            server.handle_error(None, None)
    report.assert_not_called()
    try:
        raise RuntimeError("internal failure")
    except RuntimeError:
        server.handle_error(None, None)
    report.assert_called_once()


def test_windows_thermal_probe_is_optional_and_separate(monkeypatch):
    from birdcam.metrics import apex_temperature

    monkeypatch.setattr(sys, "platform", "win32")
    run = Mock(side_effect=[PermissionError(), Mock(stdout=b"3100")])
    monkeypatch.setattr(tpu_top.subprocess, "run", run)
    assert apex_temperature() is None
    assert tpu_top.local_temperature() == ""
    assert tpu_top.local_temperature().startswith("System zone 36.")
    assert run.call_args.kwargs["capture_output"] and run.call_args.kwargs["timeout"] == 2


def test_tpu_top_http_and_file_fallback(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text('{"fps": 12}')
    fetch = Mock(side_effect=[io.BytesIO(b'{"fps": 41}'), TimeoutError()])
    monkeypatch.setattr(tpu_top, "urlopen", fetch)
    assert tpu_top.read_status(tpu_top.DEFAULT_URL, path)["fps"] == 41
    assert tpu_top.read_status(tpu_top.DEFAULT_URL, path)["fps"] == 12


@pytest.mark.parametrize("script", ["main.py", "birdcam/sources.py"])
def test_ffmpeg_import_default_and_overrides(monkeypatch, script):
    key = "OPENCV_FFMPEG_LOGLEVEL"
    monkeypatch.setenv(key, "48")
    monkeypatch.setattr(sys, "argv", [script])
    runpy.run_path(script)
    assert os.environ[key] == "48"
    monkeypatch.delenv(key)
    runpy.run_path(script)
    assert os.environ[key] == "8"
    monkeypatch.delenv(key)
    monkeypatch.setattr(sys, "argv", [script, "--verbose-ffmpeg"])
    runpy.run_path(script)
    assert os.environ[key] == "32"


@pytest.mark.parametrize("threshold,score,expected", [
    (0.18, 0.099, "bird 80%"),
    (0.18, 0.10, "bird 80% | Finch? 10%"),
    (0.24, 0.12, "bird 80% | Finch? 12%"),
    (0.65, 0.15, "bird 80% | Finch? 15%"),
    (0.30, 0.30, "Finch 30%"),
])
def test_dynamic_species_floor_and_off(threshold, score, expected):
    track = Track(1, (0, 0, 80, 80), 0.80, 15, 0, 0.65)
    track.votes.append(("Finch", score))
    assert track.display(threshold).text == expected
    assert track.display(threshold, species_enabled=False).text == "bird 80%"


@pytest.mark.parametrize("shift,expected", [
    (5, "House Finch 30%"),
    (55, "House Finch 30%"),  # IoMin = 0.45, IoU below 0.30
    (56, "bird 80%"),
])
def test_slow_first_vote_after_reidentification(tmp_path, monkeypatch, shift, expected):
    now = [0.0]
    monkeypatch.setattr("birdcam.pipeline.time.monotonic", lambda: now[0])
    draw = Mock()
    monkeypatch.setattr("birdcam.pipeline._draw_detection_box", draw)
    classifier = Mock(enabled=True, backend="cpu")
    classifier.classify_crop.side_effect = [("House Finch", 0.30), None]
    detector = BirdDetector(mock=True)
    first = Detection(15, "bird", 0.8, (0, 0, 100, 100))
    second = Detection(15, "bird", 0.8, (shift, 0, shift + 100, 100))
    detector.detect = Mock(side_effect=[DetectionResult([d], 1, "mock") for d in (first, second)])
    pipeline = pipeline_for(tmp_path, detector, classifier=classifier)
    frame = np.zeros((120, 200, 3), np.uint8)
    try:
        pipeline.process_frame(frame)
        pipeline.worker.jobs.join()
        now[0] = 1.8
        pipeline.process_frame(frame)
        assert list(pipeline.tracker.tracks) == [2]
        assert draw.call_args.args[1].text == expected
        assert pipeline.hud.bird_count == 0
    finally:
        pipeline.worker.close()


def test_spatial_fallback_prefers_closest_box_regardless_of_order():
    original = (60, 0, 160, 100)
    left = Track(2, (5, 0, 105, 100), 0.95, 15, 0, 1)
    right = Track(3, (85, 0, 185, 100), 0.75, 15, 0, 1)
    assert _spatial_match(original, {2: left, 3: right}) is right
    assert _spatial_match(original, {3: right, 2: left}) is right


@pytest.mark.parametrize("reset", ["toggle", "camera"])
def test_inflight_species_never_crosses_pause_or_source(tmp_path, monkeypatch, reset):
    started = threading.Event()
    finish = threading.Event()

    def classify(crop):
        started.set()
        finish.wait(timeout=3)
        return ("Old camera", 0.9)

    classifier = Mock(enabled=True, backend="cpu", classify_crop=Mock(side_effect=classify))
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), classifier=classifier, output_mode="mjpeg")
    draw = Mock()
    monkeypatch.setattr("birdcam.pipeline._draw_detection_box", draw)
    frame = np.zeros((200, 200, 3), np.uint8)
    try:
        pipeline.process_frame(frame)
        assert started.wait(timeout=1)
        if reset == "toggle":
            pipeline.tracker.tracks[1].votes.append(("Old vote", 0.8))
            pipeline.settings({"species_enabled": False})
            pipeline.process_frame(frame)
            assert draw.call_args.args[1].text == "bird 88%"
            assert pipeline.worker.jobs.empty()
            assert pipeline._health("live")["species_backend"] == "disabled"
            pipeline.settings({"species_enabled": True})
        else:
            monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url, **kw: VideoSource("synthetic"))
            monkeypatch.setattr("birdcam.pipeline.Weather", Mock())
            pipeline._switch_source(PRESETS[0])
        finish.set()
        pipeline.worker.jobs.join()
        classifier.classify_crop.side_effect = None
        classifier.classify_crop.return_value = ("Jacobin", 0.26)
        pipeline.process_frame(frame)
        assert draw.call_args.args[1].text == "bird 88%"
        pipeline.worker.jobs.join()
        pipeline.process_frame(frame)
        assert draw.call_args.args[1].text == "bird 88% | Jacobin? 26%"
        assert classifier.classify_crop.call_count == 2
    finally:
        finish.set()
        pipeline.worker.close()
        if pipeline.weather:
            pipeline.weather.close()


def test_no_species_model_cannot_be_enabled(tmp_path):
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True))
    assert not pipeline.settings()["species_available"]
    assert pipeline._health("live")["species_backend"] == "disabled"
    with pytest.raises(ValueError):
        pipeline.settings({"species_enabled": True})


@pytest.mark.parametrize("backend,expected", [
    ("edgetpu", "Stage-2 TPU 6.8 ms"), ("cpu", "Stage-2 CPU 6.8 ms"), ("disabled", "Stage-2 off")
])
def test_tpu_top_reports_active_species_backend(backend, expected):
    line = tpu_top.render({"species_backend": backend, "species_ms": 6.8, "cpu_species_ms": 1800})
    assert expected in line and "1800" not in line


def test_last_species_hud_and_hot_switch(monkeypatch, tmp_path):
    classifier = Mock(enabled=True, backend="cpu")
    classifier.classify_crop.side_effect = [("Low", 0.09), ("White-necked Jacobin", 0.26), ("Weak", 0.14), None]
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), classifier=classifier, output_mode="mjpeg")
    pipeline.enable_hud = True
    frame = np.full((480, 1280, 3), 160, np.uint8)
    put = Mock(wraps=cv2.putText)
    monkeypatch.setattr(cv2, "putText", put)
    monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url, **kw: VideoSource("synthetic"))
    monkeypatch.setattr("birdcam.pipeline.Weather", Mock())
    pipeline._mjpeg = Mock()

    def render():
        put.reset_mock()
        out, _ = pipeline.process_frame(frame)
        pipeline.worker.jobs.join()
        labels = [c.args[1] for c in put.call_args_list if c.args[1].startswith("Last:")]
        if labels:
            assert 20 < out[-12, -30, 0] < 160
        else:
            assert np.all(out[-33:, -300:] == 160)
        return labels

    try:
        assert render() == []
        track = pipeline.tracker.tracks[1]
        track.last_job = -float("inf")
        assert render() == []  # Low score never qualifies.
        track.last_job = -float("inf")
        assert render() == ["Last: White-necked Jacobin 26%"]
        assert render() == ["Last: White-necked Jacobin 26%"]
        assert pipeline.streams.request_switch(PRESETS[1].url)
        pipeline._switch_source(pipeline.streams.pending)
        switching = pipeline._mjpeg.update_health.call_args.args[0]
        assert switching["last_top_species"] is switching["last_top_species_conf"] is None
        assert render() == []
        pipeline.worker.last_hit = ("Finch", 0.72)
        pipeline.settings({"species_enabled": False})
        assert render() == []
        assert pipeline._health("live")["last_top_species"] is None
    finally:
        pipeline.worker.close()


def test_session_csv_download_and_enrichment(tmp_path, monkeypatch):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.DashboardHTTPServer", server)
    monkeypatch.setattr("birdcam.pipeline.Weather", Mock())
    detector = BirdDetector(mock=True)
    classifier = Mock(enabled=True, backend="cpu")
    pipeline = pipeline_for(tmp_path, detector, output_mode="mjpeg", city_name="Zürich, CH", classifier=classifier)
    monkeypatch.setattr(pipeline.streams, "refresh", Mock())
    monkeypatch.setattr(pipeline.worker, "update", Mock(return_value=[]))
    pipeline._init_output(320, 180, 30)
    handler = server.call_args.args[1]
    frame = np.zeros((180, 320, 3), np.uint8)

    def download():
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(b"GET /api/session.csv HTTP/1.0\r\n\r\n")
        handler(sock, ("127.0.0.1", 1), server)
        head, payload = b"".join(c.args[0] for c in sock.sendall.call_args_list).split(b"\r\n\r\n", 1)
        assert b"200 OK" in head and b"Content-Type: text/csv; charset=utf-8" in head
        assert re.search(rb'Content-Disposition: attachment; filename="coral_birdcam_session_\d{8}_\d{6}\.csv"', head)
        assert f"Content-Length: {len(payload)}".encode() in head
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8")))
        assert reader.fieldnames == [
            "timestamp_utc", "source_url", "city", "track_id", "class_label", "det_confidence",
            "species", "species_confidence", "x1", "y1", "x2", "y2",
        ]
        return list(reader)

    def detect(score):
        det = Detection(15, "bird", score, (10, 30, 120, 110))
        detector.detect = Mock(return_value=DetectionResult([det], 1, "mock"))
        pipeline.process_frame(frame)

    detect(0.82)
    assert download() == []
    detect(0.61)
    first, = download()
    assert first["timestamp_utc"].endswith("+00:00")
    assert first["city"] == "Zürich, CH" and first["source_url"] == "synthetic"
    assert first["track_id"] == "1" and first["class_label"] == "bird"
    assert [first[k] for k in ("x1", "y1", "x2", "y2")] == ["10", "30", "120", "110"]
    assert first["species"] == first["species_confidence"] == ""
    assert first["det_confidence"] == "0.82"
    track = pipeline.tracker.tracks[1]
    track.votes.append(("House Finch", 0.4))
    detect(0.94)
    assert download()[0]["species"] == "House Finch"
    track.votes.append(("House Finch", 0.8))
    detect(0.74)
    track.votes.append(("Other", 0.35))
    detect(0.69)
    row, = download()
    assert row["timestamp_utc"] == first["timestamp_utc"]
    assert float(row["species_confidence"]) == pytest.approx(0.60) and row["det_confidence"] == "0.94"
    monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url, **kw: VideoSource("synthetic"))
    pipeline._switch_source(PRESETS[0])
    detect(0.8)
    detect(0.8)
    previous, current = download()
    assert previous == row and current["track_id"] == "2"
    assert current["city"] == "Ithaca" and current["source_url"] == PRESETS[0].url
    pipeline._mjpeg.release()


def test_session_bound_and_safe_cells(tmp_path):
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), city_name="=1+2")
    pipeline.session = SessionLog(limit=2)
    for key in range(1, 4):
        track = Track(key, (0, 0, 80, 80), 0.8, 15, 0, 1, hits=2)
        pipeline._log_track(track, track.display(0.3))
    rows = list(csv.DictReader(io.StringIO(pipeline.session.csv_bytes().decode())))
    assert [r["track_id"] for r in rows] == ["2", "3"]
    assert rows[-1]["city"] == "'=1+2"


def test_class_modes_privacy_and_bird_only_worker(tmp_path, monkeypatch):
    detector = BirdDetector(mock=True, confidence_threshold=0.75)
    classifier = Mock(enabled=True, backend="cpu")
    classifier.classify_crop.return_value = ("Finch", 0.72)
    pipeline = pipeline_for(tmp_path, detector, enable_privacy_blur=True, classifier=classifier)
    frame = np.arange(160 * 480 * 3, dtype=np.uint8).reshape(160, 480, 3)
    detections = [
        Detection(22, " Bear ", 0.84, (10, 60, 110, 150)),
        Detection(4, "airplane", 0.76, (130, 60, 230, 150)),
        Detection(0, " PERSON ", 0.61, (360, 20, 470, 140)),
    ]
    detector.detect = lambda _: DetectionResult(detections, 2, "mock")
    put = Mock(wraps=cv2.putText)
    monkeypatch.setattr(cv2, "putText", put)

    def render(mode, expected):
        pipeline.settings({"class_mode": mode})
        for _ in range(2):
            put.reset_mock()
            out, _ = pipeline.process_frame(frame)
            pipeline.worker.jobs.join()
            assert {c.args[1] for c in put.call_args_list} == expected
            blurred = apply_privacy_blur(frame.copy(), (360, 20, 470, 140))
            assert np.array_equal(out[:, 360:], blurred[:, 360:])
        return out

    try:
        render("birds", set())
        out = render("wildlife", {"bear 84%"})
        assert tuple(out[60, 70]) == (0, 191, 255)
        render("all", {"bear 84%", "airplane 76%"})
        classifier.classify_crop.assert_not_called()
        detections.append(Detection(15, "bird", 0.91, (245, 60, 340, 150)))
        pipeline.process_frame(frame)
        pipeline.worker.jobs.join()
        out = render("birds", {"Finch 72%"})
        assert tuple(out[60, 300]) == (0, 255, 0)
        classifier.classify_crop.assert_called_once()
        assert np.array_equal(classifier.classify_crop.call_args.args[0], crop_bird(frame, detections[-1].bbox_xyxy))
        rows = list(csv.DictReader(io.StringIO(pipeline.session.csv_bytes().decode())))
        assert [row["class_label"] for row in rows] == ["bear", "airplane", "bird"]
        assert [row["species"] for row in rows] == ["", "", "Finch"]
        assert "person" not in Path(pipeline.jsonl_path).read_text().lower()
    finally:
        pipeline.worker.close()


def test_class_consistent_tracking_and_spatial_fallback():
    tracker = Tracker(0.65)
    box = (0, 0, 100, 100)
    bear = Detection(22, "bear", 0.94, box)
    bird = Detection(15, "bird", 0.71, box)
    tracker.update([bear], 0)
    assert _spatial_match(box, tracker.tracks) is None
    tracker.update([bird, bear], 0.1)
    assert [t.class_label for t in tracker.tracks.values()] == ["bear", "bird"]
    assert _spatial_match(box, tracker.tracks).track_id == 2
    tracker.update([bird], 0.2)
    assert [t.hits for t in tracker.tracks.values()] == [2, 2]


def test_class_mode_cli_and_coco_labels(monkeypatch):
    monkeypatch.delenv("DRAW_ALL_CLASSES", raising=False)
    parser = build_parser()
    assert parser.parse_args([]).class_mode == "birds"
    assert parser.parse_args(["--draw-all"]).class_mode == "all"
    assert parser.parse_args(["--class-mode", "wildlife"]).class_mode == "wildlife"
    for layout, bear in (("ssd", 22), ("yolo", 21)):
        labels = load_labels(None, layout)
        assert labels[bear] == "bear" and labels[4] == "airplane"
        assert len(set(labels.values()) - {"n/a"}) == 80


def test_late_species_updates_expired_sighting_without_labeling_bear(tmp_path, monkeypatch):
    finish = threading.Event()

    def classify(crop):
        finish.wait(timeout=3)
        return ("House Finch", 0.74)

    classifier = Mock(enabled=True, backend="cpu", classify_crop=classify)
    detector = BirdDetector(mock=True)
    pipeline = pipeline_for(tmp_path, detector, classifier=classifier, class_mode="wildlife")
    now = [0.0]
    monkeypatch.setattr("birdcam.pipeline.time.monotonic", lambda: now[0])
    frame = np.zeros((200, 200, 3), np.uint8)
    try:
        pipeline.process_frame(frame)
        pipeline.process_frame(frame)
        box = pipeline.tracker.tracks[1].bbox_xyxy
        finish.set()
        pipeline.worker.jobs.join()
        now[0] = 1.8
        detector.detect = lambda _: DetectionResult([Detection(22, "bear", 0.9, box)], 2, "mock")
        pipeline.process_frame(frame)
        assert not pipeline.tracker.tracks[2].votes
        row, = csv.DictReader(io.StringIO(pipeline.session.csv_bytes().decode()))
        assert row["track_id"] == "1" and row["species"] == "House Finch"
        assert row["species_confidence"] == "0.74"
    finally:
        finish.set()
        pipeline.worker.close()


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=EdDdTrahHjI&pp=abc",
    "https://youtube.com/watch?list=PL123&v=EdDdTrahHjI&t=8",
    "https://youtu.be/EdDdTrahHjI?si=abc",
    "https://www.youtube.com/live/EdDdTrahHjI?feature=share",
    "https://m.youtube.com/watch?v=EdDdTrahHjI",
    "https://youtube.com/live/EdDdTrahHjI#t=50",
])
def test_youtube_paste_normalization(url, tmp_path):
    expected = WATCH_URL + "EdDdTrahHjI"
    assert normalize_youtube_url(url) == expected
    registry = StreamRegistry("synthetic", "", data_dir=tmp_path)
    assert registry.request_switch(url, "Katmai")
    assert registry.pending.url == expected and registry.pending.city == "Katmai"


@pytest.mark.parametrize("url", [
    "https://youtu.be.evil/EdDdTrahHjI",
    "https://user:secret@www.youtube.com/watch?v=EdDdTrahHjI",
    "https://youtube.com@127.0.0.1/watch?v=EdDdTrahHjI",
    "https://127.0.0.1/live/EdDdTrahHjI",
    "https://[::1]/live/EdDdTrahHjI",
    "https://[::1/live/EdDdTrahHjI",
    "https://www.youtube.com:8080/watch?v=EdDdTrahHjI",
    "http://youtu.be/EdDdTrahHjI",
    "https://www.youtube.com/playlist?list=EdDdTrahHjI",
    "https://youtube.com/watch?list=EdDdTrahHjI",
    "https://youtube.com/watch?v=EdDdTrahHjI%0A",
    "https://youtube.com/live/EdDdTrahHjI/extra",
    "https://youtu.be/EdDdTrahHjI!",
    "https://youtu.be/EdDdTrahHjIx",
    "file:///tmp/EdDdTrahHjI",
])
def test_youtube_rejects_unsafe_pastes(url, tmp_path):
    assert normalize_youtube_url(url) is None
    registry = StreamRegistry("synthetic", "", data_dir=tmp_path)
    with pytest.raises(ValueError):
        registry.request_switch(url)
    assert registry.pending is None


def test_youtube_h264_selection_and_startup_metadata(monkeypatch, tmp_path, public_dns):
    info = {"title": "🔴 🔴 Brooks Falls", "channel": "Katmai", "is_live": False}
    proc = Mock(return_value=Mock(stderr="", stdout=(
        "notice\nfile:///tmp/ignored\n  https://cdn.example/first.mp4  \nhttps://cdn.example/audio\n"
        "birdcam:" + json.dumps(info) + "\n"
    )))
    monkeypatch.setattr("birdcam.sources.subprocess.run", proc)
    capture = Mock()
    monkeypatch.setattr("birdcam.sources._open_network_capture", capture)
    source = VideoSource("https://youtu.be/EdDdTrahHjI?si=abc")
    capture.assert_called_once_with("https://cdn.example/first.mp4")
    args = proc.call_args.args[0]
    assert args[-3:] == ["-g", "--", WATCH_URL + "EdDdTrahHjI"]
    assert "--no-playlist" in args and "--print" in args and proc.call_args.kwargs["timeout"] == 15
    assert args[args.index("-f") + 1] == (
        "best[vcodec^=avc1][height<=720]/bestvideo[vcodec^=avc1][height<=720]/"
        "best[ext=mp4][height<=720]/best[height<=720]/best"
    )
    pipe = BirdcamPipeline(source, BirdDetector(mock=True), output_mode="mjpeg", city_name="Katmai",
                           data_dir=tmp_path, snapshots_dir=tmp_path / "shots")
    state = pipe.streams.state()
    assert state["source"] == pipe.safe_source == WATCH_URL + "EdDdTrahHjI"
    active = state["streams"][0]
    assert active["title"] == "Brooks Falls" and active["channel"] == "Katmai"
    assert active["is_live"] is False
    proc.return_value.stdout = "warning\nfile:///tmp/ignored\n"
    with pytest.raises(RuntimeError, match="yt-dlp"):
        resolve_stream_url(source.raw_source)


@pytest.mark.parametrize("switch_again", [False, True])
def test_custom_youtube_oembed_background_and_stale_results(monkeypatch, tmp_path, switch_again):
    started, release = threading.Event(), threading.Event()
    threads = []

    def get(url, **kwargs):
        threads.append(threading.current_thread())
        started.set()
        release.wait(3)
        response = Mock()
        response.json.return_value = {"title": "🔴🔴 Bear Cave", "author_name": "Katmai", "is_live": True}
        return response

    fetch = Mock(side_effect=get)
    monkeypatch.setattr("birdcam.discovery.requests.get", fetch)
    monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url, **kw: VideoSource("synthetic"))
    monkeypatch.setattr("birdcam.pipeline.Weather", Mock())
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), output_mode="mjpeg")
    registry = pipeline.streams
    assert registry.request_switch("https://www.youtube.com/live/EdDdTrahHjI?feature=share", "Alaska")
    try:
        assert pipeline._switch_source(registry.pending) is not None
        assert started.wait(1)
        assert registry.state()["streams"][0]["title"] != "EdDdTrahHjI"
        assert not registry.state()["switching"]
        if switch_again:
            assert registry.request_switch(PRESETS[0].url)
            pipeline._switch_source(registry.pending)
    finally:
        release.set()
        for thread in threads:
            thread.join(2)
    fetch.assert_called_once_with(
        "https://www.youtube.com/oembed", params={"url": WATCH_URL + "EdDdTrahHjI", "format": "json"},
        timeout=3, allow_redirects=False,
    )
    active = registry.state()["streams"][0]
    if switch_again:
        assert active["title"] == PRESETS[0].title
    else:
        assert (active["title"], active["channel"], active["city"]) == ("Bear Cave", "Katmai", "Alaska")
        assert active["is_live"] is True


def test_youtube_metadata_timeout_keeps_video_available(monkeypatch):
    started = threading.Event()
    threads = []

    def timeout(*args, **kwargs):
        threads.append(threading.current_thread())
        started.set()
        raise TimeoutError

    monkeypatch.setattr("birdcam.discovery.requests.get", timeout)
    registry = StreamRegistry("https://m.youtube.com/watch?v=EdDdTrahHjI", "Katmai", {
        "title": "EdDdTrahHjI", "channel": "Nature", "live_status": "was_live",
    })
    assert started.wait(1)
    threads[0].join(2)
    assert not threads[0].is_alive()
    state = registry.state()
    assert state["source"] == WATCH_URL + "EdDdTrahHjI" and not state["error"]
    active = state["streams"][0]
    assert active["title"] == "YouTube video" and active["channel"] == "Nature"
    assert active["is_live"] is False


BOT_ERROR = "ERROR: [youtube] Sign in to confirm you're not a bot. secret-diagnostic"


@pytest.fixture
def blocked_youtube(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("YTDLP_BIN", "yt-dlp")
    for name in ("YTDLP_COOKIES_FILE", "YTDLP_COOKIES_BROWSER"):
        monkeypatch.delenv(name, raising=False)
    run = Mock(side_effect=subprocess.CalledProcessError(1, ["yt-dlp"], stderr=BOT_ERROR))
    monkeypatch.setattr("birdcam.sources.subprocess.run", run)
    return run


@pytest.fixture
def public_dns(monkeypatch):
    answers = [(2, 1, 6, "", ("8.8.8.8", 0))]
    monkeypatch.setattr("birdcam.sources.socket.getaddrinfo", Mock(return_value=answers))


def test_youtube_bot_pause_and_manual_retry(blocked_youtube, monkeypatch, caplog, public_dns):
    source = VideoSource(PRESETS[0].url)
    for _ in range(8):
        assert source.get_frame() is None
        assert source.last_stream_error_kind == "youtube_bot_block"
    blocked_youtube.assert_called_once()
    assert "--extractor-args" not in blocked_youtube.call_args.args[0]
    assert "secret-diagnostic" not in caplog.text
    for field in ("yt-dlp=", "js_runtime=", "cookies_present=False", "kind=youtube_bot_block"):
        assert field in caplog.text
    cap = Mock()
    cap.read.return_value = (True, 123)
    monkeypatch.setattr("birdcam.sources._open_network_capture", lambda url: cap)
    blocked_youtube.side_effect = None
    blocked_youtube.return_value = subprocess.CompletedProcess([], 0, "https://cdn.example/", "")
    source.resume()
    assert source.get_frame() == 123 and source.last_stream_error_kind is None
    assert blocked_youtube.call_count == 2


def test_youtube_block_health_and_interruptible_switch(blocked_youtube, tmp_path, monkeypatch):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.DashboardHTTPServer", server)
    monkeypatch.setattr("birdcam.pipeline.Weather", Mock(return_value=Mock(text="")))
    camera = VideoSource(PRESETS[0].url)
    pipeline = BirdcamPipeline(
        camera, BirdDetector(mock=True), output_mode="mjpeg", city_name="",
        data_dir=tmp_path, snapshots_dir=tmp_path / "shots",
    )
    registry = pipeline.streams
    monkeypatch.setattr(registry, "refresh", Mock())
    real_wait = registry.switch_event.wait

    def switch_during_pause(interval):
        request = dashboard_client(server)
        health = request("GET", "/health.json")[1]
        disk = json.loads(pipeline.status_path.read_text())
        for report in (health, disk):
            assert report["stream_error_kind"] == "youtube_bot_block"
            assert report["status"] == "paused_on_error" and report["paused"]
            assert "Resume" in report["stream_error_hint"]
            assert "secret-diagnostic" not in str(report)
        assert camera.retry_delay == 0
        assert request("POST", "/api/source", {"url": PRESETS[1].url})[0] == 202
        assert request("GET", "/health.json")[1]["stream_error_kind"] is None
        return real_wait(0)

    wait = Mock(side_effect=switch_during_pause)
    monkeypatch.setattr(registry.switch_event, "wait", wait)
    monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url, **kw: VideoSource("synthetic"))
    assert pipeline.run(max_frames=1) == 1
    wait.assert_called_once()
    assert not registry.switch_event.is_set() and blocked_youtube.call_count == 1
    assert pipeline.source.last_stream_error_kind is None
    assert json.loads(pipeline.status_path.read_text())["stream_error_hint"] == ""


@pytest.mark.parametrize(("stderr", "kind"), [
    ("WARNING: No supported JavaScript runtime could be found.", "youtube_missing_js_runtime"),
    ("ERROR: This live event will begin in 2 hours", "stream_offline"),
    ("ERROR: Unable to download webpage: Connection timed out", "network_error"),
])
def test_youtube_non_bot_errors_do_not_retry(blocked_youtube, stderr, kind):
    blocked_youtube.side_effect.stderr = stderr
    with pytest.raises(StreamResolutionError) as error:
        resolve_stream_url(PRESETS[0].url)
    assert error.value.kind == kind and error.value.hint
    assert blocked_youtube.call_count == 1


def test_youtube_service_path_and_cookies(blocked_youtube, tmp_path, monkeypatch):
    run = blocked_youtube
    deno_bin = tmp_path / ".deno" / "bin"
    deno_bin.mkdir(parents=True)
    for binary in (deno_bin / "deno", tmp_path / "node"):
        if os.name == "nt":
            binary = binary.with_suffix(".exe")
        binary.touch()
        binary.chmod(0o755)
    cookies = Path("data/cookies.txt")
    cookies.parent.mkdir()
    cookies.write_text("test-only")
    with pytest.raises(StreamResolutionError):
        resolve_stream_url(PRESETS[0].url)
    assert run.call_count == 1
    assert os.environ["PATH"] == str(tmp_path)

    run.side_effect = None
    run.return_value = subprocess.CompletedProcess([], 0, '{"entries":[]}', "")
    monkeypatch.setenv("PATH", os.pathsep.join([str(deno_bin), str(tmp_path)]))
    discover_streams()
    for call in run.call_args_list:
        assert call.kwargs["env"]["PATH"].split(os.pathsep) == [str(deno_bin), str(tmp_path)]
        args = call.args[0]
        assert args[3:5] == ["--cookies", str(cookies)]
        binary = "deno.exe" if os.name == "nt" else "deno"
        assert args[1:3] == ["--js-runtimes", "deno:" + str(deno_bin / binary)]
        assert "--extractor-args" not in args

    deno_bin.rename(tmp_path / "disabled")
    cookies.write_text("")
    discover_streams()
    assert run.call_args.args[0][1:3] == ["--js-runtimes", "node"]
    assert "--cookies" not in run.call_args.args[0]


@pytest.mark.parametrize(("name", "flag", "value"), [
    ("YTDLP_COOKIES_BROWSER", "--cookies-from-browser", "firefox"),
    ("YTDLP_COOKIES_FILE", "--cookies-file", "my private file.txt"),
])
def test_youtube_explicit_cookies(blocked_youtube, monkeypatch, tmp_path, name, flag, value):
    monkeypatch.setenv(name, value)
    Path("data").mkdir()
    Path("data/cookies.txt").write_text("unused")
    with pytest.raises(StreamResolutionError):
        resolve_stream_url(PRESETS[0].url)
    assert blocked_youtube.call_count == 1
    expected = "--cookies" if flag == "--cookies-file" else flag
    assert blocked_youtube.call_args.args[0][1:3] == [expected, value]
    assert str(Path("data/cookies.txt")) not in blocked_youtube.call_args.args[0]
    monkeypatch.setattr(birdcam_ctl, "DATA", tmp_path)
    start = Mock(return_value=0)
    monkeypatch.setattr(birdcam_ctl, "start", start)
    assert birdcam_ctl.main(["start", flag, value]) == 0
    forwarded = start.call_args.args[1]
    assert forwarded == [flag, value]
    parsed = build_parser().parse_args(forwarded)
    assert getattr(parsed, flag[2:].replace("-", "_")) == value


def test_doctor_youtube_offline(blocked_youtube):
    blocked_youtube.side_effect = None
    blocked_youtube.return_value = subprocess.CompletedProcess([], 0, "test-version", "")
    checks = {item["name"]: item for item in doctor.video_checks()}
    warning = checks["YouTube JS runtime"]
    assert warning["status"] == "WARN" and doctor.DENO_INSTALL in warning["fix"]
    assert 'pip install -U --pre "yt-dlp[default]"' in warning["fix"]
    assert checks["YouTube cookies"]["status"] == "INFO"
    assert blocked_youtube.call_count == 1 and "--version" in blocked_youtube.call_args.args[0]


@pytest.mark.parametrize("url", [
    "rtsp://192.168.3.2:554/live", "rtsps://10.12.0.3/main", "http://100.64.5.1:8080/video",
    "http://172.29.2.3/axis-cgi/mjpg/video.cgi", "https://192.168.4.4/stream?resolution=high",
    "http://192.168.5.1/live.M3U8?key=a", "https://10.0.0.1/first.mp4", "http://10.0.0.9/camfeed",
])
def test_direct_camera_routing(url, monkeypatch):
    resolver = Mock(side_effect=AssertionError("unexpected yt-dlp call"))
    monkeypatch.setattr("birdcam.sources.subprocess.run", resolver)
    monkeypatch.setattr("requests.sessions.Session.request", Mock(side_effect=AssertionError("HTTP probe")))
    capture = Mock()
    monkeypatch.setattr("birdcam.sources._open_network_capture", capture)
    source = VideoSource(validate_dashboard_source(url))
    capture.assert_called_once_with(url)
    source.release()
    resolver.assert_not_called()


def test_web_mode_and_direct_override(monkeypatch, public_dns):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "https://cdn.example/a.mp4", ""))
    monkeypatch.setattr("birdcam.sources.subprocess.run", run)
    capture = Mock()
    monkeypatch.setattr("birdcam.sources._open_network_capture", capture)
    url = "https://example.com/watch?v=EdDdTrahHjI"
    assert normalize_youtube_url(url) is None
    VideoSource(validate_dashboard_source(url), source_mode="direct").release()
    run.assert_not_called()
    capture.assert_called_once_with(url)
    VideoSource(url, source_mode="web").release()
    run.assert_called_once()
    assert run.call_args.args[0][-1] == url
    capture.assert_called_with("https://cdn.example/a.mp4")


@pytest.mark.parametrize("url", [
    "../clip.mp4", "media/../clip.mp4", "media/sub/clip.mp4", "media/..\\clip.mp4", "media/clip.mp4:evil",
    "/tmp/file.mp4", "file:///tmp/clip.mp4", "data:text/html,test", "javascript:alert(1)", "ftp://cam/foo",
    "http://localhost:9000/video", "rtsp://127.0.0.1/video", "http://127.12.3.4/video",
    "https://[::1]/stream", "rtsp://[::ffff:127.0.0.1]/stream", "http://0.0.0.0",
    "http://169.254.169.254/latest/meta-data", "http://metadata.google.internal./",
    "http://10.0.0.1@127.0.0.1/video", "http://127.0.0.1\\@10.0.0.1/video",
])
def test_bad_camera_sources(url, tmp_path):
    registry = StreamRegistry("synthetic", "", data_dir=tmp_path)
    with pytest.raises(ValueError):
        registry.request_switch(url)
    assert registry.pending is None and not (tmp_path / "custom_sources.json").exists()


def test_dns_rejects_mixed_answers_and_local_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr("birdcam.sources.socket.getaddrinfo", Mock(return_value=[
        (2, 1, 6, "", ("10.0.0.1", 0)), (2, 1, 6, "", ("169.254.169.254", 0))
    ]))
    with pytest.raises(ValueError):
        validate_dashboard_source("http://camera.example/video")
    media = tmp_path / "media"
    media.mkdir()
    monkeypatch.setattr("birdcam.sources.MEDIA_DIR", media)
    (tmp_path / "outside.mp4").touch()
    try:
        (media / "alias.mp4").symlink_to(tmp_path / "outside.mp4")
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError):
        validate_dashboard_source("media/alias.mp4")
    assert StreamRegistry("synthetic", "", data_dir=tmp_path).state()["local_files"] == []


def test_local_dashboard_loop_and_headless_eof(tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    monkeypatch.setattr("birdcam.sources.MEDIA_DIR", media)
    (media / "sample.mp4").touch()
    (media / "readme.txt").touch()
    monkeypatch.setattr("birdcam.sources.subprocess.run", Mock(side_effect=AssertionError("yt-dlp")))
    cap = Mock()
    cap.read.side_effect = [(True, 1), (False, None), (True, 2), (False, None)]
    capture = Mock(return_value=cap)
    monkeypatch.setattr(cv2, "VideoCapture", capture)
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), output_mode="mjpeg")
    assert pipeline.streams.state()["local_files"] == ["media/sample.mp4"]
    assert pipeline.streams.request_switch("media/sample.mp4")
    assert pipeline._switch_source(pipeline.streams.pending) == 1
    capture.assert_called_once_with(str(media / "sample.mp4"))
    assert pipeline.source.get_frame() == 2 and not pipeline.source.eof
    cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 0)
    plain = VideoSource("media/sample.mp4")
    assert plain.get_frame() is None and plain.eof


def test_custom_camera_store_http_redaction_and_delete(tmp_path, monkeypatch, caplog):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.DashboardHTTPServer", server)
    cap = Mock()
    cap.read.return_value = (True, np.zeros((320, 480, 3), np.uint8))
    capture = Mock(return_value=cap)
    monkeypatch.setattr("birdcam.sources._open_network_capture", capture)
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), output_mode="mjpeg", city_name="")
    pipeline._init_output(320, 180, 30)
    request = dashboard_client(server)
    url = "rtsp://viewer:private-password@192.168.5.2:554/main"
    masked = "rtsp://***@192.168.5.2:554/main"
    caplog.set_level(logging.INFO)
    code, state = request("POST", "/api/source", {"url": url, "label": "Garden", "source_mode": "direct"})
    assert code == 202 and "private-password" not in str(state)
    frame = pipeline._switch_source(pipeline.streams.pending)
    capture.assert_called_once_with(url)
    for _ in range(3):
        pipeline.process_frame(frame)
    pipeline._mjpeg.update_health(pipeline._heartbeat("live"))
    state = request("GET", "/api/streams")[1]
    key = state["source_id"]
    assert state["custom_sources"] == [
        {"id": key, "label": "Garden", "masked_url": masked, "city": "", "source_mode": "direct"}
    ]
    assert state["privacy_blur"] is True
    health = request("GET", "/health.json")[1]
    assert health["source"] == state["source"] == masked
    for route in ("/api/citizen-science", "/api/citizen-science.csv"):
        report = str(request("GET", route)[1])
        assert "private-password" not in report and "viewer:" not in report
    for value in (str(state), str(health), caplog.text, pipeline.status_path.read_text(),
                  (tmp_path / "detections.jsonl").read_text(), pipeline.session.csv_bytes().decode()):
        assert "viewer:private-password" not in value and masked in value
    store = tmp_path / "custom_sources.json"
    assert json.loads(store.read_text())[0]["raw_url"] == url
    if os.name == "posix":
        assert store.stat().st_mode & 0o077 == 0
    restored = StreamRegistry("synthetic", "", data_dir=tmp_path)
    assert restored.state()["custom_sources"] == state["custom_sources"]
    assert request("POST", "/api/source", {"source_id": key})[0] == 202
    assert pipeline.streams.pending.url == url
    pipeline._switch_source(pipeline.streams.pending)
    assert request("DELETE", "/api/sources/" + key)[0] == 200
    assert json.loads(store.read_text()) == []
    assert request("POST", "/api/source", {"source_id": key})[0] == 400
    pipeline._mjpeg.release()


def test_pause_resume_releases_capture_and_idles(tmp_path, monkeypatch):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.DashboardHTTPServer", server)
    cap = Mock()
    cap.get.return_value = 0
    cap.read.return_value = (True, np.zeros((240, 320, 3), np.uint8))
    capture = Mock(return_value=cap)
    monkeypatch.setattr("birdcam.sources._open_network_capture", capture)
    camera = VideoSource("http://100.70.0.5/video")
    pipeline = BirdcamPipeline(camera, BirdDetector(mock=True), output_mode="mjpeg", city_name="",
                               data_dir=tmp_path, snapshots_dir=tmp_path / "shots")
    original_init = pipeline._init_output
    pipeline.metrics.record_tpu(50)

    def start_paused(*args):
        original_init(*args)
        request = dashboard_client(server)
        assert request("POST", "/api/pause", {"paused": "true"})[0] == 400
        assert request("POST", "/api/pause", {"paused": True})[0] == 202

    def resume(interval):
        request = dashboard_client(server)
        health = request("GET", "/health.json")[1]
        assert health["paused"] and health["status"] == "paused"
        assert health["tpu_load_pct"] == health["fps"] == 0
        assert pipeline._mjpeg._latest_jpeg
        cap.release.assert_called_once()
        cap.read.assert_not_called()
        assert request("POST", "/api/pause", {"paused": False})[0] == 202
        return True

    monkeypatch.setattr(pipeline, "_init_output", start_paused)
    monkeypatch.setattr(pipeline.streams.switch_event, "wait", resume)
    assert pipeline.run(1) == 1
    assert capture.call_count == 2 and cap.read.call_count == 1


def test_doctor_and_camera_use_identical_resolver_arguments(blocked_youtube, tmp_path):
    # The subprocess is fully mocked. The online CLI option is never executed here.
    deno = tmp_path / ".deno" / "bin" / ("deno.exe" if os.name == "nt" else "deno")
    deno.parent.mkdir(parents=True)
    deno.touch()
    deno.chmod(0o755)
    camera = VideoSource(PRESETS[0].url)
    first = blocked_youtube.call_args
    assert camera.last_stream_error_kind == "youtube_bot_block"
    assert f"deno:{deno}" in first.args[0]
    assert doctor.probe_youtube()["detail"] == "youtube_bot_block"
    assert blocked_youtube.call_args == first


@pytest.fixture
def offline_dashboard(tmp_path, monkeypatch):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.DashboardHTTPServer", server)
    monkeypatch.setattr("birdcam.discovery.requests.get", Mock(side_effect=AssertionError("network")))
    pipeline = pipeline_for(tmp_path, BirdDetector(mock=True), output_mode="mjpeg", city_name="")
    pipeline._init_output(640, 480, 25)
    yield pipeline, dashboard_client(server)
    pipeline._mjpeg.release()


def test_builtin_offline_source_and_favicon(offline_dashboard, monkeypatch):
    pipeline, request = offline_dashboard
    monkeypatch.setattr("birdcam.sources.subprocess.run", Mock(side_effect=AssertionError("yt-dlp")))
    html = request("GET", "/")[1]
    assert 'rel="icon" href="data:image/svg+xml,' in html and "🐦" in html
    assert request("GET", "/api/streams")[1]["built_in"]["url"] == "synthetic"
    for field in ("source", "url"):
        pipeline.streams.block()
        assert request("POST", "/api/source", {field: "synthetic"})[0] == 202
        assert pipeline._switch_source(pipeline.streams.pending).shape == (480, 640, 3)
        assert not pipeline.streams.state()["paused"]


def test_fine_tiles_and_health(offline_dashboard, monkeypatch):
    pipeline, request = offline_dashboard
    assert build_parser().parse_args(["--tile-mode", "3x3"]).tile_mode == "3x3"
    monkeypatch.setattr(birdcam_ctl, "DATA", pipeline.data_dir)
    start = Mock(return_value=0)
    monkeypatch.setattr(birdcam_ctl, "start", start)
    assert birdcam_ctl.main(["start", "--tile-mode", "3x3"]) == 0
    assert start.call_args.args[1] == ["--tile-mode", "3x3"]
    assert request("POST", "/api/settings", {"tile_mode": "3x3"})[0] == 200
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:, :, 0], frame[:, :, 1] = np.indices((100, 100))
    origins = []
    people = [Detection(0, "person", .9, (x, 1, x + 12, 21)) for x in (1, 25)]

    def detect(image):
        if image.shape == frame.shape:
            return DetectionResult(people, 3, "mock")
        assert image.shape == (42, 42, 3)
        origins.append(tuple(image[0, 0, :2]))
        return DetectionResult([], 3, "mock")

    monkeypatch.setattr(pipeline.detector, "detect", detect)
    for i in range(3):
        pipeline.process_frame(frame)
        assert len(origins) == (i + 1) * 3
    assert set(origins) == {(x, y) for x in (0, 29, 58) for y in (0, 29, 58)}
    pipeline._mjpeg.update_health(pipeline._heartbeat("live"))
    for data in (request("GET", "/health.json")[1], json.loads(pipeline.status_path.read_text())):
        assert data["passes_per_frame"] == 4 and data["tile_mode_effective"] == "3x3"
        assert data["stage1_ms"] >= 0 and data["privacy_blurred_frames"] == 3
        assert data["source_kind"] == "synthetic" and data["privacy_blur_active"]
        assert data["frame_width"] == data["frame_height"] == 100
        assert data["disk_free_gb"] >= 0 and data["detections_log_bytes"] == 0
        assert data["snapshots_count"] == data["reconnect_count"] == 0
        assert data["python_version"] and data["platform_tag"]


def test_count_window_peaks_and_reset(offline_dashboard, monkeypatch):
    pipeline, request = offline_dashboard
    frame = np.zeros((100, 300, 3), np.uint8)
    birds = [Detection(15, "bird", .9, (x, 10, x + 30, 50)) for x in (5, 65, 125)]
    batches = [birds[:2], birds[:2], birds[2:], birds[2:]]
    detect = Mock(side_effect=[DetectionResult(batch, 1, "mock") for batch in batches])
    monkeypatch.setattr(pipeline.detector, "detect", detect)
    for _ in batches:
        pipeline.process_frame(frame)
    path = "/api/citizen-science"
    row, = request("GET", path)[1]["species"]
    assert row["species_label"] == "Unclassified bird"
    assert row["confirmed_tracks"] == 3 and row["peak_simultaneous_count"] == 2
    assert row["first_seen_utc"] <= row["last_seen_utc"]
    tracks = list(pipeline.tracker.tracks.values())
    for track in tracks[:2]:
        track.votes.append(("Robin", .87))
    pipeline.science.observe([], [(t, t.display(.3)) for t in tracks])
    rows = list(csv.DictReader(io.StringIO(request("GET", path + ".csv")[1])))
    assert [(r["species_label"], r["peak_simultaneous_count"], r["confirmed_tracks"]) for r in rows] == [
        ("Robin", "2", "2"), ("Unclassified bird", "1", "1")
    ]
    log = Path(pipeline.jsonl_path).read_bytes()
    assert request("POST", path + "/reset", {})[0] == 200
    assert request("GET", path)[1]["species"] == []
    assert Path(pipeline.jsonl_path).read_bytes() == log and pipeline.hud.bird_count == 3
