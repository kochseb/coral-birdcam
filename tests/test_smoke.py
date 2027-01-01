from __future__ import annotations

import io
import json
import logging
import os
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
from birdcam.pipeline import BirdcamPipeline, MJPEGServer, apply_privacy_blur
from birdcam.sources import VideoSource, redact_source_url, resolve_ytdlp_command
from birdcam.weather import Weather, wmo_label
from main import build_parser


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
    assert redact_source_url(f"{protocol}://user:p%40ss@host:554/a") == f"{protocol}://host:554/a"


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
def test_species_contract(tmp_path, monkeypatch, dtype, zp, caplog):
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
    classifier = BirdSpeciesClassifier(str(cpu), str(labels), "edgetpu", delegate, lock)
    factory.assert_called_once_with(model_path=str(tpu), experimental_delegates=[delegate])
    frame = np.full((100, 120, 3), (10, 30, 50), np.uint8)
    assert crop_bird(frame, (0, 0, 47, 80)) is None
    crop = crop_bird(frame, (0, 0, 100, 60))
    assert crop.shape == (69, 115, 3)
    assert classifier.classify_crop(crop) == ("Great Tit", 0.875)
    assert locks == [True, True]
    pixels = engine.set_tensor.call_args.args[1]
    assert pixels.shape == (1, 224, 224, 3)
    assert tuple(pixels[0, 0, 0]) == (128, 128, 128)
    assert tuple(pixels[0, 112, 112]) == (50, 30, 10)
    failed = Mock()
    failed.allocate_tensors.side_effect = RuntimeError("delegate busy")
    factory.side_effect = [failed, engine]
    fallback = BirdSpeciesClassifier(str(cpu), str(labels), "edgetpu", delegate, lock)
    assert fallback.enabled and fallback.delegate is None
    assert f"backend=edgetpu model={tpu}: delegate busy" in caplog.text
    factory.assert_called_with(model_path=str(cpu))


def test_track_votes_events_and_hold(tmp_path, monkeypatch):
    detector = BirdDetector(mock=True)
    pipeline = pipeline_for(tmp_path, detector)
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
    birds = [Detection(15, "bird", 0.4, (i, 10, i + 80, 90)) for i in (0, 8)]
    detector.detect = lambda _: DetectionResult(birds, 0, "mock")
    frame = np.zeros((100, 100, 3), np.uint8)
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
    assert json.loads(path.read_text())["source"] == "rtsp://camera/live"
    monkeypatch.setattr(mcp_server, "DATA_DIR", str(tmp_path))
    status = mcp_server.get_tpu_health()
    assert status["source"] == "rtsp://camera/live"
    assert status["bird_count"] == status["active_tracks"] == 1
    assert not status["ready"] and status["backend"] == "mock"


def test_reconnect_and_refresh(monkeypatch, caplog):
    now = [0.0]
    monkeypatch.setattr("birdcam.sources.time.monotonic", lambda: now[0])
    sleep = Mock()
    monkeypatch.setattr("birdcam.sources.time.sleep", sleep)
    proc = Mock(return_value=Mock(stdout="https://video.example/live"))
    monkeypatch.setattr("birdcam.sources.subprocess.run", proc)
    cap = Mock()
    cap.read.side_effect = [(True, 1), (True, 2), (False, None), (False, None), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    source = VideoSource("https://user:secret@example.com/live.m3u8", max_backoff=2)
    assert source.get_frame() == 1
    now[0] = 14401
    assert source.get_frame() == 2
    assert proc.call_count == 2 and proc.call_args.kwargs["timeout"] == 15
    for _ in range(3):
        assert source.get_frame() is None and not source.eof
    assert [c.args[0] for c in sleep.call_args_list] == [1, 2, 2]
    assert "secret" not in caplog.text


def test_ffmpeg_options_and_overrides(monkeypatch):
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
    VideoSource("https://example.org/camera").release()
    assert opened[-1][0] == cv2.CAP_FFMPEG and opened[-1][2] == "16"
    parsed = dict(pair.split(";") for pair in opened[-1][1].split("|"))
    assert parsed["http_persistent"] == "0" and parsed["reconnect"] == "1"
    assert setter.called and options not in os.environ
    monkeypatch.setenv(options, "timeout;123")
    monkeypatch.setenv(level, "48")
    VideoSource("https://example.org/custom").release()
    assert opened[-1][1:] == ("timeout;123", "48")


def test_ytdlp_dual_venv(tmp_path, monkeypatch):
    monkeypatch.delenv("YTDLP_BIN", raising=False)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv-tpu"))
    monkeypatch.setattr("birdcam.sources.__file__", str(tmp_path / "birdcam" / "sources.py"))
    which = Mock(return_value="system-yt-dlp")
    monkeypatch.setattr("birdcam.sources.shutil.which", which)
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
    (tmp_path / "birds_edgetpu.tflite").touch()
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
    assert np.all(engine.set_tensor.call_args.args[1] == 96)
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
    crop = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    result = classifier.classify_crop(crop)
    output = classifier.interpreter.get_tensor(classifier.output["index"]).ravel()
    idx = int(output.argmax())
    assert output.max() > 0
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
        {"id": "0a_bc-DEFG1", "title": "Live hummingbirds", "channel": "Bird Lab"},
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
    assert result[-1].url == WATCH_URL + "0a_bc-DEFG1" and result[-1].channel == "Bird Lab"
    assert run.call_args.args[0] == [
        "my-tools/yt-dlp",
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
        "--",
        SEARCH_URL,
    ]
    assert run.call_args.kwargs["timeout"] == 12


def test_dashboard_api_offline(monkeypatch):
    server = Mock()
    monkeypatch.setattr("birdcam.pipeline.ThreadingHTTPServer", server)
    monkeypatch.setattr("birdcam.discovery.discover_streams", lambda: list(PRESETS))
    registry = StreamRegistry("rtsp://user:secret@camera/live", "Berlin")
    start = Mock()
    monkeypatch.setattr(registry, "refresh", start)
    mjpeg = MJPEGServer(registry)
    start.assert_called_once_with(background=True)
    monkeypatch.delattr(registry, "refresh")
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
        return int(head.split()[1]), json.loads(payload)

    code, state = request("GET", "/api/streams")
    assert code == 200 and state["city"] == "Berlin"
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
        PRESETS[0].url + "&extra=1",
        WATCH_URL + "short",
        None,
        [],
    ]:
        assert request("POST", "/api/source", {"url": url})[0] == 400
        assert registry.pending is None
    code, state = request("POST", "/api/source", {"url": PRESETS[0].url})
    assert code == 202 and state["switching"] and registry.pending.city == "Ithaca"
    assert request("POST", "/api/source", {"url": PRESETS[1].url})[0] == 409
    registry.complete(registry.pending)
    assert request("GET", "/api/streams")[1]["streams"][0]["city"] == "Ithaca"
    assert request("POST", "/api/source", {"url": "https://youtube.com/watch?v=01234567890"})[0] == 202
    mjpeg.release()


@pytest.mark.parametrize("failure", [False, True])
def test_pipeline_hot_switch_and_rollback(tmp_path, monkeypatch, failure):
    detector = BirdDetector(mock=True)
    pipeline = pipeline_for(tmp_path, detector, output_mode="mjpeg", city_name="Berlin")
    old = pipeline.source
    old.release = Mock(wraps=old.release)
    pipeline.process_frame(old.get_frame())
    candidate = Mock()
    candidate.get_frame.return_value = None if failure else old.get_frame()
    factory = Mock(return_value=candidate)
    monkeypatch.setattr("birdcam.pipeline.VideoSource", factory)
    monkeypatch.setattr("birdcam.pipeline.MJPEGServer", Mock())
    weather = Mock()
    weather.return_value.text = "Weather"
    monkeypatch.setattr("birdcam.pipeline.Weather", weather)
    assert pipeline.streams.request_switch(PRESETS[1].url)
    assert pipeline.run(max_frames=1) == 1
    factory.assert_called_once_with(PRESETS[1].url)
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
    monkeypatch.setattr("birdcam.pipeline.VideoSource", lambda url: VideoSource("synthetic"))
    pipeline.streams.request_switch(WATCH_URL + "01234567890")
    pipeline._switch_source(pipeline.streams.pending)
    old_weather.close.assert_called_once()
    assert pipeline.weather is None and pipeline.streams.state()["city"] == ""
