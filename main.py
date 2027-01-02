from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from dotenv import load_dotenv

from scripts import download_models

# Windows OpenCV can read FFmpeg settings as soon as cv2 is imported.
if __name__ == "__main__":
    load_dotenv()
if "--verbose-ffmpeg" in sys.argv:
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "32")
else:
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


CPU_MODEL = Path("models") / download_models.CPU_MODEL
TPU_MODEL = Path("models") / download_models.TPU_MODEL
COCO_LABELS = Path("models/coco_labels.txt")


def _custom_model(args: argparse.Namespace) -> bool:
    path = args.model or os.getenv("MODEL_PATH")
    return bool(path and Path(path).resolve() not in (CPU_MODEL.resolve(), TPU_MODEL.resolve()))


def _bootstrap_models(args: argparse.Namespace) -> None:
    if (
        args.no_auto_download or args.mock_detector or args.model is not None or _custom_model(args)
        or Path(args.labels).resolve() != COCO_LABELS.resolve()
        or args.species_model is not None or args.species_labels is not None
    ):
        return
    cpu_only = args.device == "cpu" and (args.no_species or args.species_device == "cpu")
    files = download_models.model_files(cpu_only=cpu_only, species=not args.no_species)
    missing = download_models.missing_files("models", files)
    if missing:
        logger.info("First-run setup: fetching %d missing model/label file(s) in models/", len(missing))
        download_models.download_models("models", files)


def _resolve_model_path(explicit_model: str | None) -> str | None:
    if explicit_model or os.getenv("MODEL_PATH"):
        return explicit_model or os.getenv("MODEL_PATH")
    for candidate in (TPU_MODEL, CPU_MODEL):
        if candidate.is_file() and candidate.stat().st_size:
            return str(candidate)
    return None


def _resolve_source(explicit_source: str | None) -> str:
    if explicit_source:
        return explicit_source
    env_source = os.getenv("SOURCE_URI") or os.getenv("CAMERA_URL")
    if env_source and "your_camera_url_here" not in env_source:
        return env_source
    return "synthetic"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="coral-birdcam EdgeTPU/CPU vision sensor")
    cookies = parser.add_mutually_exclusive_group()
    cookies.add_argument("--cookies-file", help="Netscape cookie file for YouTube")
    cookies.add_argument("--cookies-from-browser", help="Import YouTube cookies via yt-dlp, e.g. firefox")
    parser.add_argument("--source-mode", choices=("auto", "direct", "web"), default="auto")
    parser.add_argument(
        "--source", default=None, help="RTSP URL, YouTube/HTTP URL, file path, webcam index, or 'synthetic'"
    )
    parser.add_argument(
        "--output",
        choices=["headless", "mjpeg", "window", "youtube"],
        default=os.getenv("OUTPUT_MODE", "headless"),
        help="Output mode",
    )
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("MJPEG_PORT", "8080")), help="MJPEG HTTP port"
    )
    parser.add_argument("--no-auto-download", action="store_true", help="Never fetch missing default models")
    parser.add_argument("--model", default=None, help="Path to TFLite model")
    parser.add_argument(
        "--labels", default=os.getenv("LABELS_PATH", "models/coco_labels.txt"), help="Path to labels file"
    )
    parser.add_argument("--device", choices=["auto", "edgetpu", "cpu"], default=os.getenv("DEVICE", "auto"))
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--city", default=os.getenv("CITY_NAME"))
    parser.add_argument("--privacy-threshold", type=float, default=os.getenv("PRIVACY_THRESHOLD", "0.55"))
    parser.add_argument("--verbose-ffmpeg", action="store_true", help="Show FFmpeg diagnostics")
    parser.add_argument(
        "--tile-mode", choices=["auto", "off", "2x2", "3x3"], default="auto",
        help="Add rotating tiles per frame (auto on EdgeTPU at widths >= 960)",
    )
    parser.add_argument("--species-device", choices=["auto", "edgetpu", "cpu"], default="auto")
    parser.add_argument("--species-model")
    parser.add_argument("--species-labels")
    parser.add_argument("--species-threshold", type=float, default=0.30)
    parser.add_argument("--no-species", action="store_true")
    parser.add_argument(
        "--mock-detector",
        action="store_true",
        default=os.getenv("MOCK_DETECTOR", "false").lower() == "true",
        help="Use synthetic detector for offline testing",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N processed frames")
    parser.add_argument(
        "--confidence",
        type=float,
        default=float(os.getenv("CONFIDENCE_THRESHOLD", "0.28")),
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--class-mode", choices=["birds", "wildlife", "all"],
        default="all" if os.getenv("DRAW_ALL_CLASSES", "false").lower() == "true" else "birds",
    )
    scope.add_argument(
        "--draw-all", dest="class_mode", action="store_const", const="all", help="Alias for --class-mode all"
    )
    return parser


def _service_shutdown() -> None:
    """Let the pipeline's KeyboardInterrupt handler release the camera and publish stopped."""
    if os.name != "nt":
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        return
    import _thread
    import threading
    import time

    signal.signal(signal.SIGINT, signal.default_int_handler)
    marker = Path(__file__).resolve().parent / "data" / "birdcam.stop"

    def wait_for_stop():
        while not marker.is_file():
            time.sleep(0.25)
        _thread.interrupt_main()

    threading.Thread(target=wait_for_stop, daemon=True).start()


def main() -> None:
    args = build_parser().parse_args()
    source_uri = _resolve_source(args.source)
    # FFmpeg can cache its log level at import. Dashboard cameras may acquire
    # credentials long after startup, so silence the unredactable native channel.
    if args.output == "mjpeg" or "@" in source_uri:
        os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
        os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

    from birdcam.classifier import DEFAULT_LABELS, BirdSpeciesClassifier
    from birdcam.detector import BirdDetector
    from birdcam.pipeline import BirdcamPipeline
    from birdcam.sources import VideoSource, configure_ffmpeg_logging

    if args.cookies_file or args.cookies_from_browser:
        os.environ["YTDLP_COOKIES_FILE"] = args.cookies_file or ""
        os.environ["YTDLP_COOKIES_BROWSER"] = args.cookies_from_browser or ""

    configure_ffmpeg_logging(source_uri, args.verbose_ffmpeg)
    _bootstrap_models(args)
    model_path = _resolve_model_path(args.model)
    detector = BirdDetector(
        model_path=model_path,
        confidence_threshold=args.confidence,
        device=args.device,
        labels_path=args.labels,
        mock=args.mock_detector,
        allow_cpu_sibling=not _custom_model(args),
    )
    classifier = None
    if not args.no_species:
        classifier = BirdSpeciesClassifier(
            args.species_model,
            args.species_labels or DEFAULT_LABELS,
            args.species_device,
            detector.delegate,
            detector.tpu_lock,
        )
    video_source = VideoSource(source_uri, source_mode=args.source_mode)
    pipeline = BirdcamPipeline(
        source=video_source,
        detector=detector,
        output_mode=args.output,
        port=args.port,
        host=args.host,
        data_dir=os.getenv("DATA_DIR", "data"),
        classifier=classifier,
        species_threshold=args.species_threshold,
        privacy_threshold=args.privacy_threshold,
        snapshot_threshold=float(os.getenv("SNAPSHOT_THRESHOLD", "0.5")),
        enable_privacy_blur=os.getenv("ENABLE_PRIVACY_BLUR", "true").lower() == "true",
        enable_hud=os.getenv("ENABLE_HUD", "true").lower() == "true",
        enable_audio=os.getenv("ENABLE_AUDIO", "false").lower() == "true",
        youtube_stream_key=os.getenv("YOUTUBE_STREAM_KEY"),
        city_name=args.city,
        log_interval_sec=float(os.getenv("LOG_INTERVAL_SEC", "5.0")),
        class_mode=args.class_mode,
        tile_mode=args.tile_mode,
    )
    if os.getenv("BIRDCAM_SERVICE") == "1":
        _service_shutdown()
    processed = pipeline.run(max_frames=args.max_frames)
    logger.info("Processed %d frames (backend=%s, output=%s).", processed, detector.backend, args.output)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ImportError, ValueError) as exc:
        logger.error("%s Run python scripts/doctor.py for setup checks.", exc)
        sys.exit(1)
