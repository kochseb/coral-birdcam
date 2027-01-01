from __future__ import annotations

import argparse
import logging
import os
import sys

from dotenv import load_dotenv

# Windows OpenCV can read FFmpeg settings as soon as cv2 is imported.
if __name__ == "__main__":
    load_dotenv()
if "--verbose-ffmpeg" in sys.argv:
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "32")
else:
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _resolve_model_path(explicit_model: str | None) -> str | None:
    if explicit_model:
        return explicit_model
    env_model = os.getenv("MODEL_PATH")
    if env_model:
        return env_model
    for candidate in (
        "models/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
        "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite",
    ):
        if os.path.isfile(candidate):
            return candidate
    return env_model


def _resolve_source(explicit_source: str | None) -> str:
    if explicit_source:
        return explicit_source
    env_source = os.getenv("SOURCE_URI") or os.getenv("CAMERA_URL")
    if env_source and "your_camera_url_here" not in env_source:
        return env_source
    return "synthetic"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="coral-birdcam EdgeTPU/CPU vision sensor")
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
        "--tile-mode", choices=["auto", "off", "2x2"], default="auto",
        help="Add two rotating tiles per frame (auto on EdgeTPU at widths >= 960)",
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


def main() -> None:
    from birdcam.classifier import DEFAULT_LABELS, BirdSpeciesClassifier
    from birdcam.detector import BirdDetector
    from birdcam.pipeline import BirdcamPipeline
    from birdcam.sources import VideoSource, configure_ffmpeg_logging

    args = build_parser().parse_args()

    source_uri = _resolve_source(args.source)
    configure_ffmpeg_logging(source_uri, args.verbose_ffmpeg)
    model_path = _resolve_model_path(args.model)
    detector = BirdDetector(
        model_path=model_path,
        confidence_threshold=args.confidence,
        device=args.device,
        labels_path=args.labels,
        mock=args.mock_detector,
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
    video_source = VideoSource(source_uri)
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
        enable_privacy_blur=os.getenv("ENABLE_PRIVACY_BLUR", "false").lower() == "true",
        enable_hud=os.getenv("ENABLE_HUD", "true").lower() == "true",
        enable_audio=os.getenv("ENABLE_AUDIO", "false").lower() == "true",
        youtube_stream_key=os.getenv("YOUTUBE_STREAM_KEY"),
        city_name=args.city,
        log_interval_sec=float(os.getenv("LOG_INTERVAL_SEC", "5.0")),
        class_mode=args.class_mode,
        tile_mode=args.tile_mode,
    )
    processed = pipeline.run(max_frames=args.max_frames)
    logger.info("Processed %d frames (backend=%s, output=%s).", processed, detector.backend, args.output)


if __name__ == "__main__":
    main()
