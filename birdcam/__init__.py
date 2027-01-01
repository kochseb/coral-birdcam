# Configure FFmpeg before the vision modules import OpenCV.
from .sources import VideoSource

# isort: split
from .classifier import BirdSpeciesClassifier
from .detector import BirdDetector, Detection, DetectionResult
from .pipeline import BirdcamPipeline, apply_privacy_blur

__all__ = [
    "BirdDetector",
    "BirdSpeciesClassifier",
    "BirdcamPipeline",
    "Detection",
    "DetectionResult",
    "VideoSource",
    "apply_privacy_blur",
]
