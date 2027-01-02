from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.request
from http.client import HTTPException

logger = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/google-coral/test_data/master/"

CPU_MODEL = "ssd_mobilenet_v2_coco_quant_postprocess.tflite"
TPU_MODEL = "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"

CPU_FILES = (
    CPU_MODEL,
    "coco_labels.txt",
    "mobilenet_v2_1.0_224_inat_bird_quant.tflite",
    "inat_bird_labels.txt",
)

EDGETPU_FILES = (
    TPU_MODEL,
    "mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite",
)


def download_file(url: str, dest: str, timeout: int = 30) -> bool:
    tmp_dest = f"{dest}.{os.getpid()}.part"
    try:
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "coral-birdcam/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_dest, "wb") as out:
            expected = resp.getheader("Content-Length")
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        size = os.path.getsize(tmp_dest)
        if not size or (expected and size != int(expected)):
            raise ValueError(f"Downloaded file is incomplete: {dest}")
        os.replace(tmp_dest, dest)
        logger.info("Downloaded %s (%d bytes)", dest, size)
        return True
    except (HTTPException, OSError, ValueError) as exc:
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        logger.warning("Could not download %s: %s", url, exc)
        return False


def model_files(cpu_only: bool = False, species: bool = True) -> tuple[str, ...]:
    files = CPU_FILES if cpu_only else CPU_FILES + EDGETPU_FILES
    return tuple(name for name in files if species or "inat_bird" not in name)


def missing_files(models_dir: str, files: tuple[str, ...]) -> list[str]:
    missing = []
    for name in files:
        path = os.path.join(models_dir, name)
        if not os.path.isfile(path) or not os.path.getsize(path):
            missing.append(name)
    return missing


def download_models(models_dir: str, files: tuple[str, ...]) -> int:
    missing = missing_files(models_dir, files)
    if not missing:
        logger.info("All requested models and labels are present in %s", models_dir)
        return 0
    failures = 0
    for name in missing:
        logger.info("Downloading %s from Coral test_data", name)
        if not download_file(BASE_URL + name, os.path.join(models_dir, name)):
            failures += 1
    if failures:
        logger.warning("%d download(s) failed. Retry with python scripts/download_models.py", failures)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Coral SSD and iNaturalist bird models and labels")
    parser.add_argument("--models-dir", default="models", help="Target directory for downloaded models")
    parser.add_argument("--cpu-only", action="store_true", help="Download only CPU TFLite model and labels")
    args = parser.parse_args()

    return download_models(args.models_dir, model_files(cpu_only=args.cpu_only))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sys.exit(main())
