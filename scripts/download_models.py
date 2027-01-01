from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.request
from http.client import HTTPException

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/google-coral/test_data/master/"

CPU_FILES = (
    "ssd_mobilenet_v2_coco_quant_postprocess.tflite",
    "coco_labels.txt",
    "mobilenet_v2_1.0_224_inat_bird_quant.tflite",
    "inat_bird_labels.txt",
)

EDGETPU_FILES = (
    "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
    "mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite",
)


def download_file(url: str, dest: str, timeout: int = 30) -> bool:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp_dest = f"{dest}.part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "coral-birdcam/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_dest, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        size = os.path.getsize(tmp_dest)
        if size <= 0:
            raise ValueError(f"Downloaded file is empty: {dest}")
        os.replace(tmp_dest, dest)
        logger.info("Downloaded %s (%d bytes)", dest, size)
        return True
    except (HTTPException, OSError, ValueError) as exc:
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        logger.warning("Could not download %s: %s", url, exc)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Coral SSD and iNaturalist bird models and labels")
    parser.add_argument("--models-dir", default="models", help="Target directory for downloaded models")
    parser.add_argument("--cpu-only", action="store_true", help="Download only CPU TFLite model and labels")
    args = parser.parse_args()

    files = list(CPU_FILES) if args.cpu_only else list(EDGETPU_FILES) + list(CPU_FILES)
    failures = 0
    for filename in files:
        dest = os.path.join(args.models_dir, filename)
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            logger.info("Already present: %s (%d bytes)", dest, os.path.getsize(dest))
            continue
        ok = download_file(f"{BASE_URL}{filename}", dest)
        if not ok:
            failures += 1

    if failures:
        logger.warning("Completed with %d download warning(s). Offline or restricted network?", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
