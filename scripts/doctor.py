"""Read-only preflight for the current Python and a local Coral Birdcam checkout."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

from scripts.birdcam_ctl import probe_port
from scripts.download_models import CPU_FILES, EDGETPU_FILES, missing_files
from scripts.runtime_support import (
    _resolve_interpreter_api,
    edgetpu_library,
    resolve_ytdlp_command,
    youtube_cookie_args,
    ytdlp_environment,
)

YTDLP_UPGRADE = 'pip install -U --pre "yt-dlp[default]"'
DENO_INSTALL = (
    "irm https://deno.land/install.ps1 | iex" if os.name == "nt"
    else "curl -fsSL https://deno.land/install.sh | sh"
)


def check(level: str, name: str, detail: str, fix: str = "") -> dict[str, str]:
    return {"status": level, "name": name, "detail": detail, "fix": fix}


def runtime_checks() -> list[dict]:
    fix = "python -m pip install -r requirements.txt"
    try:
        interpreter, loader = _resolve_interpreter_api()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return [
            check("FAIL", "TFLite / LiteRT", str(exc), fix),
            check("WARN", "EdgeTPU", f"{edgetpu_library()} probe needs a working interpreter", fix),
        ]
    checks = [check("OK", "TFLite / LiteRT", interpreter.__module__)]
    library = edgetpu_library()
    try:
        if loader is None:
            raise RuntimeError("no delegate loader")
        # Avoid invoking legacy TFLite finalizers with a missing DLL.
        ctypes.pydll.LoadLibrary(library)
        delegate = loader(library)
        if delegate is None:
            raise RuntimeError("no delegate returned")
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        checks.append(
            check(
                "WARN",
                "EdgeTPU",
                str(exc) if library in str(exc) else f"{library}: {exc}",
                "Optional Coral runtime: install the driver and retry python scripts/doctor.py",
            )
        )
        checks.append(check("OK", "Backend", "CPU mode ready (no Coral hardware required)"))
    else:
        checks.append(check("OK", "EdgeTPU", f"Coral EdgeTPU ready ({library})"))
    return checks


def video_checks() -> list[dict]:
    checks = []
    try:
        import cv2

        ffmpeg = bool(re.search(r"FFMPEG:\s+YES", cv2.getBuildInformation(), re.IGNORECASE))
        if ffmpeg:
            checks.append(check("OK", "OpenCV FFmpeg", cv2.__version__))
        else:
            checks.append(
                check(
                    "FAIL",
                    "OpenCV FFmpeg",
                    "FFmpeg disabled",
                    "python -m pip install --upgrade opencv-python-headless",
                )
            )
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        checks.append(check("FAIL", "OpenCV FFmpeg", str(exc), "python -m pip install -r requirements.txt"))
    env, runtime = ytdlp_environment()
    try:
        cmd = resolve_ytdlp_command()
        js_args = ["--js-runtimes", "node"] if runtime == "node" else []
        result = subprocess.run(
            [*cmd, "--ignore-config", "--no-cache-dir", *js_args, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        checks.append(check("OK", "yt-dlp", f"{subprocess.list2cmdline(cmd)} ({result.stdout.strip()})"))
    except (ImportError, OSError, subprocess.SubprocessError) as exc:
        checks.append(check("WARN", "yt-dlp", str(exc), YTDLP_UPGRADE))
    if runtime:
        checks.append(check("OK", "YouTube JS runtime", runtime))
    else:
        checks.append(check(
            "WARN", "YouTube JS runtime", "Deno and Node.js not found",
            f"{DENO_INSTALL}\n       {YTDLP_UPGRADE}",
        ))
    cookies = youtube_cookie_args()
    if cookies:
        mode = "Browser" if cookies[0] == "--cookies-from-browser" else "File"
        checks.append(check("OK", "YouTube cookies", f"{mode} configured"))
    else:
        checks.append(check("INFO", "YouTube cookies", "Anonymous (optional data/cookies.txt)"))
    return checks


def probe_youtube() -> dict:
    """Resolve one preset with the camera's settings. Never print the signed media URL."""
    try:
        from birdcam.discovery import PRESETS
        from birdcam.sources import StreamResolutionError, resolve_stream_url
    except (ImportError, OSError) as exc:
        return check("FAIL", "YouTube probe", str(exc), "python -m pip install -r requirements.txt")
    try:
        resolve_stream_url(PRESETS[0].url)
    except StreamResolutionError as exc:
        return check("FAIL", "YouTube probe", exc.kind, exc.hint)
    return check("OK", "YouTube probe", f"Resolved {PRESETS[0].title}")


def diagnose(port: int = 8080) -> list[dict]:
    version = sys.version.split()[0]
    venv = Path(sys.prefix).name if sys.prefix != sys.base_prefix else "system"
    checks = [
        check("OK", "Python", version)
        if sys.version_info >= (3, 9)
        else check("FAIL", "Python", version, "python3.12 -m venv .venv"),
        check("OK", "Environment", f"{venv} ({sys.executable})")
        if venv != "system"
        else check("WARN", "Environment", f"system ({sys.executable})", "python -m venv .venv"),
    ]
    for dependency in ("requests", "dotenv", "numpy"):
        if importlib.util.find_spec(dependency) is None:
            checks.append(
                check("FAIL", dependency, "Not installed", "python -m pip install -r requirements.txt")
            )
    checks.extend(runtime_checks())
    for name, files, level in (
        ("CPU models and labels", CPU_FILES, "FAIL"),
        ("EdgeTPU models", EDGETPU_FILES, "WARN"),
    ):
        missing = missing_files(str(ROOT / "models"), files)
        if missing:
            checks.append(
                check(
                    level,
                    name,
                    "Missing or empty: " + ", ".join(missing),
                    "python scripts/download_models.py",
                )
            )
        else:
            checks.append(check("OK", name, ", ".join(files)))
    checks.extend(video_checks())
    state, info = probe_port(port)
    if state == "busy":
        checks.append(
            check(
                "FAIL",
                f"Port {port}",
                "In use by another or unresponsive service",
                f"python scripts/birdcam_ctl.py start --port {8081 if port != 8081 else 8082}",
            )
        )
    else:
        detail = (
            f"active coral-birdcam ({info['status']}, {info['backend']})" if state == "birdcam" else "free"
        )
        checks.append(check("OK", f"Port {port}", detail))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable checks")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--probe-youtube", action="store_true", help="Resolve one live preset online")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535")
    checks = diagnose(args.port)
    if args.probe_youtube:
        checks.append(probe_youtube())
    ok = not any(item["status"] == "FAIL" for item in checks)
    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}))
    else:
        for item in checks:
            print(f"[{item['status']}] {item['name']}: {item['detail']}")
            if item["fix"]:
                print("       " + item["fix"])
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass  # diagnose() reports the missing package independently.
    else:
        load_dotenv(ROOT / ".env")
    sys.exit(main())
