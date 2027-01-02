"""Dependency discovery shared by the camera and the standalone preflight.

Keep imports lightweight so one missing dependency cannot mask the other checks.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _resolve_interpreter_api() -> tuple[Any, Callable[[str], Any] | None]:
    # Lookup order: ai_edge_litert -> tflite_runtime -> tensorflow.lite
    try:
        from ai_edge_litert import interpreter as litert_interp  # type: ignore

        def load_litert_delegate(library: str) -> Any:
            # LiteRT's Delegate finalizer assumes the library was loaded. Check
            # first so an absent runtime raises just the original loader error.
            ctypes.pydll.LoadLibrary(library)
            return litert_interp.load_delegate(library)

        loader = load_litert_delegate if hasattr(litert_interp, "load_delegate") else None
        return litert_interp.Interpreter, loader
    except (ImportError, OSError):
        pass

    try:
        import tflite_runtime.interpreter as tflite_interp  # type: ignore

        return tflite_interp.Interpreter, getattr(tflite_interp, "load_delegate", None)
    except (ImportError, OSError):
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


def edgetpu_library() -> str:
    return {"Windows": "edgetpu.dll", "Darwin": "libedgetpu.1.dylib"}.get(
        platform.system(), "libedgetpu.so.1"
    )


def resolve_ytdlp_command() -> list[str]:
    override = os.getenv("YTDLP_BIN")
    if override:
        return [override]
    prefix = Path(sys.prefix)
    for root in (
        prefix.parent / ".venv",
        Path(__file__).resolve().parents[1] / ".venv",
        prefix,
    ):
        for relative in ("Scripts/yt-dlp.exe", "bin/yt-dlp"):
            candidate = root / relative
            if candidate.is_file():
                return [str(candidate)]
    binary = shutil.which("yt-dlp")
    return [binary] if binary else [sys.executable, "-m", "yt_dlp"]


def ytdlp_environment() -> tuple[dict[str, str], str | None]:
    """Find a JS runtime in the same PATH the detached child will inherit."""
    env = os.environ.copy()
    deno_bin = Path.home() / ".deno" / "bin"
    path = env.get("PATH", "")
    if deno_bin.is_dir() and deno_bin not in map(Path, path.split(os.pathsep)):
        path = str(deno_bin) + (os.pathsep + path if path else "")
        env["PATH"] = path
    runtime = next((name for name in ("deno", "node") if shutil.which(name, path=path)), None)
    return env, runtime


def youtube_cookie_args() -> list[str]:
    """Never combine browser import with file export (yt-dlp would save both)."""
    filename = os.getenv("YTDLP_COOKIES_FILE", "").strip()
    if filename:
        return ["--cookies", os.path.expanduser(filename)]
    browser = os.getenv("YTDLP_COOKIES_BROWSER", "").strip()
    if browser:
        return ["--cookies-from-browser", browser]
    default = Path("data/cookies.txt")
    try:
        if default.is_file() and default.stat().st_size:
            return ["--cookies", str(default)]
    except OSError:
        pass
    return []


def ytdlp_options(*, youtube: bool = True) -> tuple[list[str], dict[str, str]]:
    env, runtime = ytdlp_environment()
    args = ["--js-runtimes", "node"] if runtime == "node" else []
    if youtube:
        args += youtube_cookie_args()
    return args, env
