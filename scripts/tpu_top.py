"""One-line Coral Birdcam monitor using only the Python standard library."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

DEFAULT_URL = "http://127.0.0.1:8080/health.json"
DEFAULT_FILE = Path("data/runtime_status.json")


def read_status(url: str | None, path: Path | None) -> dict:
    if url:
        try:
            with urlopen(url, timeout=2) as response:
                data = json.load(response)
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError):
            if not path:
                raise
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    raise ValueError("Invalid status JSON")


def local_temperature() -> str:
    """ACPI zones on Windows are system readings, never a Coral die temperature."""
    try:
        if sys.platform.startswith("linux"):
            temp = int(Path("/sys/class/apex/apex_0/temp").read_text().strip()) / 1000
            return f"TPU {temp:.1f} C"
        if sys.platform == "win32":
            command = (
                "Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature "
                "-ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty CurrentTemperature"
            )
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True,
                timeout=2,
                check=True,
            )
            return f"System zone {int(result.stdout) / 10 - 273.15:.1f} C"
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return ""


def render(data: dict, thermal: str = "") -> str:
    load = min(100.0, max(0.0, float(data.get("tpu_load_pct") or 0)))
    filled = round(load / 10)
    bar = "#" * filled + "-" * (10 - filled)
    # Older status files only reported cpu_species_ms.
    backend = data.get("species_backend", "cpu" if data.get("cpu_species_ms") else "disabled")
    device = {"edgetpu": "TPU", "cpu": "CPU"}.get(backend)
    elapsed = data.get("species_ms", data.get("cpu_species_ms")) or 0
    stage = f"Stage-2 {device} {elapsed:.1f} ms" if device else "Stage-2 off"
    top = data.get("last_top_species") if device else None
    guess = f"{top} {data.get('last_top_species_conf') or 0:.0%}" if top else "-"
    if data.get("tpu_temp_c") is not None:
        thermal = f"TPU {data['tpu_temp_c']:.1f} C"
    fields = [
        f"TPU Load [{bar}] {load:.1f}%",
        f"{data.get('per_pass_ms') or 0:.1f} ms/pass ({data.get('tpu_passes_per_sec') or 0}/s)",
        f"FPS {data.get('fps') or 0:.1f}",
        stage,
        f"Top: {guess}",
        f"Sightings {data.get('bird_count') or 0}",
    ]
    if thermal:
        fields.append(thermal)
    if data.get("status", "live") != "live":
        fields.insert(0, data["status"])
    return " | ".join(fields)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help=f"Health endpoint (default {DEFAULT_URL})")
    parser.add_argument("--status-file", type=Path, help="Local JSON file, or fallback when --url is set")
    parser.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Print one sample and exit")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    url, path = args.url, args.status_file
    if not url and not path:
        url, path = DEFAULT_URL, DEFAULT_FILE
    interactive = sys.stdout.isatty() and not args.once
    thermal, next_probe, width = "", 0.0, 0
    try:
        while True:
            try:
                status = read_status(url, path)
                if not args.url and status.get("tpu_temp_c") is None and time.monotonic() >= next_probe:
                    thermal = local_temperature()
                    next_probe = time.monotonic() + 30
                line = render(status, thermal)
                code = 0
            except (OSError, ValueError, TypeError) as exc:
                line, code = f"Birdcam unavailable: {exc}", 1
            if interactive:
                columns = max(1, shutil.get_terminal_size().columns - 1)
                print("\r" + line.ljust(width)[:columns], end="", flush=True)
                width = len(line)
            else:
                print(line, flush=True)
            if args.once:
                return code
            time.sleep(args.interval)
    except KeyboardInterrupt:
        if interactive:
            print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
