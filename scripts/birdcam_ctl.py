"""Per-user Coral Birdcam service controller. No third-party dependencies."""

from __future__ import annotations

import argparse
import contextlib
import json
import ntpath
import os
import re
import signal
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.runtime_support import ytdlp_environment

DATA = ROOT / "data"
PID_FILE = DATA / "birdcam.pid"
LOG = DATA / "birdcam_service.log"
WINDOWS = os.name == "nt"
UNIT = "coral-birdcam.service"
ACTIONS = ("status", "start", "stop", "restart", "install-startup", "remove-startup")


def interpreter(device: str) -> Path:
    relative = "Scripts/python.exe" if WINDOWS else "bin/python"
    for name in (".venv-tpu", ".venv") if device != "cpu" else (".venv",):
        candidate = ROOT / name / relative
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def probe_port(port: int, timeout: float = 0.6) -> tuple[str, dict]:
    """Only trust a local Birdcam health response. Never follow redirects or proxies."""
    # Windows can take about two seconds to report a refused loopback connection.
    conn = HTTPConnection("127.0.0.1", port, timeout=max(timeout, 3.0) if WINDOWS else timeout)
    try:
        try:
            conn.connect()
        except ConnectionRefusedError:
            return "free", {}
        conn.request("GET", "/health.json")
        response = conn.getresponse()
        if response.status == 200:
            info = json.loads(response.read(65536))
            if isinstance(info, dict) and {"status", "backend", "bird_count"} <= info.keys():
                return "birdcam", info
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return "busy", {}


def read_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text(encoding="ascii").strip())
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise RuntimeError(f"Invalid PID file. Inspect {PID_FILE}") from exc
    if not 1 < pid <= 2**31 - 1 or pid == os.getpid():
        raise RuntimeError(f"Unsafe PID in {PID_FILE}")
    return pid


def powershell(script: str, **values: str) -> str:
    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; " + script,
        ],
        env={**os.environ, **values},
        capture_output=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "PowerShell failed")
    return result.stdout.strip()


def windows_camera_command(cmd: str) -> bool:
    """Identify the camera script, not a controller, monitor or an unrelated main.py."""
    match = re.match(
        r'^(?:"([^"]+)"|(\S+))\s+(?:(?:-u|-B|-O|-OO|-E|-s)\s+)*(?:"([^"]+)"|(\S+))(?:\s|$)',
        cmd.strip(),
    )
    if not match:
        return False
    exe = ntpath.normcase(ntpath.normpath(match[1] or match[2]))
    script = ntpath.normcase(ntpath.normpath(match[3] or match[4]))
    if ntpath.basename(exe) != "python.exe" or ntpath.basename(script) != "main.py":
        return False
    root = ntpath.normcase(str(ROOT))
    if script == "main.py":
        # A manual launch from the project's virtual environment may use .\main.py.
        prefix = ntpath.dirname(ntpath.dirname(exe))
        if ntpath.basename(prefix) not in (".venv", ".venv-tpu"):
            return False
        directory = ntpath.dirname(prefix)
    else:
        directory = ntpath.dirname(script)
    return directory == root or ntpath.basename(directory) == "coral-birdcam"


def windows_cameras() -> dict[int, int]:
    """Include the virtualenv launcher and any surviving interpreter it started."""
    raw = powershell(
        """$items = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Select-Object ProcessId,CommandLine,@{Name='Started';Expression={$_.CreationDate.Ticks}})
        ConvertTo-Json -InputObject $items -Compress"""
    )
    return {
        int(item["ProcessId"]): int(item["Started"])
        for item in json.loads(raw)
        if item["ProcessId"] != os.getpid() and windows_camera_command(item["CommandLine"] or "")
    }


def terminate_windows_camera(pid: int, started: int) -> None:
    # Re-check the process identity so a PID reused since enumeration is left alone.
    powershell(
        f"""$p = Get-CimInstance Win32_Process -Filter "Name='python.exe' AND ProcessId={pid}"
        if ($p -and $p.CreationDate.Ticks -eq {started}) {{
            $result = Invoke-CimMethod -InputObject $p -MethodName Terminate
            if ($result.ReturnValue -ne 0) {{ throw 'Cannot terminate Birdcam PID {pid}' }}
        }}"""
    )


def stop_windows(port: int) -> int:
    marker = DATA / "birdcam.stop"
    targets = windows_cameras()
    if targets:
        marker.touch()
    try:
        # Give managed cameras a chance to flush their status and release the device.
        deadline = time.monotonic() + 2.0
        while targets and time.monotonic() < deadline:
            time.sleep(0.25)
            targets = windows_cameras()
        for pid, started in targets.items():
            terminate_windows_camera(pid, started)

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if not windows_cameras() and probe_port(port)[0] == "free":
                PID_FILE.unlink(missing_ok=True)
                print(f"Birdcam stopped. Port {port} is free. Waiting 3 seconds for apex.sys.")
                time.sleep(3.0)
                return 0
            time.sleep(0.25)
        raise RuntimeError(f"Birdcam is still running or port {port} is busy. Restart cancelled.")
    finally:
        marker.unlink(missing_ok=True)


def process_state(pid: int) -> str:
    """Match the actual script argument for this checkout, never arbitrary substrings."""
    expected = ROOT / "main.py"
    if WINDOWS:
        cmd = powershell(
            f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
            "if($p){if(!$p.CommandLine){throw 'Cannot verify process command line'}; $p.CommandLine}"
        )
        if not cmd:
            return "gone"
        return "ours" if windows_camera_command(cmd) else "other"
    proc = Path("/proc") / str(pid)
    if sys.platform.startswith("linux"):
        try:
            argv = proc.joinpath("cmdline").read_bytes().split(b"\0")
            if not argv[0]:  # A zombie has already exited.
                return "gone"
            if len(argv) > 1 and Path(os.fsdecode(argv[0])).name.startswith("python"):
                script = Path(os.fsdecode(argv[1]))
                if not script.is_absolute():
                    script = (proc / "cwd").resolve(strict=True) / script
                if script.resolve() == expected:
                    return "ours"
        except (FileNotFoundError, ProcessLookupError):
            return "gone"
    else:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 1 and not result.stdout.strip():
            return "gone"
        cmd = result.stdout.strip()
        if re.match(rf"^.*?python[0-9.]*\s+{re.escape(str(expected))}(?:\s|$)", cmd):
            return "ours"
    return "other"


def managed_pid() -> int | None:
    pid = read_pid()
    if pid is not None:
        state = process_state(pid)
        if state == "other":
            raise RuntimeError(f"PID {pid} does not match {ROOT / 'main.py'}. Refusing to manage it.")
        if state == "ours":
            return pid
        PID_FILE.unlink(missing_ok=True)
    return None


def status(port: int) -> int:
    state, info = probe_port(port)
    if state == "birdcam":
        print(f"Coral Birdcam {info['status']} ({info['backend']}) at http://127.0.0.1:{port}/")
        return 0
    if state == "busy":
        print(f"Port {port} is occupied or not responding as Coral Birdcam.")
    else:
        pid = read_pid()
        if pid and process_state(pid) == "ours":
            print(f"PID {pid} is running but health is unavailable on port {port}. See {LOG}")
        else:
            print("Coral Birdcam is stopped.")
    return 1


def tail_log() -> None:
    if LOG.is_file():
        with LOG.open("rb") as log:
            log.seek(max(0, LOG.stat().st_size - 128 * 1024))
            print(
                "\n".join(log.read().decode("utf-8", errors="replace").splitlines()[-20:]), file=sys.stderr
            )


def start(args: argparse.Namespace, extra: list[str]) -> int:
    state, _ = probe_port(args.port)
    if state == "birdcam":
        print(f"Coral Birdcam is already running on port {args.port}.")
        return 0
    if state != "free":
        raise RuntimeError(f"Port {args.port} is occupied. Choose another --port.")
    pid = managed_pid()
    child = None
    if pid is None:
        if LOG.exists() and LOG.stat().st_size > 5 * 1024**2:
            LOG.replace(LOG.with_suffix(".log.old"))
        cmd = [
            str(interpreter(args.device)),
            str(ROOT / "main.py"),
            *extra,
            "--output",
            "mjpeg",
            "--device",
            args.device,
            "--port",
            str(args.port),
        ]
        flags = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
            if WINDOWS
            else {"start_new_session": True}
        )
        if WINDOWS:
            (DATA / "birdcam.stop").unlink(missing_ok=True)
        env, _ = ytdlp_environment()
        with LOG.open("ab") as log:
            child = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **env,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "BIRDCAM_SERVICE": "1",
                },
                **flags,
            )
        pid = child.pid
        try:
            temp = PID_FILE.with_suffix(".pid.tmp")
            temp.write_text(f"{pid}\n", encoding="ascii")
            temp.replace(PID_FILE)
        except OSError:
            child.terminate()
            raise
        print(f"Starting Coral Birdcam (PID {pid}, {cmd[0]}).")
    else:
        print(f"Waiting for existing PID {pid}.")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if child and child.poll() is not None:
            PID_FILE.unlink(missing_ok=True)
            break
        if probe_port(args.port)[0] == "birdcam":
            print(f"Coral Birdcam ready at http://127.0.0.1:{args.port}/")
            return 0
        time.sleep(0.25)
    print(
        f"No healthy service on port {args.port}. Check status and {LOG}. Last 20 lines:", file=sys.stderr
    )
    tail_log()
    return 1


def stop(port: int) -> int:
    if WINDOWS:
        return stop_windows(port)
    pid = managed_pid()
    if not pid:
        if probe_port(port)[0] == "birdcam":
            raise RuntimeError(
                "Birdcam is running without a verified PID. Stop it from its original terminal."
            )
        print("Coral Birdcam is stopped.")
        return 0
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        if process_state(pid) != "ours":
            PID_FILE.unlink(missing_ok=True)
            print(f"Stopped Coral Birdcam (PID {pid}).")
            return 0
        time.sleep(0.3)
    raise RuntimeError(f"PID {pid} has not stopped yet. Check {LOG} and retry.")


def pull() -> None:
    result = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, check=True)
    if result.stdout.strip():
        raise RuntimeError("Working tree is not clean. Commit or stash changes before restart --pull.")
    subprocess.run(["git", "pull", "--ff-only"], cwd=ROOT, check=True)


def startup_command(args: argparse.Namespace, extra: list[str]) -> list[str]:
    return [
        str(interpreter(args.device)),
        str(ROOT / "scripts/birdcam_ctl.py"),
        "start",
        "--device",
        args.device,
        "--port",
        str(args.port),
        *extra,
    ]


def systemd_arg(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ValueError("Invalid systemd argument")
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{escaped}"'


def startup(args: argparse.Namespace, extra: list[str], install: bool) -> int:
    cmd = startup_command(args, extra)
    if WINDOWS:
        if not os.getenv("APPDATA"):
            raise RuntimeError("The APPDATA user profile directory is unavailable.")
        directory = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup"
        path = directory / "CoralBirdcam.lnk"
        if install:
            directory.mkdir(parents=True, exist_ok=True)
            powershell(
                "$link=(New-Object -ComObject WScript.Shell).CreateShortcut($env:BC_LINK); "
                "$link.TargetPath=$env:BC_PY; $link.WorkingDirectory=$env:BC_ROOT; "
                "$link.Arguments=$env:BC_ARGS; $link.WindowStyle=7; $link.Save()",
                BC_LINK=str(path),
                BC_PY=cmd[0],
                BC_ROOT=str(ROOT),
                BC_ARGS=subprocess.list2cmdline([*cmd[1:], "--delay", "20"]),
            )
        else:
            path.unlink(missing_ok=True)
    elif sys.platform.startswith("linux"):
        path = Path.home() / ".config/systemd/user" / UNIT
        if install:
            path.parent.mkdir(parents=True, exist_ok=True)
            launch = " ".join(map(systemd_arg, cmd))
            halt = " ".join(map(systemd_arg, [*cmd[:2], "stop", "--port", str(args.port)]))
            unit = (
                "[Unit]\nDescription=Coral Birdcam\nAfter=network.target\n\n"
                f"[Service]\nType=forking\nWorkingDirectory={ROOT}\nPIDFile={PID_FILE}\n"
                f"ExecStart={launch}\nExecStop={halt}\nRestart=on-failure\nRestartSec=10\n\n"
                "[Install]\nWantedBy=default.target\n"
            )
            path.write_text(unit, encoding="utf-8")
            systemctl("daemon-reload")
            systemctl("enable", UNIT)
        else:
            systemctl("disable", UNIT)
            path.unlink(missing_ok=True)
            link = path.parent / "default.target.wants" / UNIT
            if link.is_symlink() and link.resolve() == path.resolve():
                link.unlink()
            systemctl("daemon-reload")
    else:
        raise RuntimeError("Login startup is supported on Windows and Linux.")
    print(f"{'Installed' if install else 'Removed'} {path}")
    return 0


def systemctl(*args: str) -> None:
    cmd = ["systemctl", "--user", *args]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        print(f"[WARN] User systemd unavailable. Retry {' '.join(cmd)} in your login session.")


@contextlib.contextmanager
def service_lock():
    """Serialize start/stop across simultaneous calls, including login startup."""
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "birdcam.lock").open("a+b") as lock:
        try:
            if WINDOWS:
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another service operation is in progress.") from exc
        yield


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--device", choices=("auto", "edgetpu", "cpu"), default="auto")
    parser.add_argument("--port", type=int, default=8080)
    cookies = parser.add_mutually_exclusive_group()
    cookies.add_argument("--cookies-file", help="Netscape cookie file for YouTube")
    cookies.add_argument("--cookies-from-browser", help="Import YouTube cookies via yt-dlp, e.g. firefox")
    parser.add_argument("--delay", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--pull", action="store_true", help="Update a clean checkout before restarting")
    parser.add_argument("--tile-mode", choices=("auto", "off", "2x2", "3x3"))
    args, extra = parser.parse_known_args(argv)
    if args.tile_mode:
        extra.extend(["--tile-mode", args.tile_mode])
    if args.cookies_file:
        extra.extend(["--cookies-file", args.cookies_file])
    if args.cookies_from_browser:
        extra.extend(["--cookies-from-browser", args.cookies_from_browser])
    if not 1 <= args.port <= 65535 or args.delay < 0:
        parser.error("Expected a valid port and a nonnegative delay")
    if extra and args.action in ("status", "stop", "remove-startup"):
        parser.error("Unexpected arguments for this action")
    if args.pull and args.action != "restart":
        parser.error("--pull requires restart")
    if any(arg == "--output" or arg.startswith("--output=") or arg == "--" for arg in extra):
        parser.error("The service always uses --output mjpeg")
    try:
        if args.delay:
            time.sleep(args.delay)
        if args.action == "status":
            return status(args.port)
        if args.action in ("install-startup", "remove-startup"):
            return startup(args, extra, args.action == "install-startup")
        with service_lock():
            if args.pull:
                pull()
            if args.action in ("stop", "restart"):
                stop(args.port)
                if args.action == "stop":
                    return 0
            return start(args, extra)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
