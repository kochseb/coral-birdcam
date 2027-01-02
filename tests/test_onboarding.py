"""Offline onboarding, health and service control checks."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from birdcam.detector import BirdDetector
from scripts import birdcam_ctl as ctl
from scripts import doctor, download_models


@pytest.fixture
def clean_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("MODEL_PATH", "LABELS_PATH", "MOCK_DETECTOR", "DEVICE"):
        monkeypatch.delenv(name, raising=False)

    def download(url, dest):
        assert url == download_models.BASE_URL + Path(dest).name
        Path(dest).parent.mkdir(exist_ok=True)
        Path(dest).write_bytes(b"fixture")
        return True

    fetch = Mock(side_effect=download)
    monkeypatch.setattr(download_models, "download_file", fetch)
    return fetch


def test_default_bootstrap_once(clean_setup):
    args = main.build_parser().parse_args([])
    main._bootstrap_models(args)
    files = {path.name for path in Path("models").iterdir()}
    assert files == set(download_models.CPU_FILES + download_models.EDGETPU_FILES)
    assert main.CPU_MODEL.name in files and main.TPU_MODEL.name in files
    assert clean_setup.call_count == len(files) == 6
    main._bootstrap_models(args)
    assert clean_setup.call_count == 6
    main.CPU_MODEL.write_bytes(b"")
    main._bootstrap_models(args)
    assert clean_setup.call_count == 7 and main.CPU_MODEL.stat().st_size


@pytest.mark.parametrize(
    "argv",
    [
        ["--no-auto-download"],
        ["--mock-detector"],
        ["--model", "external.tflite"],
        ["--labels", "custom.txt"],
        ["--species-model", "external.tflite"],
        ["--species-labels", "labels.txt"],
    ],
)
def test_bootstrap_opt_out(clean_setup, argv):
    main._bootstrap_models(main.build_parser().parse_args(argv))
    clean_setup.assert_not_called()
    assert not Path("models").exists()


def test_custom_env_and_cpu_only_setup(clean_setup, monkeypatch):
    args = main.build_parser().parse_args(["--device", "cpu", "--no-species"])
    monkeypatch.setenv("MODEL_PATH", "custom.tflite")
    main._bootstrap_models(args)
    clean_setup.assert_not_called()
    monkeypatch.delenv("MODEL_PATH")
    main._bootstrap_models(args)
    assert set(Path("models").iterdir()) == {main.CPU_MODEL, main.COCO_LABELS}


@pytest.mark.parametrize("device,loader", [("cpu", True), ("auto", False), ("auto", True)])
def test_no_compiled_model_reaches_cpu(clean_setup, monkeypatch, device, loader):
    main._bootstrap_models(main.build_parser().parse_args([]))
    factory = Mock()
    factory.return_value.get_output_details.return_value = [{}] * 4
    delegate = Mock(side_effect=OSError("no device")) if loader else None
    monkeypatch.setattr("birdcam.detector._resolve_interpreter_api", lambda: (factory, delegate))
    detector = BirdDetector(main._resolve_model_path(None), device=device)
    assert detector.backend == "cpu_tflite"
    factory.assert_called_once_with(model_path=str(main.CPU_MODEL))
    if device == "cpu":
        delegate.assert_not_called()
    with pytest.raises(ValueError, match="plain"):
        BirdDetector(str(main.TPU_MODEL), device=device, allow_cpu_sibling=False)
    assert factory.call_count == 1


@pytest.fixture
def service(tmp_path, monkeypatch):
    root = tmp_path / "Bird Cam"
    data = root / "data"
    data.mkdir(parents=True)
    monkeypatch.setattr(ctl, "ROOT", root)
    monkeypatch.setattr(ctl, "DATA", data)
    monkeypatch.setattr(ctl, "PID_FILE", data / "birdcam.pid")
    monkeypatch.setattr(ctl, "LOG", data / "birdcam_service.log")
    monkeypatch.setattr(ctl, "probe_port", Mock(return_value=("free", {})))
    return root


def test_controller_venv_priority(service):
    assert ctl.interpreter("auto") == Path(sys.executable)
    relative = "Scripts/python.exe" if ctl.WINDOWS else "bin/python"
    cpu, coral = (service / name / relative for name in (".venv", ".venv-tpu"))
    for binary in (cpu, coral):
        binary.parent.mkdir(parents=True)
        binary.touch()
    assert ctl.interpreter("auto") == ctl.interpreter("edgetpu") == coral
    assert ctl.interpreter("cpu") == cpu


@pytest.mark.parametrize("mode", ["free", "busy", "birdcam", "other"])
def test_probe_port(monkeypatch, mode):
    conn = Mock()
    conn.getresponse.return_value.status = 200
    health = {"status": "live", "backend": "cpu_tflite", "bird_count": 1}
    conn.getresponse.return_value.read.return_value = json.dumps(
        health if mode == "birdcam" else {}
    ).encode()
    if mode == "free":
        conn.connect.side_effect = ConnectionRefusedError
    if mode == "busy":
        conn.getresponse.side_effect = TimeoutError
    factory = Mock(return_value=conn)
    monkeypatch.setattr(ctl, "HTTPConnection", factory)
    assert ctl.probe_port(8080)[0] == ("busy" if mode == "other" else mode)
    factory.assert_called_once_with("127.0.0.1", 8080, timeout=3.0 if ctl.WINDOWS else 0.6)
    conn.close.assert_called_once()


def test_service_start_idempotent_rotation_and_stop(service, monkeypatch):
    deno_bin = service / ".deno" / "bin"
    deno_bin.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(service))
    monkeypatch.setenv("USERPROFILE", str(service))
    live = ("birdcam", {"status": "live", "backend": "cpu_tflite"})
    ctl.probe_port.side_effect = [("free", {}), live, live, live, ("free", {})]
    child = Mock(pid=45678)
    child.poll.return_value = None
    spawn = Mock(return_value=child)
    monkeypatch.setattr(ctl.subprocess, "Popen", spawn)
    with ctl.LOG.open("wb") as file:
        file.truncate(5 * 1024**2 + 1)
    assert ctl.main(["start", "--source", "synthetic"]) == 0
    assert ctl.main(["start"]) == ctl.main(["status"]) == 0
    assert ctl.read_pid() == child.pid and ctl.LOG.with_suffix(".log.old").exists()
    spawn.assert_called_once()
    assert spawn.call_args.kwargs["env"]["PATH"].split(os.pathsep)[0] == str(deno_bin)
    cmd = spawn.call_args.args[0]
    assert cmd[1] == str(service / "main.py")
    assert cmd[cmd.index("--output") + 1] == "mjpeg" and cmd[cmd.index("--device") + 1] == "auto"
    if ctl.WINDOWS:
        assert (
            spawn.call_args.kwargs["creationflags"]
            == subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
    else:
        assert spawn.call_args.kwargs["start_new_session"]
    kill = Mock()
    monkeypatch.setattr(ctl.os, "kill", kill)
    monkeypatch.setattr(ctl, "process_state", Mock(side_effect=["ours", "gone"]))
    monkeypatch.setattr(ctl, "windows_cameras", Mock(side_effect=[{45678: 123}, {}, {}]))
    monkeypatch.setattr(ctl.time, "sleep", Mock())
    assert ctl.main(["stop"]) == 0
    if not ctl.WINDOWS:
        kill.assert_called_once_with(child.pid, signal.SIGTERM)
    assert not ctl.PID_FILE.exists()


def test_service_refuses_wrong_pid_or_port(service, monkeypatch):
    ctl.PID_FILE.write_text("45678")
    kill, spawn = Mock(), Mock()
    monkeypatch.setattr(ctl.os, "kill", kill)
    monkeypatch.setattr(ctl.subprocess, "Popen", spawn)
    monkeypatch.setattr(ctl, "process_state", lambda pid: "other")
    with monkeypatch.context() as context:
        context.setattr(ctl, "WINDOWS", False)
        with pytest.raises(RuntimeError, match="Refusing"):
            ctl.stop(8080)
    assert ctl.read_pid() == 45678
    ctl.probe_port.return_value = ("busy", {})
    assert ctl.main(["start"]) == 1
    kill.assert_not_called()
    spawn.assert_not_called()


def test_failed_start_reports_log_tail(service, monkeypatch, capsys):
    ctl.LOG.write_text("".join(f"line {n}\n" for n in range(25)))
    child = Mock(pid=45678)
    child.poll.return_value = 1
    monkeypatch.setattr(ctl.subprocess, "Popen", Mock(return_value=child))
    assert ctl.main(["start"]) == 1
    log = capsys.readouterr().err
    assert "line 4\n" not in log and "line 5\n" in log and "line 24\n" in log
    assert not ctl.PID_FILE.exists()


def test_pull_requires_clean_tree_before_stopping(service, monkeypatch):
    run, stop = Mock(), Mock()
    run.return_value.stdout = b" M local.py"
    monkeypatch.setattr(ctl.subprocess, "run", run)
    monkeypatch.setattr(ctl, "stop", stop)
    monkeypatch.setattr(ctl, "start", Mock(return_value=0))
    assert ctl.main(["restart", "--pull"]) == 1
    assert run.call_count == 1
    stop.assert_not_called()
    run.return_value.stdout = b""
    assert ctl.main(["restart", "--pull"]) == 0
    assert run.call_args.args[0] == ["git", "pull", "--ff-only"]
    stop.assert_called_once()


def test_windows_pid_and_shortcut(service, monkeypatch):
    monkeypatch.setattr(ctl, "WINDOWS", True)
    monkeypatch.setenv("APPDATA", str(service))
    ps = Mock(return_value=f'"C:/Python/python.exe" "{service / "main.py"}" --device auto')
    monkeypatch.setattr(ctl, "powershell", ps)
    assert ctl.process_state(123) == "ours"
    assert "Get-CimInstance Win32_Process" in ps.call_args.args[0]
    ps.return_value = 'python.exe "C:/other/main.py"'
    assert ctl.process_state(123) == "other"
    assert ctl.main(["install-startup", "--city", "Halle (Saale)"]) == 0
    args = ps.call_args.kwargs
    shortcut = Path(args["BC_LINK"])
    assert shortcut.name == "CoralBirdcam.lnk" and shortcut.parent.name == "Startup"
    assert "WScript.Shell" in ps.call_args.args[0] and "WindowStyle=7" in ps.call_args.args[0]
    assert "--delay 20" in args["BC_ARGS"] and '"Halle (Saale)"' in args["BC_ARGS"]
    shortcut.touch()
    assert ctl.main(["remove-startup"]) == 0 and not shortcut.exists()


def test_linux_user_startup_without_session(service, monkeypatch):
    monkeypatch.setattr(ctl, "WINDOWS", False)
    monkeypatch.setattr(ctl.sys, "platform", "linux")
    monkeypatch.setattr(Path, "home", lambda: service)
    systemctl = Mock(side_effect=FileNotFoundError)
    monkeypatch.setattr(ctl.subprocess, "run", systemctl)
    assert ctl.main(["install-startup", "--port", "8181"]) == 0
    path = service / ".config/systemd/user/coral-birdcam.service"
    text = path.read_text()
    assert "ExecStart=" in text and "8181" in text and "WantedBy=default.target" in text
    assert ctl.main(["remove-startup"]) == 0 and not path.exists()
    assert [c.args[0][2] for c in systemctl.call_args_list] == [
        "daemon-reload",
        "enable",
        "disable",
        "daemon-reload",
    ]


@pytest.mark.parametrize("coral", [True, False])
def test_doctor_read_only_json(service, monkeypatch, capsys, coral):
    monkeypatch.setattr(doctor, "ROOT", service)
    monkeypatch.setattr(
        doctor, "_resolve_interpreter_api", lambda: (BirdDetector, Mock(return_value=object()))
    )
    loader = Mock(side_effect=None if coral else OSError("no device"))
    monkeypatch.setattr(doctor.ctypes.pydll, "LoadLibrary", loader)
    monkeypatch.setattr(doctor, "probe_port", lambda port: ("free", {}))
    monkeypatch.setattr(doctor.subprocess, "run", Mock(return_value=Mock(stdout="2026.1")))
    assert doctor.main(["--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and not (service / "models").exists()
    assert any("download_models.py" in item["fix"] for item in report["checks"])
    expected = "Coral EdgeTPU ready" if coral else "CPU mode ready (no Coral hardware required)"
    assert any(expected in item["detail"] for item in report["checks"])


def test_incomplete_download_never_becomes_a_model(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    response = MagicMock()
    response.__enter__.return_value = response
    response.getheader.return_value = "1024"
    response.read.side_effect = [b"partial", b""]
    monkeypatch.setattr(download_models.urllib.request, "urlopen", Mock(return_value=response))
    target = tmp_path / "model.tflite"
    assert not download_models.download_file("https://example.invalid/mock", str(target))
    assert not list(tmp_path.iterdir())


def test_windows_detached_service_and_graceful_stop(service, monkeypatch):
    monkeypatch.setattr(ctl, "WINDOWS", True)
    monkeypatch.setattr(ctl.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    monkeypatch.setattr(ctl.subprocess, "DETACHED_PROCESS", 8, raising=False)
    ctl.probe_port.side_effect = [("free", {}), ("birdcam", {}), ("free", {})]
    child = Mock(pid=45678)
    child.poll.return_value = None
    spawn = Mock(return_value=child)
    monkeypatch.setattr(ctl.subprocess, "Popen", spawn)
    options = ctl.argparse.Namespace(device="auto", port=8080)
    assert ctl.start(options, ["--source", "synthetic"]) == 0
    assert spawn.call_args.kwargs["creationflags"] == 520
    assert spawn.call_args.kwargs["env"]["BIRDCAM_SERVICE"] == "1"
    marker = ctl.DATA / "birdcam.stop"
    monkeypatch.setattr(ctl, "windows_cameras", lambda: {} if marker.exists() else {45678: 123})
    sleep = Mock()
    monkeypatch.setattr(ctl.time, "sleep", sleep)
    assert spawn.call_args.args[0][:2] == [str(ctl.interpreter("auto")), str(service / "main.py")]
    assert ctl.stop(8080) == 0
    assert not marker.exists() and not ctl.PID_FILE.exists()
    sleep.assert_called_with(3.0)


def test_windows_cim_matches_only_camera_processes(service, monkeypatch):
    commands = [
        f'"C:/Python/python.exe" "{service / "main.py"}" --device auto',
        r'"C:\coral-birdcam\.venv-tpu\Scripts\python.exe" -u .\main.py --source synthetic',
        r'python.exe "D:\Other Folder\Coral-Birdcam\MAIN.PY" --device cpu',
        r'python.exe C:\other\main.py --source coral-birdcam',
        r'python.exe C:\coral-birdcam\scripts\birdcam_ctl.py restart',
        r'python.exe C:\coral-birdcam\scripts\tpu_top.py',
        r'python.exe C:\other\not-coral-birdcam\main.py',
        r'python.exe -c "print(123)" C:\coral-birdcam\main.py',
        None,
    ]
    rows = [
        {"ProcessId": n, "Started": n * 100, "CommandLine": cmd}
        for n, cmd in enumerate(commands, start=50100)
    ]
    ps = Mock(return_value=json.dumps(rows))
    monkeypatch.setattr(ctl, "powershell", ps)
    assert ctl.windows_cameras() == {50100: 5010000, 50101: 5010100, 50102: 5010200}
    assert "Get-CimInstance Win32_Process" in ps.call_args.args[0]
    ctl.terminate_windows_camera(50100, 5010000)
    script = ps.call_args.args[0]
    assert "ProcessId=50100" in script and "CreationDate.Ticks -eq 5010000" in script
    assert "-MethodName Terminate" in script


@pytest.mark.parametrize("blocked", [None, "process", "port"])
def test_windows_restart_waits_for_orphans_port_and_driver(service, monkeypatch, blocked):
    # No PID file. Both a launcher and the interpreter survived an earlier run.
    import contextlib

    clock = [0.0]
    events = []
    remaining = {120: 456, 130: 789}

    def sleep(seconds):
        clock[0] += seconds
        if seconds == 3.0:
            events.append("cooldown")

    def cameras():
        if remaining or blocked == "process" or clock[0] < 2.5:
            return remaining.copy() or {130: 789}
        events.append("exited")
        return {}

    def terminate(pid, started):
        assert remaining.pop(pid) == started
        events.append(f"terminate {pid}")

    def probe(port):
        assert port == 8123 and "exited" in events
        if blocked == "port" or clock[0] < 3.5:
            events.append("busy")
            return "busy", {}
        events.append("free")
        return "free", {}

    monkeypatch.setattr(ctl, "WINDOWS", True)
    monkeypatch.setattr(ctl, "service_lock", contextlib.nullcontext)
    monkeypatch.setattr(ctl.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ctl.time, "sleep", sleep)
    monkeypatch.setattr(ctl, "windows_cameras", cameras)
    monkeypatch.setattr(ctl, "terminate_windows_camera", terminate)
    monkeypatch.setattr(ctl, "probe_port", probe)
    monkeypatch.setattr(ctl, "start", lambda *_: events.append("start") or 0)
    assert ctl.main(["restart", "--port", "8123"]) == int(bool(blocked))
    assert events[:2] == ["terminate 120", "terminate 130"]
    assert not (ctl.DATA / "birdcam.stop").exists()
    if blocked:
        assert "start" not in events and "cooldown" not in events
    else:
        assert "busy" in events and events[-3:] == ["free", "cooldown", "start"]
        assert clock[0] == 6.5
