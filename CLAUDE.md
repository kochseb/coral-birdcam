# Coral Birdcam

Run commands from the repository root. Keep camera code compatible with Python 3.9.
Use `python scripts/doctor.py` in the camera environment before investigating setup failures.
Use `--json` for structured checks. The doctor does not install dependencies or download models.

## Environments

- CPU laptops use Python 3.12 in `.venv` and `--device cpu --species-device cpu`.
- On Windows Coral hosts use Python 3.9 in `.venv-tpu` for the camera and `.venv` for yt-dlp and MCP.
- For `auto` and `edgetpu`, the controller prefers `.venv-tpu`, then `.venv`, then the current interpreter.
- Run `python scripts/download_models.py` to prefetch both model variants. CPU needs plain TFLite files.
- Keep `.env`, downloaded models, snapshots and runtime data out of commits.
- YouTube uses Deno (including `~/.deno/bin`) or Node.js. Update with `pip install -U --pre "yt-dlp[default]"`.
- Keep optional `data/cookies.txt` private. Use `python scripts/doctor.py --probe-youtube` only for an explicit online check.

## Service

- Run `python scripts/birdcam_ctl.py status` before starting a second process.
- Use `start`, `stop` or `restart` with the same port and repeat source/device options on restart.
- Windows also supports `.\scripts\birdcam_ctl.ps1`. Preserve the three-second PCIe cooldown after exit and port release.
- Check `data/birdcam_service.log` and `python scripts/tpu_top.py --once` for runtime details.

## Local MJPEG API

The default base URL is `http://127.0.0.1:8080`. Use JSON for POST requests.
- `GET /health.json` reports status, FPS, active backends, TPU load, `stream_error_kind` and `stream_error_hint`.
- `POST /api/source` accepts a validated `url` or `source_id`. Keep raw camera URLs in the private store only.
- `POST /api/pause` takes a `paused` boolean. Never retry a bot block automatically.
- `POST /api/settings` accepts `class_mode`, `confidence`, `tile_mode`, `species_enabled` and `species_threshold`.
- `GET /api/session.csv` exports confirmed sightings. The in-memory session ends on restart.

Run `pytest -q` and `ruff check --target-version py39 .`. Keep tests offline and mock hardware and HTTP.
