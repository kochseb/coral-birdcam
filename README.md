# coral-birdcam — Cross-Platform Edge-TPU Vision Sensor & MCP Server

Automatische Vogel- und Objekterkennung für **Windows 11** (Coral M.2 PCIe / USB via `edgetpu.dll`) und **Ubuntu / Linux** (`libedgetpu.so.1`) mit sauberem CPU-Fallback, input-agnostischer Stream-Anbindung (RTSP, YouTube/Twitch/HLS via `yt-dlp`, Dateien, Webcam) und integriertem **FastMCP-Server**.

## Architektur

- `birdcam/detector.py`: Lädt automatisch `ai_edge_litert` → `tflite_runtime` → `tensorflow.lite`, erkennt `edgetpu.dll` (Windows) bzw. `libedgetpu.so.1` (Linux) mit CPU-Fallback (`--device cpu`) und unterstützt sowohl **4-Tensor-SSD** (Coral MobileNet SSD COCO) als auch **1-Tensor-YOLO** (`[1, C+4, N]` / `[1, N, C+4]` + `NMSBoxes`).
- `birdcam/sources.py`: Einheitlicher Reader für YouTube/HLS (`yt-dlp`), `rtsp://` (mit Reconnect-Backoff), lokale Videos/Bilder, Webcams (`0`) oder `synthetic`.
- `birdcam/pipeline.py` & `main.py`: Privacy-Blur (`person`), Live-HUD, Low-Confidence-Snapshots (`snapshots/` für `hermes_refiner.py`) und 4 Output-Modi (`headless`, `mjpeg`, `window`, `youtube`).
- `mcp_server.py`: FastMCP-Server (`stdio` und `sse`) mit `get_tpu_health`, `detect_image`, `watch_stream` und `get_recent_detections`.

## Setup

### 1. Abhängigkeiten & Modelle (Turn-Key)

```bash
python -m venv .venv
# Linux: source .venv/bin/activate | Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Offizielle Coral SSD MobileNet v2 Modelle (EdgeTPU + CPU) + Labels laden
python scripts/download_models.py
```

### 2. Edge-TPU Treiber

- **Windows 11 (Coral M.2 PCIe / USB):** Coral PCIe/USB-Treiber + Edge TPU Runtime installieren, sodass `edgetpu.dll` im Systempfad liegt.
- **Ubuntu / Debian:** `sudo apt-get install libedgetpu1-std` (für `libedgetpu.so.1`).

## Schnellstart (YouTube-Livestream, RTSP & Headless)

```bash
# Live-YouTube-Stream analysieren & im Browser unter http://localhost:8080 ansehen
python main.py --source "https://www.youtube.com/watch?v=LIVE_STREAM_ID" --output mjpeg --port 8080

# Headless-Sensor (schreibt data/detections.jsonl + data/latest_annotated.jpg)
python main.py --output headless --max-frames 50

# RTSP-Kamera nach YouTube RTMP (mit Audio-Muxing über .env: ENABLE_AUDIO=true)
python main.py --source "rtsp://user:pass@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0" --output youtube
```

## MCP-Registrierung (1-Zeiler)

- **Claude Code (`stdio`):**
  ```bash
  claude mcp add coral-birdcam -- python /pfad/zu/coral-birdcam/mcp_server.py
  ```
- **Gemini CLI / Antigravity (`~/.gemini/settings.json` oder `mcp_config.json`):**
  ```json
  {"mcpServers": {"coral-birdcam": {"command": "python", "args": ["/pfad/zu/coral-birdcam/mcp_server.py"]}}}
  ```
- **Remote LAN Agenten (`SSE` auf Port `8765`):**
  ```bash
  python mcp_server.py --transport sse --host 0.0.0.0 --port 8765
  ```
