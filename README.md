# coral-birdcam

Zweistufige Vogelerkennung für Windows und Linux mit Coral EdgeTPU oder CPU. SSD oder YOLO erkennt Vögel, ein optionales iNaturalist-Modell bestimmt die Art. Die Klassifikation läuft in einem Worker-Thread mit höchstens zwei wartenden Bildausschnitten.

## Installation

Unter Windows 11 die Coral-Treiber und die Edge TPU Runtime installieren, sodass `edgetpu.dll` im Suchpfad liegt. PowerShell im Projektverzeichnis öffnen. Das Beispiel trennt den Kameraprozess in `.venv-tpu` vom MCP-Server in `.venv`.

```powershell
py -3.12 -m venv .venv-tpu
.\.venv-tpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-tpu\Scripts\python.exe scripts\download_models.py
.\.venv-tpu\Scripts\python.exe main.py --source 0 --output mjpeg --city "Halle (Saale)" --species-device auto

# In einem zweiten PowerShell-Fenster
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:DEVICE = "cpu"
.\.venv\Scripts\python.exe mcp_server.py
```

Unter Ubuntu mit Coral wird `libedgetpu.so.1` aus `libedgetpu1-std` benötigt. Für CPU-Betrieb genügt der Download mit `--cpu-only`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py
python main.py --source clip.mp4 --device cpu --species-device cpu
```

## Betrieb

- `--source` akzeptiert Webcam-Index, Bild, Video, RTSP(S), YouTube, Twitch, HLS oder `synthetic`. Lokale Dateien enden am Dateiende. Ohne Quelle startet die synthetische Kamera.
- `--output mjpeg` liefert die Live-Ansicht unter <http://127.0.0.1:8080/> und den Status unter `/health.json`. Nur diese Ansicht fragt Open-Meteo mit `--city` oder `CITY_NAME` ab. Für LAN/Tailscale explizit `--host 0.0.0.0` setzen. Beide Server haben keine eingebaute Anmeldung. Zugriff per Firewall begrenzen.
- `--output headless` aktualisiert `data/latest_annotated.jpg`. Für `window` ist OpenCV mit GUI nötig, für `youtube` FFmpeg und `YOUTUBE_STREAM_KEY`. Einstellungen aus `.env.example` bei Bedarf nach `.env` kopieren. Mit `ENABLE_PRIVACY_BLUR=true` werden erkannte Personen ab `--privacy-threshold 0.55` unabhängig von `--confidence` verpixelt.
- `--species-device auto` nutzt bevorzugt die gemeinsame TPU und wechselt bei Bedarf zur CPU. Alternativ `cpu` oder `edgetpu` wählen. `--species-model` und `--species-labels` überschreiben die Standarddateien. Ab `--species-threshold 0.70` erscheint die Art im Bild. Ohne Artmodell oder mit `--no-species` bleibt die Vogelerkennung aktiv.
- `data/runtime_status.json` enthält den letzten Betriebsstatus. `data/detections.jsonl` protokolliert Sichtungen ab zwei Frames und spätere Artbestimmungen einmalig (10 MiB plus eine Sicherung). Für unsichere Erkennungen bleiben die letzten 200 JPEGs in `snapshots/` erhalten.

## MCP und Offline-Test

`python mcp_server.py` verwendet standardmäßig stdio. Kamera und MCP im selben Projektverzeichnis starten oder `DATA_DIR` identisch setzen. Für SSE im vertrauenswürdigen Netz gilt `python mcp_server.py --transport sse --host 0.0.0.0 --port 8765`.

`get_tpu_health` liest den Betriebsstatus, `get_recent_detections` die Ereignisse. `detect_image` akzeptiert lokale Bilder bis 15 MiB unter `MCP_ALLOWED_ROOT` (Standard ist das Arbeitsverzeichnis). Für HTTP(S) direkte öffentliche Medien-URLs verwenden. Private HTTP-Ziele sind nur mit `MCP_ALLOW_PRIVATE_URLS=true` erlaubt. Diese Freigabe für `watch_stream` ermöglicht auch verschachtelte Streams wie HLS und sollte nur für vertrauenswürdige Quellen verwendet werden.

Ohne Erkennungsmodell ist der Testbetrieb explizit mit `--mock-detector` oder `MOCK_DETECTOR=true` möglich. Der Status meldet dann `backend=mock` und `ready=false`.

```bash
pytest -q
python main.py --source synthetic --mock-detector --output headless --max-frames 5
```

## MCP-Registrierung

- **Claude Code (`stdio`):**
  ```bash
  claude mcp add coral-birdcam -- python /pfad/zu/coral-birdcam/mcp_server.py
  ```
- **Gemini CLI / Antigravity (`~/.gemini/settings.json` oder `mcp_config.json`):**
  ```json
  {"mcpServers": {"coral-birdcam": {"command": "python", "args": ["/pfad/zu/coral-birdcam/mcp_server.py"]}}}
  ```
