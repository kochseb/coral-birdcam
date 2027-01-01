# coral-birdcam

Zweistufige Vogelerkennung für Windows und Linux mit Coral EdgeTPU oder CPU. SSD oder YOLO erkennt Vögel, ein optionales iNaturalist-Modell bestimmt die Art. Die Klassifikation läuft in einem Worker-Thread mit höchstens zwei wartenden Bildausschnitten.

## Installation

Unter Windows 11 die Coral-Treiber und die Edge TPU Runtime installieren, sodass `edgetpu.dll` im Suchpfad liegt. PowerShell im Projektverzeichnis öffnen. Das Beispiel trennt den Kameraprozess in `.venv-tpu` vom MCP-Server in `.venv`.

```powershell
# Kamera mit dem Windows-Wheel für Python 3.9 und Coral
py -3.9 -m venv .venv-tpu
.\.venv-tpu\Scripts\python.exe -m pip install "numpy<2" "opencv-python-headless<4.12" python-dotenv requests
# Das passende tflite-runtime 2.5.0.post1 Wheel für CPython 3.9 unter Windows separat installieren.

# Werkzeuge und yt-dlp
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv-tpu\Scripts\python.exe main.py --source "https://www.youtube.com/watch?v=x10vL6_47Dw" --output mjpeg --species-device auto

# In einem zweiten PowerShell-Fenster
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
- Im MJPEG-Menü stehen fünf feste Kameras und Ergebnisse der YouTube-Livesuche. Beim Start und über ↻ sucht `yt-dlp` nach weiteren Streams (mindestens 10 Sekunden Abstand). Der Wechsel akzeptiert nur öffentliche YouTube-Watch-URLs. Bei einem Fehler verbindet sich die Kamera wieder mit der bisherigen Quelle. Die Wetteranzeige übernimmt beim Wechsel den Ort der gewählten Kamera und entfällt bei unbekanntem Ort.
- `YTDLP_BIN` kann direkt auf die ausführbare Datei zeigen. Ohne Vorgabe sucht Birdcam zuerst in der benachbarten `.venv`, dann in der aktiven Umgebung und im Suchpfad. `--verbose-ffmpeg` aktiviert zusätzliche Diagnosen. Eigene Werte für `OPENCV_FFMPEG_CAPTURE_OPTIONS` und `OPENCV_FFMPEG_LOGLEVEL` haben Vorrang.
- `--tile-mode auto` verarbeitet auf der EdgeTPU ab 960 Pixel Bildbreite zusätzlich zum Gesamtbild abwechselnd zwei diagonal gegenüberliegende Ausschnitte. Mit `2x2` ist das auch auf der CPU möglich, mit `off` bleibt es beim Gesamtbild. Ab `--confidence 0.28` erscheint sofort ein grüner Rahmen, der nach dem letzten Treffer noch 0,65 Sekunden sichtbar bleibt.
- `--output headless` aktualisiert `data/latest_annotated.jpg`. Für `window` ist OpenCV mit GUI nötig, für `youtube` FFmpeg und `YOUTUBE_STREAM_KEY`. Einstellungen aus `.env.example` bei Bedarf nach `.env` kopieren. Mit `ENABLE_PRIVACY_BLUR=true` werden erkannte Personen ab `--privacy-threshold 0.55` unabhängig von `--confidence` verpixelt.
- `--species-device auto` bevorzugt die CPU, wenn die EdgeTPU bereits die Vogelerkennung ausführt. Bei freier TPU versucht Birdcam zuerst die TPU. `edgetpu` erzwingt den TPU-Versuch mit CPU-Rückfall, `cpu` nutzt ausschließlich die CPU. `--species-model` und `--species-labels` überschreiben die Standarddateien. Ab `--species-threshold 0.45` erscheint der Artname mit dem gemeinsamen Ergebnis der letzten bis zu fünf Vorhersagen. Ab 15 % und unter dieser Schwelle erscheint eine Vermutung wie `bird 95% | White-necked Jacobin? 24%`. Nur bestätigte Arten werden als Artbestimmung protokolliert. Ohne Artmodell oder mit `--no-species` bleibt die Vogelerkennung aktiv.
- `data/runtime_status.json` enthält den letzten Betriebsstatus. `data/detections.jsonl` protokolliert Sichtungen ab zwei Treffern innerhalb einer aktiven Spur (auch mit Lücken) und spätere Artbestimmungen einmalig (10 MiB plus eine Sicherung). Für unsichere Erkennungen bleiben die letzten 200 JPEGs in `snapshots/` erhalten.

## Live-Einstellungen und TPU-Monitor

Im MJPEG-Dashboard lassen sich die Erkennungsschwelle und der Kachelmodus während des Betriebs ändern. Eigene Startwerte für `--confidence` bleiben im Menü auswählbar. `POST /api/settings` akzeptiert beispielsweise `{"confidence": 0.42, "tile_mode": "off"}`. Änderungen gelten ab dem nächsten Bild bis zum Neustart. Die API begrenzt die Erkennungsschwelle auf 0,15 bis 0,85. Die Schwellen für Personenverpixelung und Artbestimmung bleiben unverändert.

Für eine laufende Anzeige in einem zweiten PowerShell-Fenster genügt Python ohne Zusatzpakete.

```powershell
python scripts/tpu_top.py
```

Der Monitor liest standardmäßig `http://127.0.0.1:8080/health.json` und bei Bedarf `data/runtime_status.json`. Mit `--url` lässt sich ein anderer Endpunkt wählen. Für den Headless-Betrieb liest `python scripts/tpu_top.py --status-file data/runtime_status.json --once` einmalig die zuletzt geschriebene Datei. Ohne `--once` aktualisiert sich die Anzeige jede Sekunde, einstellbar über `--interval`. Die Datei folgt dem Schreibintervall `LOG_INTERVAL_SEC`.

- `tpu_load_pct` schätzt den Zeitanteil der TPU-Inferenzen in der letzten Sekunde aus der gemessenen Laufzeit. Dazu zählen Vollbild, Kacheln und gegebenenfalls die Artbestimmung auf der TPU. `tpu_passes_per_sec` zählt diese Durchläufe, `per_pass_ms` zeigt ihre mittlere Dauer. `inference_ms` ist die gesamte Erkennungszeit des letzten Bilds. `cpu_species_ms` zeigt separat die Dauer der letzten CPU-Klassifikation.
- `last_top_species` und `last_top_species_conf` zeigen die letzte gültige Einzelvorhersage vor der Abstimmung. Unter Linux liefert `/sys/class/apex/apex_0/temp` bei Verfügbarkeit die Chiptemperatur. Unter Windows bleibt `tpu_temp_c` leer. Eine auslesbare lokale ACPI-Temperatur kennzeichnet der Monitor separat als `System zone`.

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
