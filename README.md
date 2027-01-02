# coral-birdcam

Zweistufige Vogelerkennung für Windows und Linux mit Coral EdgeTPU oder CPU. SSD oder YOLO erkennt Vögel, ein optionales iNaturalist-Modell bestimmt die Art. Die Klassifikation läuft in einem Worker-Thread mit höchstens zwei wartenden Bildausschnitten.

## Schnellstart auf einem CPU-Laptop

Python 3.12 und eine Kopie dieses Repositorys genügen. Die Befehle im Projektverzeichnis ausführen. Beim ersten Start holt Birdcam fehlende Standardmodelle und Labels aus [Coral test_data](https://github.com/google-coral/test_data). Ein separater Download ist optional.

**Windows 11 mit PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\birdcam_ctl.py start --device cpu --species-device cpu --source synthetic
.\.venv\Scripts\python.exe scripts\doctor.py
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/birdcam_ctl.py start --device cpu --species-device cpu --source synthetic
python scripts/doctor.py
```

Das Dashboard unter <http://127.0.0.1:8080/> öffnen. Die Testquelle zeigt einen bewegten Punkt. Im Kameramenü einen öffentlichen Stream auswählen oder beim Start `--source synthetic` durch eine YouTube-URL, eine RTSP-Quelle oder `0` für die Webcam ersetzen. Ohne `--source` verwendet Birdcam die Quelle aus der Umgebung bzw. aus `.env` und sonst die Testquelle.

**Offline-Betrieb** · Vorab `python scripts/download_models.py` ausführen. Für reine CPU-Installationen genügen `python scripts/download_models.py --cpu-only` und beim Start `--device cpu --species-device cpu`. Mit `--no-auto-download` unterbleibt der Modell-Download. Auch bei `--mock-detector`, explizitem `--model` oder benutzerdefinierten Modell- und Labelpfaden lädt Birdcam keine Standarddateien nach. Bei einem eigenen CPU-Modell die normale `.tflite`-Datei angeben. Dateien mit der Endung `_edgetpu.tflite` benötigen den Coral.

## Installation mit Coral EdgeTPU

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

## Diagnose und Hintergrunddienst

`python scripts/doctor.py` prüft die aktive Python-Umgebung, Interpreter und Delegate, Modell- und Labeldateien, OpenCV mit FFmpeg, yt-dlp und Port 8080. Die Diagnose installiert und startet nichts. Für einen anderen Port `--port 8181` ergänzen. `--json` liefert maschinenlesbare Ergebnisse. Der Exitcode ist 1 bei `FAIL`, sonst 0. Ein fehlender Coral ist für CPU-Nutzer nur eine Warnung. Auf Windows die Diagnose mit der Python-Datei der gewünschten Umgebung starten, zum Beispiel `.\.venv-tpu\Scripts\python.exe scripts\doctor.py`.

Der Controller benötigt nur die Python-Standardbibliothek. Er wählt für `auto` und `edgetpu` zuerst `.venv-tpu`, für `cpu` direkt `.venv` und sonst den aufrufenden Interpreter. Unter PowerShell kann `.\scripts\birdcam_ctl.ps1` den Aufruf `python scripts/birdcam_ctl.py` ersetzen. Die folgenden Beispiele sind einzelne Aktionen.

```bash
python scripts/birdcam_ctl.py status
python scripts/birdcam_ctl.py start --source "https://www.youtube.com/watch?v=x10vL6_47Dw"
python scripts/birdcam_ctl.py restart --device cpu --species-device cpu
python scripts/birdcam_ctl.py restart --pull
python scripts/birdcam_ctl.py stop
python scripts/birdcam_ctl.py install-startup --device auto
python scripts/birdcam_ctl.py remove-startup
```

- Der Dienst verwendet MJPEG. Bei abweichendem Port bei jeder Aktion dasselbe `--port` angeben. Gewünschte Kamera- und Geräteoptionen bei Neustart und Autostart erneut angeben. Zugangsdaten für private Kameras in der lokalen `.env` aufbewahren. Argumente können in der Prozessliste und im Autostart sichtbar sein.
- `start` wartet bis zu 15 Sekunden auf `/health.json`. Ein großer Erstdownload kann länger dauern. In diesem Fall später `status` prüfen. Der Controller zeigt bei Startfehlern die letzten 20 Logzeilen aus `data/birdcam_service.log`. Beim Start rotiert eine Datei über 5 MiB nach `.log.old`.
- Nur ein über `data/birdcam.pid` und die Kommandozeile bestätigter Prozess dieser Installation wird beendet. Eine manuell gestartete Kamera im ursprünglichen Terminal mit Strg+C stoppen. `restart --pull` ruft vor dem Stoppen `git pull --ff-only` auf, sofern der Arbeitsbaum sauber ist.
- Der Windows-Autostart legt `CoralBirdcam.lnk` im persönlichen Autostartordner an und wartet nach der Anmeldung 20 Sekunden. Linux verwendet `~/.config/systemd/user/coral-birdcam.service`. Fehlt eine aktive Benutzersitzung, die Aktivierung nach der Anmeldung mit `systemctl --user daemon-reload` und `systemctl --user enable coral-birdcam.service` nachholen. `remove-startup` entfernt den automatischen Start. Ein laufender Dienst lässt sich separat mit `stop` beenden.

## Betrieb

- `--source` akzeptiert Webcam-Index, Bild, Video, RTSP(S), YouTube, Twitch, HLS oder `synthetic`. Lokale Dateien enden am Dateiende. Ohne Quelle startet die synthetische Kamera.
- `--output mjpeg` liefert die Live-Ansicht unter <http://127.0.0.1:8080/> und den Status unter `/health.json`. Nur diese Ansicht fragt Open-Meteo mit `--city` oder `CITY_NAME` ab. Für LAN/Tailscale explizit `--host 0.0.0.0` setzen. Beide Server haben keine eingebaute Anmeldung. Zugriff per Firewall begrenzen.
- Im MJPEG-Menü stehen fünf feste Kameras und Ergebnisse der YouTube-Livesuche. Beim Start und über ↻ sucht `yt-dlp` nach weiteren Streams (mindestens 10 Sekunden Abstand). Über `＋ Custom YouTube URL…` lassen sich öffentliche Livestreams und Aufzeichnungen mit optionaler Stadt öffnen. Das Menü und `--source` erkennen HTTPS-Links mit `watch?v=`, `/live/` oder `youtu.be/` sowie mobile YouTube-Links. Zusatzparameter entfallen beim Öffnen. Das Menü zeigt Titel und Kanal, sobald sie verfügbar sind. Der rote Punkt kennzeichnet Livestreams. Bei einem Fehler verbindet sich die Kamera wieder mit der bisherigen Quelle. Die Wetteranzeige übernimmt beim Wechsel den Ort der gewählten Kamera und entfällt bei unbekanntem Ort.
- Für YouTube bevorzugt `yt-dlp` H.264 bis 720p und liefert die Metadaten beim Auflösen der Video-URL mit. Fehlt bei einem eigenen Link der Titel oder Kanal, fragt das Dashboard im Hintergrund YouTube oEmbed mit drei Sekunden Timeout ab.
- `YTDLP_BIN` kann direkt auf die ausführbare Datei zeigen. Ohne Vorgabe sucht Birdcam zuerst in der benachbarten `.venv`, dann in der aktiven Umgebung und im Suchpfad. FFmpeg meldet standardmäßig nur fatale Fehler (`OPENCV_FFMPEG_LOGLEVEL=8`). Birdcam protokolliert fehlgeschlagene Verbindungen und erneute Verbindungsversuche weiterhin selbst. `--verbose-ffmpeg` aktiviert zusätzliche Diagnosen. Eigene Werte für `OPENCV_FFMPEG_CAPTURE_OPTIONS` und `OPENCV_FFMPEG_LOGLEVEL` haben Vorrang.
- `--tile-mode auto` verarbeitet auf der EdgeTPU ab 960 Pixel Bildbreite zusätzlich zum Gesamtbild abwechselnd zwei diagonal gegenüberliegende Ausschnitte. Mit `2x2` ist das auch auf der CPU möglich, mit `off` bleibt es beim Gesamtbild. Ab `--confidence 0.28` erscheint sofort ein Rahmen, der nach dem letzten Treffer noch 0,65 Sekunden sichtbar bleibt.
- `--class-mode birds` zeigt standardmäßig nur Vögel. `wildlife` ergänzt Bär, Katze, Hund, Pferd, Schaf, Rind, Elefant, Zebra und Giraffe. `all` (auch `--draw-all`) berücksichtigt alle COCO-Klassen außer Personen. Vögel erhalten grüne Rahmen und als einzige Klasse eine Artbestimmung. Andere Klassen erscheinen in Bernstein. Personen erhalten in keinem Modus ein Label oder einen Eintrag im Sichtungsprotokoll.
- `--output headless` aktualisiert `data/latest_annotated.jpg`. Für `window` ist OpenCV mit GUI nötig, für `youtube` FFmpeg und `YOUTUBE_STREAM_KEY`. Einstellungen aus `.env.example` bei Bedarf nach `.env` kopieren. Mit `ENABLE_PRIVACY_BLUR=true` werden erkannte Personen ab `--privacy-threshold 0.55` unabhängig von `--confidence` verpixelt.
- `--species-device auto` versucht zuerst das kompilierte Artmodell auf der EdgeTPU. Bei aktiver TPU-Vogelerkennung teilen sich beide Modelle den Coral und greifen abwechselnd darauf zu. Schlägt das Laden oder die Testinferenz fehl, wechselt die Artbestimmung zum CPU-Modell. Auch `edgetpu` erlaubt diesen Rückfall, `cpu` nutzt ausschließlich die CPU. `--species-model` und `--species-labels` überschreiben die Standarddateien. Ohne Artmodell oder mit `--no-species` bleibt die Vogelerkennung aktiv.
- Bereits das erste Ergebnis kann am Vogel erscheinen. Danach zählen bis zu fünf Vorhersagen. Hat sich die Track-ID inzwischen geändert, ordnet Birdcam das Ergebnis anhand der überlappenden Boxen zu. Ab `--species-threshold 0.30` (Standard) erscheint die Art, etwa `House Finch 30%`. Ab der halben Schwelle, begrenzt auf 10 bis 15 %, erscheint eine Vermutung wie `bird 95% | White-necked Jacobin? 26%`. Unten rechts zeigt `Last` die letzte Vorhersage ab der Vermutungsgrenze. Ein Kamerawechsel oder `Species Off` löscht diese Anzeige. Nur bestätigte Arten werden als Artbestimmung protokolliert.
- `data/runtime_status.json` enthält den letzten Betriebsstatus. `data/detections.jsonl` protokolliert Sichtungen ab zwei Treffern innerhalb einer aktiven Spur (auch mit Lücken) und spätere Artbestimmungen einmalig (10 MiB plus eine Sicherung). Für unsichere Erkennungen bleiben die letzten 200 JPEGs in `snapshots/` erhalten.

## Live-Einstellungen und TPU-Monitor

Mit `⬇ CSV` oder `GET /api/session.csv` lassen sich die letzten 10.000 bestätigten Sichtungen seit dem Start als UTF-8-Datei herunterladen. Jede Spur belegt eine Zeile mit UTC-Zeit, Quelle, Ort, Track-ID, Klasse und Box zum Zeitpunkt der Bestätigung. Der höchste Erkennungswert und die beste bestätigte Art werden nachgetragen. Kamerawechsel erhalten die bisherigen Zeilen. Ein Neustart leert den Speicher.

Im MJPEG-Dashboard wechselt `Detect` während des Betriebs zwischen Birds, Wildlife und All COCO. Erkennungsschwelle, Artbestimmung und Kachelmodus sind unabhängig davon einstellbar. Eigene Startwerte für `--confidence` und `--species-threshold` bleiben im Menü auswählbar. `Species Off` pausiert die Artbestimmung. Eine der Stufen Eager (0,18), Balanced (0,30), Confident (0,45) oder Strict (0,65) aktiviert sie wieder. Ohne geladenes Artmodell ist das Menü deaktiviert.

`POST /api/settings` akzeptiert beispielsweise `{"class_mode": "wildlife", "confidence": 0.42, "species_enabled": true, "species_threshold": 0.30, "tile_mode": "off"}`. Änderungen gelten ab dem nächsten Bild bis zum Neustart. Die API begrenzt die Erkennungsschwelle auf 0,15 bis 0,85 und die Artschwelle auf 0,10 bis 0,90. Die Schwelle für Personenverpixelung bleibt unverändert. `GET /api/streams` und `/health.json` zeigen die aktuellen Einstellungen.

Für eine laufende Anzeige in einem zweiten PowerShell-Fenster genügt Python ohne Zusatzpakete.

```powershell
python scripts/tpu_top.py
```

Der Monitor liest standardmäßig `http://127.0.0.1:8080/health.json` und bei Bedarf `data/runtime_status.json`. Mit `--url` lässt sich ein anderer Endpunkt wählen. Für den Headless-Betrieb liest `python scripts/tpu_top.py --status-file data/runtime_status.json --once` einmalig die zuletzt geschriebene Datei. Ohne `--once` aktualisiert sich die Anzeige jede Sekunde, einstellbar über `--interval`. Die Datei folgt dem Schreibintervall `LOG_INTERVAL_SEC`.

- `tpu_load_pct` schätzt den Zeitanteil der TPU-Inferenzen in der letzten Sekunde aus der gemessenen Laufzeit. Dazu zählen Vollbild, Kacheln und gegebenenfalls die Artbestimmung auf der TPU. `tpu_passes_per_sec` zählt diese Durchläufe, `per_pass_ms` zeigt ihre mittlere Dauer. `inference_ms` ist die gesamte Erkennungszeit des letzten Bilds.
- `species_backend` zeigt, ob die Artbestimmung auf der TPU (`edgetpu`) oder CPU (`cpu`) läuft oder ausgeschaltet ist (`disabled`). `species_ms` zeigt die Dauer der letzten Artbestimmung in Millisekunden. `cpu_species_ms` bleibt für die letzte CPU-Klassifikation verfügbar.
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
