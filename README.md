# coral-birdcam

Coral Birdcam verarbeitet Bilder lokal auf der CPU oder einer Coral EdgeTPU. Als Quellen eignen sich RTSP- und IP-Kameras im Heimnetz, ein Smartphone als IP-Kamera über Tailscale oder MP4-Aufnahmen einer Wildkamera. SSD MobileNet V2 COCO erkennt Objekte. Für Vögel kann ein iNaturalist-Modell die Art bestimmen. Für autorisierte öffentliche Streams steht optional `yt-dlp` zur Verfügung.

Only connect cameras, files, or streams you own or are authorized to process under applicable Terms of Service and privacy laws. Person privacy-blurring is active by default.

## Quickstart

Im Projektverzeichnis beginnen. Für die ersten Bilder genügt [Track A](#track-a). Für einen dauerhaft laufenden Rechner mit Coral-Hardware ist [Track B](#track-b) vorgesehen.

<a id="track-a"></a>
### Track A — Any Laptop/PC/Mac (CPU Mode, No Coral Required)

Python 3.12 installieren und die drei Befehle für das eigene System ausführen. Beim ersten Start holt Birdcam die fehlenden CPU-Modelle und Labels aus [Coral test_data](https://github.com/google-coral/test_data).

**Windows 11 · PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --device cpu --species-device cpu --source synthetic --output mjpeg
```

**Linux und macOS · Terminal**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --device cpu --species-device cpu --source synthetic --output mjpeg
```

Auf einem **Intel-Mac** den zweiten Befehl durch `.venv/bin/python -m pip install tensorflow==2.16.2 "opencv-python-headless<4.12" python-dotenv requests "yt-dlp[default]"` ersetzen. Das installiert die Kamera mit dem TFLite-Interpreter von TensorFlow. Auf Apple Silicon die regulären drei Befehle mit nativem ARM64-Python verwenden.

Unter <http://127.0.0.1:8080/> sollte sich ein Punkt bewegen. Über ＋ eine eigene Kamera hinzufügen oder ein Video in `media/` ablegen und im Menü auswählen. Mit Strg+C den Test beenden, bevor ein anderer Prozess denselben Port verwendet.

**Eigene Quellen** · In den folgenden Beispielen steht `python` für `.\.venv\Scripts\python.exe` unter Windows bzw. `.venv/bin/python` unter Linux und macOS.

```bash
# Lokale MP4-Datei bis zum Dateiende auswerten
python main.py --device cpu --species-device cpu --source "clip.mp4" --output headless

# Eigene Kamera im LAN oder per Tailscale (Beispieladressen ersetzen)
python main.py --device cpu --source "rtsp://192.168.1.20:554/stream" --output mjpeg
python main.py --device cpu --source "http://100.64.5.2:8080/video" --output mjpeg

# Optionaler autorisierter Webstream
python main.py --device cpu --source "https://www.youtube.com/watch?v=x10vL6_47Dw" --output mjpeg
```

Im Headless-Betrieb stehen das letzte Bild in `data/latest_annotated.jpg` und bestätigte Sichtungen in `data/detections.jsonl`. Für den Offline-Betrieb vorab `python scripts/download_models.py --cpu-only` ausführen und beim Start `--no-auto-download` ergänzen. Auch bei `--mock-detector`, explizitem `--model` oder benutzerdefinierten Modell- und Labelpfaden lädt Birdcam keine Standarddateien nach. Für eigene CPU-Modelle die normale `.tflite`-Datei wählen. Dateien mit der Endung `_edgetpu.tflite` benötigen den Coral.

<a id="track-b"></a>
### Track B — 24/7 Coral EdgeTPU Host (Windows 11 Dual-Venv / Linux)

**Windows 11 · Zwei Python-Umgebungen**

Für Coral M.2 den PCIe-Treiber und die Edge TPU Runtime installieren. `edgetpu.dll` muss im Suchpfad liegen. Das Windows-Wheel für `tflite-runtime 2.5.0.post1` für CPython 3.9 x64 separat bereitstellen. Im Beispiel liegt es im Ordner `wheels`. Die Kamera verwendet `.venv-tpu` mit Python 3.9, die Werkzeuge und yt-dlp verwenden `.venv` mit Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
py -3.9 -m venv .venv-tpu
.\.venv-tpu\Scripts\python.exe -m pip install "numpy<2" "opencv-python-headless<4.12" python-dotenv requests
.\.venv-tpu\Scripts\python.exe -m pip install --no-index --find-links .\wheels tflite-runtime==2.5.0.post1

.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv-tpu\Scripts\python.exe scripts\doctor.py
.\scripts\birdcam_ctl.ps1 start --device auto --source synthetic
.\scripts\birdcam_ctl.ps1 status
.\.venv\Scripts\python.exe scripts\tpu_top.py --once
```

Falls PowerShell die Ausführung von Skripten blockiert, direkt `.\.venv\Scripts\python.exe scripts\birdcam_ctl.py` mit denselben Argumenten aufrufen.

**Linux · Benutzerkonto mit Coral-Zugriff**

Die Edge TPU Runtime mit `libedgetpu.so.1` installieren, unter Debian oder Ubuntu aus `libedgetpu1-std`. Bei einem PCIe- oder M.2-Modul zusätzlich den Apex-Treiber und die Zugriffsrechte auf `/dev/apex_0` prüfen.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py
python scripts/doctor.py
python scripts/birdcam_ctl.py start --device auto --source synthetic
python scripts/birdcam_ctl.py status
python scripts/tpu_top.py --once
```

Vor dem Dienststart sollte der Doctor `Coral EdgeTPU ready` melden. Danach unter <http://127.0.0.1:8080/health.json> die Felder `backend` und `species_backend` prüfen. Bei TPU-Betrieb enthält das erste Feld `edgetpu` und das zweite lautet `edgetpu`. Für den Monitor im Dauerbetrieb `--once` weglassen. Für den Start bei der Anmeldung die gewünschte Quelle als `SOURCE_URI` in `.env` eintragen und `install-startup --device auto` ausführen. Bei Bedarf den MCP-Server separat in `.venv` mit `DEVICE=cpu` betreiben.

### Hinweis für die Forschung

Das Artmodell `inat_bird` in Stufe 2 unterscheidet 964 Vogelarten aus iNaturalist. Es hilft, Aufnahmen nach Aktivität und möglichen Arten vorzusortieren. Für Wettervergleiche die Sitzungs-CSV vor dem Neustart exportieren und UTC-Zeit und Ort mit externen Wetterdaten verknüpfen. Die CSV enthält keine Wetterreihe. Seltene Arten und unsichere Vorhersagen am Originalmaterial prüfen. Eine Spur kann denselben Vogel bei einer späteren Rückkehr erneut zählen.

## Kameras und lokale Videos

Über **＋ Add Camera or Stream** eine Kamera mit URL, optionalem Namen und Ort hinzufügen. Für das Wetter wird der Ort an Open-Meteo gesendet. Ohne Ortsangabe entfällt die Wetterabfrage bei eigenen Kameras. Über **Pause** schließt Birdcam die Quelle und stoppt die Inferenz. Der HTTP-Dienst bleibt erreichbar. **Resume** öffnet die Quelle erneut. Die Steuerung gilt für alle verbundenen Geräte.

- **My Cameras & Streams** zeigt gespeicherte Kameras auf jedem Gerät. **Delete** entfernt den gespeicherten Eintrag. Zum Beenden der Wiedergabe zusätzlich pausieren oder die Quelle wechseln.
- **Local Video Files (media/)** erscheint, sobald Dateien direkt in `media/` liegen. Erlaubt sind MP4, MKV, MOV und AVI. Unterordner, absolute Pfade und symbolische Links sind im Dashboard gesperrt. Das Dashboard wiederholt Videos am Dateiende. Im Headless-Betrieb endet die Verarbeitung nach einem Durchlauf.
- **Public Demo Streams** bietet optionale Beispiele. Nur ↻ startet die Suche nach weiteren YouTube-Kameras. Für eigene YouTube-Links funktionieren `watch?v=`, `/live/` und `youtu.be/`.

`--source-mode auto` öffnet RTSP(S), lokale Videos, direkte Medienadressen und übliche Kameraendpunkte wie `/video` mit OpenCV. Bei einem ungewöhnlichen Kamerapfad `--source-mode direct` wählen. Für externe Webseiten verwendet Birdcam in `auto` oder `web` optional yt-dlp. Direkte Medien haben immer Vorrang.

### Zugriff schützen

Die Datei `data/custom_sources.json` enthält die vollständigen Kamera-URLs **einschließlich Zugangsdaten im Klartext**. Nur dem Dienstkonto Lesezugriff geben, auch auf Sicherungen. Git ignoriert die Datei und eigene Videos. Im Dashboard, Status und Export erscheint beispielsweise `rtsp://***@192.168.1.20/stream`. Keine Passwörter oder Zugriffstoken in Namen, Pfade, URL-Parameter oder Kommandozeilen eintragen.

Die API prüft Zieladressen und DNS-Antworten auf Loopback, Link-Local und Metadatenadressen. Kameras im LAN und im Tailscale-Netz sind erlaubt. Die Prüfung umfasst keine nachgelagerten Weiterleitungen oder Verweise in externen Wiedergabelisten. Nur vertrauenswürdige Quellen verwenden. Das Dashboard hat keine Anmeldung. Für Fernzugriff eine geschützte Verbindung und Firewall-Regeln verwenden. Jeder mit Zugriff kann Kameras sehen, hinzufügen, wechseln oder löschen.

### Lokale HTTP-API

JSON mit `Content-Type: application/json` senden. `GET /api/streams` liefert gespeicherte Einträge in `custom_sources`, lokale Dateinamen in `local_files` und öffentliche Beispiele in `demos`. Bei einem Wechsel `switching` und `error` prüfen.

| Aktion | Methode und Pfad | JSON |
| --- | --- | --- |
| Kamera speichern und öffnen | `POST /api/source` | `{"url":"http://100.64.5.2:8080/video","label":"Pixel Cam","source_mode":"direct"}` |
| Gespeicherte Kamera wählen | `POST /api/source` | `{"source_id":"<id>"}` |
| Video wählen | `POST /api/source` | `{"url":"media/sample.mp4"}` |
| Pausieren oder fortsetzen | `POST /api/pause` | `{"paused":true}` oder `{"paused":false}` |
| Kamera entfernen | `DELETE /api/sources/<id>` | — |

## Diagnose und Hintergrunddienst

`python scripts/doctor.py` prüft die aktive Python-Umgebung, Interpreter und Delegate, Modell- und Labeldateien, OpenCV mit FFmpeg, yt-dlp und Port 8080. Die Diagnose installiert und startet nichts. Für einen anderen Port `--port 8181` ergänzen. `--json` liefert maschinenlesbare Ergebnisse. Der Exitcode ist 1 bei `FAIL`, sonst 0. Ein fehlender Coral ist für CPU-Nutzer nur eine Warnung. Auf Windows die Diagnose mit der Python-Datei der gewünschten Umgebung starten, zum Beispiel `.\.venv-tpu\Scripts\python.exe scripts\doctor.py`.

Der Controller benötigt nur die Python-Standardbibliothek. Er wählt für `auto` und `edgetpu` zuerst `.venv-tpu`, für `cpu` direkt `.venv` und sonst den aufrufenden Interpreter. Unter PowerShell kann `.\scripts\birdcam_ctl.ps1` den Aufruf `python scripts/birdcam_ctl.py` ersetzen. Die folgenden Beispiele sind einzelne Aktionen.

```bash
python scripts/birdcam_ctl.py status
python scripts/birdcam_ctl.py start --source "media/sample.mp4"
python scripts/birdcam_ctl.py restart --device cpu --species-device cpu
python scripts/birdcam_ctl.py restart --pull
python scripts/birdcam_ctl.py stop
python scripts/birdcam_ctl.py install-startup --device auto
python scripts/birdcam_ctl.py remove-startup
```

- Der Dienst verwendet MJPEG. Bei abweichendem Port bei jeder Aktion dasselbe `--port` angeben. Gewünschte Kamera- und Geräteoptionen bei Neustart und Autostart erneut angeben. Zugangsdaten für private Kameras in der lokalen `.env` aufbewahren. Argumente können in der Prozessliste und im Autostart sichtbar sein.
- `start` wartet bis zu 15 Sekunden auf `/health.json`. Ein großer Erstdownload kann länger dauern. In diesem Fall später `status` prüfen. Der Controller zeigt bei Startfehlern die letzten 20 Logzeilen aus `data/birdcam_service.log`. Beim Start rotiert eine Datei über 5 MiB nach `.log.old`.
- Unter Windows suchen `stop` und `restart` per CIM auch ohne PID-Datei nach Python-Prozessen, die Birdcams `main.py` ausführen. Nach einer kurzen Frist zum regulären Beenden beendet der Controller verbliebene Treffer. Sobald die Prozesse beendet sind und der gewählte Port frei ist, wartet er drei Sekunden, damit `apex.sys` den PCIe-Zugriff freigeben kann. Bleibt der Port belegt, bricht der Neustart ab.
- Unter Linux und macOS prüft der Controller die PID aus `data/birdcam.pid` und die Kommandozeile dieser Installation. Manuell gestartete Kameras mit Strg+C beenden. `restart --pull` ruft auf allen Systemen vor dem Stoppen `git pull --ff-only` auf, sofern der Arbeitsbaum sauber ist.
- Der Windows-Autostart legt `CoralBirdcam.lnk` im persönlichen Autostartordner an und wartet nach der Anmeldung 20 Sekunden. Linux verwendet `~/.config/systemd/user/coral-birdcam.service`. Fehlt eine aktive Benutzersitzung, die Aktivierung nach der Anmeldung mit `systemctl --user daemon-reload` und `systemctl --user enable coral-birdcam.service` nachholen. `remove-startup` entfernt den automatischen Start. Ein laufender Dienst lässt sich separat mit `stop` beenden.

### Optionaler YouTube-Zugriff auf Windows, Linux und macOS

`python scripts/doctor.py` prüft lokal, ob yt-dlp Deno oder Node.js findet und ob Cookies konfiguriert sind. Erst `python scripts/doctor.py --probe-youtube` testet eine Livekamera online. Der Test löst die Medienadresse auf, ohne sie auszugeben.

1. Deno in Windows PowerShell mit `irm https://deno.land/install.ps1 | iex` installieren. Unter Linux und macOS `curl -fsSL https://deno.land/install.sh | sh` verwenden. Dienst und Doctor ergänzen `~/.deno/bin` im Suchpfad und übergeben den vollständigen Pfad mit `--js-runtimes deno:<Pfad>`. Fehlt Deno, verwendet Birdcam verfügbares Node.js.
2. In der yt-dlp-Umgebung (auf Windows in `.venv`) mit `pip install -U --pre "yt-dlp[default]"` die aktuelle Vorabversion samt JavaScript-Komponenten installieren.
3. Bei Bedarf eigene YouTube-Cookies im Netscape-Format als `data/cookies.txt` speichern. Birdcam verwendet die Datei automatisch, wenn sie nicht leer ist. Alternativ in `.env` entweder `YTDLP_COOKIES_FILE` oder `YTDLP_COOKIES_BROWSER=firefox` setzen. Bei `main.py` und `scripts/birdcam_ctl.py` haben `--cookies-file PFAD` bzw. `--cookies-from-browser firefox` Vorrang. Cookies wie Passwörter schützen und nur vertrauenswürdigen Nutzern Zugriff auf das Dashboard geben.

Bei einer YouTube-Anmeldeaufforderung stoppt Birdcam alle automatischen Verbindungsversuche. `/health.json` und `data/runtime_status.json` melden `paused_on_error`, `stream_error_kind: youtube_bot_block` und einen Hinweis. Erst **Resume** oder die Auswahl einer anderen Quelle startet die Wiedergabe erneut. Ohne Dashboard endet der Prozess bei einer Sperre.

## Betrieb

- `--source` akzeptiert Webcam-Index, Bild, Video, RTSP(S), YouTube, Twitch, HLS oder `synthetic`. Ohne Quelle startet die synthetische Kamera.
- `--output mjpeg` liefert die Live-Ansicht unter <http://127.0.0.1:8080/> und den Status unter `/health.json`. Nur diese Ansicht fragt Open-Meteo mit `--city` oder `CITY_NAME` ab. Für LAN/Tailscale explizit `--host 0.0.0.0` setzen. Beide Server haben keine eingebaute Anmeldung. Zugriff per Firewall begrenzen.
- Ein fehlgeschlagener Wechsel stellt die vorige Kamera wieder her. Eine Bot-Prüfung pausiert die gewählte Quelle.
- Für YouTube bevorzugt `yt-dlp` H.264 bis 720p und liefert die Metadaten beim Auflösen der Video-URL mit. Fehlt bei einem eigenen Link der Titel oder Kanal, fragt das Dashboard im Hintergrund YouTube oEmbed mit drei Sekunden Timeout ab.
- `YTDLP_BIN` kann direkt auf die ausführbare Datei zeigen. Ohne Vorgabe sucht Birdcam zuerst in der benachbarten `.venv`, dann in der aktiven Umgebung und im Suchpfad. Bei Fehlern protokolliert Birdcam den Pfad zum Programm, die JavaScript-Laufzeit, den Cookie-Status und die Fehlerart. Im MJPEG-Betrieb und bei Kameras mit Zugangsdaten bleiben native FFmpeg-Logs zum Schutz der Zugangsdaten aus.
- `--tile-mode auto` verarbeitet auf der EdgeTPU ab 960 Pixel Bildbreite zusätzlich zum Gesamtbild abwechselnd zwei diagonal gegenüberliegende Ausschnitte. Mit `2x2` ist das auch auf der CPU möglich, mit `off` bleibt es beim Gesamtbild. Ab `--confidence 0.28` erscheint sofort ein Rahmen, der nach dem letzten Treffer noch 0,65 Sekunden sichtbar bleibt.
- **Tiles 3×3 (Fine)** oder `--tile-mode 3x3` hilft bei weit entfernten Vögeln. Pro Bild verarbeitet Stufe 1 das Gesamtbild und drei versetzte Ausschnitte mit jeweils 42 % der Bildbreite und -höhe. Nach drei Bildern sind alle neun Felder abgedeckt. Die vier Durchläufe pro Bild erhöhen die Last. `auto` bleibt unverändert.
- `--class-mode birds` zeigt standardmäßig nur Vögel. `wildlife` ergänzt Bär, Katze, Hund, Pferd, Schaf, Rind, Elefant, Zebra und Giraffe. `all` (auch `--draw-all`) berücksichtigt alle COCO-Klassen außer Personen. Vögel erhalten grüne Rahmen und als einzige Klasse eine Artbestimmung. Andere Klassen erscheinen in Bernstein. Personen erhalten in keinem Modus ein Label oder einen Eintrag im Sichtungsprotokoll.
- `--output headless` aktualisiert `data/latest_annotated.jpg`. Für `window` ist OpenCV mit GUI nötig, für `youtube` FFmpeg und `YOUTUBE_STREAM_KEY`. Einstellungen aus `.env.example` bei Bedarf nach `.env` kopieren. Standardmäßig (`ENABLE_PRIVACY_BLUR=true`) werden erkannte Personen ab `--privacy-threshold 0.55` unabhängig von `--confidence` verpixelt.
- `--species-device auto` versucht zuerst das kompilierte Artmodell auf der EdgeTPU. Bei aktiver TPU-Vogelerkennung teilen sich beide Modelle den Coral und greifen abwechselnd darauf zu. Schlägt das Laden oder die Testinferenz fehl, wechselt die Artbestimmung zum CPU-Modell. Auch `edgetpu` erlaubt diesen Rückfall, `cpu` nutzt ausschließlich die CPU. `--species-model` und `--species-labels` überschreiben die Standarddateien. Ohne Artmodell oder mit `--no-species` bleibt die Vogelerkennung aktiv.
- Bereits das erste Ergebnis kann am Vogel erscheinen. Danach zählen bis zu fünf Vorhersagen. Hat sich die Track-ID inzwischen geändert, ordnet Birdcam das Ergebnis anhand der überlappenden Boxen zu. Ab `--species-threshold 0.30` (Standard) erscheint die Art, etwa `House Finch 30%`. Ab der halben Schwelle, begrenzt auf 10 bis 15 %, erscheint eine Vermutung wie `bird 95% | White-necked Jacobin? 26%`. Unten rechts zeigt `Last` die letzte Vorhersage ab der Vermutungsgrenze. Ein Kamerawechsel oder `Species Off` löscht diese Anzeige. Nur bestätigte Arten werden als Artbestimmung protokolliert.
- `data/runtime_status.json` enthält den letzten Betriebsstatus. `data/detections.jsonl` protokolliert Sichtungen ab zwei Treffern innerhalb einer aktiven Spur (auch mit Lücken) und spätere Artbestimmungen einmalig (10 MiB plus eine Sicherung). Für unsichere Erkennungen bleiben die letzten 200 JPEGs in `snapshots/` erhalten.

## Zählung für Citizen Science

**🌿 Sightings** zeigt pro Art die höchste Zahl gleichzeitig im selben Bild bestätigter Vögel (**Max Simultaneous**) und die Gesamtzahl bestätigter Spuren (**Total Visits**). Kurz nachgezeichnete Rahmen erhöhen den Höchstwert nicht. Spätere Artbestimmungen korrigieren die Zuordnung einer Spur. Ohne sichere Artbestimmung erscheint „Unclassified bird“. Die Konfidenz bezieht sich dann auf die Vogelerkennung.

Mit **Reset Count Window** zu Beginn einer Gartenbeobachtung ein neues Zeitfenster starten. Das Fenster läuft über Pausen und Kamerawechsel hinweg weiter. Ort und Wetter beziehen sich auf die aktuelle Kamera. Nach einem Standortwechsel oder einem Test mit **Built-in Test Source → Synthetic Test Stream (Offline)** vor der echten Zählung zurücksetzen. Das Sitzungsprotokoll und die normale CSV bleiben erhalten.

**↓ Summary CSV** lädt die Übersicht herunter. **Copy Checklist** kopiert die Höchstwerte. Arten und Zahlen selbst prüfen, besonders bei Fensterglas und schwachem Licht. Für die NABU-Aktionen den gleichzeitigen Höchstwert melden. Die Links zu Meldeportalen und regionalen NABU-Gruppen öffnen sich nur auf Klick. Die regionale Suche übermittelt dabei den angegebenen Ort an DuckDuckGo. Es erfolgt keine automatische Meldung.

Die lokale API liefert die Übersicht unter `GET /api/citizen-science` und `GET /api/citizen-science.csv`. `POST /api/citizen-science/reset` startet das Fenster für alle verbundenen Geräte neu.

## Live-Einstellungen und TPU-Monitor

Die Statuszeile mit Backend und TPU-Last öffnet per Klick oder Eingabetaste **System & Camera Telemetry**. Die drei Karten zeigen Kameraeingang, Erkennungszeiten und Speicherplatz. `stage1_ms` mittelt die Gesamtdauer der ersten Stufe über bis zu 60 Bilder. Speicherwerte werden alle fünf Sekunden aktualisiert. Die gleichen Messwerte stehen in `/health.json` und `data/runtime_status.json`.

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
