# Bird Observation & Recognition with Google Coral TPU

Dieses Projekt ermöglicht die automatische Vogelbeobachtung und -erkennung mittels einer Dahua IP-Kamera (RTSP), einem YOLOv11-Modell und einem Google Coral USB TPU. Das verarbeitete Video wird live an YouTube gestreamt.

## Voraussetzungen

- **OS:** Ubuntu 22.04 LTS
- **Hardware:**
  - HP G5 (i5, 16GB RAM) oder vergleichbar
  - Dahua IP-Kamera (RTSP Stream)
  - Google Coral USB TPU
- **Software:**
  - Python 3.10+
  - FFmpeg

## Installation

### 1. Edge TPU Runtime & Treiber

Um den Coral USB TPU unter Ubuntu 22.04 zu nutzen, müssen der Edge TPU Stack und die Treiber installiert werden:

```bash
# Repo hinzufügen
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
sudo apt-get update

# Laufzeitumgebung installieren (Standard oder Maximum für höhere Performance)
sudo apt-get install libedgetpu1-std
# Optional: sudo apt-get install libedgetpu1-max

# Benutzer zur 'plugdev' Gruppe hinzufügen für USB-Zugriff
sudo usermod -aG plugdev $USER
```

*Hinweis: Nach der Installation den Rechner ggf. neu starten oder den USB TPU neu einstecken.*

### 2. FFmpeg & Python Abhängigkeiten

```bash
# FFmpeg installieren
sudo apt-get update && sudo apt-get install -y ffmpeg

# Virtuelle Umgebung erstellen
python3 -m venv .venv
source .venv/bin/activate

# Abhängigkeiten installieren
pip install -r requirements.txt
```

### 3. PyCoral Installation (Optional aber empfohlen)

Für die Nutzung des Edge TPU Delegaten ist oft `pycoral` hilfreich. Da dieses Paket oft spezifische Python-Versionen benötigt, kann es manuell installiert werden:

```bash
# Beispiel für Python 3.10
pip install --extra-index-url https://google-coral.github.io/py-repo/ pycoral~=2.0
```

## Konfiguration

1. Kopiere die `.env.example` zu `.env`:
   ```bash
   cp .env.example .env
   ```
2. Bearbeite die `.env` und trage deine Kamera-URL, den YouTube Stream Key und den Pfad zum Modell ein.

## Nutzung

Starte das Hauptskript:

```bash
python main.py
```

Das Skript führt folgende Schritte aus:
- Verbindet sich mit dem RTSP-Stream.
- Lädt das YOLOv11 TFLite-Modell auf den Coral TPU.
- Erkennt Vögel und zeichnet Bounding Boxes ein.
- Speichert Snapshots von Vögeln mit niedriger Konfidenz (< 50%) im Ordner `/snapshots`.
- **Privacy Blur:** Personen (Class-ID 0) werden automatisch verpixelt, um den Datenschutz zu gewährleisten.
- **Audio-Muxing:** Streamt optional das Audio der Kamera direkt zu YouTube.
- **Live-HUD:** Zeigt Wetter, Vogel-Statistiken und System-Metriken (FPS/Latenz) direkt im Stream an.
- **Hermes Agent:** Bereitet gesammelte Snapshots automatisch für das Re-Training vor (YOLO-Annotationen).
- Streamt das Ergebnis live zu YouTube via FFmpeg.

## Konfiguration (Erweitert)

In der `.env` können folgende neue Flags gesetzt werden:
- `ENABLE_AUDIO=true`: Aktiviert das Muxen des RTSP-Audios in den YouTube-Stream.
- `ENABLE_PRIVACY_BLUR=true`: Aktiviert die automatische Verpixelung von Personen.
- `ENABLE_HUD=true`: Aktiviert das Info-Overlay im Stream.
- `WEATHER_API_KEY`: Dein OpenWeatherMap API-Key (optional, sonst Mockup).
- `CITY_NAME`: Deine Stadt für die Wetteranzeige (Standard: Halle (Saale)).
- `PERSON_CLASS_ID=0`: Die COCO Class-ID für Personen (Standard: 0).

## Nutzung des Hermes Agenten

Hermes hilft dabei, das Modell kontinuierlich zu verbessern. Er scannt den `/snapshots` Ordner und erstellt Annotationsdateien:

```bash
python hermes_refiner.py
```

Dieser Befehl kann auch als Cron-Job (z.B. einmal täglich) eingerichtet werden.

## Projektstruktur

- `main.py`: Hauptlogik (Inferenz, Video-Handling, Streaming).
- `models/`: Verzeichnis für deine TFLite-Modelle (muss erstellt werden).
- `snapshots/`: Hier werden automatisch Bilder für das Training gesammelt.
- `.env`: Konfigurationsdatei (nicht im Repo).
