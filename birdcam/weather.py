from __future__ import annotations

import threading

import requests


def wmo_label(code: int) -> str:
    for codes, name in (
        ((0,), "Clear"),
        ((1, 2), "Partly Cloudy"),
        ((3,), "Overcast"),
        ((45, 48), "Fog"),
        ((51, 53, 55, 56, 57), "Drizzle"),
        ((61, 63, 65, 66, 67), "Rain"),
        ((71, 73, 75, 77, 85, 86), "Snow"),
        ((80, 81, 82), "Showers"),
        ((95, 96, 99), "Thunderstorm"),
    ):
        if code in codes:
            return name
    return "Unknown"


def _fetch(url, **params):
    response = requests.get(url, params=params, timeout=3)
    response.raise_for_status()
    return response.json()


class Weather:
    def __init__(self, city: str):
        self.city = city
        self.coords = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._text = f"{city}: weather unavailable"
        self.thread = threading.Thread(target=self._run, daemon=True)

    @property
    def text(self):
        with self.lock:
            return self._text

    def refresh(self):
        if self.coords is None:
            location = _fetch(
                "https://geocoding-api.open-meteo.com/v1/search", name=self.city, count=1, format="json"
            )["results"][0]
            self.coords = (location["latitude"], location["longitude"])
        current = _fetch(
            "https://api.open-meteo.com/v1/forecast",
            latitude=self.coords[0],
            longitude=self.coords[1],
            current="temperature_2m,weather_code",
            timezone="auto",
        )["current"]
        with self.lock:
            self._text = f"{self.city}: {current['temperature_2m']}°C, {wmo_label(current['weather_code'])}"

    def _run(self):
        retry = 15
        while not self.stop_event.is_set():
            try:
                self.refresh()
                delay, retry = 900, 15
            except (requests.RequestException, LookupError, TypeError, ValueError):
                with self.lock:
                    self._text = f"{self.city}: weather unavailable"
                delay, retry = retry, min(900, retry * 2)
            self.stop_event.wait(delay)

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=0.2)
