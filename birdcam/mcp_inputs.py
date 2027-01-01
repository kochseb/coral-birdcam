"""Constrain untrusted MCP inputs before handing data to media decoders."""

from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
import urllib3

from .sources import _IMAGE_EXTENSIONS, _YTDLP_HOSTS, VideoSource, resolve_stream_url

MAX_IMAGE_BYTES = 15 * 1024**2


def local_file(source: str, image: bool) -> Path:
    root = Path(os.getenv("MCP_ALLOWED_ROOT") or ".").resolve()
    if ".." in PureWindowsPath(source).parts or source.startswith(("//", "\\\\")):
        raise ValueError("Invalid local path")
    path = (root / source).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("File must be inside the allowed directory")
    if image and (
        Path(source).suffix.lower() not in _IMAGE_EXTENSIONS
        or path.suffix.lower() not in _IMAGE_EXTENSIONS
        or path.stat().st_size > MAX_IMAGE_BYTES
    ):
        raise ValueError("Expected an image up to 15 MB")
    return path


def scheme(source: str) -> str:
    if source != source.strip() or any(ord(c) < 32 for c in source):
        raise ValueError("Invalid source")
    if os.name == "nt" and Path(source).drive and not source.startswith("\\\\"):
        return ""
    parsed = urlsplit(source)
    if parsed.scheme and (
        parsed.scheme not in {"http", "https", "rtsp", "rtsps"} or not parsed.hostname or "\\" in source
    ):
        raise ValueError("Invalid source URL")
    return parsed.scheme


def private_allowed():
    return os.getenv("MCP_ALLOW_PRIVATE_URLS", "false").lower() == "true"


def http_address(source: str):
    parsed = urlsplit(source)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        hosts = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except OSError:
        raise ValueError("Could not resolve HTTP host") from None
    for host in hosts:
        address = ipaddress.ip_address(host[4][0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        if not private_allowed() and (not address.is_global or address.is_multicast):
            raise ValueError("Private HTTP targets are disabled")
    return hosts[0][4][0], port


def fetch(source: str):
    # Connect to the checked address, retaining TLS verification and HTTP Host.
    address, port = http_address(source)
    parsed = urlsplit(source)
    headers = {"Host": parsed.netloc.rsplit("@", 1)[-1]}
    if parsed.username is not None:
        auth = unquote(parsed.username) + ":" + unquote(parsed.password or "")
        headers.update(urllib3.make_headers(basic_auth=auth))
    if parsed.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            address,
            port,
            server_hostname=parsed.hostname,
            assert_hostname=parsed.hostname,
            cert_reqs="CERT_REQUIRED",
        )
    else:
        pool = urllib3.HTTPConnectionPool(address, port)
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    try:
        response = pool.urlopen(
            "GET", target, headers=headers, redirect=False, retries=False, preload_content=False, timeout=15
        )
    except (OSError, urllib3.exceptions.HTTPError):
        raise ValueError("HTTP fetch failed") from None
    if not 200 <= response.status < 300:
        response.close()
        raise ValueError("Expected a direct HTTP media URL")
    return response


def load_image(source: str) -> np.ndarray:
    protocol = scheme(source)
    if protocol in ("rtsp", "rtsps"):
        stream = VideoSource(source)
        try:
            frame = stream.get_frame()
        finally:
            stream.release()
    else:
        handle = fetch(source) if protocol else local_file(source, True).open("rb")
        with handle:
            data = handle.read(MAX_IMAGE_BYTES + 1)
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ValueError("Expected an image up to 15 MB")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    return frame


class HTTPVideo:
    """Feed pinned HTTP bytes to FFmpeg without enabling nested network/file URLs."""

    def __init__(self, source):
        self.response = fetch(source)
        try:
            import av

            self.container = av.open(self.response, options={"protocol_whitelist": "pipe"})
            self.frames = self.container.decode(video=0)
        except (ImportError, OSError, RuntimeError, ValueError, urllib3.exceptions.HTTPError):
            self.response.close()
            raise ValueError("Cannot open direct HTTP video") from None

    def get_frame(self):
        frame = next(self.frames, None)
        return frame.to_ndarray(format="bgr24") if frame is not None else None

    def release(self):
        self.container.close()
        self.response.close()


def open_stream(source: str):
    protocol = scheme(source)
    if protocol in ("http", "https") and not private_allowed():
        if urlsplit(source).hostname in _YTDLP_HOSTS:
            http_address(source)
            source = resolve_stream_url(source)
            if scheme(source) not in ("http", "https"):
                raise ValueError("Expected HTTP media")
        return HTTPVideo(source)
    if not protocol and not source.isdigit() and source != "synthetic":
        path = local_file(source, False)
        if path.suffix.lower() not in _IMAGE_EXTENSIONS | {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            raise ValueError("Expected a local media file")
        source = str(path)
    return VideoSource(source)
