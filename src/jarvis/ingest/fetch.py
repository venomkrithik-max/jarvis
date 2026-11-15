"""Polite single-URL fetcher: SSRF-guarded, honours robots.txt, rate-limits, records provenance.

Manual downloads into data/raw/ are preferred. Use this only for sites whose robots.txt
*and* terms allow it (as of 2026-11-15, vtu.ac.in only disallows /wp-admin/).

SSRF defences, applied to the first request, every redirect hop and robots.txt:
1. only http(s); localhost-style names refused;
2. IP literals and *every* DNS answer must be globally routable (no loopback, private,
   link-local/metadata, CGNAT, multicast, reserved; IPv4-mapped/6to4 IPv6 unwrapped);
3. after connecting, the peer address actually used is re-checked (DNS-rebinding defence).
Proxies from the environment are ignored so the checks apply to the real destination.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import re
import socket
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from jarvis.ingest.manifest import update_manifest

USER_AGENT = "JarvisStudentBot/0.1 (personal research; non-commercial)"
MAX_BYTES = 20 * 1024 * 1024
MIN_DELAY_S = 3.0
_EXT_BY_TYPE = {"application/pdf": ".pdf", "text/html": ".html", "text/plain": ".txt"}
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa", ".intranet")

Resolver = Callable[[str, int], list[str]]
_last_hit: dict[str, float] = {}


class FetchRefusedError(RuntimeError):
    pass


def system_resolve(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    return sorted({str(info[4][0]) for info in infos})


def is_public_address(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])  # drop IPv6 zone id
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip.sixtofour:
            ip = ip.sixtofour
        elif ip.teredo:
            return False
    return ip.is_global and not ip.is_multicast


def assert_public_url(url: str, resolve: Resolver = system_resolve) -> None:
    try:
        u = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise FetchRefusedError(f"Invalid URL {url!r}: {exc}") from exc
    if u.scheme not in ("http", "https"):
        raise FetchRefusedError(f"Only http(s) URLs are supported: {url}")
    host = (u.host or "").rstrip(".").lower()
    if not host:
        raise FetchRefusedError(f"URL has no host: {url}")
    if host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
        raise FetchRefusedError(f"Refusing local hostname {host!r}")
    try:
        ipaddress.ip_address(host)
        addrs = [host]
    except ValueError:
        try:
            addrs = resolve(host, u.port or (443 if u.scheme == "https" else 80))
        except OSError as exc:
            raise FetchRefusedError(f"Could not resolve {host!r}: {exc}") from exc
    if not addrs:
        raise FetchRefusedError(f"Could not resolve {host!r}: no addresses")
    if bad := [a for a in addrs if not is_public_address(a)]:
        raise FetchRefusedError(f"{host!r} resolves to non-public address {bad[0]}")


def check_peer(response: httpx.Response) -> None:
    stream = response.extensions.get("network_stream")
    if stream is None:  # e.g. mock transports in tests
        return
    try:
        addr = stream.get_extra_info("server_addr")
    except OSError as exc:  # can't tell where we connected: fail closed
        response.close()
        raise FetchRefusedError(f"could not verify peer address: {exc}") from exc
    if addr and not is_public_address(str(addr[0])):
        response.close()
        raise FetchRefusedError(f"connected to non-public address {addr[0]}")


def build_client(
    resolve: Resolver = system_resolve, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        max_redirects=5,
        timeout=30,
        trust_env=False,
        transport=transport,
        event_hooks={
            "request": [lambda req: assert_public_url(str(req.url), resolve)],
            "response": [check_peer],
        },
    )


def robots_allows(client: httpx.Client, url: str, user_agent: str = USER_AGENT) -> bool:
    parts = urlparse(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    try:
        resp = client.get(robots_url)
    except httpx.TransportError:
        return False  # can't read the rules: stay out
    if resp.status_code in (401, 403):
        return False  # conservative: treat an access-controlled robots.txt as "keep out"
    if resp.status_code >= 400 or "text/plain" not in resp.headers.get("content-type", ""):
        return True  # no robots.txt (or an HTML error page) => no stated restrictions
    parser = RobotFileParser()
    parser.parse(resp.text.splitlines())
    return parser.can_fetch(user_agent, url)


def _slug(url: str) -> str:
    path = urlparse(url).path.strip("/") or "index"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", path.rsplit(".", 1)[0] if "." in path[-6:] else path)
    return stem.strip("-")[:120] or "index"


def fetch_to_raw(
    url: str,
    raw_dir: Path,
    doc_type: str = "other",
    title: str = "",
    *,
    resolve: Resolver = system_resolve,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    assert_public_url(url, resolve)  # fail fast with a clear message
    netloc = urlparse(url).netloc
    with build_client(resolve, transport) as client:
        if not robots_allows(client, url):
            raise FetchRefusedError(f"robots.txt disallows {url}")
        wait = MIN_DELAY_S - (time.monotonic() - _last_hit.get(netloc, -1e9))
        if wait > 0:
            time.sleep(wait)
        with client.stream("GET", url) as resp:
            _last_hit[netloc] = time.monotonic()
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            ext = _EXT_BY_TYPE.get(ctype)
            if ext is None:
                raise FetchRefusedError(f"Unsupported content type {ctype!r} for {url}")
            if int(resp.headers.get("content-length") or 0) > MAX_BYTES:
                raise FetchRefusedError(f"{url} is larger than {MAX_BYTES} bytes")
            body = bytearray()
            for chunk in resp.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise FetchRefusedError(f"{url} is larger than {MAX_BYTES} bytes")

    rel = f"{netloc}/{_slug(url)}{ext}"
    dest = raw_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(bytes(body))
    entry = {"url": url, "doc_type": doc_type, "retrieved": dt.date.today().isoformat()}
    if title:
        entry["title"] = title
    update_manifest(raw_dir, rel, entry)
    return dest
