"""Polite single-URL fetcher: honours robots.txt, rate-limits per host, records provenance.

Manual downloads into data/raw/ are preferred. Use this only for sites whose robots.txt
*and* terms allow it (as of 2026-11-15, vtu.ac.in only disallows /wp-admin/).
"""

from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from jarvis.ingest.manifest import update_manifest

USER_AGENT = "JarvisStudentBot/0.1 (personal research; non-commercial)"
MAX_BYTES = 20 * 1024 * 1024
MIN_DELAY_S = 3.0
_EXT_BY_TYPE = {"application/pdf": ".pdf", "text/html": ".html", "text/plain": ".txt"}

_last_hit: dict[str, float] = {}


class FetchRefusedError(RuntimeError):
    pass


def robots_allows(client: httpx.Client, url: str, user_agent: str = USER_AGENT) -> bool:
    parts = urlparse(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    resp = client.get(robots_url)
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
    client: httpx.Client | None = None,
) -> Path:
    parts = urlparse(url)
    if parts.scheme not in ("http", "https"):
        raise FetchRefusedError(f"Only http(s) URLs are supported: {url}")
    owns_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=30
    )
    try:
        if not robots_allows(client, url):
            raise FetchRefusedError(f"robots.txt disallows {url}")
        wait = MIN_DELAY_S - (time.monotonic() - _last_hit.get(parts.netloc, -1e9))
        if wait > 0:
            time.sleep(wait)
        resp = client.get(url)
        _last_hit[parts.netloc] = time.monotonic()
        resp.raise_for_status()
        if len(resp.content) > MAX_BYTES:
            raise FetchRefusedError(f"{url} is larger than {MAX_BYTES} bytes")
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        ext = _EXT_BY_TYPE.get(ctype)
        if ext is None:
            raise FetchRefusedError(f"Unsupported content type {ctype!r} for {url}")
    finally:
        if owns_client:
            client.close()

    rel = f"{parts.netloc}/{_slug(url)}{ext}"
    dest = raw_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    entry = {"url": url, "doc_type": doc_type, "retrieved": dt.date.today().isoformat()}
    if title:
        entry["title"] = title
    update_manifest(raw_dir, rel, entry)
    return dest
