import socket

import httpx
import pytest

from jarvis.ingest import fetch
from jarvis.ingest.fetch import (
    FetchRefusedError,
    assert_public_url,
    build_client,
    check_peer,
    fetch_to_raw,
    is_public_address,
    robots_allows,
)
from jarvis.ingest.manifest import load_manifest

ROBOTS = "User-agent: *\nDisallow: /private/\n"
PUBLIC_IP = "93.184.216.34"


def resolver(table: dict[str, list[str]]):
    def resolve(host, port):
        if host not in table:
            raise socket.gaierror(f"no such host {host}")
        return table[host]

    return resolve


PUBLIC = resolver({"uni.example": [PUBLIC_IP]})


def transport(routes: dict[str, httpx.Response]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(str(request.url), httpx.Response(404, text="nope"))

    return httpx.MockTransport(handler)


def no_network(request):
    raise AssertionError(f"network must not be touched: {request.url}")


NO_NETWORK = httpx.MockTransport(no_network)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch, "MIN_DELAY_S", 0.0)


def robots_resp(text=ROBOTS):
    return httpx.Response(200, text=text, headers={"content-type": "text/plain"})


def pdf_resp(body=b"%PDF-1.4 fake"):
    return httpx.Response(200, content=body, headers={"content-type": "application/pdf"})


# ---- robots.txt + happy path ---------------------------------------------------------------


def test_robots_disallow_is_respected(tmp_path):
    t = transport({"https://uni.example/robots.txt": robots_resp()})
    with pytest.raises(FetchRefusedError, match="robots.txt"):
        fetch_to_raw("https://uni.example/private/doc.pdf", tmp_path, resolve=PUBLIC, transport=t)
    assert not any(tmp_path.iterdir())


def test_missing_robots_means_allowed_forbidden_means_not():
    with build_client(PUBLIC, transport({})) as client:
        assert robots_allows(client, "https://uni.example/anything")
    t = transport({"https://uni.example/robots.txt": httpx.Response(403)})
    with build_client(PUBLIC, t) as client:
        assert not robots_allows(client, "https://uni.example/anything")


def test_allowed_fetch_saves_file_and_manifest(tmp_path):
    t = transport(
        {
            "https://uni.example/robots.txt": robots_resp(),
            "https://uni.example/circulars/exam-fee.pdf": pdf_resp(),
        }
    )
    path = fetch_to_raw(
        "https://uni.example/circulars/exam-fee.pdf",
        tmp_path,
        doc_type="circular",
        title="Exam fee",
        resolve=PUBLIC,
        transport=t,
    )
    assert path == tmp_path / "uni.example" / "circulars-exam-fee.pdf"
    entry = load_manifest(tmp_path)["uni.example/circulars-exam-fee.pdf"]
    assert entry["url"] == "https://uni.example/circulars/exam-fee.pdf"
    assert entry["doc_type"] == "circular" and entry["title"] == "Exam fee"


def test_rejects_unknown_types_and_oversize(tmp_path, monkeypatch):
    t = transport(
        {
            "https://uni.example/robots.txt": robots_resp(),
            "https://uni.example/a.zip": httpx.Response(
                200, content=b"PK", headers={"content-type": "application/zip"}
            ),
            "https://uni.example/big.pdf": pdf_resp(b"x" * 100),
        }
    )
    with pytest.raises(FetchRefusedError, match="content type"):
        fetch_to_raw("https://uni.example/a.zip", tmp_path, resolve=PUBLIC, transport=t)
    monkeypatch.setattr(fetch, "MAX_BYTES", 50)
    with pytest.raises(FetchRefusedError, match="larger"):
        fetch_to_raw("https://uni.example/big.pdf", tmp_path, resolve=PUBLIC, transport=t)
    assert not (tmp_path / "uni.example").exists()


# ---- SSRF ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://uni.example/x",
        "http://127.0.0.1/x",
        "http://127.8.9.10/x",
        "http://localhost/x",
        "http://LOCALHOST./x",
        "http://api.localhost/x",
        "http://printer.local/x",
        "http://[::1]/x",
        "http://0.0.0.0/x",
        "http://10.0.0.5/x",
        "http://172.16.0.1/x",
        "http://192.168.1.1/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://[fe80::1]/x",
        "http://[fc00::1]/x",
        "http://100.64.0.1/x",
        "http://224.0.0.1/x",
        "http://[::ffff:127.0.0.1]/x",
        "http://[::ffff:169.254.169.254]/x",
        "http://user:pw@127.0.0.1/x",
    ],
)
def test_non_public_targets_refused_before_any_request(url, tmp_path):
    with pytest.raises(FetchRefusedError):
        fetch_to_raw(url, tmp_path, resolve=resolver({}), transport=NO_NETWORK)


@pytest.mark.parametrize("url", ["http://2130706433/x", "http://0x7f.1/x"])
def test_numeric_hostname_tricks_are_caught_after_real_dns(url, tmp_path):
    # These parse as hostnames, but the system resolver maps them to 127.0.0.1.
    with pytest.raises(FetchRefusedError, match="non-public"):
        fetch_to_raw(url, tmp_path, transport=NO_NETWORK)


def test_hostname_resolving_to_private_address_refused(tmp_path):
    evil = resolver({"evil.example": ["10.1.2.3"]})
    with pytest.raises(FetchRefusedError, match="non-public"):
        fetch_to_raw("https://evil.example/x.pdf", tmp_path, resolve=evil, transport=NO_NETWORK)


def test_any_private_record_poisons_the_host(tmp_path):
    mixed = resolver({"mixed.example": [PUBLIC_IP, "127.0.0.1"]})
    with pytest.raises(FetchRefusedError, match="non-public"):
        assert_public_url("https://mixed.example/", mixed)


def test_unresolvable_host_refused():
    with pytest.raises(FetchRefusedError, match="resolve"):
        assert_public_url("https://nx.example/", resolver({}))


def test_redirect_to_private_address_refused(tmp_path):
    t = transport(
        {
            "https://uni.example/robots.txt": robots_resp(),
            "https://uni.example/doc.pdf": httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            ),
        }
    )
    with pytest.raises(FetchRefusedError):
        fetch_to_raw("https://uni.example/doc.pdf", tmp_path, resolve=PUBLIC, transport=t)
    assert not (tmp_path / "uni.example").exists()


def test_robots_redirect_to_private_address_refused(tmp_path):
    t = transport(
        {
            "https://uni.example/robots.txt": httpx.Response(
                301, headers={"location": "http://127.0.0.1/robots.txt"}
            ),
        }
    )
    with pytest.raises(FetchRefusedError):
        fetch_to_raw("https://uni.example/doc.pdf", tmp_path, resolve=PUBLIC, transport=t)


class _Stream:
    def __init__(self, ip):
        self.ip = ip

    def get_extra_info(self, key):
        return (self.ip, 443) if key == "server_addr" else None


def test_peer_address_is_rechecked_after_connect():
    # Defends against DNS rebinding: the IP actually connected to must be public too.
    check_peer(httpx.Response(200, extensions={"network_stream": _Stream(PUBLIC_IP)}))
    with pytest.raises(FetchRefusedError, match="connected to non-public"):
        check_peer(httpx.Response(200, extensions={"network_stream": _Stream("10.0.0.7")}))


@pytest.mark.parametrize(
    ("addr", "public"),
    [
        (PUBLIC_IP, True),
        ("2606:4700::1111", True),
        ("127.0.0.1", False),
        ("::1", False),
        ("::ffff:10.0.0.1", False),
        ("2002:7f00:1::", False),
        ("fe80::1%en0", False),
        ("garbage", False),
    ],
)
def test_is_public_address(addr, public):
    assert is_public_address(addr) is public
