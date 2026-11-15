import httpx
import pytest

from jarvis.ingest import fetch
from jarvis.ingest.fetch import FetchRefusedError, fetch_to_raw, robots_allows
from jarvis.ingest.manifest import load_manifest

ROBOTS = "User-agent: *\nDisallow: /private/\n"


def make_client(routes: dict[str, httpx.Response]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(str(request.url), httpx.Response(404, text="nope"))

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch, "MIN_DELAY_S", 0.0)


def robots_resp(text=ROBOTS):
    return httpx.Response(200, text=text, headers={"content-type": "text/plain"})


def test_robots_disallow_is_respected(tmp_path):
    client = make_client({"https://uni.example/robots.txt": robots_resp()})
    with pytest.raises(FetchRefusedError, match="robots.txt"):
        fetch_to_raw("https://uni.example/private/doc.pdf", tmp_path, client=client)
    assert not any(tmp_path.iterdir())


def test_missing_robots_means_allowed():
    client = make_client({})
    assert robots_allows(client, "https://uni.example/anything")


def test_forbidden_robots_means_disallowed():
    client = make_client({"https://uni.example/robots.txt": httpx.Response(403)})
    assert not robots_allows(client, "https://uni.example/anything")


def test_allowed_fetch_saves_file_and_manifest(tmp_path):
    client = make_client(
        {
            "https://uni.example/robots.txt": robots_resp(),
            "https://uni.example/circulars/exam-fee.pdf": httpx.Response(
                200, content=b"%PDF-1.4 fake", headers={"content-type": "application/pdf"}
            ),
        }
    )
    path = fetch_to_raw(
        "https://uni.example/circulars/exam-fee.pdf",
        tmp_path,
        doc_type="circular",
        title="Exam fee",
        client=client,
    )
    assert path == tmp_path / "uni.example" / "circulars-exam-fee.pdf"
    entry = load_manifest(tmp_path)["uni.example/circulars-exam-fee.pdf"]
    assert entry["url"] == "https://uni.example/circulars/exam-fee.pdf"
    assert entry["doc_type"] == "circular" and entry["title"] == "Exam fee"


def test_rejects_non_http_and_unknown_types(tmp_path):
    with pytest.raises(FetchRefusedError):
        fetch_to_raw("file:///etc/passwd", tmp_path)
    client = make_client(
        {
            "https://uni.example/robots.txt": robots_resp(),
            "https://uni.example/a.zip": httpx.Response(
                200, content=b"PK", headers={"content-type": "application/zip"}
            ),
        }
    )
    with pytest.raises(FetchRefusedError, match="content type"):
        fetch_to_raw("https://uni.example/a.zip", tmp_path, client=client)
