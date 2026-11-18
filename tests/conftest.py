from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from jarvis.rag.embeddings import HashEmbedder
from jarvis.rag.store import VectorStore

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _no_real_keychain(request, monkeypatch):
    """Tests never read or write the real Keychain or see an exported key (live tests excepted)."""
    if request.node.get_closest_marker("live"):
        return
    from jarvis import keychain

    store = keychain.MemoryKeyStore()
    monkeypatch.setattr(keychain, "default_store", lambda: store)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[str], title: str = "") -> bytes:
    """Build a tiny valid text PDF (one Helvetica text block per page)."""
    n = len(pages)
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] "
        f"/Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        ops = " ".join(f"({_pdf_escape(line)}) Tj T*" for line in text.split("\n"))
        stream = f"BT /F1 11 Tf 72 720 Td 14 TL {ops} ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    info_num = None
    if title:
        objs.append(f"<< /Title ({_pdf_escape(title)}) >>".encode())
        info_num = len(objs)
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    info = f" /Info {info_num} 0 R" if info_num else ""
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R{info} >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    return out


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A writable copy of the fixture corpus plus a generated 2-page PDF."""
    dest = tmp_path / "raw"
    shutil.copytree(FIXTURES / "raw", dest)
    (dest / "sample_internship.pdf").write_bytes(
        build_pdf(
            [
                "SYNTHETIC TEST FIXTURE: Example Summer Research Internship\n"
                "Open to third year engineering students.",
                "Stipend: Rs 10,000 per month for eight weeks.\n"
                "Apply before 15 January 2027 through the research portal.",
            ],
            title="Example Summer Research Internship",
        )
    )
    return dest


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "chroma", HashEmbedder(), collection="test_docs")


# ---- step 2 fixtures -------------------------------------------------------------------------
import json  # noqa: E402
from datetime import datetime  # noqa: E402

from jarvis.clock import IST, FixedClock  # noqa: E402
from jarvis.ingest.pipeline import ingest_dir  # noqa: E402
from jarvis.llm.fake import FakeProvider  # noqa: E402
from jarvis.tools import create_tools  # noqa: E402

PROFILE = {
    "course": "BE",
    "branch": "AIML",
    "semester": 7,
    "cgpa": 7.5,
    "annual_family_income": 200000,
    "domicile_state": "StateX",
    "category": "CAT_A",
}


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(datetime(2026, 11, 15, 10, 0, tzinfo=IST))


@pytest.fixture
def profile_path(tmp_path: Path) -> Path:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(PROFILE))
    return path


@pytest.fixture
def indexed_store(raw_dir, store):
    ingest_dir(raw_dir, store)
    return store


@pytest.fixture
def make_tools(indexed_store, profile_path, tmp_path):
    def _make(clock, llm=None, profile=profile_path):
        return create_tools(
            indexed_store,
            clock,
            llm or FakeProvider(),
            profile_path=profile,
            reminders_path=tmp_path / "reminders.json",
            max_distance=None,  # hash embedder distances aren't calibrated
        )

    return _make


@pytest.fixture
def tools(make_tools, clock):
    return make_tools(clock)
