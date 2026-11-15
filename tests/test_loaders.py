from jarvis.ingest.loaders import load_file
from jarvis.ingest.manifest import load_manifest, update_manifest


def test_html_strips_noise_and_keeps_tables(raw_dir):
    [doc] = load_file(raw_dir / "sample_scholarship.html")
    assert doc.metadata["title"].startswith("Example Merit Scholarship")
    assert doc.metadata["url"] == "https://example.org/scholarships/merit-2026"
    assert "tracking" not in doc.text  # <script> removed
    assert "Login" not in doc.text  # <nav> removed
    assert "Copyright" not in doc.text  # <footer> removed
    assert "Annual family income | Below Rs 2,50,000" in doc.text
    assert "31 December 2026" in doc.text


def test_pdf_one_document_per_page(raw_dir):
    docs = load_file(raw_dir / "sample_internship.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert docs[0].metadata["title"] == "Example Summer Research Internship"
    assert "15 January 2027" in docs[1].text


def test_text_title_from_first_line(raw_dir):
    [doc] = load_file(raw_dir / "sample_circular.txt")
    assert doc.metadata["title"].startswith("SAMPLE CIRCULAR")
    assert "20 November 2026" in doc.text


def test_manifest_roundtrip(tmp_path):
    assert load_manifest(tmp_path) == {}
    update_manifest(tmp_path, "a/b.pdf", {"url": "https://x.org/b.pdf", "doc_type": "circular"})
    assert load_manifest(tmp_path)["a/b.pdf"]["doc_type"] == "circular"
