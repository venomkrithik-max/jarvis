from jarvis.ingest.pipeline import ingest_dir


def test_ingest_indexes_all_sources_with_metadata(raw_dir, store):
    stats = ingest_dir(raw_dir, store, chunk_size=300, chunk_overlap=50)
    assert sorted(stats.added) == [
        "sample_circular.txt",
        "sample_internship.pdf",
        "sample_scholarship.html",
    ]
    assert not stats.failed
    assert store.count() == stats.chunks_written > 0

    hits = store.query("examination fee late fine", k=1)
    meta = hits[0].metadata
    assert meta["source"] == "sample_circular.txt"
    assert meta["doc_type"] == "circular"  # from manifest
    assert meta["url"] == "https://example.org/circulars/exam-fee"


def test_reingest_is_idempotent(raw_dir, store):
    first = ingest_dir(raw_dir, store)
    count = store.count()
    second = ingest_dir(raw_dir, store)
    assert second.added == second.updated == []
    assert len(second.unchanged) == len(first.added)
    assert store.count() == count


def test_changed_file_replaces_its_chunks(raw_dir, store):
    ingest_dir(raw_dir, store)
    f = raw_dir / "sample_circular.txt"
    f.write_text("Revised circular.\n\nThe deadline is now 5 December 2026.")
    stats = ingest_dir(raw_dir, store)
    assert stats.updated == ["sample_circular.txt"]
    texts = [h.text for h in store.query("examination fee deadline", k=10)]
    assert not any("20 November 2026" in t for t in texts)
    assert any("5 December 2026" in t for t in texts)


def test_deleted_file_is_pruned(raw_dir, store):
    ingest_dir(raw_dir, store)
    (raw_dir / "sample_internship.pdf").unlink()
    stats = ingest_dir(raw_dir, store)
    assert stats.removed == ["sample_internship.pdf"]
    assert "sample_internship.pdf" not in store.source_hashes()


def test_bad_file_does_not_abort_run(raw_dir, store):
    (raw_dir / "broken.pdf").write_bytes(b"not a pdf at all")
    stats = ingest_dir(raw_dir, store)
    assert "broken.pdf" in stats.failed
    assert len(stats.added) == 3
