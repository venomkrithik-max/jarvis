import pytest

from jarvis.ingest.chunker import chunk_text


def test_short_text_is_single_chunk():
    assert chunk_text("Hello world.\n\nSecond para.", size=100, overlap=10) == [
        "Hello world.\n\nSecond para."
    ]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_chunks_respect_size_and_cover_all_words():
    paras = [f"Paragraph {i} " + "word " * 40 for i in range(20)]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    for i in range(20):
        assert any(f"Paragraph {i} " in c for c in chunks)


def test_overlap_carries_tail_into_next_chunk():
    text = "\n\n".join(f"Sentence number {i} is here." for i in range(30))
    chunks = chunk_text(text, size=120, overlap=40)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev[-15:] in nxt


def test_giant_unbroken_paragraph_is_hard_wrapped():
    text = "x" * 50 + " " + "y" * 2000
    chunks = chunk_text(text, size=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_deterministic():
    text = "\n\n".join(f"Para {i}. " + "lorem ipsum " * 30 for i in range(10))
    assert chunk_text(text, 250, 40) == chunk_text(text, 250, 40)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", size, overlap)


def test_sentence_split_keeps_rupee_abbreviation():
    from jarvis.text import split_sentences

    assert split_sentences("Fee is Rs. 500 per paper. Pay by 20 Nov.\nNext line") == [
        "Fee is Rs. 500 per paper.",
        "Pay by 20 Nov.",
        "Next line",
    ]
