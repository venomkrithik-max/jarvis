"""Byte-level BPE: lossless on any text, deterministic, saved/loaded exactly."""

import pytest

from tinygpt.tokenizer import ByteBPE

TEXT = (
    "The model trains on the CPU. The model samples on the CPU.\n"
    "Attention heads attend; the heads attend again. Café, naïve, 日本語, emoji 🙂.\n"
) * 20


def test_round_trip_any_text():
    tok = ByteBPE.train(TEXT, vocab_size=300)
    for s in [TEXT, "", "unseen words zxqv", "tabs\tand\nnewlines  ", "日本語🙂", "\x00\xff"]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_shorten_the_sequence_and_vocab_is_exact():
    tok = ByteBPE.train(TEXT, vocab_size=300)
    assert tok.vocab_size == 300
    assert len(tok.encode(TEXT)) < len(TEXT.encode("utf-8")) / 2
    assert max(tok.encode(TEXT)) < tok.vocab_size


def test_training_is_deterministic():
    a = ByteBPE.train(TEXT, vocab_size=280)
    b = ByteBPE.train(TEXT, vocab_size=280)
    assert a.merges == b.merges


def test_end_of_text_token_is_last_and_never_produced_by_encode():
    tok = ByteBPE.train(TEXT, vocab_size=300)
    assert tok.eot == tok.vocab_size - 1
    assert tok.eot not in tok.encode(TEXT + "<|endoftext|>")
    assert tok.decode([*tok.encode("a"), tok.eot, *tok.encode("b")]) == "ab"


def test_save_and_load(tmp_path):
    tok = ByteBPE.train(TEXT, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    again = ByteBPE.load(path)
    assert again.merges == tok.merges and again.encode(TEXT) == tok.encode(TEXT)
    assert ByteBPE.from_dict(tok.to_dict()).encode("CPU") == tok.encode("CPU")


@pytest.mark.parametrize("size", [100, 256, 257])
def test_vocab_too_small_is_rejected(size):
    with pytest.raises(ValueError, match="vocab_size"):
        ByteBPE.train(TEXT, vocab_size=size)


def test_small_corpus_stops_early_without_crashing():
    tok = ByteBPE.train("ab", vocab_size=1000)
    assert tok.vocab_size < 1000 and tok.decode(tok.encode("ab")) == "ab"
