"""Dataset prep: a folder of .txt/.md -> train.bin / val.bin + tokenizer + meta."""

import json

import numpy as np
import pytest

from tinygpt.prepare import prepare
from tinygpt.tokenizer import ByteBPE


def make_corpus(root):
    (root / "sub").mkdir(parents=True)
    (root / ".obsidian").mkdir()
    (root / "a.md").write_text("# Alpha\n\nThe quick brown fox jumps over the lazy dog. " * 30)
    (root / "sub" / "b.txt").write_text("Pack my box with five dozen liquor jugs. " * 30)
    (root / ".obsidian" / "secret.md").write_text("SECRET SETTINGS " * 50)
    (root / ".hidden.txt").write_text("HIDDEN " * 50)
    (root / "image.png").write_bytes(b"\x89PNG not text")
    return root


def test_prepare_writes_bins_tokenizer_and_meta(tmp_path):
    src = make_corpus(tmp_path / "notes")
    out = tmp_path / "data"
    meta = prepare(src, out, vocab_size=300, val_fraction=0.1)
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    val = np.fromfile(out / "val.bin", dtype=np.uint16)
    assert meta == json.loads((out / "meta.json").read_text())
    assert meta["files"] == 2 and meta["vocab_size"] == 300 and meta["dtype"] == "uint16"
    assert (len(train), len(val)) == (meta["train_tokens"], meta["val_tokens"])
    assert len(val) > 0 and abs(len(val) / (len(train) + len(val)) - 0.1) < 0.02
    tok = ByteBPE.load(out / "tokenizer.json")
    text = tok.decode(np.concatenate([train, val]).tolist())
    assert "quick brown fox" in text and "liquor jugs" in text
    assert "SECRET" not in text and "HIDDEN" not in text  # hidden files and folders skipped
    assert int(np.concatenate([train, val]).max()) < 300


def test_documents_are_separated_by_end_of_text(tmp_path):
    src = make_corpus(tmp_path / "notes")
    prepare(src, tmp_path / "data", vocab_size=300)
    tok = ByteBPE.load(tmp_path / "data" / "tokenizer.json")
    ids = np.concatenate([np.fromfile(tmp_path / "data" / f, dtype=np.uint16)
                          for f in ("train.bin", "val.bin")])  # fmt: skip
    assert int((ids == tok.eot).sum()) == 2


def test_empty_folder_is_a_clear_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no .txt or .md"):
        prepare(tmp_path / "empty", tmp_path / "data", vocab_size=300)


def test_bad_val_fraction(tmp_path):
    src = make_corpus(tmp_path / "notes")
    with pytest.raises(ValueError, match="val_fraction"):
        prepare(src, tmp_path / "data", vocab_size=300, val_fraction=0.9)
