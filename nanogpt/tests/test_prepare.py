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


def all_ids(out):
    return np.concatenate([np.fromfile(out / f, dtype=np.uint16) for f in ("train.bin", "val.bin")])


def test_split_on_turns_a_literal_separator_into_end_of_text(tmp_path):
    # TinyStories-style: many stories in one file, separated by the literal "<|endoftext|>".
    src = tmp_path / "stories"
    src.mkdir()
    story = "Once upon a time there was a little dog. The dog was happy. "
    (src / "s.txt").write_text(
        "\n<|endoftext|>\n".join([story * 5, story * 4, "", story * 3]) + "\n<|endoftext|>\n"
    )
    meta = prepare(src, tmp_path / "data", vocab_size=300, split_on="<|endoftext|>")
    ids = all_ids(tmp_path / "data")
    tok = ByteBPE.load(tmp_path / "data" / "tokenizer.json")
    assert int((ids == tok.eot).sum()) == 3 and meta["documents"] == 3  # empty pieces dropped
    assert "endoftext" not in tok.decode(ids.tolist())  # never learned as text
    assert int(ids[-1]) == tok.eot


def test_without_split_on_each_file_is_one_document(tmp_path):
    meta = prepare(make_corpus(tmp_path / "notes"), tmp_path / "data", vocab_size=300)
    assert meta["documents"] == 2


def test_split_on_from_the_command_line(tmp_path):
    from tinygpt.prepare import main

    src = tmp_path / "s"
    src.mkdir()
    (src / "a.txt").write_text("one story here. " * 20 + "|SEP|" + "two story there. " * 20)
    assert main(["--input", str(src), "--out", str(tmp_path / "d"), "--vocab-size", "280",
                 "--split-on", "|SEP|"]) == 0  # fmt: skip
    assert json.loads((tmp_path / "d" / "meta.json").read_text())["documents"] == 2


def test_reusing_a_tokenizer_gives_the_same_tokens_as_the_one_it_came_from(tmp_path):
    import numpy as np

    from tinygpt.prepare import prepare

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text(
        "the cat sat on the mat. " * 40 + "<|endoftext|>" + "a dog ran. " * 40
    )
    first = prepare(src, tmp_path / "one", vocab_size=300, split_on="<|endoftext|>")
    again = prepare(src, tmp_path / "two", split_on="<|endoftext|>",
                    tokenizer=tmp_path / "one" / "tokenizer.json")  # fmt: skip
    assert first == again
    for split in ("train", "val"):
        a = np.fromfile(tmp_path / "one" / f"{split}.bin", dtype=np.uint16)
        b = np.fromfile(tmp_path / "two" / f"{split}.bin", dtype=np.uint16)
        assert np.array_equal(a, b)
