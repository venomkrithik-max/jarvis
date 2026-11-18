"""The smoke run: synthetic corpus -> prepare -> train -> sample, end to end, on CPU."""

from tinygpt.smoke import run_smoke, write_corpus


def test_corpus_is_synthetic_and_deterministic(tmp_path):
    write_corpus(tmp_path / "a", n_lines=50)
    write_corpus(tmp_path / "b", n_lines=50)
    a = (tmp_path / "a" / "corpus.txt").read_text()
    assert a == (tmp_path / "b" / "corpus.txt").read_text()
    assert len(a.splitlines()) == 50


def test_smoke_run_end_to_end(tmp_path):
    report = run_smoke(tmp_path, max_iters=60)
    assert report["final_val_loss"] < report["initial_val_loss"] - 0.5
    assert report["device"] == "cpu" and report["params"] < 1e6
    assert isinstance(report["sample"], str) and report["sample"]
    assert (tmp_path / "out" / "ckpt.pt").exists()
