import math

import pytest

from jarvis.rag.embeddings import HashEmbedder


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_is_normalized_and_lexical():
    e = HashEmbedder()
    a, b, c = e.embed_documents(["exam fee deadline", "deadline for exam fee", "cricket match"])
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-6)
    assert _cos(a, b) > _cos(a, c)


@pytest.mark.slow
def test_minilm_runs_on_cpu_and_is_semantic():
    from jarvis.rag.embeddings import MiniLMEmbedder

    e = MiniLMEmbedder()
    q = e.embed_query("When is the last date to apply for the scholarship?")
    near, far = e.embed_documents(
        [
            "Applications for the scholarship close on 31 December.",
            "The cricket team won the inter-college tournament.",
        ]
    )
    assert len(q) == 384
    assert _cos(q, near) > _cos(q, far)
