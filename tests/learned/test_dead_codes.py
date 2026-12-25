"""The dead-code reset of the `vqvae` quantizer: asked with the keyword the library supports, and seen to act."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from teselado.learned.nets import Quantizer  # noqa: E402

CODES = 16


def _trained(seed: int = 0):
    torch.manual_seed(seed)
    q = Quantizer("vqvae", dim=4, codebook_size=CODES)
    q.train()
    x = torch.randn(4, 4, 8, 8, generator=torch.Generator().manual_seed(seed))
    q(x)  # the first call places the codes by k-means
    return q, x


def test_a_code_is_dead_below_two_of_the_mean_cluster_size_over_the_codebook():
    q, _ = _trained()
    book = q.q._codebook
    assert book.dead_code_threshold_ratio == 2 / CODES
    assert book.reset_cluster_size_ratio == 2 / CODES


def test_a_dead_code_is_replaced_by_a_value_of_the_batch():
    q, x = _trained()
    book = q.q._codebook
    far = torch.full((4,), 1e3)
    with torch.no_grad():
        book.embed[0, 3] = far
        book.embed_avg[0, 3] = 0.0
        book.cluster_size[0, 3] = 0.0
    q(x)
    vectors = x.movedim(1, -1).reshape(-1, 4)
    assert float(torch.cdist(book.embed[0, 3][None], vectors).min()) < 1e-6


def test_the_library_does_not_call_the_keyword_deprecated(monkeypatch):
    import vector_quantize_pytorch.vector_quantize_pytorch as library

    seen = []

    monkeypatch.setattr(library.logger, "warning", lambda message, *a, **k: seen.append(str(message)))
    Quantizer("vqvae", dim=4, codebook_size=CODES)
    assert not [m for m in seen if "deprecated" in m]
