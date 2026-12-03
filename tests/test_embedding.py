from types import SimpleNamespace

import pytest

from pdf_ingestion.embedding import EmbeddingError, SentenceEncoder


def test_encoder_prevents_silent_truncation_and_propagates_model_failure():
    encoder = SentenceEncoder(max_tokens=8, overlap=2)
    calls = []

    def encode(texts, **kwargs):
        calls.append(texts)
        raise RuntimeError("model unavailable")

    encoder.model = SimpleNamespace(
        max_seq_length=10, tokenizer=lambda texts, **kwargs: {"length": [11]},
        encode=encode,
    )
    with pytest.raises(EmbeddingError, match="input limit"):
        encoder.encode(["overlong"])
    assert not calls
    encoder.model.tokenizer = lambda texts, **kwargs: {"length": [5]}
    with pytest.raises(EmbeddingError, match="inference failed"):
        encoder.encode(["short"])
    assert calls == [["short"]]
