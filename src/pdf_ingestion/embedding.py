"""Lazy batched embeddings using the encoder's own tokenizer."""
from functools import cached_property

from .chunking import TokenizerChunker


class EmbeddingError(RuntimeError):
    pass


class SentenceEncoder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L12-v2",
                 max_tokens=126, overlap=20, batch_size=32):
        if max_tokens < 1 or not 0 <= overlap < max_tokens or batch_size < 1:
            raise ValueError("Invalid embedding chunk or batch configuration")
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.batch_size = batch_size
        self.signature = f"{model_name}:content={max_tokens}:overlap={overlap}:pdf-v1"

    @cached_property
    def model(self):
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer(self.model_name)
        except Exception as exc:
            raise EmbeddingError("Embedding model could not be loaded. Check its name, local cache and network access.") from exc

    @cached_property
    def chunker(self):
        tokenizer = self.model.tokenizer
        allowance = tokenizer.num_special_tokens_to_add(pair=False)
        if self.max_tokens + allowance > self.model.max_seq_length:
            raise EmbeddingError("Chunk token budget exceeds the embedding model's input limit.")
        return TokenizerChunker(tokenizer, self.max_tokens, self.overlap)

    def split_text(self, text):
        return self.chunker.split_text(text)

    def encode(self, texts):
        if not texts:
            return []
        try:
            lengths = self.model.tokenizer(texts, truncation=False, return_length=True)["length"]
            if max(lengths) > self.model.max_seq_length:
                raise EmbeddingError("A passage exceeds the embedding input limit.")
            return self.model.encode(texts, batch_size=self.batch_size,
                                     normalize_embeddings=True, show_progress_bar=False).tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Embedding inference failed. The previously indexed document was retained.") from exc
