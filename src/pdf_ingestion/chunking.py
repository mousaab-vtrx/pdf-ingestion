from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

_CHARS_PER_TOKEN = 3.0

def _snap_overlap_to_sentence(text: str, raw_overlap_chars: int) -> int:
    """Return a character overlap size snapped to the nearest sentence boundary.

    Walks backward from *raw_overlap_chars* to find the closest sentence-ending
    punctuation (.  !  ?) so the overlap window begins at a sentence start rather
    than mid-sentence.  Falls back to *raw_overlap_chars* if no sentence boundary
    is found within the window.
    """
    if raw_overlap_chars <= 0 or raw_overlap_chars >= len(text):
        return raw_overlap_chars
    window = text[-raw_overlap_chars:]
    # Find the last sentence terminator inside the overlap window.
    best = -1
    for i, ch in enumerate(window):
        if ch in ".!?":
            best = i
    if best == -1:
        return raw_overlap_chars
    # +1 to include the punctuation character itself; the next chunk then
    # starts at the first word of the new sentence.
    return raw_overlap_chars - (best + 1)


def recursive_chunk_text(
    text: str,
    *,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text recursively using a character-budget, heading-preserving strategy.

    ``chunk_size`` and ``chunk_overlap`` are interpreted as *token equivalents*
    using a conservative 3.0 chars/token ratio.  This avoids the whitespace-split
    token counter that underestimated real BPE token counts by 2–4× for medical
    and compound-word-heavy text, causing chunks to silently exceed the LLM's
    context budget.

    Overlap is snapped to the nearest sentence boundary so that each chunk
    begins at a sentence start rather than mid-sentence, improving embedding
    coherence and reducing padding waste.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    # Convert token budget to character budget.
    char_size = int(chunk_size * _CHARS_PER_TOKEN)
    raw_overlap = int(min(chunk_overlap, max(0, chunk_size - 1)) * _CHARS_PER_TOKEN)
    # Snap overlap to the nearest sentence boundary for cleaner chunk starts.
    char_overlap = _snap_overlap_to_sentence(cleaned_text, raw_overlap)

    separators = [
        # Chapter/Part headings — match the preceding newline so the heading
        # starts the new chunk.  Using \n explicitly (rather than (?m)^) avoids
        # the "global flags not at start of expression" error that Python's re
        # raises when LangChain joins all separators into one compound regex
        # with | and the inline flag ends up mid-expression.
        r"\n(?:Chapter|CHAPTER|Part|PART)\s+\S[^\n]*\n",
        # Numbered or titled section headings
        r"\n(?:Section|SECTION|Subsection|SUBSECTION)\s+\S[^\n]*\n",
        # Markdown headings
        r"\n\s*#{1,6}\s+[^\n]+\n",
        # Blank-line paragraph boundaries (two or more consecutive newlines)
        r"\n{2,}",
        # Sentence boundaries — split after terminal punctuation followed by
        # whitespace.  Lookbehind keeps the punctuation on the preceding chunk.
        r"(?<=[.!?])\s+",
        # Single newline — last resort before character-level split
        r"\n",
        r"\s+",
        "",
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=char_size,
        chunk_overlap=char_overlap,
        length_function=len,      # character count — accurate and fast
        separators=separators,
        is_separator_regex=True,
    )
    return [chunk for chunk in splitter.split_text(cleaned_text) if chunk.strip()]

class CharacterChunker:
    """Recursive chunks with a character limit for model-independent extraction."""

    def __init__(self, chunk_size: int = 1800, overlap: int = 300):
        if chunk_size < 3 or not 0 <= overlap < chunk_size:
            raise ValueError("Require chunk_size >= 3 and 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split_text(self, text: str) -> list[str]:
        return recursive_chunk_text(text, chunk_size=self.chunk_size / 3,
                                    chunk_overlap=self.overlap / 3)


class TokenizerChunker:
    """Original-text windows measured with the consumer's tokenizer."""

    def __init__(self, tokenizer, max_tokens: int = 126, overlap: int = 20):
        if max_tokens < 1 or not 0 <= overlap < max_tokens:
            raise ValueError("Require max_tokens >= 1 and 0 <= overlap < max_tokens")
        native_limit = getattr(tokenizer, "model_max_length", None)
        special = tokenizer.num_special_tokens_to_add(pair=False)
        if native_limit and max_tokens + special > native_limit:
            raise ValueError("Chunk budget exceeds the tokenizer's model limit")
        self.tokenizer = tokenizer
        self.chunk_tokens = max_tokens
        self.chunk_overlap = overlap

    def split_text(self, text: str, *, sentence_aligned: bool = True) -> list[str]:
        """Token-bounded original-text windows; KB preserves sentence units.

        Long-message pooling uses sliding windows without sentence fragmentation.
        KB indexes individual sentence units (or bounded windows for long ones),
        so an unrelated preceding paragraph cannot hide a short tail disclosure.
        """
        if not text or not text.strip():
            return []
        if sentence_aligned:
            import re
            sentences = re.split(r'(?<=[.!?])\s+|\n{2,}', text)
            pieces = [piece for sentence in sentences if sentence.strip()
                      for piece in self.split_text(sentence, sentence_aligned=False)]
            merged = []
            pending = ''
            for piece in pieces:
                combined = (pending + ' ' + piece).strip()
                if pending and len(self.tokenizer.encode(combined, add_special_tokens=False, verbose=False)) > self.chunk_tokens:
                    merged.append(pending)
                    pending = piece
                else:
                    pending = combined
                # The existing PDF readability gate requires 100 characters.
                # Keep short sentence units together without changing that gate.
                if len(pending) >= 100:
                    merged.append(pending)
                    pending = ''
            if pending:
                if merged:
                    combined = merged[-1] + ' ' + pending
                    if len(self.tokenizer.encode(combined, add_special_tokens=False, verbose=False)) <= self.chunk_tokens:
                        merged[-1] = combined
                    else:
                        offsets = self.tokenizer(combined, add_special_tokens=False,
                            return_offsets_mapping=True, verbose=False)['offset_mapping']
                        at = max(0, len(offsets) - self.chunk_tokens)
                        tail = combined[offsets[at][0]:]
                        while len(self.tokenizer.encode(tail, add_special_tokens=False, verbose=False)) > self.chunk_tokens:
                            at += 1
                            tail = combined[offsets[at][0]:]
                        merged.append(tail)
                else:
                    merged.append(pending)
            return merged
        offsets = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 verbose=False)["offset_mapping"]
        chunks, start = [], 0
        while start < len(offsets):
            end = min(start + self.chunk_tokens, len(offsets))
            piece = text[offsets[start][0]:offsets[end - 1][1]]
            while len(self.tokenizer.encode(piece, add_special_tokens=False, verbose=False)) > self.chunk_tokens:
                end -= 1
                if end <= start:
                    raise ValueError("A source token cannot fit the embedding chunk budget")
                piece = text[offsets[start][0]:offsets[end - 1][1]]
            chunks.append(piece)
            if end == len(offsets):
                break
            start = max(start + 1, end - self.chunk_overlap)
        return chunks
