"""Export one JSON record per PDF, including rejection reasons."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .chunking import CharacterChunker, TokenizerChunker
from .pipeline import PDFIngestionLimitError, PDFIngestor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PDF file or directory of PDFs")
    parser.add_argument("--output", type=Path, help="JSONL destination, defaults to stdout")
    parser.add_argument("--inspect", action="store_true", help="Export quality results without chunk text")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer name or local directory")
    parser.add_argument("--max-tokens", type=int, default=126, help="Content token budget with --tokenizer")
    parser.add_argument("--token-overlap", type=int, default=20)
    parser.add_argument("--chunk-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=300)
    parser.add_argument("--max-chunks", type=int, default=10000)
    args = parser.parse_args(argv)
    if not args.source.exists():
        parser.error("Source does not exist")
    paths = sorted(args.source.glob("*.[pP][dD][fF]")) if args.source.is_dir() else [args.source]
    if not paths:
        parser.error("Source directory contains no PDFs")
    if any(path.suffix.lower() != ".pdf" for path in paths):
        parser.error("Source must be a PDF file or a directory")
    try:
        chunker = CharacterChunker(args.chunk_chars, args.overlap_chars)
        if args.tokenizer:
            from transformers import AutoTokenizer

            chunker = TokenizerChunker(AutoTokenizer.from_pretrained(args.tokenizer),
                                       args.max_tokens, args.token_overlap)
        pipeline = PDFIngestor(args.source if args.source.is_dir() else args.source.parent,
                               chunker=chunker, max_chunks=args.max_chunks)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.output and args.output.resolve() in {path.resolve() for path in paths}:
        parser.error("Output must differ from every source PDF")
    rejected = False
    try:
        target = args.output.open("w", encoding="utf-8") if args.output else nullcontext(sys.stdout)
    except OSError as exc:
        parser.error(f"Could not open output file: {exc}")
    with target as stream:
        for path in paths:
            record = {"filename": path.name}
            try:
                # Match the input actually parsed, even if the source changes later.
                raw = path.read_bytes()
                prepared = pipeline.prepare_pdf(path, raw)
                record.update(
                    document_id="sha256:" + hashlib.sha256(raw).hexdigest(),
                    quality=prepared.quality.model_dump(),
                    status=prepared.quality.status,
                )
                if prepared.quality.status == "unusable":
                    rejected = True
                    record["message"] = prepared.quality.rejection_message(path.name)
                elif not args.inspect:
                    record["chunks"] = [
                        {"page_number": page, "chapter_title": chapter,
                         "section_title": section, "content": text}
                        for page, chapter, section, text in prepared.chunks
                    ]
            except PDFIngestionLimitError as exc:
                rejected = True
                record.update(status="rejected", message=str(exc))
            except OSError:
                rejected = True
                record.update(status="failed", message=f"{path.name}: Could not read the source file.")
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 2 if rejected else 0
