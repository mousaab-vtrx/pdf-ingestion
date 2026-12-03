"""Export one JSON record per PDF, including rejection reasons."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from .chunking import CharacterChunker, TokenizerChunker
from .embedding import EmbeddingError
from .pipeline import PDFIngestionLimitError, PDFIngestor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default=Path("Documents"), type=Path, help="PDF file or directory, defaults to Documents/")
    parser.add_argument("--output", type=Path, help="JSONL destination, defaults to stdout")
    parser.add_argument("--inspect", action="store_true", help="Export quality results without chunk text")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer name or local directory")
    parser.add_argument("--max-tokens", type=int, default=126, help="Content token budget with --tokenizer")
    parser.add_argument("--token-overlap", type=int, default=20)
    parser.add_argument("--chunk-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=300)
    parser.add_argument("--max-chunks", type=int, default=10000)
    parser.add_argument("--postgres", action="store_true", help="Index admitted passages using POSTGRES_DSN")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L12-v2")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    if args.postgres and args.inspect:
        parser.error("--inspect is read-only; run it separately from --postgres")
    if args.postgres and args.tokenizer:
        parser.error("--postgres uses the embedding model's tokenizer; use --model to choose it")
    if args.postgres and not os.environ.get("POSTGRES_DSN"):
        parser.error("Set POSTGRES_DSN before using --postgres")
    store = None
    encoder = None
    if not args.source.exists():
        parser.error("Source does not exist")
    paths = sorted(args.source.glob("*.[pP][dD][fF]")) if args.source.is_dir() else [args.source]
    if not paths:
        parser.error("Source directory contains no PDFs")
    if any(path.suffix.lower() != ".pdf" for path in paths):
        parser.error("Source must be a PDF file or a directory")
    if args.output and args.output.resolve() in {path.resolve() for path in paths}:
        parser.error("Output must differ from every source PDF")
    try:
        chunker = CharacterChunker(args.chunk_chars, args.overlap_chars)
        if args.tokenizer:
            from transformers import AutoTokenizer

            chunker = TokenizerChunker(AutoTokenizer.from_pretrained(args.tokenizer),
                                       args.max_tokens, args.token_overlap)
        if args.postgres:
            from .embedding import SentenceEncoder
            from .postgres import PostgresIndex

            encoder = SentenceEncoder(args.model, args.max_tokens, args.token_overlap, args.batch_size)
            chunker = encoder
            store = PostgresIndex(os.environ["POSTGRES_DSN"], args.dimensions)
        pipeline = PDFIngestor(args.source if args.source.is_dir() else args.source.parent,
                               chunker=chunker, max_chunks=args.max_chunks)
    except (ImportError, OSError, ValueError) as exc:
        if store is not None:
            store.close()
        parser.error(str(exc))
    except Exception:
        parser.error("Could not initialize PostgreSQL. Check POSTGRES_DSN, server availability and extension privileges.")
    rejected = False
    try:
        target = args.output.open("w", encoding="utf-8") if args.output else nullcontext(sys.stdout)
    except OSError as exc:
        if store is not None:
            store.close()
        parser.error(f"Could not open output file: {exc}")
    from contextlib import ExitStack

    with ExitStack() as stack:
        if store is not None:
            stack.callback(store.close)
        stream = stack.enter_context(target)
        for path in paths:
            record = {"filename": path.name}
            fingerprint = ""
            prepared = None
            try:
                # Match the input actually parsed, even if the source changes later.
                raw = path.read_bytes()
                fingerprint = hashlib.sha256(raw).hexdigest()
                prepared = pipeline.prepare_pdf(path, raw)
                record.update(
                    document_id=store.document_id(path) if store is not None else "sha256:" + fingerprint,
                    fingerprint=fingerprint,
                    quality=prepared.quality.model_dump(),
                    status=prepared.quality.status,
                )
                if prepared.quality.status == "unusable":
                    rejected = True
                    record["message"] = prepared.quality.rejection_message(path.name)
                    if store is not None:
                        store.record_failure(path, fingerprint, "rejected", prepared.quality, record["message"])
                elif store is not None:
                    record["document_id"] = store.document_id(path)
                    record["chunk_count"] = len(prepared.chunks)
                    if store.skip_current(path, fingerprint, encoder.signature, prepared.quality):
                        record["status"] = "skipped"
                    else:
                        vectors = encoder.encode([chunk[3] for chunk in prepared.chunks])
                        record["status"] = store.replace(path, fingerprint, prepared, vectors, encoder.signature)
                elif not args.inspect:
                    record["chunks"] = [
                        {"page_number": page, "chapter_title": chapter,
                         "section_title": section, "content": text}
                        for page, chapter, section, text in prepared.chunks
                    ]
            except PDFIngestionLimitError as exc:
                rejected = True
                record.update(status="rejected", message=str(exc))
                if store is not None:
                    try:
                        store.record_failure(path, fingerprint, "rejected", message=str(exc))
                    except Exception:
                        print(f"{path.name}: The rejection could not be recorded in PostgreSQL.", file=sys.stderr)
            except OSError:
                rejected = True
                record.update(status="failed", message=f"{path.name}: Could not read the source file.")
                if store is not None:
                    try:
                        store.record_failure(path, fingerprint, "failed", message=record["message"])
                    except Exception:
                        print(f"{path.name}: The read failure could not be recorded in PostgreSQL.", file=sys.stderr)
            except Exception as exc:
                if not args.postgres:
                    raise
                rejected = True
                message = f"{path.name}: Indexing failed ({type(exc).__name__}). Check the database and embedding model configuration."
                if isinstance(exc, EmbeddingError):
                    message = f"{path.name}: {exc}"
                record.update(status="failed", message=message)
                try:
                    store.record_failure(path, fingerprint, "failed",
                                         prepared.quality if prepared else None, record["message"])
                except Exception:
                    print(f"{path.name}: The ingestion failure could not be recorded in PostgreSQL.", file=sys.stderr)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 2 if rejected else 0
