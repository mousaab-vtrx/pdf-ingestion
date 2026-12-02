# Academic PDF ingestion

Extract passages from academic PDFs and export their page, chapter and section metadata. Each document receives a quality result before ingestion admits its chunks.

The package derives from the PDF preparation code in [mbRAG](https://github.com/mousaab-vtrx/DakiraPermo), commit b8e75efc45478b0b051dffab90d0dd45e1b3eb93. It runs locally with PyMuPDF and Pydantic. The default recursive splitter uses LangChain text splitters.

## Install

Requires Python 3.11 or later.

```sh
python -m pip install .
```

For tokenizer-aware chunks and tests, install the optional dependencies.

```sh
python -m pip install '.[tokenizer,test]'
```

## Command line

Write one JSON object per PDF to a JSONL file.

```sh
pdf-ingestion ./books --output passages.jsonl
pdf-ingestion ./book.pdf --inspect
```

Each successful record contains a SHA-256 document identity, the quality assessment and chunks with physical PDF page numbers starting at one. The inspection command omits chunk text.

The default splitter uses 1,800 characters with up to 300 characters of overlap. To match a downstream embedding model, select its tokenizer and content-token budget.

```sh
pdf-ingestion ./books --tokenizer sentence-transformers/all-MiniLM-L12-v2 \
  --max-tokens 126 --token-overlap 20 --output passages.jsonl
```

The token budget excludes special tokens. The tokenizer adapter checks their allowance against the tokenizer's model limit. Downloading a named tokenizer requires network access on first use. A local tokenizer directory also works.

The command returns exit code 0 when every source is admitted, 2 when a source is rejected or fails to read. A batch continues after individual unusable files and reports their reasons.

## Python

```python
from pathlib import Path
from pdf_ingestion import PDFIngestor, UnusablePDFError

pipeline = PDFIngestor(max_chunks=10000)
path = Path("book.pdf")
inspection = pipeline.prepare_pdf(path)
print(inspection.quality.model_dump())

try:
    document = pipeline.ingest(path)
except UnusablePDFError as error:
    print(error)
else:
    for page, chapter, section, text in document.chunks:
        print(page, chapter, section, text)
```

Pass an optional byte buffer as the second argument to prepare or ingest an uploaded PDF. The package leaves persistence and embedding to its caller.

## Quality and book structure

Quality results distinguish extracted pages, missing text, removed reference pages and pages that produced chunks. Unreadable, locked and image-only documents receive an unusable result when they yield no indexable passages. The ingest method rejects that result with an actionable message. Documents marked review remain admissible when they contain usable passages.

The extraction code detects recurring numbered margin headers, carries chapter and section metadata between pages, and removes recognized front matter and reference sections. It normalizes common ligatures and flags detectable encoding artifacts. An optional trust_tiers.csv in the configured document directory supplies source trust independently of extraction quality.

Reading order follows PyMuPDF's sorted text blocks. Complex columns, tables and equations require inspection. Scanned pages need an existing OCR text layer. The package does not perform OCR. The inherited readability rule requires at least 100 characters and some Latin word text per chunk, so short passages and documents written entirely in other scripts need further work.

## Tests

```sh
python -m pip install '.[test,tokenizer]'
python -m pytest
```

Tests generate their PDF fixtures locally. Book files and application credentials are excluded from the repository.

Dependency licenses apply to their respective packages. Review PyMuPDF's licensing terms for your intended distribution.
