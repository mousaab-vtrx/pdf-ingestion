# Academic PDF ingestion

Place academic PDFs in Documents/. The pipeline extracts passages, assesses their quality and writes accepted documents and embeddings to PostgreSQL. A pgvector HNSW index supports cosine similarity search over the passages.

The extraction code derives from [mbRAG](https://github.com/mousaab-vtrx/DakiraPermo), commit b8e75efc45478b0b051dffab90d0dd45e1b3eb93.

## Set up

Requires Python 3.11 or later. Docker Compose provides a separate PostgreSQL 16 server with pgvector on localhost port 5433.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
python -m pip install '.[index,test]'
cp .env.example .env
```

Choose a password in .env and update POSTGRES_DSN to use the same password. Export the settings, then start PostgreSQL.

```sh
set -a
. ./.env
set +a
docker compose up -d postgres
```

The database and its index persist in the pdf_postgres_data Docker volume. The CLI reads POSTGRES_DSN from the shell environment. Docker Compose reads .env when it starts the server.

## Ingest Documents/

Copy your PDFs into Documents/. File matching accepts .pdf and .PDF. Run from the repository root.

```sh
pdf-ingestion Documents --postgres --output ingestion.jsonl
```

Omitting the source argument selects Documents/. The JSONL report contains one result per input file, including its document ID, quality, chunk count and indexed, skipped or failure status.

The first PostgreSQL run creates the vector extension and the pdf_ingestion schema. The database role needs permission to create that extension and schema. Later runs reuse the tables and index.

The default encoder is sentence-transformers/all-MiniLM-L12-v2. It produces 384-dimensional normalized vectors. PostgreSQL mode splits passages with that encoder's tokenizer, using 126 content tokens and 20 tokens of overlap. Input checks account for special tokens and reject overlong passages before inference.

```sh
pdf-ingestion Documents --postgres --batch-size 32 --max-chunks 10000
```

Model files download on first use and remain in the Hugging Face cache. Pass --model with a local SentenceTransformer directory to use a locally stored encoder. A different model must use a compatible --dimensions value and token budget. An existing schema with a different vector dimension requires a separate database or an explicit schema migration.

## How ingestion works

```mermaid
flowchart TD
    A[PDF in Documents/] --> B[Extract text and detect book structure]
    B --> C[Split passages with the encoder tokenizer]
    C --> D{Quality admission}
    D -->|Unusable| R[Record rejection and user message]
    D -->|Ready or review| E{Fingerprint and configuration already indexed?}
    E -->|Yes| S[Record skipped run]
    E -->|No| F[Encode passages in batches]
    F --> G[Begin document transaction]
    G --> H[Upsert document and replace its passage rows]
    H --> I[Record successful run and commit]
    I --> J[PostgreSQL maintains the pgvector HNSW index]
```

Each source path has a stable document ID. A SHA-256 fingerprint tracks the PDF bytes. The embedding signature records the model name, chunk token budget, overlap and pipeline version. Matching fingerprints and signatures skip embedding inference, while extraction still runs to produce the current quality report.

Model inference completes before the database transaction starts. A transaction lock serializes writes for the same source path. The document row, passage replacement and successful audit record commit together. An insertion failure rolls the transaction back, preserving the previously indexed version. Concurrent ingestion of identical content records one indexed result and one skipped result.

An unusable replacement adds a rejection record and preserves the accepted document already stored at that path. Files removed from Documents/ retain their indexed content until an operator deletes the corresponding document row.

## PostgreSQL output

All tables live in the pdf_ingestion schema.

| Table | Stored information |
| --- | --- |
| documents | Stable source ID and path, filename, SHA-256 fingerprint, embedding signature, chunk count, quality JSON and update time |
| chunks | Document foreign key, passage order, physical page number, chapter, section, text and vector embedding |
| ingestion_runs | Attempt ID, source path, fingerprint, outcome, quality JSON, user message and time |

The chunks.document_id foreign key links every passage to its accepted source. A unique index on document_id and ordinal preserves passage order. Deleting a document cascades to its chunks.

The ix_pdf_chunks_embedding_hnsw index uses HNSW and vector_cosine_ops on chunks.embedding. PostgreSQL updates it as passage rows are inserted or deleted. For small datasets, the query planner may choose a sequential scan. HNSW performs approximate nearest-neighbor search, so retrieval coverage should be evaluated with the eventual corpus. See the [pgvector documentation](https://github.com/pgvector/pgvector#hnsw).

Inspect the output with SQL.

```sh
docker compose exec postgres psql -U pdf_ingestion -d pdf_ingestion
```

```sql
SELECT filename, chunk_count, quality->>'status' AS quality, updated_at
FROM pdf_ingestion.documents;

SELECT source_path, status, message, created_at
FROM pdf_ingestion.ingestion_runs
ORDER BY created_at DESC;

SELECT d.filename, c.ordinal, c.page_number, c.chapter_title,
       c.section_title, vector_dims(c.embedding) AS dimensions
FROM pdf_ingestion.chunks c
JOIN pdf_ingestion.documents d ON d.id = c.document_id
ORDER BY d.filename, c.ordinal;

SELECT indexname, indexdef
FROM pg_indexes
WHERE schemaname = 'pdf_ingestion';
```

## Search the index

Use the same model and chunk configuration as ingestion. Search restricts results to documents with that embedding signature. Distances are cosine distances, with smaller values indicating closer vectors. Their values are not calibrated relevance probabilities.

```python
import os
from pdf_ingestion.embedding import SentenceEncoder
from pdf_ingestion.postgres import PostgresIndex

encoder = SentenceEncoder()
index = PostgresIndex(os.environ["POSTGRES_DSN"])
try:
    vector = encoder.encode(["What conditions limit the experimental result?"])[0]
    for hit in index.search(vector, encoder.signature, limit=5):
        print(hit["filename"], hit["page_number"], hit["distance"])
        print(hit["content"])
finally:
    index.close()
```

SentenceTransformer performs the batched embedding inference. The package checks token limits before calling it. Its [API documentation](https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html) describes encoder loading and inference options.

## Quality and rejection

Quality results distinguish extracted pages, missing text, removed reference pages and pages that produced chunks. Unreadable, locked and image-only PDFs receive an unusable result when they yield no indexable passages. Rejection messages explain whether to unlock the file, re-export it or supply an OCR text layer. Documents marked review remain admissible when they contain usable passages.

The extraction code detects recurring numbered margin headers, carries chapter and section metadata between pages, and removes recognized front matter and reference sections. It normalizes common ligatures and flags detectable encoding artifacts. An optional Documents/trust_tiers.csv supplies configured source trust independently of extraction quality.

The CLI returns exit code 0 when every input is admitted or skipped, and 2 when any input is rejected or fails. Batch processing continues with the remaining files. Rejections and indexing failures are audited when the database is available. A database outage can prevent its failure record from being written, so retain the JSONL run report.

Reading order follows PyMuPDF's sorted text blocks. Complex columns, tables and equations require inspection. Scans need an existing OCR text layer. The inherited readability rule requires at least 100 characters and some Latin word text per chunk, so short passages and documents written entirely in other scripts need further work.

## Inspect or export without indexing

```sh
python -m pip install .
pdf-ingestion Documents --inspect
pdf-ingestion Documents --output passages.jsonl
```

Inspection reports quality without writing PostgreSQL tables. Plain export uses a recursive character splitter with 1,800-character chunks and up to 300 characters of overlap. Install the tokenizer extra and supply --tokenizer to export token-bounded chunks without generating embeddings.

The Python PDFIngestor.prepare_pdf method returns quality and passages for inspection. PDFIngestor.ingest rejects unusable documents with UnusablePDFError. Both methods accept an optional byte buffer for uploaded files.

## Tests

```sh
python -m pip install '.[postgres,tokenizer,test]'
python -m pytest
```

Database tests run when PDF_INGESTION_TEST_DSN points to a PostgreSQL server that permits creating disposable databases. Each test creates and removes its own database.

```sh
export PDF_INGESTION_TEST_DSN="$POSTGRES_DSN"
python -m pytest
```

Tests generate their PDF fixtures locally. They cover rejection, token limits, idempotent ingestion, dimension checks, concurrent writes, rollback and index creation.

Dependency licenses apply to their respective packages. Review PyMuPDF's licensing terms for your intended distribution.
