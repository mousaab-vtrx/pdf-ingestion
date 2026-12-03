"""Integration tests use disposable databases on an explicitly selected test server."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.engine import make_url

from pdf_ingestion import PDFIngestor
from pdf_ingestion.postgres import PostgresIndex
from test_pipeline import write_book


@pytest.fixture
def database():
    dsn = os.getenv("PDF_INGESTION_TEST_DSN")
    if not dsn:
        pytest.skip("Set PDF_INGESTION_TEST_DSN to a PostgreSQL server allowing disposable test databases")
    name = "pdf_test_" + uuid4().hex
    admin = create_engine(dsn, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(dsn).set(database=name)
    try:
        yield url.render_as_string(hide_password=False)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def index(database):
    store = PostgresIndex(database, dimensions=3)
    try:
        yield store
    finally:
        store.close()


def document(tmp_path):
    path = tmp_path / "book.pdf"
    write_book(path)
    prepared = PDFIngestor(tmp_path).ingest(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, prepared, digest, [[1., 0., 0.]] * len(prepared.chunks)


def test_pgvector_index_and_atomic_replacement(index, tmp_path):
    path, prepared, digest, vectors = document(tmp_path)
    assert index.replace(path, digest, prepared, vectors, "model-v1") == "indexed"
    assert index.skip_current(path, digest, "model-v1", prepared.quality)
    with index.engine.connect() as connection:
        ddl = connection.execute(text(
            "SELECT indexdef FROM pg_indexes WHERE schemaname='pdf_ingestion' "
            "AND indexname='ix_pdf_chunks_embedding_hnsw'"
        )).scalar_one()
        assert "USING hnsw" in ddl and "vector_cosine_ops" in ddl
        assert connection.execute(select(index.runs.c.status)).scalars().all() == ["indexed", "skipped"]
    hits = index.search([1., 0., 0.], "model-v1", limit=1)
    assert hits[0]["filename"] == "book.pdf"
    assert hits[0]["distance"] == pytest.approx(0.)
    assert index.search([1., 0., 0.], "another-model") == []

    def fail_chunk_insert(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO pdf_ingestion.chunks"):
            raise RuntimeError("Injected write failure")

    event.listen(index.engine, "before_cursor_execute", fail_chunk_insert)
    try:
        with pytest.raises(RuntimeError, match="Injected"):
            index.replace(path, "b" * 64, prepared, vectors, "model-v2")
    finally:
        event.remove(index.engine, "before_cursor_execute", fail_chunk_insert)
    with index.engine.connect() as connection:
        assert connection.execute(select(index.documents.c.fingerprint)).scalar_one() == digest
        assert len(connection.execute(select(index.chunks.c.id)).all()) == len(vectors)
        assert len(connection.execute(select(index.runs.c.id)).all()) == 2
    assert index.replace(path, "b" * 64, prepared, vectors, "model-v2") == "indexed"
    assert index.search([1., 0., 0.], "model-v1") == []


def test_invalid_vectors_and_unusable_documents_preserve_index(index, tmp_path):
    path, prepared, digest, vectors = document(tmp_path)
    index.replace(path, digest, prepared, vectors, "v1")
    for invalid in [[], [[0., 0., 0.]] * len(vectors),
                    [[float("nan"), 0., 0.]] * len(vectors), [[1.]] * len(vectors)]:
        with pytest.raises(ValueError):
            index.replace(path, "c" * 64, prepared, invalid, "v1")
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"broken")
    rejected = PDFIngestor().prepare_pdf(broken)
    with pytest.raises(ValueError, match="admitted"):
        index.replace(path, "c" * 64, rejected, [], "v1")
    assert index.skip_current(path, digest, "v1", prepared.quality)


def test_concurrent_ingestion_commits_one_revision(index, tmp_path):
    path, prepared, digest, vectors = document(tmp_path)
    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(lambda _: index.replace(path, digest, prepared, vectors, "v1"), range(2)))
    assert sorted(outcomes) == ["indexed", "skipped"]
    with index.engine.connect() as connection:
        assert len(connection.execute(select(index.documents.c.id)).all()) == 1
        assert len(connection.execute(select(index.chunks.c.id)).all()) == len(vectors)


def test_cli_indexes_rejects_and_skips_without_repeating_inference(database, tmp_path, monkeypatch, capsys):
    from pdf_ingestion import CharacterChunker
    from pdf_ingestion import embedding
    from pdf_ingestion.cli import main

    class Encoder:
        calls = 0
        signature = "test-model"
        def __init__(self, *args):
            pass
        def split_text(self, value):
            return CharacterChunker().split_text(value)
        def encode(self, texts):
            Encoder.calls += 1
            return [[1., 0., 0.]] * len(texts)

    monkeypatch.setattr(embedding, "SentenceEncoder", Encoder)
    monkeypatch.setenv("POSTGRES_DSN", database)
    write_book(tmp_path / "a.pdf")
    (tmp_path / "broken.pdf").write_bytes(b"broken")
    args = [str(tmp_path), "--postgres", "--dimensions", "3"]
    assert main(args) == 2
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["status"] for r in records] == ["indexed", "unusable"]
    assert main(args) == 2
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["status"] for r in records] == ["skipped", "unusable"]
    assert Encoder.calls == 1
    store = PostgresIndex(database, dimensions=3)
    try:
        with store.engine.connect() as connection:
            assert len(connection.execute(select(store.runs.c.id)).all()) == 4
            previous_fingerprint = connection.execute(select(store.documents.c.fingerprint)).scalar_one()

        def fail_inference(self, texts):
            from pdf_ingestion.embedding import EmbeddingError
            raise EmbeddingError("Embedding inference failed.")

        monkeypatch.setattr(Encoder, "encode", fail_inference)
        with (tmp_path / "a.pdf").open("ab") as stream:
            stream.write(b"\n% changed source\n")
        assert main(args) == 2
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert records[0]["status"] == "failed"
        assert "Embedding inference failed" in records[0]["message"]
        with store.engine.connect() as connection:
            assert connection.execute(select(store.documents.c.fingerprint)).scalar_one() == previous_fingerprint
            assert len(connection.execute(select(store.runs.c.id)).all()) == 6
    finally:
        store.close()


def test_dimension_mismatch_is_reported(index, database):
    with pytest.raises(ValueError, match="Existing index"):
        PostgresIndex(database, dimensions=4)
