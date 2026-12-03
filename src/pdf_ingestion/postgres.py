"""Atomic document replacement and cosine search in a dedicated PostgreSQL schema."""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from uuid import uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, MetaData,
    String, Table, Text, create_engine, delete, select, text,
)
from sqlalchemy.dialects.postgresql import JSONB, insert


class PostgresIndex:
    def __init__(self, dsn, dimensions=384):
        if not 1 <= dimensions <= 2000:
            raise ValueError("HNSW vector dimensions must be between 1 and 2000")
        self.dimensions = dimensions
        if dsn.startswith("postgresql://"):
            dsn = dsn.replace("postgresql://", "postgresql+psycopg://", 1)
        self.engine = create_engine(dsn, hide_parameters=True)
        metadata = MetaData(schema="pdf_ingestion")
        self.documents = Table(
            "documents", metadata,
            Column("id", String(64), primary_key=True),
            Column("source_path", Text, nullable=False, unique=True),
            Column("filename", Text, nullable=False),
            Column("fingerprint", String(64), nullable=False),
            Column("embedding_signature", Text, nullable=False),
            Column("chunk_count", Integer, nullable=False),
            Column("quality", JSONB, nullable=False),
            Column("updated_at", DateTime(timezone=True), nullable=False),
            CheckConstraint("chunk_count > 0"),
        )
        self.chunks = Table(
            "chunks", metadata,
            Column("id", String(64), primary_key=True),
            Column("document_id", String(64), ForeignKey(self.documents.c.id, ondelete="CASCADE"), nullable=False),
            Column("ordinal", Integer, nullable=False),
            Column("page_number", Integer, nullable=False),
            Column("chapter_title", Text),
            Column("section_title", Text),
            Column("content", Text, nullable=False),
            Column("embedding", Vector(dimensions), nullable=False),
            CheckConstraint("page_number > 0 AND ordinal > 0"),
            Index("ix_pdf_chunks_document_ordinal", "document_id", "ordinal", unique=True),
        )
        Index("ix_pdf_chunks_embedding_hnsw", self.chunks.c.embedding,
              postgresql_using="hnsw", postgresql_ops={"embedding": "vector_cosine_ops"})
        self.runs = Table(
            "ingestion_runs", metadata,
            Column("id", String(36), primary_key=True),
            Column("source_path", Text, nullable=False),
            Column("fingerprint", String(64), nullable=False),
            Column("document_id", String(64), ForeignKey(self.documents.c.id, ondelete="SET NULL")),
            Column("status", String(16), nullable=False),
            Column("quality", JSONB),
            Column("message", Text),
            Column("created_at", DateTime(timezone=True), nullable=False),
            CheckConstraint("status IN ('indexed', 'skipped', 'rejected', 'failed')"),
        )
        try:
            with self.engine.begin() as connection:
                connection.execute(text("SELECT pg_advisory_xact_lock(429405412)"))
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                connection.execute(text("CREATE SCHEMA IF NOT EXISTS pdf_ingestion"))
                metadata.create_all(connection)
                # Detect incompatible existing schemas before any indexing.
                stored = connection.execute(text(
                    "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                    "WHERE a.attrelid = 'pdf_ingestion.chunks'::regclass "
                    "AND a.attname = 'embedding' AND NOT a.attisdropped"
                )).scalar_one()
                if stored != f"vector({dimensions})":
                    raise ValueError(f"Existing index uses {stored}; requested vector({dimensions}).")
        except BaseException:
            self.engine.dispose()
            raise

    @staticmethod
    def document_id(path):
        return hashlib.sha256(str(path.resolve()).encode()).hexdigest()

    def _record(self, connection, path, fingerprint, status, quality=None, message=None, document_id=None):
        connection.execute(self.runs.insert().values(
            id=str(uuid4()), source_path=str(path.resolve()), fingerprint=fingerprint,
            document_id=document_id, status=status,
            quality=quality.model_dump() if quality is not None else None,
            message=message, created_at=datetime.now(timezone.utc),
        ))

    def record_failure(self, path, fingerprint, status, quality=None, message=None):
        with self.engine.begin() as connection:
            self._record(connection, path, fingerprint, status, quality, message)

    def _current(self, connection, identity, fingerprint, signature):
        return connection.execute(select(self.documents.c.id).where(
            self.documents.c.id == identity,
            self.documents.c.fingerprint == fingerprint,
            self.documents.c.embedding_signature == signature,
        )).scalar_one_or_none() is not None

    def skip_current(self, path, fingerprint, signature, quality):
        identity = self.document_id(path)
        with self.engine.begin() as connection:
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"),
                               {"key": int(identity[:15], 16)})
            if self._current(connection, identity, fingerprint, signature):
                self._record(connection, path, fingerprint, "skipped", quality, document_id=identity)
                return True
        return False

    def replace(self, path, fingerprint, prepared, vectors, signature):
        if prepared.quality.status == "unusable" or not prepared.chunks:
            raise ValueError("Only admitted documents with passages can be indexed")
        self._validate_vectors(vectors, len(prepared.chunks))
        identity = self.document_id(path)
        values = dict(
            id=identity, source_path=str(path.resolve()), filename=path.name,
            fingerprint=fingerprint, embedding_signature=signature,
            chunk_count=len(prepared.chunks), quality=prepared.quality.model_dump(),
            updated_at=datetime.now(timezone.utc),
        )
        rows = [
            dict(
                id=hashlib.sha256(f"{identity}:{ordinal}".encode()).hexdigest(),
                document_id=identity, ordinal=ordinal, page_number=page,
                chapter_title=chapter, section_title=section, content=content,
                embedding=vector,
            )
            for ordinal, ((page, chapter, section, content), vector)
            in enumerate(zip(prepared.chunks, vectors), 1)
        ]
        with self.engine.begin() as connection:
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"),
                               {"key": int(identity[:15], 16)})
            if self._current(connection, identity, fingerprint, signature):
                self._record(connection, path, fingerprint, "skipped", prepared.quality, document_id=identity)
                return "skipped"
            connection.execute(insert(self.documents).values(**values).on_conflict_do_update(
                index_elements=["id"], set_={k: v for k, v in values.items() if k != "id"}))
            connection.execute(delete(self.chunks).where(self.chunks.c.document_id == identity))
            for start in range(0, len(rows), 100):
                connection.execute(self.chunks.insert(), rows[start:start + 100])
            self._record(connection, path, fingerprint, "indexed", prepared.quality, document_id=identity)
        return "indexed"

    def _validate_vectors(self, vectors, count):
        if len(vectors) != count:
            raise ValueError("Embedding count must match the passage count")
        for vector in vectors:
            if (len(vector) != self.dimensions or not all(math.isfinite(v) for v in vector)
                    or not any(vector)):
                raise ValueError("Embeddings must be finite, nonzero and match the configured dimensions")

    def search(self, vector, signature, limit=5):
        if not 1 <= limit <= 100:
            raise ValueError("Search limit must be between 1 and 100")
        self._validate_vectors([vector], 1)
        distance = self.chunks.c.embedding.cosine_distance(vector)
        statement = select(
            self.chunks.c.id, self.chunks.c.document_id, self.chunks.c.page_number,
            self.chunks.c.chapter_title, self.chunks.c.section_title,
            self.chunks.c.content, self.documents.c.filename, distance.label("distance"),
        ).join(self.documents).where(
            self.documents.c.embedding_signature == signature
        ).order_by(distance).limit(limit)
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(statement).mappings()]

    def close(self):
        self.engine.dispose()
