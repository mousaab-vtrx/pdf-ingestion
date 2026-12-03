import json

import pymupdf
import pytest

from pdf_ingestion import CharacterChunker, PDFIngestionLimitError, PDFIngestor, UnusablePDFError
from pdf_ingestion.cli import main


BODY = (
    "This result applies only to measurements collected before the intervention. "
    "The definition includes a qualification that must remain attached to the text. "
    "Observations collected afterward require a separate analysis."
)


def write_book(path):
    with pymupdf.open() as pdf:
        for number in range(1, 4):
            page = pdf.new_page()
            page.insert_text((50, 40), f"{number} Handbook of Methods")
            page.insert_textbox((50, 150, 500, 500), BODY)
        pdf.set_toc([[1, "Chapter 1. Methods", 1]])
        pdf.save(path)


def test_extracts_body_with_provenance_and_removes_running_headers(tmp_path):
    path = tmp_path / "book.pdf"
    write_book(path)
    pipeline = PDFIngestor(tmp_path)
    record = pipeline.ingest(path)
    assert record.quality.status == "ready"
    assert record.quality.pages_with_chunks == 3
    assert {c[0] for c in record.chunks} == {1, 2, 3}
    assert all(c[1] == "Chapter 1. Methods" for c in record.chunks)
    assert all("before the intervention" in c[3] for c in record.chunks)
    assert all("Handbook of Methods" not in c[3] for c in record.chunks)
    assert pipeline.prepare_pdf(path, path.read_bytes()) == record


@pytest.mark.parametrize("kind", ["empty", "encrypted", "broken", "scan"])
def test_unusable_pdf_is_inspectable_and_rejected(tmp_path, kind):
    path = tmp_path / f"{kind}.pdf"
    if kind == "broken":
        path.write_bytes(b"%PDF-invalid")
    else:
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            if kind == "scan":
                pixels = pymupdf.Pixmap(pymupdf.csRGB, 2, 2, bytes([128] * 12), False)
                page.insert_image(page.rect, pixmap=pixels)
            kwargs = dict(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader") if kind == "encrypted" else {}
            pdf.save(path, **kwargs)
    pipeline = PDFIngestor(tmp_path)
    assert pipeline.prepare_pdf(path).quality.status == "unusable"
    with pytest.raises(UnusablePDFError, match=path.name):
        pipeline.ingest(path)


def test_batch_exports_valid_book_and_rejection(tmp_path):
    write_book(tmp_path / "book.PDF")
    (tmp_path / "broken.pdf").write_bytes(b"broken")
    output = tmp_path / "records.jsonl"
    assert main([str(tmp_path), "--output", str(output)]) == 2
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ready", "unusable"]
    assert rows[0]["chunks"][0]["page_number"] == 1
    assert rows[0]["document_id"].startswith("sha256:")
    assert "Export it again" in rows[1]["message"]


def test_inspection_omits_chunk_text(tmp_path, capsys):
    path = tmp_path / "book.pdf"
    write_book(path)
    assert main([str(path), "--inspect"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["quality"]["eligible_chunks"] > 0
    assert "chunks" not in result


def test_chunk_limit_and_configuration_validation(tmp_path):
    path = tmp_path / "book.pdf"
    write_book(path)
    with pytest.raises(PDFIngestionLimitError):
        PDFIngestor(max_chunks=1).ingest(path)
    with pytest.raises(ValueError):
        CharacterChunker(chunk_size=20, overlap=20)


def test_academic_symbols_and_chapter_transition():
    assert PDFIngestor._corruption_score("α β ≠ μ ± σ") == 0
    assert PDFIngestor._corruption_score("bad\ufffd (cid:1)") == 1
    result = PDFIngestor._extract_sections_with_toc(
        BODY, 5, {5: ("New Chapter", None)},
        {"chapter": "Old Chapter", "section": "Old Section"})
    assert result == [("New Chapter", None, BODY)]


def test_tokenizer_chunks_fit_and_keep_boundary_qualification():
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from pdf_ingestion import TokenizerChunker

    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "context": 1, "Only": 2, "before": 3, "2025": 4, ".": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    chunker = TokenizerChunker(tokenizer, max_tokens=24, overlap=6)
    text = "context " * 80 + "Only before 2025."
    chunks = chunker.split_text(text)
    assert len(chunks) > 1
    assert all(len(tokenizer.encode(c, add_special_tokens=False)) <= 24 for c in chunks)
    assert "Only before 2025." in chunks[-1]
    with pytest.raises(ValueError):
        TokenizerChunker(tokenizer, max_tokens=24, overlap=24)


def test_output_cannot_overwrite_source_pdf(tmp_path):
    path = tmp_path / "book.pdf"
    write_book(path)
    original = path.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([str(path), "--output", str(path)])
    assert error.value.code == 2
    assert path.read_bytes() == original


def test_default_input_directory_is_documents(tmp_path, monkeypatch, capsys):
    documents = tmp_path / "Documents"
    documents.mkdir()
    write_book(documents / "book.pdf")
    monkeypatch.chdir(tmp_path)
    assert main(["--inspect"]) == 0
    assert json.loads(capsys.readouterr().out)["filename"] == "book.pdf"


def test_postgres_requires_connection_configuration(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path), "--postgres"])
    assert error.value.code == 2
    assert "Set POSTGRES_DSN" in capsys.readouterr().err
