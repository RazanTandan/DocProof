from io import BytesIO
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from fpdf import FPDF

from docproof import cli, web
from docproof.config import load_settings
from docproof.store import Store
from eval.run import index_is_sample_docs
from tests.test_web import SAMPLE_DOCS, with_fake_key  # noqa: F401  (fixture)

client = TestClient(web.app)


def pdf_bytes(*pages: str) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


AQUARIUM = pdf_bytes(
    "Visitor rules for the city aquarium.",
    "The aquarium opens at 9:30 every Tuesday and closes at 18:00.",
)


def upload(*files: tuple[str, bytes]) -> httpx.Response:
    response: httpx.Response = client.post(
        "/api/upload", files=[("files", (name, BytesIO(data))) for name, data in files]
    )
    return response


def sources() -> list[str]:
    data = client.get("/api/documents").json()
    return [s["source"] for s in data["sources"]]


# --- uploading replaces the documents being searched ----------------------------


def test_uploaded_pdf_replaces_the_index_and_is_searched() -> None:
    assert cli.main(["index", str(SAMPLE_DOCS)]) == 0
    response = upload(("aquarium.pdf", AQUARIUM))
    assert response.status_code == 200, response.text
    assert response.json()["files"] == 1
    assert response.json()["embeddings"] is False  # no key in tests
    assert sources() == ["aquarium.pdf"]

    data = client.post("/api/ask", json={"question": "When does the aquarium open on Tuesday?"})
    first = data.json()["passages"][0]
    assert first["source"] == "aquarium.pdf, page 2"
    assert "9:30 every Tuesday" in first["text"]


@pytest.mark.usefixtures("with_fake_key")
def test_with_a_key_the_upload_is_embedded_and_answered() -> None:
    response = upload(
        ("aquarium.pdf", AQUARIUM), ("notes.md", b"# Notes\n\nParking costs 4 euros a day.")
    )
    assert response.status_code == 200, response.text
    assert response.json()["embeddings"] is True
    assert sorted(sources()) == ["aquarium.pdf", "notes.md"]

    data = client.post("/api/ask", json={"question": "When does the aquarium open?"}).json()
    assert data["status"] == "verified"
    assert data["citations"][0]["source"].startswith(("aquarium.pdf", "notes.md"))


def test_use_samples_goes_back_to_the_sample_documents() -> None:
    upload(("aquarium.pdf", AQUARIUM))
    response = client.post("/api/use-samples")
    assert response.status_code == 200
    assert len(sources()) == 5
    with Store(load_settings().db_path) as db:
        assert index_is_sample_docs(db.load_index())


def test_document_list_is_empty_before_anything_is_indexed() -> None:
    assert client.get("/api/documents").json() == {"answers": False, "sources": []}


# --- bad uploads are refused, and the old index is kept --------------------------


@pytest.mark.parametrize(
    ("name", "data", "status", "message"),
    [
        ("virus.exe", b"MZ...", 400, "only .pdf, .txt and .md"),
        ("fake.pdf", b"this is not a pdf", 400, "is not a PDF file"),
        ("scan.pdf", pdf_bytes(""), 400, "None of the uploaded files had readable text"),
        (".env", b"SECRET=1", 400, "Not a usable file name"),
    ],
)
def test_bad_uploads_are_refused_and_the_old_index_is_kept(
    name: str, data: bytes, status: int, message: str
) -> None:
    assert cli.main(["index", str(SAMPLE_DOCS)]) == 0
    response = upload((name, data))
    assert response.status_code == status
    assert message in response.json()["detail"]
    assert len(sources()) == 5


def test_upload_larger_than_the_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 100)
    response = upload(("big.txt", b"x" * 101))
    assert response.status_code == 413


def test_too_many_files_or_duplicate_names_are_refused() -> None:
    many = [(f"f{i}.txt", b"some text here") for i in range(11)]
    assert upload(*many).status_code == 400
    response = upload(("a.txt", b"one two three"), ("a.txt", b"four five six"))
    assert response.status_code == 400
    assert "Two files are named a.txt" in response.json()["detail"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/notes.md", "notes.md"),
        ("..\\..\\Windows\\notes.txt", "notes.txt"),
        ("C:\\Users\\me\\Desktop\\plan.PDF", "plan.PDF"),
    ],
)
def test_file_names_cannot_point_outside_the_upload_folder(name: str, expected: str) -> None:
    assert web.safe_filename(name) == expected


@pytest.mark.parametrize("name", [None, "", "folder/", ".hidden.txt", "script.js"])
def test_unusable_file_names_are_refused(name: str | None) -> None:
    with pytest.raises(HTTPException):
        web.safe_filename(name)


def test_uploaded_name_with_a_path_is_stored_without_it() -> None:
    response = upload(("../../outside.txt", b"The canteen opens at noon."))
    assert response.status_code == 200
    assert sources() == ["outside.txt"]


# --- the evaluation refuses an index that is not the sample documents -------------


def test_evaluation_guard_spots_uploaded_documents(tmp_path: Path) -> None:
    assert cli.main(["index", str(SAMPLE_DOCS)]) == 0
    with Store(load_settings().db_path) as db:
        assert index_is_sample_docs(db.load_index())
    upload(("aquarium.pdf", AQUARIUM))
    with Store(load_settings().db_path) as db:
        assert not index_is_sample_docs(db.load_index())
