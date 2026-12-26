from pathlib import Path

import pytest
from fpdf import FPDF

from docproof.documents import Page, chunk_pages, load_folder, read_pages, split_words

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


def numbered_words(count: int) -> str:
    return " ".join(f"w{i}" for i in range(count))


def make_pdf(path: Path, pages: list[str]) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    pdf.output(str(path))


# --- split_words ---------------------------------------------------------------


def test_split_words_overlaps_by_the_requested_number_of_words() -> None:
    pieces = split_words(numbered_words(10), size=4, overlap=1)
    assert pieces == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_split_words_every_word_appears_in_some_piece() -> None:
    text = numbered_words(257)
    pieces = split_words(text, size=120, overlap=30)
    covered = {word for piece in pieces for word in piece.split()}
    assert covered == set(text.split())


def test_split_words_short_text_gives_one_piece() -> None:
    assert split_words("only a few words", size=120, overlap=30) == ["only a few words"]


def test_split_words_does_not_add_a_piece_that_is_only_overlap() -> None:
    # 120 words fit exactly in one piece; there must not be a second piece of overlap only.
    assert len(split_words(numbered_words(120), size=120, overlap=30)) == 1


def test_split_words_empty_or_blank_text_gives_no_pieces() -> None:
    assert split_words("", size=120, overlap=30) == []
    assert split_words("  \n\t ", size=120, overlap=30) == []


def test_split_words_collapses_whitespace() -> None:
    assert split_words("a\n\nb\t c", size=10, overlap=0) == ["a b c"]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_split_words_rejects_bad_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_words("some text", size=size, overlap=overlap)


# --- chunk_pages and read_pages ------------------------------------------------


def test_chunks_keep_source_and_page_and_never_cross_pages() -> None:
    pages = [Page(number=1, text=numbered_words(5)), Page(number=2, text="second page text")]
    chunks = chunk_pages("doc.pdf", pages, size=3, overlap=1)
    assert [(c.page, c.text) for c in chunks] == [
        (1, "w0 w1 w2"),
        (1, "w2 w3 w4"),
        (2, "second page text"),
    ]
    assert all(c.source == "doc.pdf" for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2]


def test_read_text_file_has_no_page_number(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# Title\n\nHello world.", encoding="utf-8")
    assert read_pages(path) == [Page(number=None, text="# Title\n\nHello world.")]


def test_read_pdf_gives_one_page_each_with_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "two.pdf"
    make_pdf(path, ["Alpha page text", "Beta page text"])
    pages = read_pages(path)
    assert [p.number for p in pages] == [1, 2]
    assert "Alpha" in pages[0].text
    assert "Beta" in pages[1].text


# --- load_folder ---------------------------------------------------------------


def test_load_folder_warns_about_files_it_cannot_use(tmp_path: Path) -> None:
    (tmp_path / "good.txt").write_text("useful text here", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   \n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "latin1.txt").write_bytes("caf\xe9".encode("latin-1"))
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    make_pdf(tmp_path / "blank.pdf", [""])

    result = load_folder(tmp_path, size=120, overlap=30)

    assert [c.source for c in result.chunks] == ["good.txt"]
    assert result.files_read == 1
    warned_about = sorted(w.split(":")[0] for w in result.warnings)
    assert warned_about == ["blank.pdf", "broken.pdf", "empty.txt", "image.png", "latin1.txt"]
    assert any("blank.pdf" in w and "no readable text" in w for w in result.warnings)


def test_load_folder_uses_paths_relative_to_the_folder(tmp_path: Path) -> None:
    (tmp_path / "team").mkdir()
    (tmp_path / "team" / "handbook.md").write_text("team handbook text", encoding="utf-8")
    result = load_folder(tmp_path, size=120, overlap=30)
    assert [c.source for c in result.chunks] == ["team/handbook.md"]


def test_sample_documents_all_load_and_the_pdf_has_two_pages() -> None:
    result = load_folder(SAMPLE_DOCS, size=120, overlap=30)
    assert result.warnings == []
    sources = {c.source for c in result.chunks}
    assert len(sources) >= 4
    pdf_pages = {c.page for c in result.chunks if c.source.endswith(".pdf")}
    assert pdf_pages == {1, 2}
    assert all(c.page is None for c in result.chunks if not c.source.endswith(".pdf"))
