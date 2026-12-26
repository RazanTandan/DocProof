"""Read documents and split them into overlapping chunks."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class Page:
    """Text from one page of a PDF, or from a whole text file (number is None)."""

    number: int | None
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str  # file path relative to the indexed folder, e.g. "leave_policy.txt"
    page: int | None  # 1-based page number for PDFs, None for text files
    index: int  # position of this chunk within its file, starting at 0
    text: str

    def location(self) -> str:
        if self.page is None:
            return self.source
        return f"{self.source}, page {self.page}"


class DocumentError(Exception):
    """A file could not be read."""


def read_pages(path: Path) -> list[Page]:
    """Return the text of a file. A PDF gives one Page per page."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(path)
            return [
                Page(number=i, text=page.extract_text() or "")
                for i, page in enumerate(reader.pages, start=1)
            ]
        except (PdfReadError, OSError, ValueError) as error:
            raise DocumentError(f"could not read PDF: {error}") from error
    if suffix in {".txt", ".md"}:
        try:
            return [Page(number=None, text=path.read_text(encoding="utf-8"))]
        except UnicodeDecodeError:
            raise DocumentError("not valid UTF-8 text") from None
        except OSError as error:
            raise DocumentError(f"could not read file: {error}") from error
    raise DocumentError(f"unsupported file type {suffix!r}")


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into pieces of `size` words, each sharing `overlap` words with the last.

    Whitespace is collapsed to single spaces. Empty text gives no pieces.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    words = text.split()
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = start + size
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return pieces


def chunk_pages(source: str, pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Chunk each page separately, so every chunk has exactly one page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_words(page.text, size, overlap):
            chunks.append(Chunk(source=source, page=page.number, index=len(chunks), text=piece))
    return chunks


@dataclass
class FolderResult:
    chunks: list[Chunk]
    warnings: list[str]
    files_read: int


def load_folder(folder: Path, size: int, overlap: int) -> FolderResult:
    """Read every supported file under `folder` and chunk it.

    Problems never stop the whole folder and are never silent: each file that is
    unsupported, unreadable or has no text produces a warning.
    """
    if not folder.is_dir():
        raise DocumentError(f"{folder} is not a folder")

    chunks: list[Chunk] = []
    warnings: list[str] = []
    files_read = 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        source = path.relative_to(folder).as_posix()
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            warnings.append(f"{source}: skipped, unsupported file type")
            continue
        try:
            pages = read_pages(path)
        except DocumentError as error:
            warnings.append(f"{source}: skipped, {error}")
            continue
        file_chunks = chunk_pages(source, pages, size, overlap)
        if not file_chunks:
            warnings.append(f"{source}: skipped, no readable text (a scanned PDF?)")
            continue
        chunks.extend(file_chunks)
        files_read += 1
    return FolderResult(chunks=chunks, warnings=warnings, files_read=files_read)
