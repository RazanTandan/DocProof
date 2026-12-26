"""Command line interface: `docproof <command> ...`."""

import argparse
import sys
from pathlib import Path

from docproof.config import SettingsError, load_settings
from docproof.documents import DocumentError, load_folder


def cmd_chunks(folder: Path) -> int:
    """Print every chunk of a folder, with its file name and page number."""
    settings = load_settings()
    result = load_folder(folder, settings.chunk_words, settings.chunk_overlap)
    for chunk in result.chunks:
        words = len(chunk.text.split())
        print(f"--- [{chunk.location()}] chunk {chunk.index} ({words} words)")
        print(chunk.text)
        print()
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(
        f"{len(result.chunks)} chunks from {result.files_read} files "
        f"({settings.chunk_words} words each, {settings.chunk_overlap} overlapping)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docproof", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    chunks = commands.add_parser("chunks", help="print the chunks of a folder of documents")
    chunks.add_argument("folder", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "chunks":
            return cmd_chunks(args.folder)
    except (DocumentError, SettingsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 2  # argparse already rejects unknown commands; this is only a fallback


if __name__ == "__main__":
    sys.exit(main())
