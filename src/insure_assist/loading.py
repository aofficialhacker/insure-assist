"""Load policy PDFs into page-level LangChain Documents, clean them, and split them into chunks.

Preview without touching the database:
    uv run python -m insure_assist.loading data/raw/care_care-supreme_wording.pdf
"""

import argparse
import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from insure_assist.config import get_settings

# <insurer>_<plan>_<wording|brochure>.pdf, e.g. care_care-supreme_wording.pdf
FILE_NAME_PATTERN = re.compile(
    r"^(?P<insurer>[a-z0-9]+)_(?P<plan>[a-z0-9-]+)_(?P<doc_type>wording|brochure)\.pdf$"
)
# Lines that are only a page number: "7", "Page 7", "7 of 50", "Page 7/50"
PAGE_NUMBER_LINE = re.compile(r"^(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?$", re.IGNORECASE)
MIN_CHUNK_CHARS = 40  # drop fragments too short to answer anything


@dataclass(frozen=True)
class DocInfo:
    insurer: str
    plan_name: str
    doc_type: str


def parse_file_name(name: str) -> DocInfo:
    match = FILE_NAME_PATTERN.match(name)
    if not match:
        raise ValueError(f"{name!r} does not follow <insurer>_<plan>_<wording|brochure>.pdf")
    return DocInfo(match["insurer"], match["plan"], match["doc_type"])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


Block = tuple[float, float, float, float, str]  # x0, y0, x1, y1, text


def order_blocks(blocks: list[Block], page_width: float, gutter: float = 20.0) -> list[str]:
    """Reading order for one- and two-column pages.

    Walking down the page, blocks are collected into a left and a right column. A block that
    spans both columns (a title, a table) closes the current band: the left column is emitted,
    then the right, then the spanning block, so text never jumps between columns mid-sentence.
    """
    mid = page_width / 2
    out: list[Block] = []
    left: list[Block] = []
    right: list[Block] = []

    def flush() -> None:
        out.extend(sorted(left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1]))
        left.clear()
        right.clear()

    for block in sorted(blocks, key=lambda b: b[1]):
        x0, _, x1, _, _ = block
        if x0 < mid - gutter and x1 > mid + gutter:  # spans both columns
            flush()
            out.append(block)
        elif x1 <= mid + gutter:
            left.append(block)
        else:
            right.append(block)
    flush()
    return [b[4] for b in out]


def read_pages(path: Path) -> list[str]:
    """Text of each page in reading order (column-aware)."""
    pages = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            # "blocks" = paragraphs with their position; type 0 = text (1 would be an image)
            blocks = [b[:5] for b in page.get_text("blocks") if b[6] == 0]
            # One line per block: the PDF's hard line-wraps inside a paragraph are not meaning.
            # NFKC turns typographic ligatures ("ﬁ" U+FB01) back into plain letters ("fi"),
            # otherwise a keyword search for "benefit" never matches "beneﬁt".
            paragraphs = [
                " ".join(unicodedata.normalize("NFKC", text).split())
                for text in order_blocks(blocks, page.rect.width)
            ]
            pages.append("\n".join(p for p in paragraphs if p))
    return pages


def clean_pages(pages: list[str], min_share: float = 0.6) -> list[str]:
    """Remove repeated headers/footers and page-number lines; tidy whitespace.

    A short line that appears on at least `min_share` of the pages is treated as boilerplate.
    """
    split = [[line.strip() for line in page.splitlines()] for page in pages]
    boilerplate: set[str] = set()
    if len(pages) >= 3:
        counts = Counter(line for lines in split for line in set(lines) if line)
        boilerplate = {
            line for line, n in counts.items() if n / len(pages) >= min_share and len(line) <= 150
        }

    cleaned = []
    for lines in split:
        kept = [
            re.sub(r"\s+", " ", line)
            for line in lines
            if line not in boilerplate and not PAGE_NUMBER_LINE.match(line)
        ]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        cleaned.append(text)
    return cleaned


def load_pdf(path: Path) -> list[Document]:
    """One Document per non-empty page, with the metadata every chunk will inherit."""
    info = parse_file_name(path.name)
    pages = clean_pages(read_pages(path))
    return [
        Document(
            page_content=text,
            metadata={
                "source": path.name,
                "page": number,
                "insurer": info.insurer,
                "plan_name": info.plan_name,
                "doc_type": info.doc_type,
            },
        )
        for number, text in enumerate(pages, start=1)
        if text
    ]


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split page Documents into chunks; each chunk keeps its page metadata plus a chunk_index."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Prefer breaking at paragraphs, then lines, then sentences, then words
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(docs) if len(c.page_content) >= MIN_CHUNK_CHARS]
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview how PDFs are chunked")
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--show", type=int, default=2, help="sample chunks to print per file")
    args = parser.parse_args()
    s = get_settings()

    for path in args.pdfs:
        pages = load_pdf(path)
        chunks = split_documents(pages, s.chunk_size, s.chunk_overlap)
        sizes = [len(c.page_content) for c in chunks]
        print(f"\n=== {path.name}")
        print(
            f"pages with text: {len(pages)}   chunks: {len(chunks)}   "
            f"chars per chunk: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}"
        )
        for c in chunks[: args.show]:
            print(f"\n--- chunk {c.metadata['chunk_index']} (page {c.metadata['page']})")
            print(c.page_content[:600])


if __name__ == "__main__":
    main()
