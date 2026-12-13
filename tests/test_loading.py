"""Unit tests for file-name parsing, cleaning and splitting. No PDFs or database needed."""

import pytest
from langchain_core.documents import Document

from insure_assist.loading import (
    clean_pages,
    line_text,
    normalize_text,
    order_blocks,
    parse_file_name,
    split_documents,
)


def chars(spec: list[tuple[str, float, float]]) -> list[dict]:
    """Fake PyMuPDF character dicts: (char, x0, x1)."""
    return [{"c": c, "bbox": (x0, 0.0, x1, 10.0)} for c, x0, x1 in spec]


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Protect Beneﬁt", "Protect Benefit"),  # ligature
        ("SI below `15 lac:\n up to `10,000", "SI below ₹15 lac: up to ₹10,000"),  # rupee font
        ("use the `code` style", "use the `code` style"),  # a backtick not before a number stays
    ],
)
def test_normalize_text(raw: str, clean: str) -> None:
    assert normalize_text(raw) == clean


def test_line_text_rejoins_letter_spaced_words() -> None:
    # "t o  t h e": spaces between letters touch their neighbours; the word break leaves a gap
    spec = [
        ("t", 0, 2), (" ", 2, 4), ("o", 4, 6),
        (" ", 8, 10),  # 2-point gap before it: real word break
        ("t", 14, 16), (" ", 16, 18), ("h", 18, 20), (" ", 20, 22), ("e", 22, 24),
    ]  # fmt: skip
    assert line_text(chars(spec)) == "to the"


@pytest.mark.parametrize("text", ["room rent limit", "this is a big cover", "Rs. 5 lakh"])
def test_line_text_leaves_normal_text_alone(text: str) -> None:
    spec = [(c, i * 2.0, i * 2.0 + 2) for i, c in enumerate(text)]  # no gaps anywhere
    assert line_text(chars(spec)) == text


def test_parse_file_name() -> None:
    info = parse_file_name("care_care-supreme_wording.pdf")
    assert (info.insurer, info.plan_name, info.doc_type) == ("care", "care-supreme", "wording")


@pytest.mark.parametrize(
    "bad", ["Care_Supreme_wording.pdf", "care_supreme_leaflet.pdf", "care_supreme.pdf"]
)
def test_parse_file_name_rejects_bad_names(bad: str) -> None:
    with pytest.raises(ValueError, match="does not follow"):
        parse_file_name(bad)


def test_clean_pages_removes_repeated_header_and_page_numbers() -> None:
    header = "Care Health Insurance Ltd. UIN: CHIHLIP26001V022526"
    pages = [f"{header}\nSection {i} text about waiting periods.\nPage {i} of 4" for i in range(4)]
    cleaned = clean_pages(pages)
    assert all(header not in page for page in cleaned)
    assert all("Page" not in page for page in cleaned)
    assert cleaned[2] == "Section 2 text about waiting periods."


def test_clean_pages_keeps_lines_on_few_pages() -> None:
    pages = ["Maternity cover\nbody", "other", "more", "Maternity cover\nbody two"]
    assert "Maternity cover" in clean_pages(pages)[0]  # on 2 of 4 pages: below the 60% cut


def test_order_blocks_reads_left_column_before_right() -> None:
    # Page 600 wide: left column x 40-280, right column x 320-560, rows at the same heights
    blocks = [
        (40, 100, 280, 140, "L1"),
        (320, 100, 560, 140, "R1"),
        (40, 150, 280, 190, "L2"),
        (320, 150, 560, 190, "R2"),
    ]
    assert order_blocks(blocks, page_width=600) == ["L1", "L2", "R1", "R2"]


def test_order_blocks_full_width_block_separates_bands() -> None:
    blocks = [
        (40, 50, 560, 80, "TITLE"),
        (40, 100, 280, 140, "L1"),
        (320, 100, 560, 140, "R1"),
        (40, 300, 560, 330, "TABLE"),
        (40, 350, 280, 380, "L2"),
        (320, 350, 560, 380, "R2"),
    ]
    assert order_blocks(blocks, page_width=600) == ["TITLE", "L1", "R1", "TABLE", "L2", "R2"]


def test_split_keeps_page_metadata_and_numbers_chunks() -> None:
    long_text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(6))
    docs = [Document(page_content=long_text, metadata={"source": "x.pdf", "page": 7})]
    chunks = split_documents(docs, chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(c.metadata["page"] == 7 for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(len(c.page_content) <= 400 for c in chunks)
