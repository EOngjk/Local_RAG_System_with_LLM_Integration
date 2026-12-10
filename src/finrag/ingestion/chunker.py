"""Structure-aware Markdown chunker.

Preserves `#` section headings as metadata, keeps Markdown tables intact
(`chunk_type="table"`), and applies overlapping chunking to long prose
(`chunk_type="narrative"`).
"""

import re
from collections.abc import Sequence

from finrag.models import NarrativePassage

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split long narrative text into overlapping chunks without breaking words."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking on a paragraph, sentence, or word boundary
            boundary = max(
                cleaned.rfind("\n\n", start, end),
                cleaned.rfind(". ", start, end),
                cleaned.rfind(" ", start, end),
            )
            if boundary > start + chunk_size // 2:
                end = boundary + (1 if cleaned[boundary] == "." else 0)

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _extract_blocks(
    markdown_text: str, initial_section: str
) -> tuple[list[tuple[str, str, str]], str]:
    """Parse a page's Markdown into `(section, chunk_type, text)` blocks."""
    blocks: list[tuple[str, str, str]] = []
    current_section = initial_section
    narrative_lines: list[str] = []
    table_lines: list[str] = []

    def flush_narrative() -> None:
        if narrative_lines:
            joined = "\n".join(narrative_lines).strip()
            if joined:
                blocks.append((current_section, "narrative", joined))
            narrative_lines.clear()

    def flush_table() -> None:
        if table_lines:
            joined = "\n".join(table_lines).strip()
            if joined:
                blocks.append((current_section, "table", joined))
            table_lines.clear()

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        # 1. Section heading
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_narrative()
            flush_table()
            current_section = heading_match.group(2).strip()
            continue
        # 2. Markdown table row
        if line.startswith("|") and line.endswith("|"):
            flush_narrative()
            table_lines.append(line)
            continue
        # 3. Blank line separates paragraphs / ends a table
        if not line:
            flush_table()
            flush_narrative()
            continue
        # 4. Regular prose line
        flush_table()
        narrative_lines.append(line)
    flush_table()
    flush_narrative()
    return blocks, current_section


def chunk_markdown_pages(
    pages: Sequence[tuple[int, str]],
    source_prefix: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 30,
) -> tuple[NarrativePassage, ...]:
    """Convert `(page_number, markdown_text)` pairs into `NarrativePassage` chunks."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
    passages: list[NarrativePassage] = []
    current_section = "General"
    for page_num, markdown_text in pages:
        blocks, current_section = _extract_blocks(markdown_text, current_section)
        chunk_idx = 0
        for section, chunk_type, text in blocks:
            if chunk_type == "table":
                # Keep tables intact so row/column structure is never destroyed
                pieces = [text]
            else:
                pieces = _split_long_text(text, chunk_size, chunk_overlap)
            for piece in pieces:
                if len(piece) < min_chunk_chars and chunk_type != "table":
                    continue
                passages.append(
                    NarrativePassage(
                        id=f"{source_prefix}-p{page_num}-c{chunk_idx}",
                        section=section,
                        page=page_num,
                        text=piece,
                        chunk_type=chunk_type,
                    )
                )
                chunk_idx += 1

    return tuple(passages)
