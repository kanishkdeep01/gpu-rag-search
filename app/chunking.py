import json
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/chunks.jsonl")

# Sized to stay within all-MiniLM-L6-v2's 256-token limit (including heading breadcrumb)
TARGET_WORDS = 155
MAX_WORDS = 200
OVERLAP_WORDS = 35
MIN_TAIL_WORDS = 35

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
MYST_ANCHOR_RE = re.compile(r"^\([A-Za-z0-9_.\-]+\)=\s*$")
RST_UNDERLINE_RE = re.compile(r'^([=\-~^"+#*`:\'])\1{2,}\s*$')
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def word_count(text: str) -> int:
    return len(text.split())


def clean_heading(raw: str) -> str:
    # Strip MyST role markup like {func}`torch.vmap` -> torch.vmap
    cleaned = re.sub(r"\{[a-zA-Z0-9_:\-]+\}`~?([^`]+)`", r"\1", raw)
    cleaned = cleaned.replace("``", "`").strip()
    return cleaned


def strip_yaml_frontmatter(lines: list[str]) -> list[str]:
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 40)):
            if lines[i].strip() == "---":
                return lines[i + 1 :]
    return lines


def parse_markdown_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    lines = strip_yaml_frontmatter(text.splitlines())
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        breadcrumb = (
            " > ".join(title for _, title in heading_stack)
            if heading_stack
            else default_title
        )
        sections.append((breadcrumb, body))

    for line in lines:
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not fence_match.group(2).strip():
                in_fence = False
                fence_char = ""
                fence_len = 0
            buf.append(line)
            continue

        if not in_fence:
            if MYST_ANCHOR_RE.match(line.strip()):
                continue
            h_match = MD_HEADING_RE.match(line)
            if h_match:
                flush()
                level = len(h_match.group(1))
                title = clean_heading(h_match.group(2))
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        buf.append(line)

    flush()
    return sections


def parse_rst_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    level_order: dict[tuple[str, bool], int] = {}
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        breadcrumb = (
            " > ".join(title for _, title in heading_stack)
            if heading_stack
            else default_title
        )
        sections.append((breadcrumb, body))

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        # Case 1: Overlined + underlined RST title
        over_m = RST_UNDERLINE_RE.match(line)
        if (
            over_m
            and i + 2 < n
            and lines[i + 1].strip()
            and not lines[i + 1].startswith((" ", "\t"))
            and RST_UNDERLINE_RE.match(lines[i + 2])
            and lines[i + 2].strip()[0] == over_m.group(1)
        ):
            flush()
            key = (over_m.group(1), True)
            if key not in level_order:
                level_order[key] = len(level_order) + 1
            level = level_order[key]
            title = clean_heading(lines[i + 1])
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            i += 3
            continue

        # Case 2: Underlined-only RST title
        if (
            line.strip()
            and not line.startswith((" ", "\t", ".. ", ":"))
            and i + 1 < n
        ):
            under_m = RST_UNDERLINE_RE.match(lines[i + 1])
            if under_m and len(lines[i + 1].strip()) >= max(3, len(line.strip()) - 2):
                flush()
                key = (under_m.group(1), False)
                if key not in level_order:
                    level_order[key] = len(level_order) + 1
                level = level_order[key]
                title = clean_heading(line)
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                i += 2
                continue

        buf.append(line)
        i += 1

    flush()
    return sections


def split_into_blocks(section_text: str) -> list[tuple[bool, str]]:
    """Split section into (is_code_block, block_text) atomic units."""
    blocks: list[tuple[bool, str]] = []
    cur: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    def flush_prose() -> None:
        txt = "\n".join(cur).strip()
        cur.clear()
        if txt:
            blocks.append((False, txt))

    for line in section_text.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                flush_prose()
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                cur.append(line)
            elif marker[0] == fence_char and len(marker) >= fence_len and not fence_match.group(2).strip():
                cur.append(line)
                blocks.append((True, "\n".join(cur).strip()))
                cur.clear()
                in_fence = False
                fence_char = ""
                fence_len = 0
            else:
                cur.append(line)
            continue

        if in_fence:
            cur.append(line)
        elif not line.strip():
            flush_prose()
        else:
            cur.append(line)

    if cur:
        blocks.append((in_fence, "\n".join(cur).strip()))

    # Drop empty MyST metadata-only directives like ```{currentmodule} torch.amp```
    cleaned_blocks: list[tuple[bool, str]] = []
    for is_code, blk in blocks:
        if is_code and blk.startswith("```{currentmodule}") and word_count(blk) < 6:
            continue
        cleaned_blocks.append((is_code, blk))
    return cleaned_blocks


def split_large_block(is_code: bool, block: str, max_words: int) -> list[str]:
    if word_count(block) <= max_words:
        return [block]

    if is_code:
        # Split long code blocks on line boundaries only
        lines = block.splitlines()
        parts: list[str] = []
        cur: list[str] = []
        cur_w = 0
        for line in lines:
            w = word_count(line)
            if cur and cur_w + w > max_words:
                parts.append("\n".join(cur))
                cur = [line]
                cur_w = w
            else:
                cur.append(line)
                cur_w += w
        if cur:
            parts.append("\n".join(cur))
        return parts

    # Split long prose paragraphs on sentence boundaries
    sentences = SENTENCE_SPLIT_RE.split(block)
    parts = []
    cur_sents: list[str] = []
    cur_w = 0
    for sent in sentences:
        w = word_count(sent)
        if cur_sents and cur_w + w > max_words:
            parts.append(" ".join(cur_sents))
            cur_sents = [sent]
            cur_w = w
        else:
            cur_sents.append(sent)
            cur_w += w
    if cur_sents:
        parts.append(" ".join(cur_sents))
    return parts


def trailing_sentence_overlap(chunk_text: str, overlap_words: int) -> str:
    """Take complete trailing sentences from the last prose block (never mid-sentence)."""
    if overlap_words <= 0:
        return ""
    # Skip overlap if chunk ends with a fenced code block
    if chunk_text.rstrip().endswith(("```", "~~~")):
        return ""
    paragraphs = [p.strip() for p in chunk_text.split("\n\n") if p.strip()]
    if not paragraphs:
        return ""
    last_para = paragraphs[-1]
    if last_para.startswith(("```", "~~~")):
        return ""

    sentences = SENTENCE_SPLIT_RE.split(last_para)
    selected: list[str] = []
    total_w = 0
    for sent in reversed(sentences):
        w = word_count(sent)
        if selected and total_w + w > overlap_words:
            break
        selected.append(sent)
        total_w += w
        if total_w >= overlap_words:
            break
    selected.reverse()
    overlap = " ".join(selected).strip()
    # Avoid duplicating almost the entire chunk
    if word_count(overlap) >= int(word_count(chunk_text) * 0.6):
        return ""
    return overlap


def chunk_section(
    section_text: str,
    target_words: int = TARGET_WORDS,
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[str]:
    units: list[str] = []
    for is_code, blk in split_into_blocks(section_text):
        units.extend(split_large_block(is_code, blk, max_words=max_words))

    if not units:
        return []

    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0

    for unit in units:
        u_w = word_count(unit)
        if cur and (cur_w + u_w > max_words or (cur_w >= target_words and cur_w + u_w > target_words)):
            finished = "\n\n".join(cur).strip()
            chunks.append(finished)

            overlap = trailing_sentence_overlap(finished, overlap_words)
            if overlap and word_count(overlap) + u_w <= max_words:
                cur = [overlap, unit]
                cur_w = word_count(overlap) + u_w
            else:
                cur = [unit]
                cur_w = u_w
        else:
            cur.append(unit)
            cur_w += u_w

    if cur:
        tail = "\n\n".join(cur).strip()
        # Merge tiny trailing stub into previous chunk if it fits comfortably
        if (
            chunks
            and word_count(tail) < MIN_TAIL_WORDS
            and word_count(chunks[-1]) + word_count(tail) <= max_words + 30
        ):
            chunks[-1] = f"{chunks[-1]}\n\n{tail}"
        else:
            chunks.append(tail)

    return chunks


def chunk_document(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    default_title = path.stem.replace("_", " ").title()

    if path.suffix.lower() == ".rst":
        sections = parse_rst_sections(text, default_title=default_title)
    else:
        sections = parse_markdown_sections(text, default_title=default_title)

    records: list[dict] = []
    idx = 0
    for heading, body in sections:
        for chunk in chunk_section(body):
            if word_count(chunk) < 5:
                continue
            records.append(
                {
                    "chunk_id": f"{path.name}::{idx}",
                    "source": path.name,
                    "heading": heading,
                    "text": chunk,
                }
            )
            idx += 1
    return records


def main() -> None:
    records: list[dict] = []
    for path in sorted(RAW_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".md", ".rst"}:
            continue
        records.extend(chunk_document(path))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    word_counts = [word_count(r["text"]) for r in records]
    avg_w = sum(word_counts) / len(word_counts) if word_counts else 0
    print(
        f"Created {len(records)} structure-aware chunks -> {OUT_PATH} "
        f"(avg={avg_w:.1f}w, min={min(word_counts)}, max={max(word_counts)})"
    )


if __name__ == "__main__":
    main()