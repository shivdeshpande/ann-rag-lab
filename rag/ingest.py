"""PDF -> cleaned text -> overlapping word-window chunks (data/chunks.jsonl).

    python -m rag.ingest
"""
import json
import re

import pymupdf

from . import config

REF_HEADING = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$", re.I)
APPX_HEADING = re.compile(r"^\s*([A-Z]\.?\s+|appendix\b)", re.I)


def clean(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return text


def page_lines(pdf_path):
    """Yield (page_no, line) for body text, skipping the reference list."""
    doc = pymupdf.open(pdf_path)
    in_refs = False
    for pno, page in enumerate(doc, start=1):
        for line in clean(page.get_text()).splitlines():
            if REF_HEADING.match(line):
                in_refs = True
                continue
            # Some papers put appendices after the references; keep those.
            if in_refs and APPX_HEADING.match(line) and len(line) < 80 and "appendix" in line.lower():
                in_refs = False
            if not in_refs and line.strip():
                yield pno, line.strip()


def chunk_paper(paper: dict) -> list[dict]:
    words, pages = [], []
    for pno, line in page_lines(config.PDF_DIR / f"{paper['id']}.pdf"):
        for w in line.split():
            words.append(w)
            pages.append(pno)

    step = config.CHUNK_WORDS - config.CHUNK_OVERLAP
    chunks = []
    for n, start in enumerate(range(0, max(len(words) - config.CHUNK_OVERLAP, 1), step)):
        end = min(start + config.CHUNK_WORDS, len(words))
        text = " ".join(words[start:end])
        chunks.append({
            "chunk_id": f"{paper['id']}#{n:03d}",
            "paper_id": paper["id"],
            "title": paper["title"],
            "pages": sorted(set(pages[start:end])),
            "text": text,
        })
    return chunks


def main():
    papers = json.loads(config.MANIFEST.read_text())
    total = 0
    with open(config.CHUNKS, "w") as f:
        for p in papers:
            cs = chunk_paper(p)
            total += len(cs)
            for c in cs:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
            print(f"{p['id']}: {len(cs):3d} chunks  {p['title'][:60]}")
    print(f"wrote {total} chunks to {config.CHUNKS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
