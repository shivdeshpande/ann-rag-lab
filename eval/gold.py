"""Load the gold question set and map each evidence quote onto chunk ids.

Gold chunk ids are recomputed from the verbatim evidence at eval time, so
the gold set stays valid when you change chunk size or overlap.
"""
import json
import re
from pathlib import Path

from rag import config

QUESTIONS = Path(__file__).resolve().parent / "questions.jsonl"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def attach_gold_chunks(questions: list[dict], chunks: list[dict]) -> list[dict]:
    by_paper: dict[str, list[dict]] = {}
    for c in chunks:
        by_paper.setdefault(c["paper_id"], []).append(c)
    for q in questions:
        q["gold_chunk_ids"] = []
        if q["type"] == "unanswerable":
            continue
        ev = norm(q["evidence"])
        words = ev.split()
        head, tail = " ".join(words[:8]), " ".join(words[-8:])
        for pid in q["gold_paper_ids"]:
            cands = by_paper.get(pid, [])
            full = [c["chunk_id"] for c in cands if ev in norm(c["text"])]
            # Evidence that straddles a chunk boundary: accept chunks holding either end.
            q["gold_chunk_ids"] += full or [
                c["chunk_id"] for c in cands if head in norm(c["text"]) or tail in norm(c["text"])
            ]
    return questions


def validate(questions: list[dict], chunks: list[dict]) -> list[str]:
    attach_gold_chunks(questions, chunks)
    return [q["id"] for q in questions if q["type"] != "unanswerable" and not q["gold_chunk_ids"]]


if __name__ == "__main__":
    chunks = [json.loads(l) for l in open(config.CHUNKS)]
    qs = load_questions()
    bad = validate(qs, chunks)
    print(f"{len(qs)} questions, {len(bad)} with evidence not found in any chunk: {bad}")
