"""Merge drafted question batches + unanswerable questions into eval/questions.jsonl.

    python scripts/merge_questions.py path/to/batch_*.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["question", "type", "names_system", "gold_paper_ids", "evidence", "reference_answer"]


def main(paths):
    qs = []
    for p in sorted(paths):
        for line in open(p):
            if line.strip():
                d = json.loads(line)
                qs.append({k: d[k] for k in KEYS})
    for line in open(ROOT / "eval" / "unanswerable.jsonl"):
        d = json.loads(line)
        qs.append({**d, "names_system": True, "evidence": "", "reference_answer": ""})
    with open(ROOT / "eval" / "questions.jsonl", "w") as f:
        for i, q in enumerate(qs, 1):
            f.write(json.dumps({"id": f"q{i:03d}", **q}, ensure_ascii=False) + "\n")
    print(f"wrote {len(qs)} questions")


if __name__ == "__main__":
    main(sys.argv[1:])
