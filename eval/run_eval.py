"""Evaluation harness: retrieval hit-rate for every retriever, then answer
faithfulness / correctness / abstention for one end-to-end configuration.

    python -m eval.run_eval                     # full run (retrieval + generation + judge)
    python -m eval.run_eval --retrieval-only    # fast: no LLM calls except query embeddings
    python -m eval.run_eval --limit 5           # smoke test

Writes results/results.md (tables) and results/per_question.jsonl (everything).
Generation + judging is cached in results/cache.jsonl so an interrupted run resumes.
"""
import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from tabulate import tabulate

from rag import config
from rag.answer import answer
from rag.retrieve import Retriever, load_chunks

from . import judge
from .gold import attach_gold_chunks, load_questions

RESULTS = config.ROOT / "results"
MODES = ["bm25", "dense", "hybrid"]
KS = [1, 3, 5, 10]


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


# --------------------------------------------------------------------------- retrieval
def eval_retrieval(questions, retrievers) -> tuple[dict, dict]:
    """Returns (summary rows, per-question ranks)."""
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    ranks = defaultdict(dict)  # qid -> mode -> {"paper_rank", "chunk_rank", "top"}
    for mode, r in retrievers.items():
        for q in answerable:
            top = r.search(q["question"], max(KS))
            pr = next((i for i, c in enumerate(top, 1) if c["paper_id"] in q["gold_paper_ids"]), None)
            cr = next((i for i, c in enumerate(top, 1) if c["chunk_id"] in q["gold_chunk_ids"]), None)
            ranks[q["id"]][mode] = {"paper_rank": pr, "chunk_rank": cr,
                                    "top": [c["chunk_id"] for c in top]}
    summary = {}
    for mode in retrievers:
        row = {}
        for k in KS:
            row[f"paper@{k}"] = mean([(ranks[q["id"]][mode]["paper_rank"] or 99) <= k for q in answerable])
            row[f"chunk@{k}"] = mean([(ranks[q["id"]][mode]["chunk_rank"] or 99) <= k for q in answerable])
        row["MRR@10"] = mean([1 / ranks[q["id"]][mode]["chunk_rank"] if ranks[q["id"]][mode]["chunk_rank"] else 0
                              for q in answerable])
        summary[mode] = row
    return summary, ranks


# --------------------------------------------------------------------------- generation
def load_cache(path: Path) -> dict:
    """Later lines win, so a judged record replaces its answer-only record."""
    cache = {}
    if path.exists():
        for line in open(path):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:  # line cut off by an interrupted run
                continue
            cache[(d["qid"], d["cfg"])] = d
    return cache


def cited_ids(text: str, contexts: list[dict]) -> list[str]:
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return [contexts[n - 1]["chunk_id"] for n in sorted(nums) if 1 <= n <= len(contexts)]


def needs_judging(q: dict, rec: dict) -> bool:
    return ((not rec["abstained"] and "faithfulness" not in rec)
            or (q["type"] != "unanswerable" and "correctness" not in rec))


def eval_generation(questions, retriever, k: int, cfg: str) -> list[dict]:
    """Two passes so each model is loaded once: all answers with the generator,
    then all judging with the judge. Alternating per question makes Ollama swap
    the two models in and out of memory on every call."""
    cache_path = RESULTS / "cache.jsonl"
    cache = load_cache(cache_path)
    chunk_by_id = {c["chunk_id"]: c for c in retriever.chunks}

    with open(cache_path, "a") as cf:
        def save(rec):
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            cache[(rec["qid"], cfg)] = rec

        todo = [q for q in questions if (q["id"], cfg) not in cache]
        print(f"pass 1/2: answering {len(todo)} questions with {config.GEN_MODEL}")
        for i, q in enumerate(todo, 1):
            t0 = time.time()
            a = answer(q["question"], retriever, k=k)
            save({"qid": q["id"], "cfg": cfg, "answer": a["answer"], "abstained": a["abstained"],
                  "context_ids": [c["chunk_id"] for c in a["contexts"]],
                  "cited": cited_ids(a["answer"], a["contexts"]),
                  "gen_seconds": round(time.time() - t0, 1)})
            print(f"  [{i}/{len(todo)}] {q['id']} {time.time() - t0:.1f}s")

        todo = [q for q in questions if needs_judging(q, cache[(q["id"], cfg)])]
        print(f"pass 2/2: judging {len(todo)} answers with {config.JUDGE_MODEL}")
        for i, q in enumerate(todo, 1):
            t0 = time.time()
            rec = dict(cache[(q["id"], cfg)])
            contexts = [chunk_by_id[c] for c in rec["context_ids"]]
            if not rec["abstained"]:
                rec["faithfulness"] = judge.faithfulness(rec["answer"], contexts)
            if q["type"] != "unanswerable":
                rec["correctness"] = judge.correctness(q["question"], q["reference_answer"], rec["answer"])
            rec["judge_seconds"] = round(time.time() - t0, 1)
            save(rec)
            print(f"  [{i}/{len(todo)}] {q['id']} {rec['judge_seconds']}s "
                  f"{'ABSTAIN' if rec['abstained'] else rec.get('correctness', {}).get('label', '-')}")

    return [cache[(q["id"], cfg)] for q in questions]


def failure_bucket(q, gen, rank) -> str:
    if q["type"] == "unanswerable":
        return "ok_abstained" if gen["abstained"] else "answered_unanswerable"
    label = gen["correctness"]["label"]
    if label == "correct":
        return "ok"
    faithful = gen["abstained"] or (gen["faithfulness"]["score"] in (None, 1.0))
    if rank["paper_rank"] is None:
        cause = "retrieval_wrong_paper"
    elif not set(gen["context_ids"]) & set(q["gold_chunk_ids"]):
        cause = "retrieval_right_paper_wrong_chunk"
    else:
        cause = "generation"
    if gen["abstained"]:
        return f"{cause}:abstained"
    return f"{cause}:{'unfaithful' if not faithful else 'faithful'}:{label}"


# --------------------------------------------------------------------------- report
def report(questions, ret_summary, ranks, gens, cfg, k) -> str:
    L = [f"# Results\n\nCorpus: {len(load_chunks())} chunks from 25 arXiv ANN papers. "
         f"Questions: {len(questions)} ({sum(q['type'] != 'unanswerable' for q in questions)} answerable, "
         f"{sum(q['type'] == 'unanswerable' for q in questions)} unanswerable).\n"]

    L.append("## Retrieval hit-rate (answerable questions)\n")
    L.append("`paper@k`: a chunk from the gold paper is in the top-k. "
             "`chunk@k`: the chunk holding the gold evidence is in the top-k.\n")
    hdr = ["retriever"] + [f"paper@{k}" for k in KS] + [f"chunk@{k}" for k in KS] + ["MRR@10"]
    rows = [[m] + [pct(r[h]) if h != "MRR@10" else f"{r[h]:.3f}" for h in hdr[1:]]
            for m, r in ret_summary.items()]
    L.append(tabulate(rows, hdr, tablefmt="github") + "\n")

    # breakdown by question phrasing for the generation retriever
    mode = cfg.split("|")[0]
    L.append(f"### `{mode}` chunk@{k} by question kind\n")
    rows = []
    groups = defaultdict(list)
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        groups[f"{q['type']}, {'names system' if q['names_system'] else 'unnamed'}"].append(q)
    for g, qs in sorted(groups.items()):
        rows.append([g, len(qs),
                     pct(mean([(ranks[q['id']][mode]['paper_rank'] or 99) <= k for q in qs])),
                     pct(mean([(ranks[q['id']][mode]['chunk_rank'] or 99) <= k for q in qs]))])
    L.append(tabulate(rows, ["kind", "n", f"paper@{k}", f"chunk@{k}"], tablefmt="github") + "\n")

    if gens:
        qmap = {q["id"]: q for q in questions}
        ans = [g for g in gens if qmap[g["qid"]]["type"] != "unanswerable"]
        una = [g for g in gens if qmap[g["qid"]]["type"] == "unanswerable"]
        answered = [g for g in gens if not g["abstained"]]
        labels = Counter(g["correctness"]["label"] for g in ans)
        L.append(f"## End-to-end answers (`{cfg}`)\n")
        rows = [
            ["Faithfulness (mean share of supported claims, answered questions)",
             pct(mean([g["faithfulness"]["score"] for g in answered]))],
            ["Fully faithful answers (every claim supported)",
             pct(mean([g["faithfulness"]["score"] == 1.0 for g in answered
                       if g["faithfulness"]["score"] is not None]))],
            ["Correct (answerable)", pct(labels["correct"] / len(ans))],
            ["Partially correct (answerable)", pct(labels["partial"] / len(ans))],
            ["Incorrect (answerable)", pct(labels["incorrect"] / len(ans))],
            ["False abstention (answerable, said \"don't know\")", pct(mean([g["abstained"] for g in ans]))],
            ["Correct abstention (unanswerable)", pct(mean([g["abstained"] for g in una]))],
            ["Answers citing a gold chunk (answerable, answered)",
             pct(mean([bool(set(g["cited"]) & set(qmap[g["qid"]]["gold_chunk_ids"]))
                       for g in ans if not g["abstained"]]))],
            ["Median seconds to answer one question (qwen3:4b, local)",
             f"{statistics.median(g['gen_seconds'] for g in gens if 'gen_seconds' in g):.0f}"
             if any("gen_seconds" in g for g in gens) else "–"],
        ]
        L.append(tabulate(rows, ["metric", "%"], tablefmt="github") + "\n")

        L.append("## Failure buckets\n")
        buckets = Counter(failure_bucket(qmap[g["qid"]], g, ranks.get(g["qid"], {}).get(mode, {}))
                          for g in gens)
        L.append(tabulate(sorted(buckets.items(), key=lambda x: -x[1]), ["bucket", "count"],
                          tablefmt="github") + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--mode", default=config.RETRIEVER, help="retriever for end-to-end answers")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    chunks = load_chunks()
    questions = attach_gold_chunks(load_questions(), chunks)[: a.limit]
    missing = [q["id"] for q in questions if q["type"] != "unanswerable" and not q["gold_chunk_ids"]]
    if missing:
        raise SystemExit(f"evidence not found in chunks for {missing}; run python -m eval.gold")

    retrievers = {m: Retriever(m) for m in MODES}
    print("retrieval eval ...")
    ret_summary, ranks = eval_retrieval(questions, retrievers)

    cfg = f"{a.mode}|k={a.k}|gen={config.GEN_MODEL}|judge={config.JUDGE_MODEL}|chunk={config.CHUNK_WORDS}"
    gens = []
    if not a.retrieval_only:
        print(f"generation eval ({cfg}) ...")
        gens = eval_generation(questions, retrievers[a.mode], a.k, cfg)

    md = report(questions, ret_summary, ranks, gens, cfg, a.k)
    (RESULTS / "results.md").write_text(md)
    gmap = {g["qid"]: g for g in gens}
    with open(RESULTS / "per_question.jsonl", "w") as f:
        for q in questions:
            rec = {**q, "retrieval": ranks.get(q["id"], {}), "generation": gmap.get(q["id"])}
            if q["id"] in gmap:
                rec["bucket"] = failure_bucket(q, gmap[q["id"]], ranks.get(q["id"], {}).get(a.mode, {}))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(md)


if __name__ == "__main__":
    main()
