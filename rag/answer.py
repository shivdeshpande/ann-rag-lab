"""Retrieve-then-generate answering with numbered citations.

    python -m rag.answer "Which paper proposes rewindable HNSW and why?"
"""
import argparse

from . import config, llm
from .retrieve import Retriever

ABSTAIN = "I don't know based on the provided papers."

SYSTEM = f"""You answer questions about research papers on approximate nearest neighbor search.
Use ONLY the numbered context passages. Do not use outside knowledge.
Cite the passages you used like [1] or [2][4] right after each claim.
Keep the answer to 1-4 sentences. Copy numbers exactly as written in the passages.
If the passages do not contain the answer, reply exactly: {ABSTAIN}"""


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (paper: {c['title']}; pages {c['pages']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def answer(question: str, retriever: Retriever, k: int = config.TOP_K,
           model: str = config.GEN_MODEL) -> dict:
    chunks = retriever.search(question, k)
    prompt = f"Context passages:\n\n{format_context(chunks)}\n\nQuestion: {question}\nAnswer:"
    text = llm.chat(prompt, model=model, system=SYSTEM)
    return {"question": question, "answer": text, "contexts": chunks,
            "abstained": ABSTAIN.lower().rstrip(".") in text.lower()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default=config.RETRIEVER)
    a = ap.parse_args()
    out = answer(a.question, Retriever(a.mode))
    print(out["answer"], "\n")
    for i, c in enumerate(out["contexts"], 1):
        print(f"[{i}] {c['chunk_id']}  {c['title'][:70]}")
