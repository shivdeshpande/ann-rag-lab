"""Retrievers: BM25 (lexical), dense (nomic-embed-text + FAISS HNSW), and hybrid (RRF).

    python -m rag.retrieve --build          # embed chunks, build the HNSW index
    python -m rag.retrieve "what is RaBitQ-SSD's I/O pipeline?"
"""
import argparse
import json
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from . import config, llm

TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in open(config.CHUNKS)]


def doc_text(c: dict) -> str:
    # Prefixing the paper title gives every chunk its document context,
    # so a chunk that says "our method" still matches the method's name.
    return f"{c['title']}\n{c['text']}"


def build():
    chunks = load_chunks()
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vecs = llm.embed([doc_text(c) for c in chunks], kind="document")
    index = faiss.IndexHNSWFlat(vecs.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.add(vecs)
    faiss.write_index(index, str(config.INDEX_DIR / "hnsw.faiss"))
    print(f"indexed {index.ntotal} chunks, dim={vecs.shape[1]}")


class Retriever:
    def __init__(self, mode: str = config.RETRIEVER):
        self.mode = mode
        self.chunks = load_chunks()
        self.bm25 = BM25Okapi([tokenize(doc_text(c)) for c in self.chunks])
        self.hnsw = faiss.read_index(str(config.INDEX_DIR / "hnsw.faiss"))
        self.hnsw.hnsw.efSearch = 128

    def _bm25(self, q: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-scores)[:n])

    def _dense(self, q: str, n: int) -> list[int]:
        _, ids = self.hnsw.search(llm.embed([q], kind="query"), n)
        return [int(i) for i in ids[0] if i >= 0]

    def search(self, q: str, k: int = config.TOP_K) -> list[dict]:
        if self.mode == "bm25":
            ranked = self._bm25(q, k)
        elif self.mode == "dense":
            ranked = self._dense(q, k)
        else:  # reciprocal rank fusion of both lists
            fused: dict[int, float] = {}
            for lst in (self._bm25(q, 50), self._dense(q, 50)):
                for rank, i in enumerate(lst):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank + 1)
            ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] for i in ranked]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--mode", default=config.RETRIEVER)
    a = ap.parse_args()
    if a.build:
        build()
    if a.query:
        for c in Retriever(a.mode).search(a.query):
            print(f"{c['chunk_id']}  p{c['pages']}  {c['title'][:50]}\n    {c['text'][:160]}...")
