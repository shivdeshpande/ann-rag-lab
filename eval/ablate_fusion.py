"""Retrieval-only ablation: RRF weighting and the title prefix (chunk@5).

    python -m eval.ablate_fusion
"""
import numpy as np
from rag.retrieve import Retriever, load_chunks, tokenize
from rank_bm25 import BM25Okapi
from eval.gold import load_questions, attach_gold_chunks
chunks = load_chunks()
qs = [q for q in attach_gold_chunks(load_questions(), chunks) if q['type'] != 'unanswerable']
r = Retriever('hybrid')
dense = {q['id']: r._dense(q['question'], 50) for q in qs}
bm = {q['id']: r._bm25(q['question'], 50) for q in qs}
def hit(lists_fn, k=5):
    h = []
    for q in qs:
        top = lists_fn(q)[:k]
        h.append(any(chunks[i]['chunk_id'] in q['gold_chunk_ids'] for i in top))
    return 100*np.mean(h)
def rrf(q, wb, wd):
    f = {}
    for w, lst in ((wb, bm[q['id']]), (wd, dense[q['id']])):
        for rank, i in enumerate(lst): f[i] = f.get(i, 0) + w/(60+rank+1)
    return sorted(f, key=f.get, reverse=True)
print("chunk@5  bm25:", hit(lambda q: bm[q['id']]), " dense:", hit(lambda q: dense[q['id']]))
for wb in (1, 2, 3):
    print(f"chunk@5  RRF bm25 weight {wb}:", hit(lambda q: rrf(q, wb, 1)))
# BM25 without the title prefix on every chunk
b2 = BM25Okapi([tokenize(c['text']) for c in chunks])
nt = {q['id']: list(np.argsort(-b2.get_scores(tokenize(q['question'])))[:50]) for q in qs}
print("chunk@5  bm25 no title prefix:", hit(lambda q: nt[q['id']]))
for kind in ('factual', 'method'):
    sub = [q for q in qs if q['type'] == kind]
    print(kind, len(sub), "bm25", 100*np.mean([any(chunks[i]['chunk_id'] in q['gold_chunk_ids'] for i in bm[q['id']][:5]) for q in sub]),
          "dense", 100*np.mean([any(chunks[i]['chunk_id'] in q['gold_chunk_ids'] for i in dense[q['id']][:5]) for q in sub]))
