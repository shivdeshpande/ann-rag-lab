# ANN RAG Lab

A small retrieval-augmented Q&A system over **25 recent arXiv papers on approximate nearest
neighbor (ANN) search** (Jul–Dec 2026), plus an evaluation harness that measures
**retrieval hit-rate** and **answer faithfulness**. Everything runs locally with
[Ollama](https://ollama.com): no API keys, no cost.

- Results table: [`results/results.md`](results/results.md)
- What failed and why: [`WRITEUP.md`](WRITEUP.md)

## Why this corpus

The papers are newer than the models' training data, so the model can't answer from
memory, and a faithfulness score really measures grounding. The corpus is deliberately
clustered: 7 filtered-ANN papers, 4 disk-resident papers, 8 graph-index papers, 3 on
quantization and 2 on GPUs. Near-duplicate vocabulary across papers stresses retrieval.
The list is in [`data/papers.json`](data/papers.json).

## Pipeline

```
arXiv PDFs ─► PyMuPDF text ─► 220-word chunks (40 overlap, references dropped)
                                      │
             ┌────────────────────────┼─────────────────────────┐
           BM25                nomic-embed-text            hybrid = reciprocal
        (rank-bm25)          + FAISS HNSW (M=32)            rank fusion of both
             └────────────────────────┼─────────────────────────┘
                                top-5 chunks
                                      │
                    qwen3:4b answers with [n] citations,
                    or "I don't know based on the provided papers."
```

Every chunk is indexed with its paper title prepended, so a passage that says
"our method" still matches the method's name.

## Evaluation

**Gold set** ([`eval/questions.jsonl`](eval/questions.jsonl)): 85 questions.
- 75 answerable: 3 per paper, factual and method questions. For each paper, 2 questions
  name the system and 1 describes it without naming it.
- Every answerable question carries a **verbatim evidence quote** from the paper and a
  reference answer.
- 10 unanswerable questions, either out of corpus or with a false premise (e.g. "How does
  Rewind-HNSW use homomorphic encryption?").

Gold chunk ids are recomputed from the evidence quote at eval time, so the gold set stays
valid if you change the chunk size.

| Metric | How it is computed |
|---|---|
| `paper@k` | a chunk from the gold paper is in the top-k |
| `chunk@k`, MRR@10 | the chunk containing the evidence quote is in the top-k |
| Faithfulness | judge (qwen3:8b) splits the answer into atomic claims and checks each against the retrieved passages; score = supported / total |
| Correctness | judge compares the answer to the reference: correct / partial / incorrect |
| Abstention | rate of "I don't know" on unanswerable questions (good) and on answerable ones (bad) |
| Citation hit | the answer cites the gold chunk |
| Failure bucket | each miss is attributed to wrong paper, right paper but wrong chunk, or generation, and then to faithful or unfaithful |

The judge is a different and larger model than the generator, to reduce self-preference bias.

## Run it

Requires Python 3.10+ and Ollama.

```bash
brew install ollama            # or see ollama.com for Linux/Windows
```

```bash
ollama serve                   # leave running in another terminal
```

```bash
ollama pull nomic-embed-text && ollama pull qwen3:4b && ollama pull qwen3:8b
```

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

```bash
python scripts/fetch_papers.py      # downloads the 25 PDFs from arXiv (~40 MB)
```

```bash
python -m rag.ingest                # PDFs -> data/chunks.jsonl
```

```bash
python -m rag.retrieve --build      # embeds chunks, builds the HNSW index (~1 min)
```

Ask a question:

```bash
python -m rag.answer "How does KuroANN avoid unnecessary SSD reads?"
```

Evaluate:

```bash
python -m eval.run_eval --retrieval-only   # about 1 minute
```

```bash
python -m eval.run_eval                    # full run, about 1.5 h on an M-series Mac; resumable
```

Models, chunk size and k are set with environment variables (see
[`rag/config.py`](rag/config.py)). For example:

```bash
GEN_MODEL=qwen3:8b CHUNK_WORDS=400 python -m eval.run_eval --mode bm25
```

If you change the chunk size, re-run `rag.ingest` and `rag.retrieve --build` first.

## Layout

```
rag/        config, ingest, retrieve (BM25 / FAISS-HNSW / hybrid), answer, Ollama client
eval/       questions.jsonl, unanswerable.jsonl, gold.py, judge.py, run_eval.py, ablate_fusion.py
scripts/    search_arxiv.py (corpus selection), fetch_papers.py, merge_questions.py
results/    results.md, per_question.jsonl, cache.jsonl, run logs
```

## Notes

- PDFs are not committed because arXiv's default license doesn't allow redistribution.
  `fetch_papers.py` downloads them instead.
- The gold questions were drafted with LLM help from the extracted text, and every evidence
  quote is machine-checked to appear verbatim in the corpus. See `WRITEUP.md` for the bias
  this introduces.
