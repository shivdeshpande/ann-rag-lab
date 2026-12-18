# What failed and why

**Setup:** 25 arXiv ANN papers (1,658 chunks) and 85 gold questions (75 answerable, 10
unanswerable). Retrieval is hybrid BM25 + FAISS-HNSW with top-5. Answers come from qwen3:4b
and are judged by qwen3:8b. Full numbers are in [`results/results.md`](results/results.md).

**Headline:** 78.7% of answers are correct, 96% of claims are faithful, and the system
abstained on all 10 unanswerable questions. Finding the right *paper* is solved: paper@1 is
100%. Finding the right *passage* is not: hybrid chunk@5 is 73.3%. **12 of the 16 failures
retrieved the right paper but the wrong chunk.**

## 1. Faithful but wrong: papers repeat the same metric under different settings

The biggest failure type is an answer that is fully grounded and still wrong. Papers report
their headline result several times: in the abstract, the intro and each experiment, each
under a different dataset, scale or baseline. When the retriever returns a neighbouring
experiment chunk, the model faithfully quotes the wrong number.
- **q004:** the question asks how much KuroANN beats PipeANN-Filter and Faiss, and at what
  scale. The gold answer is "up to 34.5× / 9.10× on 100M vectors". The system answered
  "4.3–11.1× / 6.9–8.2× on SIFT-1B". That is correct for SIFT-1B, but it is not the asked
  claim.
- **Same pattern:** q010 (REACH), q022 (TriVS: 2.18× over "strongest baselines" instead of
  3.42× over PipeANN), q034 (E8Q) and q058 (LGP).

**Lesson:** faithfulness alone would score these as perfect. It has to be paired with
reference-based correctness, and retrieval has to be scored at chunk level, not paper level.

## 2. Hybrid retrieval was worse than BM25 alone

| chunk@5 | BM25 | dense | RRF 1:1 (used) | RRF 2:1 | RRF 3:1 |
|---|---|---|---|---|---|
| 75 answerable | **82.7** | 61.3 | 73.3 | 78.7 | 81.3 |

These questions are full of exact tokens: system names, datasets, "Recall@10 = 0.9",
"M-BEIR". nomic-embed-text does poorly on dense, math-heavy 220-word chunks, and with
equal-weight RRF its noisy list outvotes BM25. In four failures BM25 ranked the gold chunk
1st or 2nd and fusion pushed it out of the top 5:
- q028: rank 1 → 6, and the model then abstained
- q042: rank 1 → 6
- q034: rank 2 → 7
- q022: rank 2 → 10

Reproduce these numbers with `python -m eval.ablate_fusion`.

**Caveat:** the gold questions were drafted from the evidence text, so they share its
vocabulary. That favours BM25. With real users' paraphrases the gap would likely shrink,
and a paraphrased question set is the next thing to build.

## 3. The 4B generator's own mistakes (4 of 16)

- **Did its own arithmetic (q033):** it computed "1024 bits = 128 bytes" instead of finding
  the paper's formula `D_m/8 + 12` bytes. The judge correctly flagged this as unsupported.
- **Over-generalised (q056):** it said the power law "continues to hold" on all three
  datasets and dropped the SpaceV exception.
- **Mixed settings (q058):** it combined numbers from different beam widths.
- **Format failure (q064):** it narrated its reasoning ("The question asks…") and never
  produced an answer, despite `think: false`.

## 4. Abstention worked, but the test was easy

The system said "I don't know" on 10/10 unanswerable questions. On answerable ones it
abstained 3 times, all after a retrieval miss, which is the right fallback. However, the
false-premise questions named attributes that appear nowhere in the corpus (homomorphic
encryption, Kubernetes). Harder traps that are close to real content, such as asking for a
dataset a paper did not test, would be a fairer test.

## 5. The judge is imperfect

I re-read all 16 failures and 10 random passes by hand:
- **3 "partial" grades are actually correct** (q009, q013, q036). The judge penalised extra
  detail or phrasing.
- **1 "correct" grade is generous** (q006, a sentence fragment).

That puts hand-graded accuracy at about 81–83%, compared with the judge's 78.7%. The judge
and the generator are also the same model family (Qwen3), so self-preference bias is
possible.

## What I'd change next

1. Weight BM25 3:1 in RRF, or add a cross-encoder reranker. This is a one-line change and
   worth +8 points chunk@5.
2. Disambiguate "headline number" questions: attach section and setting metadata to chunks,
   and prompt the model to state the setting a number belongs to.
3. Write a paraphrased question set to remove the lexical bias, and add near-miss
   unanswerable questions.
4. Hand-label 30 answers to calibrate the judge, and use a judge from a different model
   family.
