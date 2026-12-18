# Results

Corpus: 1658 chunks from 25 arXiv ANN papers. Questions: 85 (75 answerable, 10 unanswerable).

## Retrieval hit-rate (answerable questions)

`paper@k`: a chunk from the gold paper is in the top-k. `chunk@k`: the chunk holding the gold evidence is in the top-k.

| retriever   |   paper@1 |   paper@3 |   paper@5 |   paper@10 |   chunk@1 |   chunk@3 |   chunk@5 |   chunk@10 |   MRR@10 |
|-------------|-----------|-----------|-----------|------------|-----------|-----------|-----------|------------|----------|
| bm25        |      97.3 |      98.7 |       100 |        100 |      40   |      70.7 |      82.7 |       93.3 |    0.588 |
| dense       |      97.3 |      98.7 |       100 |        100 |      22.7 |      48   |      61.3 |       74.7 |    0.385 |
| hybrid      |     100   |     100   |       100 |        100 |      37.3 |      62.7 |      73.3 |       90.7 |    0.532 |

### `hybrid` chunk@5 by question kind

| kind                  |   n |   paper@5 |   chunk@5 |
|-----------------------|-----|-----------|-----------|
| factual, names system |  25 |       100 |      60   |
| factual, unnamed      |  16 |       100 |      75   |
| method, names system  |  25 |       100 |      80   |
| method, unnamed       |   9 |       100 |      88.9 |

## End-to-end answers (`hybrid|k=5|gen=qwen3:4b|judge=qwen3:8b|chunk=220`)

| metric                                                            |     % |
|-------------------------------------------------------------------|-------|
| Faithfulness (mean share of supported claims, answered questions) |  96   |
| Fully faithful answers (every claim supported)                    |  93.1 |
| Correct (answerable)                                              |  78.7 |
| Partially correct (answerable)                                    |  16   |
| Incorrect (answerable)                                            |   5.3 |
| False abstention (answerable, said "don't know")                  |   4   |
| Correct abstention (unanswerable)                                 | 100   |
| Answers citing a gold chunk (answerable, answered)                |  70.8 |
| Median seconds to answer one question (qwen3:4b, local)           |  35   |

## Failure buckets

| bucket                                               |   count |
|------------------------------------------------------|---------|
| ok                                                   |      59 |
| ok_abstained                                         |      10 |
| retrieval_right_paper_wrong_chunk:faithful:partial   |       6 |
| generation:faithful:partial                          |       3 |
| retrieval_right_paper_wrong_chunk:abstained          |       3 |
| retrieval_right_paper_wrong_chunk:unfaithful:partial |       2 |
| generation:unfaithful:partial                        |       1 |
| retrieval_right_paper_wrong_chunk:faithful:incorrect |       1 |
