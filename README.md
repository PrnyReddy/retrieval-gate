# retrieval-gate

[![retrieval gate](https://github.com/PrnyReddy/retrieval-gate/actions/workflows/gate.yml/badge.svg?branch=main)](https://github.com/PrnyReddy/retrieval-gate/actions/workflows/gate.yml)

**[Live report: rag.prny.tech](https://rag.prny.tech)**

A change to chunking, embeddings or ranking can make a RAG app quietly worse. retrieval-gate scores
retrieval against human-labelled queries and **fails the build when quality drops**.

It runs on a laptop CPU with no API key.

![The HTML report](docs/screenshot.png)

## Results

[BEIR SciFact](https://github.com/beir-cellar/beir): 5,183 paper abstracts, 300 test claims with the
relevant papers marked by people. Latency is one query at a time on an Apple M5.

| Strategy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.687 | 0.817 | 0.921 | 0.652 | 0.2 ms |
| Dense (bge-small) | 0.720 | 0.845 | 0.953 | 0.685 | 3.4 ms |
| **Hybrid (RRF)** | **0.737** | **0.855** | **0.965** | **0.705** | 3.8 ms |
| Hybrid + cross-encoder | 0.694 | 0.826 | 0.965 | 0.662 | 1208 ms |

What the numbers say:

- **Hybrid beats the keyword baseline**: nDCG@10 0.687 to 0.737 (+0.050, 95% interval +0.027 to +0.072).
- **The reranker made results worse** (nDCG@10 -0.043, 95% interval -0.071 to -0.015) and added about
  1.2 s per query. The [BEIR paper](https://arxiv.org/abs/2104.08663) reports 0.688 for BM25 plus a
  MiniLM cross-encoder on this dataset, already below plain hybrid here. `ms-marco-MiniLM-L-6-v2` was
  trained on web search queries; a mismatch with scientific claims is the likely reason, not a proven one.
- **Hybrid over dense alone is not proven here** (+0.017, interval -0.007 to +0.040). It is the
  best average, but 300 queries cannot separate it from noise.
- **Keywords and vectors fail differently.** Dense scored higher on 74 queries, BM25 on 50. BM25 found
  "CCL19 is absent within dLNs" (rare terms) where dense missed.

### Checked against published numbers

| Setup on SciFact, nDCG@10 | Published | Here |
| --- | ---: | ---: |
| BM25 ([BEIR paper](https://arxiv.org/abs/2104.08663), table 2) | 0.665 | 0.687 |
| bge-small-en-v1.5 ([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)) | 0.713 | 0.720 |

The dense score is within 0.01 of the published one. The BM25 gap is probably down to tokenizing and
field handling; this one indexes title and text together, with stemming.

### Cheaper embedding is not free

Dense retrieval, with each document cut to a character limit before embedding:

| Characters kept | Tokens embedded | Saved | nDCG@10 | Change (95% interval) |
| --- | ---: | ---: | ---: | --- |
| all | 1,693,234 | 0% | 0.720 | baseline |
| 1000 | 1,123,576 | 34% | 0.700 | -0.020 (-0.038 to -0.004) |
| 500 | 573,403 | 66% | 0.638 | -0.082 (-0.110 to -0.056) |
| 250 | 291,957 | 83% | 0.588 | -0.133 (-0.167 to -0.100) |

## The gate

```console
$ uv run python -m retrieval_gate --set embed_chars=500 gate
gate: hybrid, allowed drop 0.01
  ndcg@10     0.7367 -> 0.7027  FAIL
  recall@10   0.8554 -> 0.8351  FAIL
  recall@100  0.9650 -> 0.9717  ok
  mrr@10      0.7048 -> 0.6641  FAIL
retrieval quality regressed
```

Exit code 0 passes, 1 means a regression, 2 means the baseline is missing or not comparable.
`baseline.json` is committed, so accepting a new number is a reviewed change:
`uv run python -m retrieval_gate gate --update`. The workflow in `.github/workflows/gate.yml` runs
the tests and the gate on every pull request.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The first run downloads about 3 MB of data and 150 MB of models.

```bash
uv sync
uv run pytest                              # offline, no downloads
uv run python -m retrieval_gate eval       # all four strategies; reranking takes several minutes
uv run python -m retrieval_gate sweep      # embedding cost against quality
uv run python -m retrieval_gate report     # writes docs/index.html
uv run python -m retrieval_gate gate
```

## How it works

```mermaid
flowchart LR
  Q[query] --> B[BM25 inverted index]
  Q --> V[bge-small vectors, cosine]
  B --> F[reciprocal rank fusion]
  V --> F
  F -. optional .-> R[cross-encoder, top 50]
  F --> M[nDCG, recall, MRR]
  R --> M
  M --> G{below baseline?}
  G -- yes --> X[exit 1]
  G -- no --> OK[exit 0]
```

## Design choices

- **BM25 and metrics written here**, about 80 lines, so every number can be traced and tested by hand.
- **Rank fusion, not score blending.** BM25 scores and cosine similarity are on different scales.
- **Brute-force vector search.** 5,183 vectors fit in one matrix multiply; an index would only add
  approximation error. At millions of documents this needs an ANN index.
- **Paired bootstrap.** Strategies are compared query by query, to tell a real change from luck.
- **Nothing tuned on the test set.** `rrf_k=60`, `candidates=100` and `rerank_depth=50` are fixed defaults.
- **The dataset is checksum-pinned**, and the zip is read in place without extracting.

## Limits

- One dataset, in English, with short documents. It does not test chunking.
- Retrieval only. It does not judge generated answers.
- The gate compares averages against a fixed allowance (0.01). A change that helps some queries and
  hurts others by the same amount passes; the report's per-query view is there for that.

## Data

[SciFact](https://github.com/allenai/scifact): Wadden et al., *Fact or Fiction: Verifying Scientific
Claims*, EMNLP 2020, as packaged by BEIR, licensed CC BY-NC 2.0 (non-commercial). The abstracts are
downloaded at run time and are not stored here. The report in `docs/` does include the test claims and
paper titles.
