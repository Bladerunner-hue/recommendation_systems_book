# Recommendation Systems — Portfolio Sample

**Author**  
Alexandre NOUAR  
MIT Engineer · AI Research Director, [EffuzionGroup](https://effuziongroup.com)

---

A **sanitized, self-contained demo** of recommendation-system engineering.  
Suitable for a public GitHub repo: no proprietary datasets, no full benchmark harness, no production evaluation protocol.

> *Excerpt from the EffuzionGroup Recommendation Systems reference work — a production-oriented survey of offline evaluation, model families, and engineering practice.*

The complete private benchmark spans **60+ models across 16 segments** (baselines → retrieval → ranking → sequential → graph → re-ranking → RL → ensembles). This sample includes only two well-known algorithms to illustrate code style and evaluation thinking.

---

## What's in this sample

| File | Purpose |
|------|---------|
| `demo.py` | End-to-end run on synthetic data |
| `recommenders/popularity.py` | Global popularity baseline (non-personalized) |
| `recommenders/item_knn.py` | Item-based k-NN collaborative filtering |
| `synthetic_data.py` | Tiny generated catalog — **no MovieLens or real data** |
| `metrics.py` | Precision@K and NDCG@K |

### Included algorithms (full source)

1. **Popularity** — counts unique users per item; strong implicit-feedback baseline.
2. **Item-kNN** — cosine similarity on item co-rating vectors; classic “customers also liked” pattern.

Both are educational baselines found in textbooks and papers. They demonstrate a clean `fit` / `recommend` API, sparse-matrix usage, and offline metric evaluation — without exposing proprietary implementations from the full benchmark.

---

## Quick start

```bash
cd public_sample
pip install -r requirements.txt
python demo.py
```

Expected output: metric table comparing Popularity vs Item-kNN, plus sample top-5 lists for one user.

**Dependencies:** NumPy and SciPy only. No TensorFlow, PyTorch, Spark, or GPU stack.

---

## What is *not* included (stays private)

- Real datasets (MovieLens, production logs, etc.)
- Temporal split protocol, negative sampling, user-slice evaluation
- Neural, graph, sequential, RL, LLM, and ensemble implementations
- Benchmark orchestration, dashboard, and per-model result artifacts
- Hyperparameter tuning, production serving, or A/B test infrastructure

---

## Full benchmark catalog (names only)

The private system evaluates models organized as a production-style funnel.  
Listed below for portfolio context — **no implementation details, configs, or code**.

### S0 — Protocol & evaluation
Evaluation foundation, metric suite, data health checks.

### S1 — Non-personalized baselines (5)
Random · Popularity · Time-decayed popularity · Segment popularity · Rule-based fallback

### S2 — Content & hybrid (5)
Genre profile · Tag profile · Metadata BM25 · Metadata embedding SVD · Hybrid CF+content

### S3 — Neighborhood CF (3)
User-kNN · Item-kNN · Co-visitation

### S4A — Latent & linear CF (6)
Bias-only · Matrix factorization · WRMF · BPR-MF · EASE · SLIM

### S4B — Autoencoder CF (4)
MultiDAE · MultiVAE · RecVAE · MacridVAE

### S5A — Neural rankers (6)
NeuMF · Factorization machines · Wide & Deep · DeepFM · DCN · GBDT ranker

### S5B — Attention rankers (3)
AutoInt-style · Transformer feature cross · Field-aware FM

### S6 — Candidate retrieval (5)
Two-tower SVD + ANN · Popularity retrieval · Item-kNN retrieval · Trending · Hybrid union

### S7 — Sequential & session (6)
Markov chain · GRU4Rec · SASRec · BERT4Rec · TiSASRec · Transformers4Rec-style

### S8 — Graph & knowledge (5)
LightGCN · NGCF approx · Item graph co-watch · Genre/tag graph · Heterogeneous GNN approx

### S9A — Slate re-ranking (5)
MMR · xQuAD · DPP greedy · Business constraints · Exposure fairness

### S9B — Bandits & RL (8)
ε-greedy · UCB · Thompson sampling · LinUCB · DQN · REINFORCE · A2C · PPO

### S9C — LLM & generative (6)
Semantic embedding · Metadata enrichment · LLM reranker · Semantic-ID retrieval · Conversational goal · Explanation augmented

### S10 — Ensemble & calibration (4)
Borda count · Weighted linear blend · Cascade retrieve-rerank · Isotonic blend calibrator

### S11 — Robustness & cold-start (4)
Pop-corrected Item-kNN · Shrinkage User-kNN · Cold-start hybrid fallback · Tail coverage booster

---

## Legal notice

### Copyright

Copyright © 2026 **EffuzionGroup**. All rights reserved.

This repository and its contents — including but not limited to source code, documentation, algorithms, benchmarks, and associated materials (collectively, the **“Work”**) — are the exclusive property of EffuzionGroup and/or its licensors.

No part of the Work may be reproduced, distributed, transmitted, displayed, published, broadcast, stored in a retrieval system, translated, adapted, or otherwise exploited — in any form or by any means, electronic or mechanical — without the prior written permission of EffuzionGroup.

### License

The Work is distributed under a **proprietary license** owned by EffuzionGroup.

| Scope | Terms |
|-------|-------|
| **Grant** | Viewing and running this public sample for **personal, non-commercial, educational** purposes only. |
| **Restrictions** | No commercial use, sublicensing, redistribution, modification for redistribution, reverse engineering of proprietary components, or incorporation into competing products or services without express written authorization. |
| **Full benchmark** | The complete benchmark catalog, datasets, evaluation protocols, and production implementations referenced herein remain **confidential and unpublished**. Names and segment structure are disclosed for portfolio context only. |
| **Termination** | Any use outside the permitted scope automatically terminates the license. EffuzionGroup reserves all remedies available at law or in equity. |

For licensing inquiries — commercial use, republication, training programs, or enterprise deployment — contact EffuzionGroup.

### Disclaimer

THE WORK IS PROVIDED **“AS IS”**, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, AND NON-INFRINGEMENT.

IN NO EVENT SHALL EFFUZIONGROUP, ITS OFFICERS, DIRECTORS, EMPLOYEES, AGENTS, OR AFFILIATES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL, OR PUNITIVE DAMAGES ARISING OUT OF OR RELATED TO THE USE OF OR INABILITY TO USE THE WORK, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

The algorithms, metrics, and practices described are for **illustration and education**. They do not constitute production recommendations, legal advice, or a guarantee of business outcomes. Users are solely responsible for validation, compliance, and deployment in their own environments.

### Trademarks

**EffuzionGroup** and associated names, logos, and product identifiers are trademarks or registered trademarks of EffuzionGroup. Third-party names and marks are the property of their respective owners. No endorsement is implied.

---

*Recommendation Systems — Portfolio Sample*  
Alexandre NOUAR · MIT Engineer · AI Research Director, EffuzionGroup  
© 2026 EffuzionGroup. All rights reserved.

