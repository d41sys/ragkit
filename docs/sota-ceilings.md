# SOTA ceiling audit (read-only, web only, read 2026-10-30)

Budget: zero API calls, zero model downloads. No repo was edited.
Legend: † = MTEB `trainedOn=True` flag (leaderboard-declared overlap). "open" = weights on HF. "≤1 GB" = MTEB `memoryUsageMb` ≤ 1024.
Every link below was opened by me on 2026-10-30.

Our own numbers use our protocol (ragkit, safegate, evalkit READMEs and `docs/*`). The "called SOTA" column is what those docs label as best published.

---

## 1. BEIR (nDCG@10, test split)

Source for all MTEB rows: the leaderboard's own backend (the HTML page is client-rendered and has no rows):
- https://mteb-leaderboard-backend.hf.space/v1/tasks/SciFact/scores
- https://mteb-leaderboard-backend.hf.space/v1/tasks/NFCorpus/scores
- https://mteb-leaderboard-backend.hf.space/v1/tasks/FiQA2018/scores
- https://mteb-leaderboard-backend.hf.space/v1/tasks/ArguAna/scores
- https://mteb-leaderboard-backend.hf.space/v1/benchmarks/BEIR/scores

### 1a. Top of MTEB per dataset

| benchmark | our number (bge-small dense) | number we called SOTA (`docs/beir-published-numbers.md` §3.1 "best listed", README published rows) | actual best found (model, number, date, link) | verdict |
|---|---|---|---|---|
| SciFact | 0.7127 | Conan-embedding-v2 0.843 (best listed); NV-Embed-v2 0.801 and Qwen3-Emb-8B 0.785 as "top published" | papr-ai/papr-embed-code-1-4b **0.8679** (†, open, 15 GB, released 2026-10-22); openbmb/MiniCPM-Embedding **0.8660** (open, 5.2 GB, 2024-09-04, trainedOn unknown); SFR-Embedding-2_R 0.8591 (open, cc-by-nc, not †); inf-retriever-v1 0.8540 (†); voyage-3-m-exp 0.8509 (†). Link: SciFact scores endpoint above | **a better one exists**. Conan 0.843 is not #1. NV-Embed-v2 is rank 10, Qwen3-8B rank 20 |
| NFCorpus | 0.3438 | Conan-embedding-v2 0.557 (best listed); NV-Embed-v2 0.450, Qwen3-8B 0.414 | TencentBAC/Conan-embedding-v2 **0.5575** (rank 1, not †); #2 voyage-3-m-exp 0.4699 (†); best clean open model NV-Embed-v2 0.4496; Qwen3-8B 0.4145 (rank 15). Link: NFCorpus scores endpoint | **our reference was the best** (Conan 0.557). Caveat: a 0.09 outlier over #2, metadata incomplete, so treat as suspect rather than a ceiling. "Top published = NV-Embed-v2 0.450" is the best clean open model, not the best |
| FiQA-2018 | 0.4035 | Conan-embedding-v2 0.719 (best listed); NV-Embed-v2 0.657; Qwen3-8B 0.646 | ai-sage/Giga-Embeddings-instruct **0.8206** (open MIT, 3.2B, 12.9 GB, 2025-09-23, trainedOn unknown); voyage-3-m-exp 0.7801 (†); Conan 0.7186 (†). I also confirmed Giga's 0.8206 in the raw MTEB results JSON (`embeddings-benchmark/results`, `results/ai-sage__Giga-Embeddings-instruct/0ad5b29b…/FiQA2018.json`, mteb 1.38.54). It is a 0.17 jump over the next clean model (Qwen3-8B 0.6457, rank 7), so contamination is plausible [INFERENCE]. Link: FiQA2018 scores endpoint | **a better one exists** (Giga 0.8206, even Conan is †-flagged on FiQA). Best clean major open model is Qwen3-8B 0.6457, so our "0.657 NV-Embed-v2" row is †-flagged |
| ArguAna | 0.6061 | Conan-embedding-v2 0.778 (best listed); Qwen3-8B 0.768; NV-Embed-v2 0.701 | voyage-3-m-exp **0.8979** (†, closed); LGAI-Embedding-Preview 0.8695 (†, open); google/gemini-embedding-001 **0.8644** (closed, not †, 2025-07-14); geevec-embeddings-1.0 0.8634 (closed); best clean open: geevec-embeddings-1.0-lite 0.8271, Octen-Embedding-8B 0.7831. Link: ArguAna scores endpoint | **a better one exists**. Conan 0.778 is far from #1. NV-Embed-v2 is rank 33, Qwen3-8B rank 17 |

Conan's BEIR aggregate (15 tasks) 0.664 has `zeroShotPct` 60 and is trained on ArguAna, FEVER, FiQA, HotpotQA, MSMARCO, NQ. So Conan is not a zero-shot reference on FiQA/ArguAna. Link: https://mteb-leaderboard-backend.hf.space/v1/benchmarks/BEIR/scores

### 1b. Comparable class: open weights, ≤1 GB (what bge-small, 127 MB, is actually competing with)

| dataset | our bge-small | best ≤1 GB open, any | best ≤1 GB open, not †/flagged | verdict |
|---|---|---|---|---|
| SciFact | 0.7127 (rank 121) | uibk-embedding-v1 0.7857 (†, ColBERT, 683 MB, 2026-10-10) | lightonai/ColBERT-Zero-unsupervised 0.7660; gte-modernbert-base 0.7641 (284 MB) | better exists, +0.05 |
| NFCorpus | 0.3438 (rank 138) | lightonai/DenseOn 0.3903 (568 MB, 2026-04-21) | same | better exists, +0.05 |
| FiQA | 0.4035 (rank 155) | DenseOn 0.5386 (†, 568 MB) | DenseOn-unsupervised 0.5234; Giga-Embeddings-instruct-480M-0826 0.5214 (923 MB, training unknown) | better exists, +0.12 |
| ArguAna | 0.6061 (rank 88) | gte-modernbert-base 0.7456 (284 MB, apache-2.0) | same | better exists, +0.14 |

Same endpoints as 1a. Size filter applied on `memoryUsageMb`. bge-small-en-v1.5 and bge-base (390 MB) are not at the top of their own size class on any of the four sets.

### 1c. BM25 + reranker (BM25 top-100 first stage only)

| benchmark | our number | number we called SOTA (best reranked row listed) | actual best found | verdict |
|---|---|---|---|---|
| SciFact | BM25 (Anserini-matched) 0.678 | monoT5-3B 0.766 | InRanker-3b **78.31** over BM25 top-100 (arXiv 2508.16757, EMNLP Findings 2025). gpt-4 RankGPT 74.95, mxbai-rerank-large 75.1. Link: https://arxiv.org/html/2508.16757 | **a better one exists** (+1.7). Small |
| NFCorpus | 0.320 | monoT5-3B 0.390 | monoT5-3B **38.97** in the same paper; InRanker-3b 38.25 | **our reference was the best** |
| FiQA | 0.235 | BM25+CE 0.347 (BEIR paper) | No newer BM25-first-stage number found. The searches I ran did not surface one | **not comparable / unresolved**: I could not find a newer BM25+reranker FiQA row |
| ArguAna | 0.404 | BM25+CE 0.311 | Same: nothing newer found | unresolved, as above |

Rerankers whose first stage is a dense model, not BM25. Do not put these in a "BM25 + reranker" column:
- jina-reranker-v3 paper (https://arxiv.org/abs/2509.25085, v3 2025-10-03), top-100 from jina-embeddings-v3, SciFact / NFCorpus / FiQA / ArguAna:
  - jina-reranker-v3: 76.51 / 37.66 / 49.16 / 73.43
  - mxbai-rerank-large-v2: 78.86 / 37.76 / 52.75 / 74.55
  - Qwen3-Reranker-4B: 78.41 / 41.56 / 52.29 / 58.82
- jina-reranker-v3.5 (https://arxiv.org/abs/2607.18152, 2026-07-20): first stage jina-embeddings-v5-text-small, FiQA 50.83, ArguAna 77.90 (with ArguAna LoRA adapters), NFCorpus 38.45.
- Model cards for the Jina rerankers are CC-BY-NC, so they are not a commercial-use baseline.

### 1d. ColBERT / late interaction

| benchmark | our listed ColBERTv2 | best late-interaction on MTEB | verdict |
|---|---|---|---|
| SciFact | 0.693 | uibk-embedding-v1 0.7857 (†); LateOn 0.7661 (†); ColBERT-Zero 0.7633 and GTE-ModernColBERT-v1 0.7633 (not †) | a better one exists (+0.07) |
| NFCorpus | 0.338 | uibk-embedding-v1 0.3879; GTE-ModernColBERT-v1 0.3783 | a better one exists (+0.04) |
| FiQA | 0.356 | uibk-embedding-v1 0.5373 (†); LateOn 0.5312 (†) | a better one exists (+0.18) |
| ArguAna | 0.463 | mLateOn 0.5981; ColBERT-Zero 0.5282 | a better one exists (+0.13) |

Link: MTEB task endpoints in 1a (rows filtered to late-interaction models).

---

## 2. LegalBench-RAG(-mini), Recall@k

| benchmark | our number | number we called SOTA | actual best found (model, number, date, link) | verdict |
|---|---|---|---|---|
| LegalBench-RAG-mini, R@8, ALL | BM25 naive-500: 9.89; BM25-Lucene naive-500: 13.37 | Paper's own dense baseline (arXiv 2408.10343 Table 4): printed ALL R@8 34.51, our recompute 31.86. RCTS 26.30 | **StrucChunk** (arXiv 2610.26313, 2026-10-19): StrucChunk+Hybrid (BGE-M3) R@8 ALL **48.18**; recursive+dense BGE-M3 23.59; BM25-only 10.10 (matches our BM25 range). Tables checked in https://arxiv.org/html/2610.26313v1. The paper's "+83% vs published SOTA" uses the RCTS 26.30 baseline | **a better one exists**: the paper's dense row was never a ceiling. Caveat: single new preprint, no peer review seen, and the benchmark is the paper's own split |
| same | same | PAKTON (EMNLP 2025 main 403) | PAKTON Table 2 ALL: R@1..64 = 26.77, 36.32, 45.26, **56.66** (R@8), 69.17, 83.50, 89.58. Source: https://aclanthology.org/2025.emnlp-main.403.pdf. Appendix F.2: the source document is known and retrieval is in-document | **not comparable**: oracle-document retrieval (the corpus search step is skipped). Do not list as a ceiling |
| same | same | SAC (2510.06999), Embedding-Free RAG (F1), OpenContracts (config C recall 0.819 at 6,000-char budget) | not re-opened | not comparable (figures only / F1 / different budget), as the doc already says |

Searches found no other LegalBench-RAG(-mini) paper beyond those already in `docs/legalbench-rag-published-numbers.md`.

---

## Doc lines that must be corrected

ragkit
1. `README.md` BEIR "Comparison with SOTA" table (~L816-820, published rows) and verdict line (~L909): "NV-Embed-v2 0.73 / Qwen3-Embedding-8B 0.74" are not "best published". State that they are the best clean major open models on 6-dataset mean, while MTEB per-task leaders (1a) are higher (SciFact 0.868, FiQA 0.821, ArguAna 0.898 †) and that bge-small's size class (≤1 GB) tops out at 0.786 / 0.390 / 0.539 / 0.746.
2. `docs/beir-published-numbers.md` §3.1 "best listed": Conan-embedding-v2 is best only on NFCorpus. Replace SciFact (0.843 → 0.868), FiQA (0.719 → 0.821, with contamination caveat) and ArguAna (0.778 → 0.898 † / 0.864 clean). Note Conan is †-flagged for ArguAna/FiQA.
3. Same file §3.2: add InRanker-3b SciFact 78.31 (BM25 top-100); separate dense-first-stage reranker rows from BM25-first-stage rows; add better late-interaction rows (1d).
4. `docs/sota-review.md` §2c: the sentence that the live leaderboard "was not opened" is no longer true. Replace with the backend endpoints and the per-task leaders above. Also the harrier-oss-v1-27b MTEB(Multilingual, v2) claim concerns a different benchmark, label it.
5. `README.md` ~L883 and `docs/legalbench-rag-published-numbers.md`: stop calling the paper's dense baseline (31.86/34.51 R@8) the reference ceiling. Add StrucChunk R@8 ALL 48.18 as the best published *comparable* number and keep PAKTON 56.66 as "oracle-document, not comparable".

