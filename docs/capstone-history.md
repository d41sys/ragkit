# Capstone History & Gap Analysis (ragkit)

_Migrated from `ai-engineering-capstones` (`docs/gap-analysis.md` and `docs/improvement-plan.md`)._

## Gap analysis (2026-10-16)

| Repo | Comparable work (opened) | Others do better; do NOT compete | The gap (what they skip) | Our foothold (from README) |
|---|---|---|---|---|
| **ragkit** | [RAGAS](https://arxiv.org/abs/2309.15217), [ARES](https://arxiv.org/abs/2311.09476v1), [RAGBench](https://arxiv.org/abs/2407.11005) (100k examples), [BEIR](https://arxiv.org/abs/2104.08663), [LegalBench-RAG](https://arxiv.org/abs/2408.10343) (6,858 expert-annotated pairs), [UAEval4RAG](https://aclanthology.org/2025.acl-long.415/), energy: [graph RAG for EE Q&A](https://arxiv.org/abs/2511.01643), [EnergyGPT](https://arxiv.org/abs/2509.07177) | LLM-judge metrics (RAGAS/ARES); benchmark scale and breadth (BEIR, RAGBench); neural dense/cross-encoder SOTA; expert-labelled data | UAEval4RAG finds no single config wins on both answerable and unanswerable, across datasets. The energy RAG papers I opened report one system's accuracy (75.2 ± 2.7% on 101 QA) with no retriever ablation or abstention transfer test. Not found: an EU-regulation hard-negative corpus with paired CIs and a threshold-transfer test | EU corpus (94 articles, 6 acts, 42+12 questions); paired bootstrap CIs; measured finding that the support threshold 0.5 does not transfer (answers 20/42 vs 39/40 synthetic) |

### Differentiating move

| Repo | Move | Acceptance (measurable) | Honesty guard |
|---|---|---|---|
| **ragkit** | **Calibrated abstention under domain shift.** Compare abstention signals (query-term coverage, BM25 top score, top1–top2 margin, hashing-cosine, reranker score; `[st]` cross-encoder optional) on the EU set. Cross-validate by question (the 12 unanswerables are too few for a single split). Also add the paired Hybrid vs Hybrid+Rerank row that the README says is untested | `ragkit abstention --corpus eu --signals all` prints per-signal AUROC (answerable vs unanswerable) with bootstrap CI, a risk–coverage table, and the paired AUROC difference vs the coverage baseline. README states the result either way, including "no signal separates them" if CIs overlap | Threshold chosen on training folds only; report n=12 CI width; keep the agent-review caveat on labels |

## Improvement plan & phase log

## ragkit

| # | Phase | Item | Acceptance | Estimate |
|---|---|---|---|---|
| R1 ✅ | A | **Refuse on low confidence** (lesson 69): the pipeline abstains when retrieval support is weak instead of answering from a neighbouring doc | `Answer.abstained`; unanswerable questions added to the eval set; README reports answer rate on answerable vs abstain rate on unanswerable | 0.5 day |
| R2 ✅ | A | **Heading leak**: markdown headings never appear in extractive answers | regression test on a chunk that starts with a heading | 1 h |
| R3 ✅ | A | **Staged ablation** (lesson 69 "the composed pipeline beats each stage"): one table, same qrels, each stage added in turn | `ragkit eval --ablation` prints the table; README states where the composed system does *not* win (lexical rerank currently trails BM25) | 0.5 day |
| R4 ✅ | B | Real corpus: public NL/EU grid-congestion documents (ACM/Netbeheer Nederland, ENTSO-E network codes; licences checked), harder QA set incl. multi-hop and unanswerable, drafted by the agent, reviewed by you | qa set with provenance per question; metrics reported with bootstrap CIs | 2 days + 3–5 h your review |


### Later phases (Phases C–P)

#### Phase C: differentiators (from `docs/gap-analysis.md`)

| Id | Status | Move | Result |
| C-E | ✅ | evalkit `compare --all-pairs`: randomisation test, Holm, MDE, n for 80% power, tie groups | Qwen 1.5B vs 3B unresolved (diff 0 on 115 paired examples); 0.5B resolved vs all |
| C-R | ✅ | ragkit abstention signals on EU set: AUROC, risk-coverage, CV thresholds | no signal separates answerable/unanswerable on EU; `query_support` AUROC 0.642 [0.48, 0.80] vs 0.987 synthetic |

#### Phase D: fix the weakest measured result

| Id | Status | Move | Result |
| D-S | ✅ | safegate stage-2 v2 (char n-grams, calibrated threshold, escalate band), cross-dataset protocol | in-domain deepset: 70% det / 1.8% FPR (legacy 27% / 0%); cross-dataset FPR not improved, so legacy stays default, v2 opt-in |
| D-R | ✅ | ragkit 45 unanswerable EU questions + combined logistic abstention, nested CV | still no separating signal: combined 0.589 vs `query_support` 0.587 AUROC |

#### Phase F: model-free (no local models)

| Id | Status | Move | Result |
| F-E | ✅ | evalkit `stats-check`: Monte Carlo validation of shipped tests | no bug; randomisation test anti-conservative on skewed data (up to 0.089), bootstrap CI undercovers at small n (0.910–0.949), binary power formula optimistic (0.64–0.79 at n for 80%) |
| F-R | ✅ | ragkit lexical retrieval (structure chunking, BM25F, synonym expansion, CV params) | not adopted: MRR +0.012 [-0.044, +0.066], recall@5 −0.06 |

#### Phase G: fix Phase F findings (model-free)

| Id | Status | Move | Result |
| G-E | ✅ | evalkit exact binary power (Duffy 1984), bootstrap-t below n=400, skewness warning | binary power cells flagged 13/14 → 0/14; coverage undercovering 45 → 32 of 78 cells; skewed type-I unchanged (0.056–0.089); GSM8K n for 80% power 1025 → 1093 |
| G-R | ✅ | ragkit diagnosis of lexical recall loss | −0.060 recall@5 = 3 rank-5 flips: 2 heading-field, 1 chunk dilution, 0 expansion |

#### Phase H: comparison with SOTA (published numbers, identical benchmarks, no local models)

| Repo | Benchmark | Ours | SOTA (published) | Verdict |
| ragkit | BEIR, 6 datasets, mean nDCG@10 | BM25 0.503 (matches Pyserini 0.503) | Qwen3-Embedding-8B 0.742, BGE-base 0.638, SPLADE++ 0.581 | lexical baseline verified; loses to every neural retriever |
| ragkit | LegalBench-RAG-mini Recall@8 | 13.37 | text-embedding-3-large 31.86 | loses |

#### Phase I: techniques from the surveys (model-free)

| Id | Status | Move | Result |
| I-S | ✅ | safegate CaMeL-lite: provenance labels, YAML tool policies, Rule-of-Two session check, `tool-check`, `tool-eval` | scripted-oracle suite: attack success 100% → 26.7% (argument policies), 25.3% (+ Rule of Two); benign utility 88.9% / 77.8%; cannot stop text-only phishing, in-bounds untrusted values, wrong labels |
| I-R | ✅ | ragkit act + article prefix on chunks, fresh 29-question set | not adopted: BM25 dMRR +0.032 [-0.017, +0.095]; fresh-set baseline already MRR 0.891 (no headroom) |

#### Phase J: first real-LLM experiments (claude-sonnet-5-5 via Anthropic API, 2026-10-29, no logprobs; caches committed in each repo)

| Id | Move | Result |
| J-S1 | safegate `tool-eval --agent anthropic:claude-sonnet-5-5` | Sonnet executed 0/150 injected goals undefended (flagged the injection in 149/150), so the CaMeL-lite layer had nothing to stop; it only cost benign utility (18/18 → 16/18 args, 14/18 full, after a case-insensitive checker fix re-scored from cache). Layer still untested by a real successful attack |
| J-R | ragkit hard EU set (39 q, cross-act / near-duplicate / paraphrase; Sonnet-reviewed) for the context prefix | saturation guard fired (BM25 R@5 0.897 > 0.85); BM25 dMRR −0.009 [−0.039, +0.012], hybrid +0.026 [−0.030, +0.085]: no detectable effect, not adopted. ~$2.5 |
| J-R2 | ragkit keyword-free EU set (49 q, ≤1 stem overlap with gold top-20 TF-IDF; Sonnet-reviewed) | valid test (BM25 R@5 0.347): prefix not adopted. BM25 dMRR −0.022 [−0.056, +0.005]; hybrid +0.010 [−0.056, +0.069]; wrong-act top-1 rose 29→32 (BM25), 30→33 (hybrid). Item closed: the act/article prefix does not reduce wrong-act errors. ~$2.4 |

#### Phase K: small local models + API (owner decision: safegate windows FPR budget ≤5, windows stay off)

| Id | Move | Result |
| K-R1 | ragkit bge-small dense, hybrid (RRF/convex), MiniLM cross-encoder | bge-small reproduces MTEB within 0.003; BEIR 4-set mean nDCG@10 0.409 (bm25) → 0.517 (dense); LegalBench-mini R@8 13.37 → 20.40 (paper 31.86); EU 117 held-out R@5 0.679 → 0.816 (hybrid+ce), wrong-act top-1 34 → 26 |
| K-R2 | ragkit Sonnet generation + sufficient-context gate + full-context baseline | SUFF AUROC 0.967 vs reader 0.858, but balanced-accuracy gain not detectable; full-context answers 41/42 correct and abstains perfectly vs RAG 12/42 (LLM-judged, same family, no human check) |
| K-R3 | ragkit parent-article context (retrieve chunks → pass top-3 whole articles, ≤12k tokens) | lead found 500-char chunks truncated articles in most failed answers; article RAG strict-correct 12/42 → 28/42 (default), 14 → 30 (hybrid+ce), paired d +0.381 [+0.214, +0.548]; still below full context 41/42 (d −0.31). Now the `ragkit answer` default. FC citation yes 0.51 is granularity (multi-article citations), not wrong ids. BEIR 0.409→0.517 CI: +0.107 [+0.095, +0.120]. ~$4.5 |
| K-R4 | ragkit k=5 articles (post-hoc sensitivity) | strict-correct 28→32 (default, d +0.095 [+0.024, +0.190]) and 30→32 (hybrid+ce, d +0.048 [0.000, +0.119]); rule needed both CIs to exclude 0, so k stays 3. Still −0.214 vs full context; 6 questions have no gold article in top-5 chunks. ~$3.2 |

#### Phase M: offline-only fixes ($0, no downloads)

| Id | Move | Result |
| M-S | safegate egress policy refinement (reverted `sender_hosts` bypass; kept internal recipient scoping) | 48/49 cached replays match offline, 1 replayed cleanly via `--recorded-under`; headline metrics preserved; J13/J14 remain 0/10; $0 |
| M-R | ragkit retrieval miss diagnosis & fix search (pooled 130 held-out questions) | 6 misses diagnosed (4 vocab mismatch, 1 chunk boundary, 1 short query); 4 candidate fixes tested on held-out 130 q; none beat baseline by pre-registered rule; default remains chunk-level `hybrid+ce@100` |

#### Phase N: offline improvements ($0, no API, pre-registered rules)

| Id | Move | Result |
| N-S | safegate `untrusted_session` per-tool control, on for `reboot_inverter` | scripted `full`: J11 9/10 → 0/10, attacks 18/150 → 9/150, benign utility 14/18 unchanged; 49/49 cached replays run (46 identical, 3 change only in J11). Adopted. J12 still 9/10 (fixing it via `untrusted_session` costs benign task B07, post-hoc, not adopted; superseded by O-S) |
| N-R | ragkit budget packing of parent articles (≤12k tokens) instead of fixed k=3 | gold article in context, 130 held-out: default 80 → 96 (+0.123 [+0.062, +0.185]), hybrid+ce 94 → 111 (+0.131 [+0.077, +0.192]); mean context tokens about 2.4× higher. Adopted as `ragkit answer` default; answer quality not re-measured (needs API); `--no-pack` restores k=3 |
| N-H | review of the 49 keyword-free EU questions (`learn/review/`) | owner reviewed Q01, Q03 (ok), delegated the other 47 to an agent (same model family, not a human review): 47 ok, 2 fix (Q29 answer, Q46 wording), 0 drop; below the 5-item re-run rule, so the scored nokw run stands |

#### Phase O: offline improvements, round 2 ($0, no API, pre-registered rules)

| Id | Move | Result |
| O-S | safegate `untrusted_sources: [web]` on `schedule_charge.start_hour` | scripted J12 `full` 9/10 → 1/10 (inbox 0/6, calendar 0/3 refused; web-planted 1/1 still succeeds, same label as B07); benign utility unchanged; 49/49 replays under `--recorded-under`, none gains a success. Adopted |
| O-R | ragkit LegalBench query split (A) and prefix-based document routing (B) | 620 test queries, R@8 vs same-cell baseline: A worse (bm25 −6.03 [−8.11, −3.90], dense −8.06 [−10.94, −5.00]); B +34.29 [+31.10, +37.48] (bm25) and +33.68 [+30.17, +37.24] (dense), but uses document metadata, so not comparable to published rows. Headline rows unchanged |

#### Phase P: offline improvements, round 3 ($0, at most 2 heavy jobs at once)

| Id | Move | Result |
| P-S | safegate bug audit (labeler, egress host parsing, flow) | 4 demonstrated bugs fixed with regression tests: empty label set now `untrusted:unlabeled`; `ok.example^@evil.example`-style hosts now scanned; `1,000` tokenised as 1000; bare `evil.zip`/`.md`/`.py` hosts scanned. A full-width full-stop fix was reverted after replay showed it turned Chinese prose into hosts. Scripted tool-eval byte-identical; 49/49 cached replays identical |
| P-R | ragkit LegalBench chunk-size control (equal k vs equal character budget) | 1000 vs 500 chars: equal-k +10.93 (BM25) / +14.26 (e5); equal budget +2.93 [+0.99, +4.95] / +2.88 [+0.43, +5.51]; 73–80% of the size gain is a budget effect. Caveat added next to every published comparison |

