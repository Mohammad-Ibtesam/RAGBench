# RAGBench Experiment Report

- **Experiment:** `hotpotqa_standard_vs_agentic_20261203T092358925220Z_677ef147`
- **Generated:** `2026-12-03T09:39:08Z`
- **Dataset:** `hotpotqa` / `dev`
- **Examples:** 15
- **Sample seed:** 42
- **Generation provider/model:** `ollama` / `gemma4:12b`
- **Temperature:** 0.0
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Candidate-pool fingerprint:** `04571cf671cd84461345aea4e8248aa05657f67e9193bb9b1be8012955069b9f`

## Method

This is a provided-context/distractor retrieval setting. Each question searches only its own HotpotQA-supplied candidate passages; this is not full-Wikipedia retrieval. Both systems use the same selected question IDs and passage pool. Standard RAG performs one original-question retrieval; Agentic RAG may decompose and retry within the configured retrieval-round budget.

- Configured retrieval top-k: Standard `5`, Agentic `5`.
- Embedding device: `cpu`.
- Exact Match uses HotpotQA text normalization (lowercase, punctuation and article removal); token F1 is the overlap F1 after that normalization.
- Supporting evidence is scored at article-title level, matching the article-sized candidate passages.
- Wins, ties, and regressions are based on per-question Agentic-minus-Standard token F1.

## Aggregate results

| System | Exact Match | Token F1 | Support precision | Support recall | Support F1 | Mean retrieval calls | Mean LLM calls | Mean latency (ms) | Mean total tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard | 0.0000 | 0.1085 | 0.3333 | 0.8333 | 0.4762 | 1.0000 | 1.0000 | 14659.4402 | 2180.8000 |
| Agentic | 0.0000 | 0.0240 | 0.2637 | 0.8667 | 0.4013 | 2.6000 | 2.5333 | 38267.9139 | 5449.6429 |

## Paired statistical analysis

- Paired outcomes: **1 wins**, **6 ties**, **8 regressions**.

| Metric | Agentic - Standard mean delta | 95% paired bootstrap CI | Bootstrap tail p-value |
|---|---:|---:|---:|
| Exact Match | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| Token F1 | -0.0845 | [-0.1757, -0.0207] | 0.0330 |

McNemar test for paired exact-match correctness uses the exact two-sided binomial test over discordant pairs (not the asymptotic chi-square p-value). Its continuity-corrected statistic is included for reference.

- Contingency table (rows=Standard correct/incorrect; columns=Agentic correct/incorrect): `[[0, 0], [0, 15]]`.
- Discordant pairs: 0; continuity-corrected statistic: 0.0000; exact p-value: 1.0000.

Bootstrap intervals resample paired example indices with a fixed seed. The reported bootstrap tail probability is descriptive; interpret the confidence interval and McNemar result alongside sample size and effect magnitude.

## Figures

![Answer quality](answer_quality.png)

![Efficiency](efficiency.png)

![Per-question outcomes](per_question_outcomes.png)

## Missing data and limitations

- Failed example/system records: 10; failures are kept in the paired sample and are not silently dropped from answer scoring.
- Failed records: `agentic:5a72d7b35542991f9a20c5be, agentic:5adf62d05542992d7e9f932d, agentic:5a85a3005542991dd0999e72, agentic:5a831fc955429954d2e2ec28, agentic:5a812d0555429938b61422e1, agentic:5a7b443c5542992d025e67ce, agentic:5adf34d35542993a75d26425, agentic:5adf53dc5542995534e8c791, agentic:5ae788fa55429952e35ea964, agentic:5abb342055429966062416e8`.
- Token usage and latency may be unavailable from the provider. The table below reports measured and missing counts; aggregate cells show `n/a` when no value was measured.

| System | Latency measured / missing | Prompt tokens measured / missing | Completion tokens measured / missing | Total tokens measured / missing |
|---|---:|---:|---:|---:|
| Standard | 15 / 0 | 15 / 0 | 15 / 0 | 15 / 0 |
| Agentic | 15 / 0 | 14 / 1 | 14 / 1 | 14 / 1 |

- Article-level supporting evidence does not measure sentence-level supporting-fact retrieval accuracy.
- Results characterize this fixed sample, model, prompt, and provided-context/distractor setting only; Agentic RAG is not assumed to outperform Standard RAG.

## Representative traces

### Standard — `5ac2cdaa554299657fa29070`

- Answer: Neoregelia is native to South American rainforests [Passage: 5ac2cdaa554299657fa29070_neoregelia_3]. Aloysia is native to the Americas and is distributed in temperate, subtropical, and desert climates [Passage: 5ac2cdaa554299657fa29070_aloysia_0].
- Retrieved passage IDs: `5ac2cdaa554299657fa29070_aloysia_0, 5ac2cdaa554299657fa29070_aloysia_wrightii_9, 5ac2cdaa554299657fa29070_lithophyte_4, 5ac2cdaa554299657fa29070_neoregelia_3, 5ac2cdaa554299657fa29070_neoregelia_orchid_6`
- Queries: `Where are Neoregelia and Aloysia known to grow`
- Orchestration steps: `not recorded`

### Agentic — `5ac2cdaa554299657fa29070`

- Answer: Neoregelia is native to South American rainforests [Passage: 5ac2cdaa554299657fa29070_neoregelia_3]. Aloysia is native to the Americas and is distributed in temperate, subtropical, and desert climates [Passage: 5ac2cdaa554299657fa29070_aloysia_0]. Specifically, the species *Aloysia wrightii* is native to the Sonoran Desert of the southwestern United States and northern Mexico, where it can be found in woodland habitats, scrub, and moist desert canyons [Passage: 5ac2cdaa554299657fa29070_aloysia_w
- Retrieved passage IDs: `5ac2cdaa554299657fa29070_aloysia_0, 5ac2cdaa554299657fa29070_aloysia_wrightii_9, 5ac2cdaa554299657fa29070_aplysina_archeri_5, 5ac2cdaa554299657fa29070_lithophyte_4, 5ac2cdaa554299657fa29070_neoregelia_3, 5ac2cdaa554299657fa29070_neoregelia_orchid_6, 5ac2cdaa554299657fa29070_platypodium_elegans_1`
- Queries: `Where does Neoregelia grow? \| Where does Aloysia grow?`
- Orchestration steps: `planning, initial_retrieval, evidence_check_round_1, synthesis, verification`

## Reproducibility

- Bootstrap iterations: 1000
- Bootstrap seed: 42
- Sample IDs are recorded in `manifest.json` (15 IDs).
- Analysis was regenerated from persisted JSONL/CSV/manifest files; no model or API calls were made.
