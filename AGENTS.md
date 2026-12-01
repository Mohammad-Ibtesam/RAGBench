# AGENTS.md — Standard RAG vs Agentic RAG

This file is the implementation contract for Antigravity. Read it before changing the repository. Build the project incrementally, module by module. Every module must have a stable interface, independent tests, and a clear acceptance gate. Do not implement the entire project in one unverified pass.

## 1. Project objective

Build and compare two question-answering systems over identical question-specific passages:

- **Standard RAG:** retrieve once using the original question, then generate one answer.
- **Agentic RAG:** plan/decompose the question, retrieve evidence for each information need, identify missing evidence, retry targeted retrieval within a strict budget, synthesize an answer, and verify factual support.

Research question: does evidence-driven iterative retrieval improve answer correctness over single-pass retrieval, and what additional cost does it incur?

The contribution is the orchestration strategy, not model training. Do not fine-tune models.

### Non-goals for the first version

- No general-purpose autonomous agent, browser, web search, external tools, SQL, or arbitrary code execution.
- No local generative LLM, vLLM, CUDA, GPU requirement, LangChain, LangGraph, ChromaDB, RAGAS, dashboard, or web app in the initial implementation.
- No separate corpus/index or different model for the two systems.
- No access to gold answers or supporting-fact labels from either answering pipeline.
- No claim that Agentic RAG always wins. Report wins, ties, and regressions.

## 2. Confirmed project decisions

| Topic | Decision |
|---|---|
| Generation provider | Groq API |
| Hardware | Intel i3-1215U, 16 GB RAM, no dedicated GPU |
| Dataset rollout | HotpotQA first; other datasets only after the first end-to-end implementation passes |
| Searchable corpus | Passages supplied inside each dataset example; no full-Wikipedia download |
| Retrieval scope | For a given question, search only that question's supplied candidate passages, including its distractors |
| AmbigQA behavior later | Return separate answers for all plausible dataset-provided interpretations that can be supported |
| Benchmark scale | Fixed deterministic sample, not the full split |
| Technology choices | Prefer the easiest reliable setup; avoid unnecessary frameworks |
| Deliverables | Source, tests, raw results, comparison tables, graphs, paired statistical analysis, report-ready artifacts |

### Confirmed defaults (keep configurable where appropriate)

| Setting | Default |
|---|---|
| Python | 3.11, unless a dependency requires a compatible alternative |
| Test framework | pytest |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, CPU only |
| Similarity | Cosine similarity, implemented with NumPy |
| Standard RAG retrieval | top-k = 5, one retrieval call |
| Agentic RAG retrieval | top-k = 5 per query; same retriever and candidate passages |
| Agent retrieval budget | 3 retrieval rounds total: initial round + at most 2 targeted retries |
| Agent sub-question limit | 3 |
| Groq model | `openai/gpt-oss-120b` (primary; configurable) |
| Temperature | 0 where supported |
| HotpotQA split | dev |
| Sample size | 250 examples |
| Sample seed | 42 |
| Results | JSONL traces, CSV summaries, PNG plots, Markdown report |

The primary model and sample size are confirmed below. Do not silently substitute another model. Before any substantial paid run, perform and report a 5–10-question smoke test so the project owner can inspect usage and cost.

## 3. Key architecture decisions

### 3.1 Use question-specific candidate passages, not a global vector database

HotpotQA examples include a `context` field containing article titles and sentence lists. Normalize those supplied candidate passages and use them as the retrieval pool for that question. This is deliberately a **provided-context/distractor retrieval experiment**, not full-Wikipedia retrieval.

This setup is simpler and prevents cross-question passage leakage:

- Standard RAG searches the current example's candidate passages once.
- Agentic RAG searches exactly the same candidate passages, possibly several times with different queries.
- Neither system may search passages belonging to another example.
- Neither system may access gold answers or supporting-fact annotations.

Because each question has a small candidate set, do not add a persistent vector database initially. Embed the passages once, cache vectors locally, and rank them with NumPy cosine similarity. Keep the retrieval interface replaceable so a vector database can be added if a future full-corpus experiment requires it.

### 3.2 Plain Python orchestration

Implement Agentic RAG as ordinary Python functions coordinated by a bounded loop. Do not use LangGraph initially. This makes the workflow easier to understand, test, and run on the available machine. Only introduce an orchestration framework if a concrete need is demonstrated and the project owner approves it.

### 3.3 Groq is the only initial generation provider

Implement a small Groq adapter behind a provider-neutral `LLMClient` interface. Read the API key from `GROQ_API_KEY`. Keep the model ID in configuration/environment, never hard-code a guessed model. Do not implement local generation or vLLM.

### 3.4 Shared infrastructure

Both systems must use the same:

- selected HotpotQA example IDs;
- candidate passages for each example;
- passage normalization and text preprocessing;
- embedding model and embedding cache;
- cosine similarity and retriever implementation;
- Groq model and generation parameters;
- answer normalization and evaluation code.

The intended treatment difference is orchestration: Agentic RAG may decompose and make multiple targeted retrieval calls. Log the extra cost transparently.

## 4. Repository layout

Create this structure unless an existing repository already has a sensible equivalent. Do not duplicate existing modules merely to match the tree.

```text
.
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/                 # ignored by git; user-provided dataset files
│   ├── processed/           # ignored by git
│   └── cache/               # ignored by git; embedding cache
├── results/                 # ignored by git except optional examples
├── src/
│   └── rag_benchmark/
│       ├── __init__.py
│       ├── schemas.py
│       ├── config.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── hotpotqa.py
│       │   └── passages.py
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── embeddings.py
│       │   ├── cache.py
│       │   └── retriever.py
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── fake.py
│       │   └── groq_client.py
│       ├── standard_rag/
│       │   ├── __init__.py
│       │   ├── prompts.py
│       │   └── pipeline.py
│       ├── agentic_rag/
│       │   ├── __init__.py
│       │   ├── state.py
│       │   ├── planner.py
│       │   ├── evidence_checker.py
│       │   ├── query_rewriter.py
│       │   ├── synthesizer.py
│       │   ├── verifier.py
│       │   ├── orchestrator.py
│       │   └── prompts.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── answer_metrics.py
│       │   ├── retrieval_metrics.py
│       │   ├── efficiency_metrics.py
│       │   ├── statistics.py
│       │   ├── plots.py
│       │   └── comparison.py
│       ├── experiments/
│       │   ├── __init__.py
│       │   ├── runner.py
│       │   └── result_store.py
│       └── cli.py
└── tests/
    ├── unit/
    ├── integration/
    ├── fixtures/
    └── conftest.py
```

## 5. Shared data contracts

Create these contracts before implementing pipelines. Prefer Python dataclasses and standard-library typing to keep setup light. Use Pydantic only if there is a demonstrated validation need. Separate evaluation-only fields from runtime inputs.

### `Passage`

- `passage_id: str` — stable ID, derived from example ID + source title + content/position.
- `example_id: str` — owning question; mandatory for leakage prevention.
- `title: str`
- `text: str`
- `sentence_indices: list[int]` or equivalent source-position metadata.
- `metadata: dict`

### `BenchmarkExample`

- Runtime: `example_id`, `question`, `passages: list[Passage]`, `dataset_name`.
- Evaluation-only: `gold_answers`, `supporting_facts`, `supporting_document_ids`, and other gold metadata.

Create a separate `QuestionInput` passed to either RAG pipeline. It may contain only `example_id`, `question`, and the current example's candidate passages. It must not contain gold answers or supporting-fact labels.

### `RetrievalResult`

- `passage: Passage`
- `score: float`
- `rank: int`
- `query: str`
- `retrieval_round: int`

Document cosine score direction (higher is more similar). Preserve original passage IDs and titles.

### `LLMResponse`

- `text: str`
- `model: str`
- `prompt_tokens: int | None`
- `completion_tokens: int | None`
- `latency_ms: float | None`
- `provider_metadata: dict`

### `RAGRunResult`

- `example_id`
- `system_name: Literal["standard", "agentic"]`
- `answer: str`
- `source_passage_ids: list[str]`
- `trace: dict` or typed trace
- `metrics: dict`
- `error: str | None`

### Agent state

At minimum:

- original question and example ID;
- plan/question type;
- sub-questions and interpretations;
- retrieved results grouped by sub-question;
- evidence statuses and missing information;
- retrieval-round count and query history;
- draft answer and verification result;
- final answer and cited passage IDs.

## 6. Module-by-module implementation contract

Each module must be implemented and tested independently before downstream integration. Unit tests must use fixtures/fakes, not real Groq calls or model downloads. For each milestone, Antigravity must report: files changed, interface delivered, tests run, pass/fail output, and any unresolved issue. Do not silently skip a failing gate.

### M0 — Project scaffold and configuration

**Responsibilities**
- Set up package, dependency management, pytest, `.gitignore`, `.env.example`, and README skeleton.
- Load YAML/TOML configuration and environment overrides.
- Validate paths and numeric settings.
- Never print secrets in logs or validation errors.

**Interfaces**
- `load_config(path) -> AppConfig`
- `validate_config(config) -> None`

**Tests**
- Valid config loads.
- Missing/invalid setting gives actionable error.
- Environment overrides config values.
- Secret values never appear in error text.

**Done when** a clean environment can install the package and run tests without dataset, model, or API credentials.

### M1 — HotpotQA adapter

**Responsibilities**
- Inspect the actual supplied HotpotQA file before coding against it.
- Implement an adapter for the official HotpotQA dev schema.
- Convert each context title/sentence group into a `Passage` with stable IDs and source sentence indices.
- Preserve gold answer and supporting-fact annotations in evaluation-only fields.
- Select exactly 250 examples by default using configured seed 42; save selected IDs in the run manifest. Keep the limit configurable for smoke tests and future experiments.
- Do not download data automatically. If files are not present, build tests using a tiny fixture matching the expected schema and document the required file location.

**Interfaces**
- `load_hotpotqa(path, split) -> list[BenchmarkExample]`
- `select_sample(examples, limit, seed) -> list[BenchmarkExample]`
- `to_question_input(example) -> QuestionInput`

**Tests**
- Parse fixture with multiple context articles.
- Preserve question, answer, supporting facts, titles, and sentence indices.
- Stable IDs across repeated loads.
- Malformed/missing fields fail with clear errors.
- `QuestionInput` contains no gold answer or supporting-fact data.
- Sampling is repeatable for a fixed seed and changes when seed changes.

**Done when** a tiny fixture loads and becomes a valid runtime input without label leakage.

### M2 — Passage normalization

**Responsibilities**
- Convert HotpotQA title/sentence arrays into searchable passage text.
- Include title in searchable text so named-entity queries can match.
- Preserve source title and original sentence positions.
- Do not merge different source articles.
- Avoid aggressive cleaning that changes semantics.

**Interfaces**
- `normalize_context(example_id, context) -> list[Passage]`
- `normalize_passage(passage) -> Passage`

**Tests**
- Empty and short passages.
- Unicode and punctuation preservation.
- Title appears in searchable text.
- Stable IDs and correct source sentence positions.
- Passages from different articles remain separate.

**Done when** normalization is deterministic and independent of embeddings/LLM.

### M3 — Embedding adapter

**Responsibilities**
- Wrap CPU `sentence-transformers/all-MiniLM-L6-v2` behind an interface.
- Load lazily; batch passage embeddings to limit RAM use.
- Use the same model/preprocessing for query and passage embeddings.
- Validate vector dimensions and finite numeric values.
- Provide deterministic fake embeddings for tests.

**Interfaces**
```python
class EmbeddingModel(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
```

**Tests**
- Fake model output count and dimensions.
- Reject NaN/inf and inconsistent dimensions.
- Empty input behavior.
- Optional marked smoke test for real model; never part of default offline test suite.

**Done when** embedding is testable without the retriever or Groq.

### M4 — Embedding cache and cosine search

**Responsibilities**
- Cache passage vectors locally using stable passage ID, text fingerprint, and embedding model ID.
- Invalidate cache entries if passage text or model ID changes.
- Implement cosine similarity with NumPy; no vector database in v1.
- Restrict retrieval to the current example's passage list. The retriever must not accept a global corpus accidentally.
- Handle zero vectors and deterministic tie-breaking safely.

**Interfaces**
- `load_cache(path) -> EmbeddingCache`
- `save_cache(path, cache) -> None`
- `rank_passages(query_vector, passages, passage_vectors, k) -> list[RetrievalResult]`

**Tests**
- Known vectors produce expected cosine ranking.
- Top-k and empty result behavior.
- Stable tie-breaking.
- Dimension mismatch and zero-vector handling.
- Cache round-trip and invalidation.
- A passage from another example cannot enter current retrieval results.

**Done when** search and cache tests pass offline using fake vectors.

### M5 — Shared retriever

**Responsibilities**
- Expose one retrieval function used by both systems.
- Accept `QuestionInput`, query text, k, and retrieval-round number.
- Search only `QuestionInput.passages`.
- Return ranked results with scores and query provenance.
- No special Agentic ranking logic.

**Interface**
- `retrieve(question_input, query, k, round_number) -> list[RetrievalResult]`

**Tests**
- Fake embedding model/cache.
- Verify same question's passage pool is searched.
- Verify k, ordering, scores, empty results, and provenance.
- Verify no cross-example retrieval.

**Done when** both pipelines can import the exact same retriever.

### M6 — LLM protocol, fake client, and Groq adapter

**Responsibilities**
- Define one provider-neutral `LLMClient` interface.
- Implement text generation and structured JSON generation/validation.
- Implement `FakeLLMClient` for deterministic tests.
- Implement Groq as the first real provider adapter only.
- Read `GROQ_API_KEY` from environment; read model ID from config/`GROQ_MODEL`.
- Capture model name, latency, and token usage when returned by provider.
- Handle rate limits, transient errors, timeouts, and malformed output with bounded retries.

**Interface**
```python
class LLMClient(Protocol):
    def generate(self, messages, *, temperature=0.0, response_schema=None) -> LLMResponse: ...
```

**Tests**
- Fake client text and JSON responses.
- JSON/schema validation and malformed response handling.
- Mocked Groq success, timeout, rate limit, and authentication failure.
- Ensure API key is never logged.
- Default tests make no network requests.

**Done when** all downstream modules can use fake LLM and a manual Groq smoke test is documented.

### M7 — Standard RAG pipeline

**Responsibilities**
- Accept only `QuestionInput`.
- Retrieve the original question exactly once with k=5.
- Build one context prompt using retrieved passages and their IDs.
- Make exactly one generation call.
- Instruct model to answer only from supplied passages and state when evidence is insufficient.
- Return answer, cited passage IDs, trace, and metrics.

**Interface**
- `StandardRAGPipeline.run(question_input) -> RAGRunResult`

**Tests**
- Fake retriever and fake LLM.
- Assert exactly one retrieval call and one generation call.
- Context contains only retrieved passages.
- No gold labels reach prompt.
- Empty retrieval and provider failure behavior.

**Done when** baseline runs offline on a tiny fixture.

### M8 — Agent planner

**Responsibilities**
- Classify question type and decompose only when useful.
- For simple lookups, return one sub-question equivalent to original question.
- For multi-hop/comparison/aggregation questions, create focused sub-questions.
- Do not ask the model for hidden chain-of-thought. Store only concise plan fields and operational rationale.
- Enforce maximum sub-question count.

**Suggested structured output**
```json
{
  "question_type": "lookup | multi_hop | comparison | aggregation | other",
  "sub_questions": ["..."],
  "reasoning_note": "Brief operational rationale"
}
```

**Interface**
- `plan_question(question, llm, max_sub_questions) -> QuestionPlan`

**Tests**
- Lookup, multi-hop, comparison, aggregation fixture responses.
- Malformed JSON, empty plan, duplicate questions, over-limit plan.
- Planner input contains no gold labels.

**Done when** planner works without embeddings/retriever.

### M9 — Evidence retrieval and evidence checker

**Responsibilities**
- Retrieve for each planned sub-question using M5.
- Deduplicate by passage ID while retaining query provenance.
- Group evidence by sub-question.
- Decide whether retrieved text supports each required fact; non-empty results do not automatically mean sufficient evidence.
- Return statuses: `supported`, `insufficient`, `not_found`, or `conflicting`.
- Every evidence reference must point to a passage actually supplied to the checker.

**Interfaces**
- `retrieve_for_plan(question_input, plan, retriever, k) -> EvidenceBundle`
- `check_evidence(question, plan, evidence, llm) -> EvidenceCheckResult`

**Tests**
- All supported, partly supported, no results, irrelevant results, and conflicting evidence.
- Reject unknown passage IDs.
- Verify gold annotations are absent.

**Done when** checker distinguishes evidence support from mere retrieval success.

### M10 — Query rewriter and bounded retry

**Responsibilities**
- Rewrite only missing/insufficient information into focused queries.
- Use established intermediate entities when evidence provides them.
- Filter duplicate/empty queries.
- Never exceed configured retrieval-round limit.
- Do not retry already-supported sub-questions without reason.

**Interface**
- `rewrite_queries(question, missing_items, evidence, llm) -> list[str]`

**Tests**
- Missing fact produces focused query.
- Duplicate/empty outputs filtered.
- Supported items not needlessly retried.
- Retry budget enforced.
- Synthetic first-search-misses / rewritten-search-finds scenario.

**Done when** targeted retry can be demonstrated using fakes only.

### M11 — Answer synthesizer

**Responsibilities**
- Combine original question, plan, and evidence into concise answer.
- Address all requested parts.
- Cite passage IDs for factual claims.
- If evidence remains incomplete, return supported partial answer with explicit limitation or abstain.

**Interface**
- `synthesize_answer(question, plan, evidence, llm) -> DraftAnswer`

**Tests**
- Multi-hop, comparison, aggregation, partial-evidence, and no-evidence fixtures.
- Prompt contains only retrieved evidence.
- Citation IDs belong to supplied evidence.

**Done when** synthesis is testable independently with FakeLLMClient.

### M12 — Answer verifier

**Responsibilities**
- Check factual claims against retrieved passages.
- Check all required sub-questions are addressed.
- Check citations refer to known passage IDs.
- Identify unsupported claims, missing parts, and contradictions.
- Return `verified`, `needs_retrieval`, or `cannot_verify`.
- Do not use self-reported confidence thresholds as correctness criteria.

**Interface**
- `verify_answer(question, plan, draft, evidence, llm) -> VerificationResult`

**Tests**
- Supported answer passes.
- Fabricated date/name fails.
- Unknown citation fails.
- Missing comparison side fails.
- Conflicting evidence is surfaced.

**Done when** verifier rejects deliberately unsupported claims in deterministic tests.

### M13 — Agentic orchestrator

**Responsibilities**
- Coordinate planner, retrieval, evidence checker, query rewriter, synthesizer, and verifier with a readable Python loop.
- Route only on validated structured results.
- Enforce retrieval and total LLM-call limits.
- Terminate on success, exhausted retry budget, or unrecoverable error.
- Return common `RAGRunResult` plus full trace.
- If retries are exhausted, answer only supported parts or abstain.

**Interface**
- `AgenticRAGPipeline.run(question_input) -> RAGRunResult`

**Tests**
- Success without retry.
- Missing evidence then successful retry.
- Retry budget exhausted.
- Verifier requests recovery.
- Every path terminates and call counters are correct.
- All tests use fake retriever/embeddings/LLM.

**Done when** end-to-end Agentic RAG works offline on synthetic fixtures.

### M14 — Evaluation metrics

**Responsibilities**
- Implement HotpotQA-compatible Exact Match and token F1.
- Score against the dataset's gold answer using documented normalization.
- Calculate supporting-fact recall/precision where the run's retrieved passages can be mapped to the annotated supporting facts.
- Calculate retrieval calls, LLM calls, total unique passages retrieved, latency, and token usage where available.
- Align paired results by `example_id` and reject mismatched or duplicate runs.

**Tests**
- Exact match, partial token overlap, punctuation/case normalization, empty answer.
- Supporting-fact metrics with known IDs.
- Efficiency aggregation.
- Missing/duplicate paired examples rejected.

**Done when** a tiny fixture produces known metrics without Groq/network.

### M15 — Experiment runner and result persistence

**Responsibilities**
- Select the fixed sample once and persist exact example IDs in manifest.
- Run Standard and Agentic on identical selected examples.
- Save one JSONL record per example/system.
- Save config, seed, model ID, prompt versions, embedding model, sample IDs, and corpus/passages fingerprint.
- Resume safely or reject duplicates; never silently double-count.
- Record errors and continue according to configured batch policy.

**Interfaces**
- `run_experiment(config, systems, examples) -> ExperimentSummary`
- `write_jsonl(...)`, `write_csv(...)`

**Tests**
- Fake pipelines produce expected JSONL/CSV.
- Deterministic sample selection.
- Paired IDs and metadata match.
- Duplicate result protection.

**Done when** tiny offline experiment creates reproducible output files.

### M16 — Statistical analysis, plots, and report

**Responsibilities**
- Generate report-ready plots from saved result files only; never hard-code chart values.
- Compare EM/F1, retrieval metrics, latency, LLM calls, retrieval calls, and token use.
- Report per-question wins, ties, and regressions.
- Use paired statistical analysis because systems answer the same questions.
- At minimum calculate paired bootstrap confidence intervals for EM/F1 deltas. Implement McNemar's test for paired exact-match correctness if done correctly; document assumptions.
- Generate a Markdown report containing methodology, sample, model, corpus setting, metrics, plots, statistical results, limitations, and representative traces.

**Required artifacts**
- `per_example_results.jsonl`
- `summary.csv`
- `paired_comparison.csv`
- `answer_quality.png`
- `efficiency.png`
- `per_question_outcomes.png` or readable equivalent
- `report.md`

**Tests**
- Small known result fixture produces expected summary values.
- Plot generation works headlessly and uses saved results.
- Bootstrap is reproducible with fixed seed.
- McNemar implementation is checked against a known contingency table.
- Missing data is reported, not silently dropped.

**Done when** all artifacts regenerate from persisted results without API calls.

## 7. Experiment fairness and leakage prevention

For every paired run:

1. Use exactly the same example IDs.
2. Use exactly the same candidate passages for each example.
3. Use the same passage normalization and embedding model.
4. Use the same cosine-similarity retriever and per-query k.
5. Use the same Groq model and generation parameters.
6. Use the same answer-scoring code.
7. Keep gold answers, supporting facts, and labels out of prompts, runtime state, retrieval metadata, and query planning.
8. Agentic RAG may perform multiple searches; report total searches, unique passages, tokens, and latency rather than hiding the additional budget.

The main experiment compares the systems under the same candidate passage pool, not necessarily the same total retrieval budget. A retrieval/token-budget-matched secondary experiment may be added later and must be reported separately.

## 8. HotpotQA handling and sampling

- First inspect the actual dataset file and verify its schema.
- Use the dev split initially.
- Normalize each example's supplied `context` title/sentence lists into individual passages/documents.
- Keep the original supporting-fact annotations in evaluation-only data.
- Use only that example's context as its candidate retrieval pool.
- Clearly label this as a provided-context/distractor setting, never full-Wikipedia retrieval.
- Select exactly 250 examples by default (seed 42). Save the exact selected IDs and selection configuration. Keep smaller limits available for smoke tests.
- If the dataset file is not available, build a small fixture matching the official schema and document the expected path. Do not download automatically.

### Later datasets — do not implement yet

- **AmbigQA:** preserve plausible interpretations and answer each separately when supported by evidence.
- **2WikiMultiHopQA:** preserve question-type and supporting evidence annotations; it is not exclusively comparative.
- **AdversarialQA:** explicitly define passage pool and distractor construction; do not assume a full-corpus retrieval setting.
- **MuSiQue:** preserve paragraph IDs and supporting labels for evaluation only.

Add these only after HotpotQA end-to-end tests and initial experiment pass.

## 9. Hardware, setup, and dependencies

The machine is an Intel i3-1215U with 16 GB RAM and no dedicated GPU.

- Do not install/configure CUDA, vLLM, GPU-only packages, or local generative models.
- Use Groq for generation; CPU MiniLM embeddings are acceptable. Load lazily and batch to control RAM use.
- Keep dependencies minimal. Likely dependencies: `numpy`, `sentence-transformers`, official Groq Python SDK, `python-dotenv` (optional), `pytest`, `pandas`, and `matplotlib`. Verify compatibility before pinning versions.
- Do not add LangChain, LangGraph, ChromaDB, RAGAS, or a web framework to v1 without a concrete justification.
- Use `.env` locally if convenient, but ignore it in git. `.env.example` contains placeholder values only.
- Estimate Groq calls/tokens with a 5–10-question smoke test before the 250-example run. Show the smoke-test usage and cost estimate to the project owner before proceeding with the full sample.

## 10. Logging and result schema

Save raw runs as JSONL, one record per example and system. Log at minimum:

- experiment ID, timestamp, system, dataset, split, example ID;
- question or a stable question identifier;
- Groq provider/model ID and generation parameters;
- embedding model ID and passage-pool fingerprint;
- final answer and cited passage IDs;
- every retrieval query, returned passage IDs, ranks/scores, and round number;
- Agentic plan, sub-questions, evidence statuses, missing items, verifier decisions;
- LLM call count, retrieval call count, token usage when available, latency, and unique passages retrieved;
- errors and concise error messages.

Never log API keys, authorization headers, or full environment dumps. Keep full retrieved passage text out of aggregate CSVs; trace files may include it if necessary for debugging.

## 11. Prompt and answer policy

All prompts must instruct models to:

- use only the supplied candidate passages/retrieved evidence for factual claims;
- distinguish supported, missing, and conflicting facts;
- preserve entity identity and avoid merging similarly named entities;
- cite supplied passage IDs for factual claims;
- state when evidence is insufficient instead of guessing;
- return schema-conforming structured output for planner/checker/rewriter/verifier.

Do not request hidden chain-of-thought. Request only plans, sub-questions, structured evidence status, concise justifications, and answers.

## 12. Error handling

- Validate every structured LLM response before using it.
- Bound provider retries separately from agent retrieval rounds.
- Handle empty retrieval, malformed JSON, timeout, rate limit, missing dataset, cache corruption, duplicate IDs, and partial batch failures.
- Ensure agent loops cannot run indefinitely.
- Record a failed example and continue when configured; never silently drop it.
- Surface conflicting evidence rather than arbitrarily choosing one source.

## 13. Development milestones and acceptance gates

Complete in this order. Do not move to the next milestone until the current gate passes.

| Milestone | Implement | Acceptance gate |
|---|---|---|
| 0 | Scaffold, config, schemas, pytest | Imports/config/schema tests pass offline |
| 1 | HotpotQA adapter + fixture | Stable normalized examples; no label leakage |
| 2 | Passage normalization | Deterministic IDs, title/sentence provenance preserved |
| 3 | Embedding interface + fake | Fake tests pass; optional CPU smoke test documented |
| 4 | Embedding cache + cosine ranking | Known-vector ranking/cache tests pass |
| 5 | Shared retriever | Same-example candidate restriction tests pass |
| 6 | LLM protocol, fake, Groq adapter | Mocked provider tests pass; no API in default suite |
| 7 | Standard RAG | Exactly one retrieval and one generation call |
| 8 | Planner | Structured plan tests pass independently |
| 9 | Evidence checker + query rewriter | Missing-evidence retry test passes with fakes |
| 10 | Synthesizer + verifier | Citation and unsupported-claim tests pass |
| 11 | Agentic orchestrator | Success, retry, and exhausted-budget paths terminate |
| 12 | Evaluation metrics | Fixture scores and paired alignment pass |
| 13 | Runner + result persistence | Tiny offline paired run writes JSONL/CSV |
| 14 | Analysis + plots + report | Statistical and artifact tests pass |
| 15 | Groq smoke test + fixed HotpotQA sample | Small real run is reproducible and costs/usage logged |

### Required test commands

Document exact commands in README. At minimum:

```bash
pytest tests/unit -q
pytest tests/integration -q
pytest -q
```

The default suite must run offline. Mark real-model download tests, Groq API tests, and full dataset runs separately.

## 14. CLI and developer experience

Provide a small CLI using `argparse` unless another option clearly reduces complexity. Document commands in README. Equivalent commands to these should exist:

```bash
# Run all offline tests
pytest -q

# Validate configuration and dataset path
python -m rag_benchmark.cli validate

# Prepare/cache passage embeddings for selected HotpotQA sample
python -m rag_benchmark.cli prepare-passages --dataset hotpotqa --split dev --limit 250 --seed 42

# Run a tiny baseline smoke test
python -m rag_benchmark.cli run --system standard --dataset hotpotqa --split dev --limit 5

# Run Agentic RAG on the exact same selected examples
python -m rag_benchmark.cli run --system agentic --dataset hotpotqa --split dev --limit 5

# Run paired experiment and evaluation
python -m rag_benchmark.cli run-paired --dataset hotpotqa --split dev --limit 250 --seed 42
python -m rag_benchmark.cli evaluate --dataset hotpotqa --split dev
```

Adjust exact syntax to the implementation, but retain equivalent capabilities. Ensure `run-paired` uses the same saved sample IDs for both systems.

## 15. Documentation requirements

README must explain:

- project purpose and architecture;
- installation and Groq environment setup;
- expected HotpotQA dev file path and schema;
- that retrieval uses each question's supplied candidate passages, not full Wikipedia;
- how to prepare passage embeddings and run each system;
- how to run offline tests;
- how to reproduce the fixed sample and paired experiment;
- metric definitions, statistical tests, and graph regeneration;
- limitations and known failure modes.

## 16. Confirmed choices and one operational input

The project owner has confirmed:

- **Groq primary model:** `openai/gpt-oss-120b` for both Standard RAG and Agentic RAG. Keep the model ID configurable, but use this exact ID by default. Do not silently switch models.
- **Sample:** exactly 250 HotpotQA dev examples by default, selected deterministically with seed 42. Smaller limits remain available for smoke tests.
- **Report:** Markdown (`report.md`) with PNG graphs and CSV/JSONL data. Do not add PDF generation unless requested.
- **Ambiguity policy for later AmbigQA support:** return separate answers for all plausible interpretations supported by evidence; clearly label interpretations and abstain where evidence is insufficient.

**One operational input remains:** the local path to the HotpotQA dev dataset file. If it is not yet available, Antigravity must continue with a tiny schema-faithful fixture and document the expected path. Do not download data automatically or block scaffold/module work on this input.

The primary Groq model is selected based on the current Groq production-model listing. It offers a larger model for reasoning-heavy planner/evidence/verifier tasks; keep the model configurable so a separately approved smaller-model experiment can be run later. Before the 250-example experiment, execute a 5–10-example smoke test and present usage/cost information.

## 17. Instructions to Antigravity

- Work one milestone at a time. Do not implement all modules in one pass.
- Before each milestone, inspect existing files and avoid overwriting useful work.
- For each module, first define the public interface and tests, then implement the smallest working version.
- Run its unit tests before integrating it with another module.
- Use dependency injection for retriever, embeddings, and LLM so every module can be tested with fakes.
- Do not make real Groq calls in unit tests.
- After each milestone, report changed files, interfaces, tests run, test results, and next milestone. Stop if a gate fails and fix it before continuing.
- Do not silently change dataset scope, retrieval policy, model (`openai/gpt-oss-120b` by default), sample size (250 by default), or evaluation method.
- Never claim experimental success until paired runs are complete and metrics are generated from saved outputs.

---

**End of implementation contract.**
