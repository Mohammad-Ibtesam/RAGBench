# RAGBench Module Contracts Reference

This document provides the complete public contract specifications for all modules in RAGBench. Each section defines public interfaces, input/output structures, dependencies, error handling, test criteria, and implementation boundaries.

---

## 1. Configuration & Scaffolding (`rag_benchmark.config`) — Milestone 0

- **Purpose:** Loads YAML settings, applies environment overrides, enforces numeric constraints, and scrubs sensitive API tokens.
- **Public Functions & Classes:**
  - `load_config(path: str | Path | None = None) -> AppConfig`
  - `validate_config(config: AppConfig) -> None`
  - `scrub_secrets(text: str, secret: str | None) -> str`
  - `AppConfig`, `ExperimentConfig`, `DatasetConfig`, `RetrievalConfig`, `LLMConfig`, `StandardRAGConfig`, `AgenticRAGConfig`, `EvaluationConfig`
- **Dependencies:** `yaml`, standard library (`os`, `dataclasses`, `pathlib`).
- **Error Handling:** Raises `ValueError` for non-positive sample limits, invalid temperatures ($< 0$ or $> 2$), or invalid retry rounds.
- **Implementation Boundary:** Owns only configuration parsing and validation. Must never execute retrieval or API calls.

---

## 2. HotpotQA Ingestion (`rag_benchmark.ingestion.hotpotqa`) — Milestone 1

- **Purpose:** Parses the official HotpotQA dev JSON file into structured `BenchmarkExample` instances and handles deterministic sampling.
- **Public Functions:**
  - `load_hotpotqa(path: Path | str, split: str = "dev") -> list[BenchmarkExample]`
  - `select_sample(examples: list[BenchmarkExample], limit: int, seed: int = 42) -> list[BenchmarkExample]`
  - `to_question_input(example: BenchmarkExample) -> QuestionInput`
- **Dependencies:** `rag_benchmark.schemas` (`BenchmarkExample`, `QuestionInput`, `SupportingFact`).
- **Error Handling:** Raises `FileNotFoundError` if dataset file is absent; raises `ValueError` for schema corruption or invalid sample limit.
- **Implementation Boundary:** Owns dataset reading and gold label retention. Must never pass gold labels to answering pipelines.

---

## 3. Passage Normalization (`rag_benchmark.ingestion.passages`) — Milestone 2

- **Purpose:** Converts raw HotpotQA `[title, sentences]` arrays into standardized, searchable `Passage` objects.
- **Public Functions:**
  - `create_passage_id(example_id: str, title: str, index: int) -> str`
  - `normalize_context(example_id: str, context: list[Any]) -> list[Passage]`
  - `normalize_passage(passage: Passage) -> Passage`
- **Dependencies:** `rag_benchmark.schemas.Passage`.
- **Implementation Boundary:** Deterministic text normalization only. Must not merge separate articles or alter entity names.

---

## 4. Embedding Model Adapter (`rag_benchmark.retrieval.embeddings`) — Milestone 3

- **Purpose:** Provides unified embedding generation behind the `EmbeddingModel` protocol.
- **Public Protocol & Classes:**
  - `class EmbeddingModel(Protocol)`: `dimension`, `model_id`, `embed_documents(texts)`, `embed_query(text)`
  - `SentenceTransformerEmbeddingModel`: CPU-based wrapper for `sentence-transformers/all-MiniLM-L6-v2`.
  - `FakeEmbeddingModel`: Deterministic vector generator for offline testing.
- **Dependencies:** `rag_benchmark.schemas`.
- **Implementation Boundary:** Vector generation only. Does not rank or store vectors.

---

## 5. Embedding Cache & Cosine Search (`rag_benchmark.retrieval.cache`) — Milestone 4

- **Purpose:** Caches vectors locally and provides NumPy cosine similarity ranking.
- **Public Functions & Classes:**
  - `class EmbeddingCache`: `get(passage_id, text_hash)`, `put(passage_id, text_hash, vector)`
  - `load_cache(path: Path | str) -> EmbeddingCache`
  - `save_cache(path: Path | str, cache: EmbeddingCache) -> None`
  - `rank_passages(query_vector, passages, passage_vectors, k) -> list[RetrievalResult]`
- **Dependencies:** `rag_benchmark.schemas` (`Passage`, `RetrievalResult`).
- **Implementation Boundary:** Computes vector similarity strictly within the provided candidate vectors. Does not execute LLM or ingestion logic.

---

## 6. Shared Retriever (`rag_benchmark.retrieval.retriever`) — Milestone 5

- **Purpose:** Exposes a single retrieval interface ensuring question candidate isolation.
- **Public Protocol & Classes:**
  - `class Retriever(Protocol)`: `retrieve(question_input, query, k, round_number) -> list[RetrievalResult]`
  - `DenseRetriever`: Production implementation combining `EmbeddingModel` and `EmbeddingCache`.
  - `FakeRetriever`: Deterministic mock retriever for offline tests.
  - `retrieve(...)`: Functional convenience entrypoint.
- **Dependencies:** `EmbeddingModel`, `EmbeddingCache`, `QuestionInput`, `RetrievalResult`.
- **Implementation Boundary:** Searches strictly `question_input.passages`. Must reject cross-question corpus lookups.

---

## 7. LLM Provider Abstraction (`rag_benchmark.llm`) — Milestone 6

- **Purpose:** Provider-agnostic LLM client interface, offline fake, and local Ollama adapter.
- **Public Protocol & Classes:**
  - `class LLMClient(Protocol)`: `generate(messages, temperature, response_schema) -> LLMResponse`
  - `FakeLLMClient`: Records calls, returns canned responses, validates JSON schema.
  - `OllamaClient`: Local adapter for Ollama chat API with bounded retries and token accounting.
  - Exceptions: `LLMError`, `LLMTimeoutError`, `LLMRateLimitError`, `LLMAuthenticationError`, `LLMResponseFormatError`.
- **Implementation Boundary:** LLM communication only; generation requests stay on the configured Ollama endpoint.

---

## 8. Standard RAG Pipeline (`rag_benchmark.standard_rag`) — Milestone 7

- **Purpose:** Single-pass retrieval and generation baseline.
- **Public Classes & Functions:**
  - `StandardRAGPipeline`: `__init__(retriever, llm, k=5, temperature=0.0)`, `run(question_input) -> RAGRunResult`
  - `build_standard_rag_prompt(question, passages) -> list[dict[str, str]]`
- **Dependencies:** `Retriever`, `LLMClient`, `QuestionInput`, `RAGRunResult`.
- **Invariants:** Exactly one retrieval call ($k=5$) and exactly one LLM generation call per question.

---

## 9. Agent Planner (`rag_benchmark.agentic_rag.planner`) — Milestone 8

- **Purpose:** Classifies question type and decomposes into focused sub-questions.
- **Public Functions:**
  - `plan_question(question: str, llm: LLMClient, max_sub_questions: int = 3) -> QuestionPlan`
- **Output Schema:** `QuestionPlan` with `question_type`, `sub_questions`, and `reasoning_note`.
- **Implementation Boundary:** Structured planning only. Does not execute retrieval.

---

## 10. Evidence Checker (`rag_benchmark.agentic_rag.evidence_checker`) — Milestone 9

- **Purpose:** Aggregates retrieved evidence across sub-questions and evaluates factual support.
- **Public Functions:**
  - `retrieve_for_plan(question_input, plan, retriever, k=5, round_number=1) -> EvidenceBundle`
  - `check_evidence(question, plan, evidence, llm) -> EvidenceCheckResult`
- **Implementation Boundary:** Distinguishes evidence presence from factual sufficiency.

---

## 11. Query Rewriter (`rag_benchmark.agentic_rag.query_rewriter`) — Milestone 10

- **Purpose:** Rewrites missing information needs into targeted search queries for retry rounds.
- **Public Functions:**
  - `rewrite_queries(question: str, missing_items: list[str], evidence: EvidenceBundle, llm: LLMClient) -> list[str]`
- **Invariants:** Filters duplicate queries, ignores already-supported sub-questions, respects round budget.

---

## 12. Answer Synthesizer (`rag_benchmark.agentic_rag.synthesizer`) — Milestone 11

- **Purpose:** Combines retrieved candidate evidence into a final cited answer.
- **Public Functions:**
  - `synthesize_answer(question: str, plan: QuestionPlan, evidence: EvidenceBundle, llm: LLMClient) -> DraftAnswer`
- **Invariants:** Answers strictly from retrieved evidence and cites valid `Passage` IDs in brackets.

---

## 13. Answer Verifier (`rag_benchmark.agentic_rag.verifier`) — Milestone 12

- **Purpose:** Audits draft answers against supplied candidate passages for unsupported claims and citations.
- **Public Functions:**
  - `verify_answer(question, plan, draft, evidence, llm) -> VerificationResult`
- **Invariants:** Returns `verified`, `needs_retrieval`, or `cannot_verify`. Does not use self-reported confidence.

---

## 14. Agentic RAG Orchestrator (`rag_benchmark.agentic_rag.orchestrator`) — Milestone 13

- **Purpose:** Coordinates the full iterative Agentic RAG cycle in a bounded Python loop.
- **Public Class:**
  - `AgenticRAGPipeline`: `__init__(retriever, llm, max_rounds=3, max_sub_questions=3, k=5, max_llm_calls=10)`, `run(question_input) -> RAGRunResult`
- **Invariants:** Maximum 3 retrieval rounds total (initial round + at most 2 targeted retries). Terminates predictably.

---

## 15. Evaluation Metrics (`rag_benchmark.evaluation`) — Milestone 14

- **Purpose:** Computes HotpotQA EM, token F1, and supporting fact precision/recall.
- **Public Functions:**
  - `normalize_answer(s: str) -> str`
  - `exact_match_score(prediction: str, ground_truth: str) -> float`
  - `f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]`
  - `supporting_fact_metrics(retrieved_passages, gold_supporting_facts) -> dict[str, float]`
  - `calculate_efficiency_metrics(run_results) -> dict[str, Any]`
- **Supporting evidence granularity:** Article-level. Supporting-fact sentence annotations are collapsed to unique titles because each retrieved HotpotQA `Passage` represents an article. Passage IDs are resolved through the optional `passage_metadata_map`; callers may also pass `Passage` objects or article titles directly.
- **Paired comparison:** `compare_paired_runs(standard_results, agentic_results, examples)` requires exact one-to-one ID alignment across both systems and benchmark examples, rejects duplicates, scores each answer against its best-matching gold answer, and labels outcomes by F1 delta. It uses all passage IDs present in retrieval traces for supporting-evidence metrics (falling back to `source_passage_ids` for traces without retrieval entries). It returns `paired_records` and descriptive `summary`; significance tests remain in M16.
- **Efficiency reporting:** Totals and means are accompanied by measured/missing run counts. Unknown latency and token values remain `None` rather than being presented as zero.

---

## 16. Experiment Persistence & Runner (`rag_benchmark.experiments`) — Milestone 15

- **Purpose:** Runs paired experiments on identical samples and persists traces to JSONL and CSV.
- **Public Functions:**
  - `run_experiment(config, systems=None, examples=None, *, pipeline_overrides=None) -> ExperimentSummary`
  - `write_jsonl(path, records)`
  - `read_jsonl(path) -> list[dict]`
  - `write_csv(path, rows, fieldnames)`
- **Sample contract:** Uses `dataset.sample_limit` and `dataset.sample_seed`, selecting once from unique example IDs and rejecting an undersized source pool rather than silently running fewer questions. Both systems receive each selected example's `QuestionInput`, never its evaluation annotations.
- **Artifacts:** Each run creates a unique directory under `experiment.results_dir` containing `manifest.json`, `per_example_results.jsonl`, and `summary.csv`; paired runs also write `paired_comparison.csv`. The manifest records exact sample IDs, effective config, model/provider and generation settings, embedding model, prompt-source fingerprints, and a candidate-passage-pool fingerprint.
- **Failure safety:** Result files use atomic replacement; duplicate `(example_id, system_name)` records are rejected. The runner does not overwrite or resume an existing run directory, and per-example pipeline exceptions are persisted as failed records while remaining examples continue.
- **Dependency injection:** `pipeline_overrides` can supply fake/test pipelines to `run_experiment`; production construction shares one retriever, embedding cache, and Ollama client between selected systems.

---

## 17. Statistical Analysis & Visualizations (`rag_benchmark.evaluation`) — Milestone 16

- **Purpose:** Computes paired statistical significance and generates publication figures.
- **Public Functions:**
  - `paired_bootstrap_ci(standard_scores, agentic_scores, num_bootstrap=1000, seed=42, confidence_level=0.95) -> dict`
  - `mcnemar_test(standard_correct, agentic_correct) -> dict`
  - `compare_paired_runs(standard_results, agentic_results, examples) -> dict`
  - `generate_answer_quality_plot(summary_data, output_path)`
  - `generate_efficiency_plot(summary_data, output_path)`
  - `generate_per_question_outcomes_plot(comparison_data, output_path)`
- **Statistical methods:** Bootstrap samples are paired by example index; interval endpoints are percentile quantiles with linear interpolation. The bootstrap tail probability is a two-sided centered-bootstrap approximation. McNemar reports the continuity-corrected statistic and exact two-sided binomial p-value over discordant pairs.
- **Saved-run report:** `evaluate_saved_experiment(experiment_dir)` reads the M15 manifest, JSONL, summary CSV, and paired CSV; validates exact paired coverage against the persisted sample; and writes `answer_quality.png`, `efficiency.png`, `per_question_outcomes.png`, `statistical_analysis.json`, and `report.md`. It does not call an LLM or reload data/models.
- **Experiment selection:** `find_experiment_directory(results_dir, dataset_name, split, experiment_id)` rejects ambiguous results-root selection rather than silently analyzing an arbitrary run.
