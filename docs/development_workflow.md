# Developer Workflow & Module Implementation Guide

This guide outlines how developers can independently implement, verify, and integrate each planned milestone in RAGBench without stepping on shared contracts or requiring external network calls.

---

## 1. Principles of Development

1. **Strict Interface Adherence:**
   All module signatures, classes, protocols, and data models are defined in [schemas.py](file:///home/aliyan/Desktop/RAGBench/src/rag_benchmark/schemas.py) and [module_contracts.md](file:///home/aliyan/Desktop/RAGBench/docs/module_contracts.md). Never alter a shared schema without team consensus and approval.

2. **Offline-First Testing:**
   Default unit and integration tests must run 100% offline. Use the provided test fakes:
   - `FakeEmbeddingModel`: deterministic text-to-vector hashing.
   - `FakeRetriever`: candidate-pool ranking with mock scores.
   - `FakeLLMClient`: canned string/JSON responses and schema checking.

3. **Dependency Injection:**
   Pipelines, checkers, synthesizers, and verifiers must accept dependencies (`Retriever`, `LLMClient`, `EmbeddingModel`) through constructors or function arguments, never hardcoded imports.

4. **Milestone-by-Milestone Progression:**
   Do not implement multiple milestones in one unverified pass. Each milestone has an explicit acceptance gate specified in `AGENTS.md`.

---

## 2. Implementing a Module: Step-by-Step

### Step 1: Review Contract & Specifications
Read the corresponding section in [docs/module_contracts.md](file:///home/aliyan/Desktop/RAGBench/docs/module_contracts.md) and `AGENTS.md` Section 6.

### Step 2: Create or Expand Dedicated Unit Tests
Create unit tests under `tests/unit/` testing:
- Valid input behavior.
- Edge cases (empty strings, single item, boundary limits).
- Expected exceptions (`ValueError`, `FileNotFoundError`, `LLMError`).
- Strict isolation (e.g. verifying no gold answers enter runtime inputs).

### Step 3: Implement Module Logic
Replace the stub's `raise NotImplementedError(...)` with the actual implementation. Keep functions focused and respect module boundaries.

### Step 4: Run Tests
Run the offline test suite:
```bash
# Run tests for the specific module
pytest tests/unit/test_<module_name>.py -v

# Run the complete test suite to check for regressions
pytest -q
```

### Step 5: Check Quality Gates
Verify that:
- No circular dependencies were introduced.
- All tests pass offline.
- No secrets are leaked in error messages or logs.
- Documentation and types match the implementation.

---

## 3. Milestone Sequence & Acceptance Criteria

| Milestone | Module | File Location | Key Acceptance Gate |
|---|---|---|---|
| **M0** | Scaffold & Config | `config.py`, `schemas.py` | Config loads, masks secrets, 60+ tests pass offline |
| **M1** | HotpotQA Adapter | `ingestion/hotpotqa.py` | Loads dev JSON, samples 250 deterministically, no gold leakage |
| **M2** | Passage Normalizer | `ingestion/passages.py` | Stable IDs, title preserved in searchable text, article isolation |
| **M3** | Embedding Model | `retrieval/embeddings.py` | MiniLM CPU adapter, batching, fake model passes dimension checks |
| **M4** | Cache & Cosine Search | `retrieval/cache.py` | NumPy cosine ranking, disk cache round-trip, tie-breaking |
| **M5** | Shared Retriever | `retrieval/retriever.py` | Question candidate pool isolation strictly enforced |
| **M6** | LLM Provider & Groq | `llm/groq_client.py` | Mocked API calls, retry handling, token accounting, secret protection |
| **M7** | Standard RAG | `standard_rag/pipeline.py` | Exactly 1 retrieval ($k=5$) and 1 generation call |
| **M8** | Agent Planner | `agentic_rag/planner.py` | Structured JSON plan, max 3 sub-questions, no chain-of-thought |
| **M9** | Evidence Checker | `agentic_rag/evidence_checker.py` | Distinguishes evidence presence from factual sufficiency |
| **M10** | Query Rewriter | `agentic_rag/query_rewriter.py` | Rewrites only missing facts, respects round budget |
| **M11** | Synthesizer | `agentic_rag/synthesizer.py` | Cites valid passage IDs, handles partial evidence |
| **M12** | Verifier | `agentic_rag/verifier.py` | Flags unsupported claims and missing comparison sides |
| **M13** | Agent Orchestrator | `agentic_rag/orchestrator.py` | Bounded loop terminates in $\le 3$ rounds, outputs RAGRunResult |
| **M14** | Evaluation Metrics | `evaluation/answer_metrics.py` | HotpotQA EM, F1, and supporting-fact metrics match reference |
| **M15** | Experiment Runner | `experiments/runner.py` | Paired execution on identical sample, writes JSONL/CSV |
| **M16** | Statistics & Report | `evaluation/statistics.py` | Bootstrap CI, McNemar test, PNG figures, Markdown report |

---

## 4. Useful Development Commands

```bash
# Validate environment and configuration
python -m rag_benchmark.cli validate

# Run unit tests
pytest tests/unit -v

# Run integration tests
pytest tests/integration -v

# Run with test coverage
pytest --cov=rag_benchmark tests/
```
