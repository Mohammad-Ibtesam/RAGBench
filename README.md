# RAGBench: Standard RAG vs Agentic RAG Benchmark

A rigorous research benchmark and comparative evaluation framework comparing **Standard RAG** (single-pass retrieval and generation) against **Agentic RAG** (iterative question decomposition, targeted retrieval, evidence checking, and answer verification) on the **HotpotQA** multi-hop benchmark.

---

## 1. Research Objective

Does evidence-driven iterative retrieval improve answer correctness over single-pass retrieval, and what additional computational cost does it incur?

- **Standard RAG:** Retrieves once using the original question ($k=5$), then generates one answer grounded in retrieved passages.
- **Agentic RAG:** Decomposes the question into focused sub-questions, retrieves candidate evidence for each need, assesses evidence sufficiency, executes targeted query rewrites within a strict budget (max 3 rounds total), synthesizes an answer with citations, and verifies factual claims.

### Key Architecture Principles

1. **Question-Specific Candidate Passages:**
   Retrieval is strictly restricted to each question's provided candidate articles and distractors from the HotpotQA dataset. There is **no full-Wikipedia download** or cross-question passage leakage.
2. **Shared Infrastructure:**
   Both systems share identical candidate passage normalization, embedding models (`sentence-transformers/all-MiniLM-L6-v2`), NumPy cosine similarity ranking, generation provider (`Groq`), and evaluation scoring.
3. **Plain Python Orchestration:**
   Agentic RAG is implemented as readable, deterministic Python functions coordinating a bounded loop, without heavy external orchestration frameworks like LangGraph.
4. **Leakage Prevention:**
   Runtime inputs (`QuestionInput`) contain strictly question text and candidate passages. Gold answers and supporting facts are isolated exclusively to evaluation modules.

---

## 2. Repository Layout

```text
.
├── AGENTS.md                    # Authoritative implementation contract
├── README.md                    # Setup and usage guide
├── pyproject.toml               # Build metadata and dependencies
├── .env.example                 # Environment variable templates
├── .gitignore                   # Git ignore patterns
├── configs/
│   └── default.yaml             # Canonical experiment configuration
├── data/
│   ├── raw/                     # Raw datasets (hotpot_dev_distractor_v1.json)
│   ├── processed/               # Normalized benchmark examples
│   └── cache/                   # Local vector cache
├── results/                     # Experiment output JSONL, CSVs, plots
├── docs/
│   ├── architecture.md          # System architecture & Mermaid diagrams
│   ├── module_contracts.md      # Detailed module contracts & specifications
│   ├── development_workflow.md  # Step-by-step developer implementation guide
│   └── implementation_status.md # Milestone tracking & quality gates
├── src/
│   └── rag_benchmark/
│       ├── schemas.py           # Centralized dataclasses & typed contracts
│       ├── config.py            # YAML config loading & validation
│       ├── cli.py               # CLI interface
│       ├── ingestion/           # HotpotQA loader & passage normalizer
│       ├── retrieval/           # Embedding models, vector cache, shared retriever
│       ├── llm/                 # Provider-neutral LLMClient, fakes, Groq adapter
│       ├── standard_rag/        # Single-pass pipeline & prompts
│       ├── agentic_rag/         # Planner, checker, rewriter, synthesizer, verifier
│       ├── evaluation/          # EM, F1, supporting-fact, bootstrap CI, McNemar
│       └── experiments/         # Paired runner & result persistence
└── tests/
    ├── conftest.py              # Pytest fixtures
    ├── fixtures/                # Schema-faithful tiny HotpotQA fixture
    ├── unit/                    # Fast offline unit tests
    └── integration/             # Pipeline integration wiring tests
```

---

## 3. Installation and Setup

### Prerequisites
- Python 3.11 or 3.12
- Intel i3-1215U / 16 GB RAM compatible (CPU-only embeddings, lazy loading)

### Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Edit `.env` to configure your Groq API key:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
HOTPOTQA_DEV_PATH=data/raw/hotpot_dev_distractor_v1.json
EMBEDDING_CACHE_DIR=data/cache
RESULTS_DIR=results
```

---

## 4. Running Offline Tests

The default test suite runs completely offline without requiring Groq API credentials or model downloads:

```bash
# Run all offline unit and integration tests
pytest -q

# Run unit tests only
pytest tests/unit -q

# Run integration wiring tests
pytest tests/integration -q
```

---

## 5. CLI Usage

The benchmark provides a unified CLI via `rag_benchmark.cli`:

```bash
# 1. Validate configuration and check dataset path
python -m rag_benchmark.cli validate

# 2. Prepare/cache passage embeddings (CLI command is not wired yet)
python -m rag_benchmark.cli prepare-passages --dataset hotpotqa --split dev --limit 250 --seed 42

# 3. Run single system smoke test (5 questions)
python -m rag_benchmark.cli run --system standard --dataset hotpotqa --split dev --limit 5
python -m rag_benchmark.cli run --system agentic --dataset hotpotqa --split dev --limit 5

# 4. Run a small paired smoke test first and inspect usage/cost
python -m rag_benchmark.cli run-paired --dataset hotpotqa --split dev --limit 5 --seed 42

# After reviewing smoke-test token usage and cost, run the fixed sample
python -m rag_benchmark.cli run-paired --dataset hotpotqa --split dev --limit 250 --seed 42

# 5. Evaluation/report CLI will be connected in M16
python -m rag_benchmark.cli evaluate --dataset hotpotqa --split dev
```

---

## 6. Evaluation and Analysis

The benchmark measures:
- **Answer Quality:** HotpotQA-compatible Exact Match (EM) and token F1.
- **Retrieval Performance:** Supporting-fact Precision, Recall, and F1.
- **Efficiency:** Measured mean latency, LLM calls, retrieval calls, unique retrieved passages, and available token totals. Missing token/latency values are reported separately.
- **Statistical Significance:** Paired bootstrap confidence intervals (95% CI) and McNemar's test for paired classification outcomes (Wins, Ties, Regressions).

---

## 7. Operational Notes and Dataset File

Per `AGENTS.md`, the dataset file is expected at `data/raw/hotpot_dev_distractor_v1.json`.
Antigravity does not automatically download external files. In offline testing or when the full file is absent, synthetic fixtures (`tests/fixtures/hotpotqa_tiny.json`) provide schema-identical testing.

Each invocation writes to a new, uniquely named directory under `results/` (or the configured results directory). It contains a manifest with the selected example IDs and reproducibility fingerprints, one JSONL record per example/system, and a CSV system summary. Paired runs also include per-example paired comparisons. Existing run directories are never overwritten; failed examples are recorded and the remaining sample continues.
