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
   Both systems share identical candidate passage normalization, embedding models (`sentence-transformers/all-MiniLM-L6-v2`), NumPy cosine similarity ranking, generation provider (local Ollama), and evaluation scoring.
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
│       ├── llm/                 # Provider-neutral LLMClient, fakes, Ollama adapter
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
Install Ollama, download the model, and start its local service:
```bash
ollama pull gemma4:12b
ollama serve
```

RAGBench connects to `http://localhost:11434` by default. The CLI reads
overrides from the process environment (or the `llm` section in your YAML
config); set these if you use a non-default model or endpoint:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:12b
```
The base URL should be the Ollama root URL without `/v1`. The standalone
RAGAS runner also loads these variables from a local `.env` file.

---

## 4. Running Offline Tests

The default test suite runs completely offline without requiring a running Ollama service or model downloads:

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

# 2. Prepare/cache passage embeddings
python -m rag_benchmark.cli prepare-passages --dataset hotpotqa --split dev --limit 250 --seed 42

# 3. Run single system smoke test (5 questions)
python -m rag_benchmark.cli run --system standard --dataset hotpotqa --split dev --limit 5
python -m rag_benchmark.cli run --system agentic --dataset hotpotqa --split dev --limit 5

# 4. Run a small paired smoke test first and inspect usage/cost
python -m rag_benchmark.cli run-paired --dataset hotpotqa --split dev --limit 5 --seed 42

# After reviewing smoke-test token usage and cost, run the fixed sample
python -m rag_benchmark.cli run-paired --dataset hotpotqa --split dev --limit 250 --seed 42

# 5. Regenerate analysis and report from one saved run (no API calls)
python -m rag_benchmark.cli evaluate --dataset hotpotqa --split dev
# If multiple matching runs exist, select by experiment ID:
python -m rag_benchmark.cli evaluate --results-dir results --experiment-id EXPERIMENT_ID
```

---

## 6. Evaluation and Analysis

The benchmark measures:
- **Answer Quality:** HotpotQA-compatible Exact Match (EM) and token F1.
- **Retrieval Performance:** Supporting-fact Precision, Recall, and F1.
- **Efficiency:** Measured mean latency, LLM calls, retrieval calls, unique retrieved passages, and available token totals. Missing token/latency values are reported separately.
- **Statistical Analysis:** Paired-index bootstrap confidence intervals (95% CI) for EM/F1 deltas and exact two-sided binomial McNemar testing for paired exact-match correctness.

---

## 7. Operational Notes and Dataset File

The official HotpotQA dev file is expected at `data/raw/hotpot_dev_distractor_v1.json`. It is not bundled or downloaded automatically. If it is stored elsewhere, set `HOTPOTQA_DEV_PATH` to its path before running an experiment.

For a local data-loading smoke test only, the repository includes a two-example schema-faithful fixture. In PowerShell:

```powershell
$env:HOTPOTQA_DEV_PATH = "tests\fixtures\hotpotqa_tiny.json"
python -m rag_benchmark.cli validate
```

The fixture is not a substitute for the official 250-example benchmark. Without the official dataset file, experiment commands using the default path will fail explicitly rather than silently switching datasets.

Each invocation writes to a new, uniquely named directory under `results/` (or the configured results directory). It contains a manifest with the selected example IDs and reproducibility fingerprints, one JSONL record per example/system, and a CSV system summary. Paired runs also include per-example paired comparisons. Existing run directories are never overwritten; failed examples are recorded and the remaining sample continues.

The `evaluate` command reads only the saved manifest, JSONL, and CSV files. It validates that the complete paired sample is present, then regenerates `answer_quality.png`, `efficiency.png`, `per_question_outcomes.png`, `statistical_analysis.json`, and `report.md` without LLM calls, embeddings, or dataset reloads. If a results directory contains multiple matching experiments, pass `--experiment-id`; the CLI will not silently choose one.

---

## 8. Separate RAGAS Evaluation Experiment

The optional RAGAS workflow is independent of the benchmark pipelines. It accepts a JSON array containing each question/reference plus already-generated outputs from both systems; it does not import the benchmark package or run either RAG pipeline.

1. Copy [ragas_input.example.json](./ragas_input.example.json) and replace its example with your paired data. Each record has shared `user_input` and `reference` fields, and `standard` / `agentic` objects containing `retrieved_contexts` (a list of passage strings) and `response`.
2. Export two RAGAS datasets:

   ```bash
   .venv/bin/python prepare_ragas_datasets.py ragas_input.json --output-dir ragas_data
   ```

   This writes `ragas_data/standard_ragas.json` and `ragas_data/agentic_ragas.json`, each containing `user_input`, `retrieved_contexts`, `response`, and `reference`.
3. Evaluate each dataset independently:

   ```bash
   .venv/bin/python run_ragas_evaluation.py ragas_data/standard_ragas.json
   .venv/bin/python run_ragas_evaluation.py ragas_data/agentic_ragas.json
   ```

Install the optional dependencies with `.venv/bin/python -m pip install -r ragas-requirements.txt`. The RAGAS runner uses the local Ollama OpenAI-compatible endpoint for evaluation and loads `sentence-transformers/all-MiniLM-L6-v2` locally on CPU by default; `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `RAGAS_EMBEDDING_MODEL` can be set in the environment or `.env`. Ensure Ollama is running and `gemma4:12b` is available before evaluating. The exporter itself uses only the Python standard library and does not require RAGAS or model dependencies.
