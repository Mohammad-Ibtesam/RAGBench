# System Architecture: Standard RAG vs Agentic RAG

## 1. Architectural Overview

RAGBench is designed to empirically evaluate whether iterative, evidence-driven retrieval orchestration improves question-answering accuracy over single-pass retrieval on multi-hop questions, and to quantify the exact computational cost of that orchestration.

The system enforces strict architectural boundaries:
- **Shared Infrastructure:** Both pipelines use identical candidate pools, passage normalization, embedding models, cosine ranking, and LLM providers.
- **Question Isolation:** Each question searches strictly within its own provided candidate passages (articles + distractors). There is no global corpus index or cross-question leakage.
- **Label Isolation:** Pipelines receive only `QuestionInput`, which is provably free of gold answers and supporting-fact annotations.

---

## 2. Mermaid Architecture Diagram

```mermaid
graph TD
    subgraph Dataset["Dataset Ingestion & Preprocessing"]
        RAW["HotpotQA Dev Split (JSON)"] --> INGEST["hotpotqa.py: load_hotpotqa()"]
        INGEST --> NORM["passages.py: normalize_context()"]
        NORM --> EXAMPLES["BenchmarkExample (Runtime + Gold Labels)"]
        EXAMPLES --> STRIP["to_question_input()"]
        STRIP --> QI["QuestionInput (Question + Candidate Passages)"]
    end

    subgraph SharedInfra["Shared Retrieval & Modeling Infrastructure"]
        EMBED["embeddings.py: SentenceTransformerEmbeddingModel"]
        CACHE["cache.py: EmbeddingCache (Local Vector Disk Cache)"]
        RANK["cache.py: rank_passages() (NumPy Cosine Similarity)"]
        RETR["retriever.py: DenseRetriever"]
        LLM["llm: GroqClient (openai/gpt-oss-120b)"]
        EMBED --> RETR
        CACHE --> RETR
        RANK --> RETR
    end

    subgraph StandardRAG["Standard RAG Pipeline (Single-Pass)"]
        QI --> S_RET["Single Retrieval Call (k=5)"]
        S_RET -.-> RETR
        S_RET --> S_PROMPT["Context Assembly (Passage IDs + Text)"]
        S_PROMPT --> S_GEN["Single LLM Generation"]
        S_GEN -.-> LLM
        S_GEN --> S_RES["RAGRunResult (system='standard')"]
    end

    subgraph AgenticRAG["Agentic RAG Pipeline (Bounded Iterative Loop)"]
        QI --> A_PLAN["planner.py: plan_question()"]
        A_PLAN -.-> LLM
        A_PLAN --> A_INIT_RET["Round 1 Retrieval (per sub-question)"]
        A_INIT_RET -.-> RETR
        A_INIT_RET --> A_BUNDLE["EvidenceBundle (Aggregated & Deduplicated)"]
        A_BUNDLE --> A_CHECK["evidence_checker.py: check_evidence()"]
        A_CHECK -.-> LLM
        A_CHECK --> A_DECIDE{"Sufficient or Max Rounds?"}
        A_DECIDE -- "No (Missing Info)" --> A_REWRITE["query_rewriter.py: rewrite_queries()"]
        A_REWRITE -.-> LLM
        A_REWRITE --> A_RETRY_RET["Targeted Retry Retrieval"]
        A_RETRY_RET -.-> RETR
        A_RETRY_RET --> A_BUNDLE
        A_DECIDE -- "Yes / Budget Exhausted" --> A_SYNTH["synthesizer.py: synthesize_answer()"]
        A_SYNTH -.-> LLM
        A_SYNTH --> A_VERIFY["verifier.py: verify_answer()"]
        A_VERIFY -.-> LLM
        A_VERIFY --> A_RES["RAGRunResult (system='agentic')"]
    end

    subgraph Evaluation["Evaluation & Statistical Analysis"]
        EXAMPLES --> EVAL["evaluation: answer_metrics & retrieval_metrics"]
        S_RES --> EVAL
        A_RES --> EVAL
        EVAL --> STATS["statistics.py: Paired Bootstrap CI & McNemar Test"]
        EVAL --> PLOTS["plots.py: Answer Quality & Efficiency Charts"]
        EVAL --> REPORT["Markdown Report (report.md)"]
    end
```

---

## 3. Data Flow and Module Relationships

### Ingestion to Runtime
1. `hotpotqa.py` parses dataset records into `BenchmarkExample` instances.
2. `passages.py` creates standardized `Passage` instances with deterministic IDs (`{example_id}_{title}_{index}`).
3. Calling `example.to_question_input()` creates a `QuestionInput` object containing only `example_id`, `question`, and `passages`. Gold answers and annotations are never passed to pipelines.

### Standard RAG Workflow
1. Calls `retriever.retrieve(question_input, query=question, k=5, round_number=1)`.
2. Assembles context prompt citing `[Passage: <id>]`.
3. Calls `llm.generate()`.
4. Emits `RAGRunResult` containing answer, cited IDs, trace, and call counts.

### Agentic RAG Workflow
1. **Planning:** Decomposes the question into focused sub-questions (capped at `max_sub_questions=6`).
2. **Initial Retrieval:** Retrieves top-$k$ passages for each sub-question.
3. **Evidence Checking:** Evaluates whether the retrieved passages factually satisfy each sub-question.
4. **Targeted Rewriting (Bounded Loop):** If evidence is insufficient and rounds $< 3$, generates targeted queries for missing information.
5. **Synthesis:** Drafts a response citing specific passage IDs.
6. **Verification:** Validates that all factual claims match evidence and all question parts are answered.
7. Emits `RAGRunResult` containing final answer, full execution history, and detailed metrics.

### Evaluation Workflow
1. Aligns Standard and Agentic results by `example_id`.
2. Evaluates against gold answers using official HotpotQA token normalization (EM and F1).
3. Evaluates supporting fact recall and precision.
4. Computes paired statistical significance (bootstrap confidence intervals and McNemar's test).
5. Writes outputs to `results/` (`per_example_results.jsonl`, `summary.csv`, `report.md`, and PNG plots).
