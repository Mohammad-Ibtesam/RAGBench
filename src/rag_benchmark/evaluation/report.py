"""Rebuild paired analysis artifacts from a persisted experiment directory."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import uuid
from typing import Any

from rag_benchmark.evaluation.plots import (
    generate_answer_quality_plot,
    generate_efficiency_plot,
    generate_per_question_outcomes_plot,
)
from rag_benchmark.evaluation.statistics import mcnemar_test, paired_bootstrap_ci
from rag_benchmark.experiments.result_store import read_jsonl

_SYSTEMS = ("standard", "agentic")
_PAIRED_METRICS = (
    "standard_em",
    "agentic_em",
    "standard_f1",
    "agentic_f1",
    "em_delta",
    "f1_delta",
)


def _atomic_write_text(path: Path, text: str) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(text, encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def find_experiment_directory(
    results_dir: Path | str,
    *,
    dataset_name: str | None = None,
    split: str | None = None,
    experiment_id: str | None = None,
) -> Path:
    """Resolve a saved experiment without silently choosing among multiple runs."""
    root = Path(results_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {root}")

    candidates = [root] if (root / "manifest.json").is_file() else [
        path for path in root.iterdir() if path.is_dir() and (path / "manifest.json").is_file()
    ]
    matches: list[Path] = []
    for candidate in candidates:
        try:
            manifest = json.loads(
                (candidate / "manifest.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict):
            continue
        dataset = manifest.get("dataset", {})
        if not isinstance(dataset, dict):
            continue
        if experiment_id is not None and manifest.get("experiment_id") != experiment_id:
            continue
        if dataset_name is not None and dataset.get("name") != dataset_name:
            continue
        if split is not None and dataset.get("split") != split:
            continue
        matches.append(candidate)

    if not matches:
        requested = f"experiment_id={experiment_id!r}, dataset={dataset_name!r}, split={split!r}"
        raise FileNotFoundError(
            f"No saved experiment matches {requested} under {root}."
        )
    if len(matches) > 1:
        ids = []
        for candidate in matches:
            payload = json.loads(
                (candidate / "manifest.json").read_text(encoding="utf-8")
            )
            ids.append(payload.get("experiment_id", candidate.name))
        raise ValueError(
            "Multiple saved experiments match; specify --experiment-id. "
            f"Matches: {sorted(ids)}"
        )
    return matches[0]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment artifact not found: {path}")
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _required_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is missing or not numeric: {value!r}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number


def _required_unique_ids(
    rows: list[dict[str, Any]],
    *,
    label: str,
    expected_ids: set[str],
) -> None:
    ids = [row.get("example_id") for row in rows]
    if any(not isinstance(example_id, str) or not example_id for example_id in ids):
        raise ValueError(f"{label} contains a missing or invalid example_id.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label} contains duplicate example IDs.")
    actual = set(ids)
    if actual != expected_ids:
        raise ValueError(
            f"{label} IDs do not match the manifest sample "
            f"(missing={sorted(expected_ids - actual)}, extra={sorted(actual - expected_ids)})."
        )


def _validate_records(
    records: list[dict[str, Any]],
    expected_ids: set[str],
    required_systems: tuple[str, ...],
) -> int:
    seen: set[tuple[str, str]] = set()
    errors = 0
    for row in records:
        example_id = row.get("example_id")
        system = row.get("system_name")
        if not isinstance(example_id, str) or example_id not in expected_ids:
            raise ValueError(f"Raw results contain unexpected example ID {example_id!r}.")
        if not isinstance(system, str) or system not in required_systems:
            raise ValueError(f"Raw results contain unexpected system {system!r}.")
        key = (example_id, system)
        if key in seen:
            raise ValueError(f"Raw results contain duplicate run {key!r}.")
        seen.add(key)
        if not isinstance(row.get("answer"), str):
            raise ValueError(f"Raw result {key!r} is missing its answer string.")
        if row.get("error"):
            errors += 1

    expected = {
        (example_id, system)
        for example_id in expected_ids
        for system in required_systems
    }
    if seen != expected:
        raise ValueError(
            "Raw results are incomplete; "
            f"missing={sorted(expected - seen)}, extra={sorted(seen - expected)}."
        )
    return errors


def _summary_by_system(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        system = row.get("system")
        if system not in _SYSTEMS:
            raise ValueError(f"Summary CSV contains invalid system {system!r}.")
        if system in result:
            raise ValueError(f"Summary CSV contains duplicate system {system!r}.")
        result[system] = row
    if set(result) != set(_SYSTEMS):
        raise ValueError(
            f"Summary CSV must contain both systems; found {sorted(result)}."
        )
    for system, row in result.items():
        for metric in ("exact_match", "f1"):
            _required_number(row.get(metric), f"{system}.{metric}")
        for metric in (
            "supporting_fact_precision",
            "supporting_fact_recall",
            "supporting_fact_f1",
            "latency_ms_mean",
            "retrieval_calls_mean",
            "llm_calls_mean",
            "unique_passages_retrieved_mean",
            "prompt_tokens_mean",
            "completion_tokens_mean",
            "total_tokens_mean",
        ):
            if row.get(metric) not in (None, ""):
                _required_number(row[metric], f"{system}.{metric}")
        if row.get("run_count") not in (None, ""):
            _required_number(row["run_count"], f"{system}.run_count")
        for metric in (
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ):
            measured = row.get(f"{metric}_measured_runs")
            missing = row.get(f"{metric}_missing_runs")
            if measured not in (None, ""):
                _required_number(measured, f"{system}.{metric}_measured_runs")
            if missing not in (None, ""):
                _required_number(missing, f"{system}.{metric}_missing_runs")
            if measured not in (None, "") and missing not in (None, ""):
                if float(measured) + float(missing) != float(row.get("run_count", 0)):
                    raise ValueError(
                        f"{system}.{metric} measured/missing counts do not match run_count."
                    )
    return result


def _paired_rows(
    rows: list[dict[str, str]], expected_ids: set[str]
) -> list[dict[str, Any]]:
    _required_unique_ids(rows, label="Paired comparison CSV", expected_ids=expected_ids)
    parsed: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = dict(row)
        for metric in _PAIRED_METRICS:
            record[metric] = _required_number(
                row.get(metric), f"paired[{row['example_id']}].{metric}"
            )
        outcome = row.get("outcome")
        if outcome not in {"win", "tie", "regression"}:
            raise ValueError(
                f"Paired result {row['example_id']!r} has invalid outcome {outcome!r}."
            )
        record["outcome"] = outcome
        for metric in (
            "standard_retrieval_calls",
            "agentic_retrieval_calls",
            "standard_llm_calls",
            "agentic_llm_calls",
        ):
            record[metric] = _required_number(
                row.get(metric), f"paired[{row['example_id']}].{metric}"
            )
        for metric in (
            "standard_total_tokens",
            "agentic_total_tokens",
            "standard_latency_ms",
            "agentic_latency_ms",
        ):
            value = row.get(metric)
            record[metric] = (
                None
                if value in (None, "")
                else _required_number(value, f"paired[{row['example_id']}].{metric}")
            )
        parsed.append(record)
    return sorted(parsed, key=lambda row: row["example_id"])


def _trace_summary(record: dict[str, Any]) -> dict[str, Any]:
    trace = record.get("trace")
    passage_ids: set[str] = set()
    queries: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            passage = value.get("passage")
            if isinstance(passage, dict) and isinstance(passage.get("passage_id"), str):
                passage_ids.add(passage["passage_id"])
            query = value.get("query")
            if isinstance(query, str) and query and query not in queries:
                queries.append(query)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(trace)
    for query in (trace or {}).get("query_history", []) if isinstance(trace, dict) else []:
        if isinstance(query, str) and query and query not in queries:
            queries.append(query)
    if not passage_ids:
        passage_ids.update(
            item for item in record.get("source_passage_ids", []) if isinstance(item, str)
        )
    step_names = []
    if isinstance(trace, dict):
        steps = trace.get("trace_steps", [])
        if isinstance(steps, list):
            step_names = [
                step["step_name"]
                for step in steps
                if isinstance(step, dict) and isinstance(step.get("step_name"), str)
            ]
    return {
        "example_id": record.get("example_id"),
        "system": record.get("system_name"),
        "answer": record.get("answer", ""),
        "retrieved_passage_ids": sorted(passage_ids),
        "queries": queries,
        "trace_steps": step_names,
    }


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _render_report(
    manifest: dict[str, Any],
    summary: dict[str, dict[str, Any]],
    paired: list[dict[str, Any]],
    stats: dict[str, Any],
    raw_records: list[dict[str, Any]],
    error_count: int,
    generated_at: str,
) -> str:
    dataset = manifest.get("dataset", {})
    sample = manifest.get("sample", {})
    config = manifest.get("config", {})
    retrieval = config.get("retrieval", {}) if isinstance(config, dict) else {}
    generation = manifest.get("generation_parameters", {})
    outcome_counts = {
        outcome: sum(row["outcome"] == outcome for row in paired)
        for outcome in ("win", "tie", "regression")
    }
    failures = [
        f"{row.get('system_name')}:{row.get('example_id')}"
        for row in raw_records
        if row.get("error")
    ]

    lines = [
        "# RAGBench Experiment Report",
        "",
        f"- **Experiment:** `{_markdown_cell(manifest.get('experiment_id'))}`",
        f"- **Generated:** `{generated_at}`",
        f"- **Dataset:** `{_markdown_cell(dataset.get('name'))}` / "
        f"`{_markdown_cell(dataset.get('split'))}`",
        f"- **Examples:** {len(sample.get('example_ids', []))}",
        f"- **Sample seed:** {sample.get('seed')}",
        f"- **Generation provider/model:** "
        f"`{_markdown_cell(manifest.get('provider'))}` / "
        f"`{_markdown_cell(manifest.get('model_id'))}`",
        f"- **Temperature:** {generation.get('temperature', 'not recorded')}",
        f"- **Embedding model:** `{_markdown_cell(manifest.get('embedding_model_id'))}`",
        f"- **Candidate-pool fingerprint:** "
        f"`{_markdown_cell(manifest.get('passage_pool_fingerprint'))}`",
        "",
        "## Method",
        "",
        "This is a provided-context/distractor retrieval setting. Each question "
        "searches only its own HotpotQA-supplied candidate passages; this is not "
        "full-Wikipedia retrieval. Both systems use the same selected question "
        "IDs and passage pool. Standard RAG performs one original-question "
        "retrieval; Agentic RAG may decompose and retry within the configured "
        "retrieval-round budget.",
        "",
        f"- Configured retrieval top-k: Standard `{config.get('standard_rag', {}).get('top_k', 'unknown')}`, "
        f"Agentic `{config.get('agentic_rag', {}).get('top_k', 'unknown')}`.",
        f"- Embedding device: `{_markdown_cell(retrieval.get('device', 'unknown'))}`.",
        "- Exact Match uses HotpotQA text normalization (lowercase, punctuation "
        "and article removal); token F1 is the overlap F1 after that normalization.",
        "- Supporting evidence is scored at article-title level, matching the "
        "article-sized candidate passages.",
        "- Wins, ties, and regressions are based on per-question Agentic-minus-"
        "Standard token F1.",
        "",
        "## Aggregate results",
        "",
        "| System | Exact Match | Token F1 | Support precision | Support recall | Support F1 | Mean retrieval calls | Mean LLM calls | Mean latency (ms) | Mean total tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for system in _SYSTEMS:
        row = summary[system]
        fields = (
            ("exact_match", "exact_match"),
            ("f1", "f1"),
            ("supporting_fact_precision", "supporting_fact_precision"),
            ("supporting_fact_recall", "supporting_fact_recall"),
            ("supporting_fact_f1", "supporting_fact_f1"),
            ("retrieval_calls_mean", "retrieval_calls_mean"),
            ("llm_calls_mean", "llm_calls_mean"),
            ("latency_ms_mean", "latency_ms_mean"),
            ("total_tokens_mean", "total_tokens_mean"),
        )
        values = [row.get(key) for key, _ in fields]
        rendered = [
            "n/a" if value in (None, "") else f"{float(value):.4f}"
            for value in values
        ]
        lines.append(f"| {system.capitalize()} | " + " | ".join(rendered) + " |")
    lines.extend(
        [
            "",
            "## Paired statistical analysis",
            "",
            f"- Paired outcomes: **{outcome_counts['win']} wins**, "
            f"**{outcome_counts['tie']} ties**, "
            f"**{outcome_counts['regression']} regressions**.",
            "",
            "| Metric | Agentic - Standard mean delta | 95% paired bootstrap CI | Bootstrap tail p-value |",
            "|---|---:|---:|---:|",
        ]
    )
    for metric, label in (("exact_match_bootstrap", "Exact Match"), ("f1_bootstrap", "Token F1")):
        result = stats[metric]
        lines.append(
            f"| {label} | {result['mean_delta']:.4f} | "
            f"[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}] | "
            f"{result['p_value']:.4f} |"
        )
    mcnemar = stats["exact_match_mcnemar"]
    table = mcnemar["contingency_table"]
    lines.extend(
        [
            "",
            "McNemar test for paired exact-match correctness uses the exact "
            "two-sided binomial test over discordant pairs (not the asymptotic "
            "chi-square p-value). Its continuity-corrected statistic is included "
            "for reference.",
            "",
            f"- Contingency table (rows=Standard correct/incorrect; columns=Agentic "
            f"correct/incorrect): `[[{table[0][0]}, {table[0][1]}], "
            f"[{table[1][0]}, {table[1][1]}]]`.",
            f"- Discordant pairs: {mcnemar['discordant_pairs']}; "
            f"continuity-corrected statistic: {mcnemar['chi2_statistic']:.4f}; "
            f"exact p-value: {mcnemar['p_value']:.4f}.",
            "",
            "Bootstrap intervals resample paired example indices with a fixed "
            "seed. The reported bootstrap tail probability is descriptive; "
            "interpret the confidence interval and McNemar result alongside "
            "sample size and effect magnitude.",
            "",
            "## Figures",
            "",
            "![Answer quality](answer_quality.png)",
            "",
            "![Efficiency](efficiency.png)",
            "",
            "![Per-question outcomes](per_question_outcomes.png)",
            "",
            "## Missing data and limitations",
            "",
            f"- Failed example/system records: {error_count}; failures are kept in "
            "the paired sample and are not silently dropped from answer scoring.",
            f"- Failed records: `{_markdown_cell(', '.join(failures) or 'none')}`.",
            "- Token usage and latency may be unavailable from the provider. The "
            "table below reports measured and missing counts; aggregate cells show "
            "`n/a` when no value was measured.",
            "",
            "| System | Latency measured / missing | Prompt tokens measured / missing | Completion tokens measured / missing | Total tokens measured / missing |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for system in _SYSTEMS:
        row = summary[system]
        pairs = (
            ("latency_ms_measured_runs", "latency_ms_missing_runs"),
            ("prompt_tokens_measured_runs", "prompt_tokens_missing_runs"),
            ("completion_tokens_measured_runs", "completion_tokens_missing_runs"),
            ("total_tokens_measured_runs", "total_tokens_missing_runs"),
        )
        rendered_pairs = [
            f"{row.get(measured, 'unknown')} / {row.get(missing, 'unknown')}"
            for measured, missing in pairs
        ]
        lines.append(f"| {system.capitalize()} | " + " | ".join(rendered_pairs) + " |")
    lines.extend(
        [
            "",
            "- Article-level supporting evidence does not measure sentence-level "
            "supporting-fact retrieval accuracy.",
            "- Results characterize this fixed sample, model, prompt, and "
            "provided-context/distractor setting only; Agentic RAG is not assumed "
            "to outperform Standard RAG.",
            "",
            "## Representative traces",
            "",
        ]
    )
    by_system = {system: None for system in _SYSTEMS}
    for record in raw_records:
        system = record.get("system_name")
        if system in by_system and by_system[system] is None:
            by_system[system] = _trace_summary(record)
    for system in _SYSTEMS:
        trace = by_system[system]
        if trace is None:
            continue
        lines.extend(
            [
                f"### {system.capitalize()} — `{_markdown_cell(trace['example_id'])}`",
                "",
                f"- Answer: {_markdown_cell(trace['answer'])[:500]}",
                f"- Retrieved passage IDs: "
                f"`{_markdown_cell(', '.join(trace['retrieved_passage_ids']))}`",
                f"- Queries: "
                f"`{_markdown_cell(' | '.join(trace['queries']))}`",
                f"- Orchestration steps: "
                f"`{_markdown_cell(', '.join(trace['trace_steps']) or 'not recorded')}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Reproducibility",
            "",
            f"- Bootstrap iterations: {stats['bootstrap_iterations']}",
            f"- Bootstrap seed: {stats['bootstrap_seed']}",
            f"- Sample IDs are recorded in `manifest.json` "
            f"({len(sample.get('example_ids', []))} IDs).",
            "- Analysis was regenerated from persisted JSONL/CSV/manifest files; "
            "no model or API calls were made.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_saved_experiment(
    experiment_dir: Path | str,
    *,
    bootstrap_iterations: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate statistical analysis, plots, and Markdown from saved run files.

    No dataset labels, embedding model, LLM, or network access are required:
    M15's paired CSV already contains per-example answer scores calculated
    against gold labels. The manifest's exact sample is used to validate
    complete paired coverage before analysis.
    """
    directory = Path(experiment_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Experiment manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid experiment manifest JSON: {exc.msg}.") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Experiment manifest must contain a JSON object.")
    if manifest.get("status") != "complete":
        raise ValueError(
            f"Experiment status must be 'complete', got {manifest.get('status')!r}."
        )

    sample = manifest.get("sample")
    if not isinstance(sample, dict) or not isinstance(sample.get("example_ids"), list):
        raise ValueError("Experiment manifest is missing the exact sample IDs.")
    sample_ids = sample["example_ids"]
    if any(not isinstance(value, str) or not value for value in sample_ids):
        raise ValueError("Experiment manifest contains invalid sample IDs.")
    if len(sample_ids) != len(set(sample_ids)) or not sample_ids:
        raise ValueError("Experiment manifest sample IDs must be unique and non-empty.")
    expected_ids = set(sample_ids)
    systems = manifest.get("systems")
    if (
        not isinstance(systems, list)
        or any(not isinstance(system, str) for system in systems)
        or set(systems) != set(_SYSTEMS)
    ):
        raise ValueError("M16 requires a paired manifest containing both systems.")

    raw_records = read_jsonl(directory / "per_example_results.jsonl")
    error_count = _validate_records(raw_records, expected_ids, _SYSTEMS)
    summary = _summary_by_system(_read_csv(directory / "summary.csv"))
    paired = _paired_rows(
        _read_csv(directory / "paired_comparison.csv"),
        expected_ids,
    )
    config = manifest.get("config")
    evaluation_config = (
        config.get("evaluation", {}) if isinstance(config, dict) else {}
    )
    iterations = bootstrap_iterations
    if iterations is None:
        iterations = evaluation_config.get("bootstrap_iterations", 1000)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("bootstrap_iterations must be a positive integer.")
    configured_seed = seed
    if configured_seed is None:
        configured_seed = evaluation_config.get(
            "bootstrap_seed",
            sample.get("seed", 42),
        )
    if isinstance(configured_seed, bool) or not isinstance(configured_seed, int):
        raise ValueError("Bootstrap seed in manifest must be an integer.")

    standard_em = [row["standard_em"] for row in paired]
    agentic_em = [row["agentic_em"] for row in paired]
    standard_f1 = [row["standard_f1"] for row in paired]
    agentic_f1 = [row["agentic_f1"] for row in paired]
    stats: dict[str, Any] = {
        "exact_match_bootstrap": paired_bootstrap_ci(
            standard_em,
            agentic_em,
            num_bootstrap=iterations,
            seed=configured_seed,
        ),
        "f1_bootstrap": paired_bootstrap_ci(
            standard_f1,
            agentic_f1,
            num_bootstrap=iterations,
            seed=configured_seed,
        ),
        "exact_match_mcnemar": mcnemar_test(
            [score == 1.0 for score in standard_em],
            [score == 1.0 for score in agentic_em],
        ),
        "bootstrap_iterations": iterations,
        "bootstrap_seed": configured_seed,
    }

    plot_data = {"systems": [summary[system] for system in _SYSTEMS]}
    generate_answer_quality_plot(plot_data, directory / "answer_quality.png")
    generate_efficiency_plot(plot_data, directory / "efficiency.png")
    generate_per_question_outcomes_plot(
        paired,
        directory / "per_question_outcomes.png",
    )

    generated_at = (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
    report = _render_report(
        manifest=manifest,
        summary=summary,
        paired=paired,
        stats=stats,
        raw_records=raw_records,
        error_count=error_count,
        generated_at=generated_at,
    )
    report_path = directory / "report.md"
    stats_path = directory / "statistical_analysis.json"
    _atomic_write_text(report_path, report)
    _atomic_write_text(
        stats_path,
        json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    existing_artifacts = manifest.get("artifacts")
    artifacts = dict(existing_artifacts) if isinstance(existing_artifacts, dict) else {}
    artifacts.update(
        {
            "report": str(report_path),
            "statistical_analysis": str(stats_path),
            "answer_quality_plot": str(directory / "answer_quality.png"),
            "efficiency_plot": str(directory / "efficiency.png"),
            "per_question_outcomes_plot": str(
                directory / "per_question_outcomes.png"
            ),
        }
    )
    manifest["artifacts"] = artifacts
    _atomic_write_text(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )

    return {
        "experiment_id": manifest.get("experiment_id"),
        "report": str(report_path),
        "plots": {
            "answer_quality": str(directory / "answer_quality.png"),
            "efficiency": str(directory / "efficiency.png"),
            "per_question_outcomes": str(directory / "per_question_outcomes.png"),
        },
        "statistics": stats,
        "error_count": error_count,
    }
