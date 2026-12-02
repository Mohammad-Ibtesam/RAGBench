"""Evaluation metrics, statistical analysis, plots, and saved-run reports."""

from rag_benchmark.evaluation.answer_metrics import (
    exact_match_score,
    f1_score,
    normalize_answer,
)
from rag_benchmark.evaluation.comparison import (
    compare_paired_runs,
    extract_retrieved_passage_ids,
)
from rag_benchmark.evaluation.efficiency_metrics import (
    calculate_efficiency_metrics,
)
from rag_benchmark.evaluation.plots import (
    generate_answer_quality_plot,
    generate_efficiency_plot,
    generate_per_question_outcomes_plot,
)
from rag_benchmark.evaluation.report import (
    evaluate_saved_experiment,
    find_experiment_directory,
)
from rag_benchmark.evaluation.retrieval_metrics import (
    supporting_fact_metrics,
)
from rag_benchmark.evaluation.statistics import (
    mcnemar_test,
    paired_bootstrap_ci,
)

__all__ = [
    "normalize_answer",
    "exact_match_score",
    "f1_score",
    "supporting_fact_metrics",
    "calculate_efficiency_metrics",
    "paired_bootstrap_ci",
    "mcnemar_test",
    "compare_paired_runs",
    "extract_retrieved_passage_ids",
    "generate_answer_quality_plot",
    "generate_efficiency_plot",
    "generate_per_question_outcomes_plot",
    "evaluate_saved_experiment",
    "find_experiment_directory",
]
