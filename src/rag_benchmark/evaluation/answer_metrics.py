"""HotpotQA-compatible answer evaluation metrics (Milestone 14 Contract).

Authoritative contract: AGENTS.md Section 6 (M14) and Section 3.4.
Implements exact match (EM), token precision, recall, and F1 with official
HotpotQA text normalization (lowercasing, punctuation removal, article stripping).
"""

from __future__ import annotations

import collections
import re
import string


def normalize_answer(s: str) -> str:
    """Normalize answer text using official HotpotQA evaluation rules.

    Lowercases, removes punctuation, removes articles ('a', 'an', 'the'),
    and collapses whitespace.
    """

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Compute binary Exact Match (EM) score (1.0 or 0.0)."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Compute token-level precision, recall, and F1 score.

    Returns:
        tuple of (f1, precision, recall) as floats in [0.0, 1.0].
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        # If either is empty, F1 is 1.0 only if both are empty
        exact = float(prediction_tokens == ground_truth_tokens)
        return exact, exact, exact

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return f1, precision, recall
