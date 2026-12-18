"""Loader for preprocessed DART-Math-hard (``question`` / ``cot`` / ``answer``).

Expects a materialized dataset derived from ``hkust-nlp/dart-math-hard`` with
normalized ``question``, ``cot``, and ``answer`` string columns (where ``cot``
and ``answer`` hold the cleaned worked solution ending in a single canonical
``\\boxed{...}`` expression).
"""

from __future__ import annotations

from typing import Any

from latentflow.data.base import ReasoningDataset


def extract(example: dict[str, Any]) -> tuple[str, str, str]:
    """Extract ``(question, cot, answer)`` from a preprocessed DART-Math row."""
    question = str(example.get("question", "") or "")
    cot = str(example.get("cot", "") or "")
    answer = str(example.get("answer", "") or "")
    return question, cot, answer


class DartMathDataset(ReasoningDataset):
    """Preprocessed DART-Math-hard dataset adapter."""

    def __init__(
        self,
        name: str = "YukinoshitaYukino/dart-math-hard-boxed",
        *,
        config: str = "",
        split: str = "train",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, config=config, split=split, **kwargs)

    def extract(self, example: dict[str, Any]) -> tuple[str, str, str]:
        return extract(example)
