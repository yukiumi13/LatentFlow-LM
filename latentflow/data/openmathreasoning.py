"""Loader for ``nvidia/OpenMathReasoning`` (``cot`` split)."""

from __future__ import annotations

from typing import Any

from latentflow.data.base import ReasoningDataset
from latentflow.data.openr1 import split_think_tags


def extract(example: dict[str, Any]) -> tuple[str, str, str]:
    """Extract ``(question, cot, answer)`` from an OpenMathReasoning row.

    Falls back to ``expected_answer`` when no text follows ``</think>``.
    """
    question = str(example.get("problem", "") or "")
    solution = str(example.get("generated_solution", "") or "")
    cot, answer = split_think_tags(solution)
    if not answer:
        answer = str(example.get("expected_answer", "") or "")
    return question, cot, answer


class OpenMathReasoningDataset(ReasoningDataset):
    """``nvidia/OpenMathReasoning`` dataset adapter."""

    def __init__(
        self,
        name: str = "nvidia/OpenMathReasoning",
        *,
        config: str = "",
        split: str = "cot",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, config=config, split=split, **kwargs)

    def extract(self, example: dict[str, Any]) -> tuple[str, str, str]:
        return extract(example)
