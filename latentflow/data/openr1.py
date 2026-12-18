"""Loader for ``open-r1/OpenR1-Math-220k``."""

from __future__ import annotations

from typing import Any

from latentflow.data.base import ReasoningDataset


def _first_text(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "")


def split_think_tags(text: str) -> tuple[str, str]:
    """Split ``<think>...cot...</think>\\nanswer`` into ``(cot, answer)``."""
    stripped = text.strip()
    if stripped.startswith("<think>"):
        stripped = stripped[len("<think>") :]
    if "</think>" in stripped:
        cot, answer = stripped.split("</think>", 1)
        return cot.strip(), answer.strip()
    return stripped.strip(), ""


def extract(example: dict[str, Any]) -> tuple[str, str, str]:
    """Extract ``(question, cot, answer)`` from an OpenR1-Math-220k row."""
    question = str(example.get("problem", "") or "")
    cot, answer = split_think_tags(_first_text(example.get("generations", "")))
    return question, cot, answer


class OpenR1Dataset(ReasoningDataset):
    """``open-r1/OpenR1-Math-220k`` dataset adapter."""

    def __init__(
        self,
        name: str = "open-r1/OpenR1-Math-220k",
        *,
        config: str = "default",
        split: str = "train",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, config=config, split=split, **kwargs)

    def extract(self, example: dict[str, Any]) -> tuple[str, str, str]:
        return extract(example)
