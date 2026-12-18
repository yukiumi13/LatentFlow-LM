"""Tests for dataset adapters, registry, and CombinedDataset (offline)."""

from __future__ import annotations

import pytest
from datasets import Dataset

from latentflow.data import (
    DATASET_REGISTRY,
    CombinedDataset,
    DartMathDataset,
    OpenMathReasoningDataset,
    OpenR1Dataset,
    ReasoningDataset,
    build_dataset,
    register_dataset,
    split_train_val,
    stable_fingerprint,
)


class _DummyDataset(ReasoningDataset):
    def __init__(self, rows: list[dict], **kwargs) -> None:
        super().__init__(name=kwargs.pop("name", "dummy"), **kwargs)
        self._rows = rows

    def load_raw(self) -> Dataset:
        return Dataset.from_list(self._rows)

    def extract(self, example: dict) -> tuple[str, str, str]:
        return example["q"], example["c"], example["a"]


def test_extractors() -> None:
    r1 = OpenR1Dataset()
    assert r1.extract({"problem": "1+1?", "generations": ["<think>\nadd\n</think>\n\n2"]}) == (
        "1+1?",
        "add",
        "2",
    )
    assert r1.extract({"problem": "q", "generations": ["<think>no close"]}) == (
        "q",
        "no close",
        "",
    )

    omr = OpenMathReasoningDataset()
    assert omr.extract(
        {"problem": "q", "generated_solution": "<think>step</think>", "expected_answer": "42"}
    ) == ("q", "step", "42")

    dart = DartMathDataset()
    assert dart.extract({"question": "q", "cot": "sol", "answer": "sol"}) == ("q", "sol", "sol")


def test_combined_dataset_validation_and_prepare(synthetic_tokenizer) -> None:
    rows_a = [{"q": "w3 w4", "c": "w5 w6 w7 w8", "a": "w9"} for _ in range(10)]
    rows_b = [{"q": "w10", "c": "w11 w12 w13 w14", "a": "w15"} for _ in range(10)]
    sub_a = _DummyDataset(rows_a, name="a", max_question_tokens=8, max_answer_tokens=4, num_proc=1)
    sub_b = _DummyDataset(rows_b, name="b", max_question_tokens=8, max_answer_tokens=4, num_proc=1)

    comb = CombinedDataset([sub_a, sub_b], val_size=2, num_proc=1)
    raw = comb.load_raw()
    assert len(raw) == 20
    assert comb.extract(raw[0]) == ("w3 w4", "w5 w6 w7 w8", "w9")

    train_ds, val_ds, _, total_raw = comb.prepare(
        synthetic_tokenizer, pad_token_id=0, max_cot_tokens=8, chunk_size=4
    )
    assert total_raw == 20
    assert len(train_ds) + len(val_ds) == 20
    assert len(val_ds) == 1  # capped at 5% of 20 = 1

    bad = _DummyDataset(rows_b, name="bad", max_question_tokens=16, max_answer_tokens=4)
    with pytest.raises(ValueError, match="max_question_tokens"):
        CombinedDataset([sub_a, bad])
    with pytest.raises(ValueError, match="at least one"):
        CombinedDataset([])


def test_registry_and_build_dataset() -> None:
    ds = build_dataset(
        {
            "kind": "combined",
            "name": "mix",
            "sub_datasets": [
                {"kind": "openr1", "name": "open-r1/OpenR1-Math-220k", "config": "all"},
                {"kind": "openmathreasoning", "name": "nvidia/OpenMathReasoning", "split": "cot"},
            ],
        }
    )
    assert isinstance(ds, CombinedDataset) and len(ds.sub_datasets) == 2

    with pytest.raises(ValueError, match="Unknown dataset kind"):
        build_dataset({"kind": "nonexistent"})
    with pytest.raises(ValueError, match="reserved"):
        register_dataset("combined", OpenR1Dataset)

    register_dataset("_test_custom", OpenR1Dataset)
    try:
        assert isinstance(build_dataset({"kind": "_test_custom"}), OpenR1Dataset)
    finally:
        DATASET_REGISTRY.pop("_test_custom", None)


def test_fingerprint_and_split_guard() -> None:
    assert stable_fingerprint("a", 1) == stable_fingerprint("a", 1)
    assert stable_fingerprint("a", 1) != stable_fingerprint("a", 2)
    with pytest.raises(ValueError):
        split_train_val(Dataset.from_list([{"x": 1}]), val_size=1)
