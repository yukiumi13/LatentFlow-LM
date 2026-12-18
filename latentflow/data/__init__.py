"""Dataset adapters, registry, tokenization, and collators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from latentflow.data.base import ReasoningDataset, split_train_val, stable_fingerprint
from latentflow.data.combined import CombinedDataset
from latentflow.data.dartmath import DartMathDataset
from latentflow.data.openmathreasoning import OpenMathReasoningDataset
from latentflow.data.openr1 import OpenR1Dataset, split_think_tags
from latentflow.data.tokenization import (
    ChunkedTextCollator,
    PrefixBatchCollator,
    make_cot_tokenize_fn,
    make_prefix_tokenize_fn,
    prepare_vae_tokenizer,
)

DATASET_REGISTRY: dict[str, type[ReasoningDataset]] = {
    "openr1": OpenR1Dataset,
    "openmathreasoning": OpenMathReasoningDataset,
    "dartmath": DartMathDataset,
}

_COMMON_DATASET_KEYS = (
    "name",
    "config",
    "split",
    "max_question_tokens",
    "max_answer_tokens",
    "val_size",
    "num_proc",
    "append_eos",
    "cot_required",
    "cot_floor_align",
)


def register_dataset(kind: str, cls: type[ReasoningDataset]) -> None:
    """Register a custom :class:`ReasoningDataset` subclass under ``kind``."""
    if not issubclass(cls, ReasoningDataset):
        raise TypeError(f"{cls!r} must subclass ReasoningDataset.")
    if kind == "combined":
        raise ValueError("'combined' is reserved for CombinedDataset.")
    DATASET_REGISTRY[kind] = cls


def build_dataset(spec: Mapping[str, Any]) -> ReasoningDataset:
    """Instantiate a :class:`ReasoningDataset` from a plain config mapping.

    Uses an explicit registry (``spec["kind"]``) rather than arbitrary Python
    import paths, so configs remain safe and decoupled from module layout.
    """
    kind = spec.get("kind")
    if not kind:
        raise ValueError("Dataset config must specify a non-empty 'kind'.")

    if kind == "combined":
        raw_subs = spec.get("sub_datasets")
        if not raw_subs:
            raise ValueError("Dataset kind='combined' requires a non-empty 'sub_datasets' list.")
        subs = [build_dataset(sub) for sub in raw_subs]
        return CombinedDataset(
            subs,
            name=str(spec.get("name", "combined")),
            val_size=int(spec.get("val_size", 2000)),
            num_proc=int(spec.get("num_proc", 8)),
        )

    if kind not in DATASET_REGISTRY:
        available = sorted([*DATASET_REGISTRY, "combined"])
        raise ValueError(f"Unknown dataset kind {kind!r}. Available: {available}.")

    cls = DATASET_REGISTRY[kind]
    kwargs = {k: spec[k] for k in _COMMON_DATASET_KEYS if k in spec and spec[k] is not None}
    return cls(**kwargs)


__all__ = [
    "DATASET_REGISTRY",
    "ChunkedTextCollator",
    "CombinedDataset",
    "DartMathDataset",
    "OpenMathReasoningDataset",
    "OpenR1Dataset",
    "PrefixBatchCollator",
    "ReasoningDataset",
    "build_dataset",
    "make_cot_tokenize_fn",
    "make_prefix_tokenize_fn",
    "prepare_vae_tokenizer",
    "register_dataset",
    "split_think_tags",
    "split_train_val",
    "stable_fingerprint",
]
