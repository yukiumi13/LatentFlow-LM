"""Concatenation wrapper over multiple :class:`ReasoningDataset` sources."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from latentflow.data.base import (
    ReasoningDataset,
    source_hash,
    split_train_val,
    stable_fingerprint,
)
from latentflow.data.tokenization import PrefixBatchCollator, make_prefix_tokenize_fn

logger = logging.getLogger(__name__)


class CombinedDataset(ReasoningDataset):
    """Combine multiple :class:`ReasoningDataset` instances into one corpus.

    Each sub-dataset keeps its own :meth:`extract` implementation. Shared
    tokenization settings (``max_question_tokens``, ``max_answer_tokens``, and
    ``cot_floor_align``) must agree across all sub-datasets to prevent silent
    mismatches when tokenizing unified rows.
    """

    def __init__(
        self,
        sub_datasets: Sequence[ReasoningDataset],
        *,
        name: str = "combined",
        val_size: int = 2000,
        num_proc: int = 8,
    ) -> None:
        if not sub_datasets:
            raise ValueError("CombinedDataset requires at least one sub-dataset.")
        first = sub_datasets[0]
        for i, sub in enumerate(sub_datasets[1:], start=1):
            if sub.max_question_tokens != first.max_question_tokens:
                raise ValueError(
                    f"sub_datasets[{i}].max_question_tokens={sub.max_question_tokens} "
                    f"differs from sub_datasets[0]={first.max_question_tokens}."
                )
            if sub.max_answer_tokens != first.max_answer_tokens:
                raise ValueError(
                    f"sub_datasets[{i}].max_answer_tokens={sub.max_answer_tokens} "
                    f"differs from sub_datasets[0]={first.max_answer_tokens}."
                )
            if sub.cot_floor_align != first.cot_floor_align:
                raise ValueError(
                    f"sub_datasets[{i}].cot_floor_align={sub.cot_floor_align} "
                    f"differs from sub_datasets[0]={first.cot_floor_align}."
                )

        super().__init__(
            name=name,
            max_question_tokens=first.max_question_tokens,
            max_answer_tokens=first.max_answer_tokens,
            val_size=val_size,
            num_proc=num_proc,
            cot_floor_align=first.cot_floor_align,
        )
        self.sub_datasets = list(sub_datasets)

    def load_raw(self) -> Any:
        """Materialize each sub-dataset into ``{question, cot, answer}`` and concatenate."""
        from datasets import concatenate_datasets

        parts = []
        for i, sub in enumerate(self.sub_datasets):
            logger.info("Materializing sub[%d]: %s (split=%s)", i, sub.name, sub.split)
            raw = sub.load_raw()
            sub_extract = sub.extract

            def _unify(ex: dict[str, Any], _fn: Any = sub_extract) -> dict[str, str]:
                q, cot, a = _fn(ex)
                return {"question": q, "cot": cot, "answer": a}

            fp = stable_fingerprint(
                "latentflow_unify_v1",
                sub.name,
                sub.split,
                sub.config,
                f"{type(sub).__module__}.{type(sub).__name__}",
                source_hash(sub.extract),
            )
            unified = raw.map(
                _unify,
                remove_columns=raw.column_names,
                num_proc=self.num_proc,
                desc=f"Materializing {sub.name}",
                new_fingerprint=fp,
            )
            parts.append(unified)

        combined = concatenate_datasets(parts)
        logger.info("Combined dataset total: %s rows.", f"{len(combined):,}")
        return combined

    def extract(self, example: dict[str, Any]) -> tuple[str, str, str]:
        """Pass-through extractor for unified rows returned by :meth:`load_raw`."""
        return example["question"], example["cot"], example["answer"]

    def prepare(
        self,
        tokenizer: Any,
        pad_token_id: int,
        max_cot_tokens: int,
        *,
        chunk_size: int = 1,
        question_suffix: list[int] | None = None,
        wrap_think_tags: bool = False,
    ) -> tuple[Any, Any, PrefixBatchCollator, int]:
        """Tokenize each sub-dataset independently, concatenate, and split."""
        from datasets import concatenate_datasets

        tok_name = getattr(tokenizer, "name_or_path", str(tokenizer))
        parts = []
        total_raw = 0
        for i, sub in enumerate(self.sub_datasets):
            raw = sub.load_raw()
            total_raw += len(raw)
            tokenize_fn = make_prefix_tokenize_fn(
                tokenizer,
                sub.extract,
                max_question_tokens=sub.max_question_tokens,
                max_cot_tokens=max_cot_tokens,
                max_answer_tokens=sub.max_answer_tokens,
                column_names=raw.column_names,
                chunk_size=chunk_size,
                question_suffix=question_suffix,
                append_eos=sub.append_eos,
                wrap_think_tags=wrap_think_tags,
                cot_required=sub.cot_required,
                cot_floor_align=sub.cot_floor_align,
            )
            fp = stable_fingerprint(
                "latentflow_tok_v1",
                sub.name,
                sub.split,
                sub.config,
                sub.max_question_tokens,
                max_cot_tokens,
                sub.max_answer_tokens,
                chunk_size,
                tuple(question_suffix or ()),
                tok_name,
                f"{type(sub).__module__}.{type(sub).__name__}",
                sub.append_eos,
                wrap_think_tags,
                sub.cot_required,
                sub.cot_floor_align,
                source_hash(sub.extract),
                source_hash(make_prefix_tokenize_fn),
            )
            tokenized = raw.map(
                tokenize_fn,
                batched=True,
                num_proc=self.num_proc,
                remove_columns=raw.column_names,
                desc=f"Tokenizing sub[{i}] {sub.name}",
                new_fingerprint=fp,
            )
            logger.info(
                "sub[%d] %s: %s raw -> %s tokenized.",
                i,
                sub.name,
                f"{len(raw):,}",
                f"{len(tokenized):,}",
            )
            parts.append(tokenized)

        combined = concatenate_datasets(parts)
        train_ds, val_ds = split_train_val(combined, self.val_size)
        return train_ds, val_ds, PrefixBatchCollator(pad_token_id, chunk_size), total_raw
