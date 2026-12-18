"""Base dataset abstraction and deterministic cache fingerprinting."""

from __future__ import annotations

import hashlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from latentflow.data.tokenization import PrefixBatchCollator, make_prefix_tokenize_fn


def stable_fingerprint(*parts: Any) -> str:
    """Return a deterministic 16-hex-char SHA-256 fingerprint over ``parts``."""
    payload = "::".join(str(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def source_hash(fn: Callable[..., Any]) -> str:
    """Return source text of ``fn`` for cache invalidation (with stable fallback)."""
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        return f"<no-source:{getattr(fn, '__qualname__', repr(fn))}>"


def split_train_val(
    dataset: Any,
    val_size: int,
    *,
    max_val_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[Any, Any]:
    """Split a Hugging Face ``Dataset`` into ``(train, val)`` deterministically.

    Caps the validation set at ``int(len(dataset) * max_val_fraction)`` (at
    least 1 row when ``val_size > 0`` and ``len(dataset) >= 2``).
    """
    n = len(dataset)
    if n < 2 or val_size <= 0:
        raise ValueError(
            f"Cannot create a non-empty train/val split from {n} rows with val_size={val_size}."
        )
    num_val = min(val_size, max(1, int(n * max_val_fraction)))
    split = dataset.train_test_split(test_size=num_val, seed=seed)
    return split["train"], split["test"]


class ReasoningDataset(ABC):
    """Abstract dataset source yielding ``(question, cot, answer)`` string triples."""

    cot_floor_align: bool = True

    def __init__(
        self,
        name: str,
        *,
        config: str = "",
        split: str = "train",
        max_question_tokens: int = 256,
        max_answer_tokens: int = 256,
        val_size: int = 2000,
        num_proc: int = 8,
        append_eos: bool = False,
        cot_required: bool = True,
        cot_floor_align: bool = True,
    ) -> None:
        self.name = name
        self.config = config
        self.split = split
        self.max_question_tokens = max_question_tokens
        self.max_answer_tokens = max_answer_tokens
        self.val_size = val_size
        self.num_proc = num_proc
        self.append_eos = append_eos
        self.cot_required = cot_required
        self.cot_floor_align = cot_floor_align

    @abstractmethod
    def extract(self, example: dict[str, Any]) -> tuple[str, str, str]:
        """Extract ``(question, cot, answer)`` strings from one raw row."""

    def load_raw(self) -> Any:
        """Load the raw Hugging Face dataset split."""
        from datasets import load_dataset

        if self.config:
            return load_dataset(self.name, self.config, split=self.split)
        return load_dataset(self.name, split=self.split)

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
        """Load, tokenize (with stable cache fingerprinting), and split.

        Returns:
            ``(train_dataset, val_dataset, collator, raw_row_count)``.
        """
        raw = self.load_raw()
        tokenize_fn = make_prefix_tokenize_fn(
            tokenizer,
            self.extract,
            max_question_tokens=self.max_question_tokens,
            max_cot_tokens=max_cot_tokens,
            max_answer_tokens=self.max_answer_tokens,
            column_names=raw.column_names,
            chunk_size=chunk_size,
            question_suffix=question_suffix,
            append_eos=self.append_eos,
            wrap_think_tags=wrap_think_tags,
            cot_required=self.cot_required,
            cot_floor_align=self.cot_floor_align,
        )
        tok_name = getattr(tokenizer, "name_or_path", str(tokenizer))
        fingerprint = stable_fingerprint(
            "latentflow_tok_v1",
            self.name,
            self.split,
            self.config,
            self.max_question_tokens,
            max_cot_tokens,
            self.max_answer_tokens,
            chunk_size,
            tuple(question_suffix or ()),
            tok_name,
            f"{type(self).__module__}.{type(self).__name__}",
            self.append_eos,
            wrap_think_tags,
            self.cot_required,
            self.cot_floor_align,
            source_hash(self.extract),
            source_hash(make_prefix_tokenize_fn),
        )
        tokenized = raw.map(
            tokenize_fn,
            batched=True,
            num_proc=self.num_proc,
            remove_columns=raw.column_names,
            desc=f"Tokenizing {self.name}",
            new_fingerprint=fingerprint,
        )
        train_ds, val_ds = split_train_val(tokenized, self.val_size)
        return train_ds, val_ds, PrefixBatchCollator(pad_token_id, chunk_size), len(raw)
