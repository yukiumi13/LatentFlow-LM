"""Tokenization and dynamic-padding collation for CR-VAE and downstream LMs."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from transformers import AutoTokenizer

from latentflow.vae.modeling import CausalRegisterVAE

logger = logging.getLogger(__name__)

ExtractFn = Callable[[dict[str, Any]], tuple[str, str, str]]


def prepare_vae_tokenizer(
    model_name: str,
    *,
    use_prefix: bool,
) -> tuple[Any, int, int | None]:
    """Load a tokenizer aligned with the CR-VAE encoder tower.

    Sets ``pad_token = eos_token`` when unset and, when ``use_prefix=True``,
    registers the ``<latent>`` boundary token.

    Returns:
        ``(tokenizer, pad_token_id, latent_start_id)`` where
        ``latent_start_id`` is ``None`` when ``use_prefix=False``.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = int(tokenizer.pad_token_id)

    latent_start_id: int | None = None
    if use_prefix:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [CausalRegisterVAE.LATENT_START]}
        )
        latent_start_id = int(tokenizer.convert_tokens_to_ids(CausalRegisterVAE.LATENT_START))
    return tokenizer, pad_token_id, latent_start_id


def make_cot_tokenize_fn(
    tokenizer: Any,
    extract_fn: ExtractFn,
    field_idx: int,
    max_text_tokens: int,
    chunk_size: int,
) -> Callable[[dict[str, list[Any]]], dict[str, list[list[int]]]]:
    """Build a batched tokenization function for unconditional (no-prefix) VAE.

    Extracts ``extract_fn(row)[field_idx]``, tokenizes, floor-aligns to a
    multiple of ``chunk_size``, and drops examples shorter than one chunk or
    longer than ``max_text_tokens``.

    Returns columns ``input_ids`` and ``labels`` (unpadded).
    """
    if field_idx not in (0, 1, 2):
        raise ValueError(f"field_idx must be 0, 1, or 2, got {field_idx}.")
    if chunk_size <= 0 or max_text_tokens <= 0:
        raise ValueError("chunk_size and max_text_tokens must be positive.")

    def tokenize_fn(examples: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        keys = list(examples.keys())
        n = len(examples[keys[0]])
        texts = [extract_fn({k: examples[k][i] for k in keys})[field_idx] for i in range(n)]
        tok = tokenizer(
            texts,
            truncation=True,
            max_length=max_text_tokens + 1,
            padding=False,
            return_attention_mask=False,
        )
        all_ids: list[list[int]] = []
        all_labels: list[list[int]] = []
        for ids in tok["input_ids"]:
            if len(ids) > max_text_tokens:
                continue
            n_tok = (len(ids) // chunk_size) * chunk_size
            if n_tok == 0:
                continue
            aligned = ids[:n_tok]
            all_ids.append(aligned)
            all_labels.append(aligned[:])
        return {"input_ids": all_ids, "labels": all_labels}

    return tokenize_fn


def make_prefix_tokenize_fn(
    tokenizer: Any,
    extract_fn: ExtractFn,
    *,
    max_question_tokens: int,
    max_cot_tokens: int,
    max_answer_tokens: int,
    column_names: Sequence[str],
    chunk_size: int = 1,
    question_suffix: Sequence[int] | None = None,
    append_eos: bool = False,
    wrap_think_tags: bool = False,
    cot_required: bool = True,
    cot_floor_align: bool = True,
) -> Callable[[dict[str, list[Any]]], dict[str, list[list[int]]]]:
    """Build a batched tokenization function for ``(question, cot, answer)`` rows.

    Returns variable-length token ID lists (no global padding); pair with
    :class:`PrefixBatchCollator` for dynamic per-batch padding.

    Args:
        tokenizer: Hugging Face tokenizer (fast backend recommended).
        extract_fn: Maps a raw row dict to ``(question, cot, answer)`` strings.
        max_question_tokens: Maximum total length of ``question_ids``,
            *including* ``question_suffix`` so ``len(question_ids) <=
            max_question_tokens`` holds strictly (preventing RoPE overlap when
            ``prefix_offset == max_question_tokens``).
        max_cot_tokens: Maximum CoT length; longer rows are dropped rather than
            truncated to avoid partial reasoning traces.
        max_answer_tokens: Maximum answer length (tail-truncated).
        column_names: Column names present in the input Hugging Face dataset.
        chunk_size: Chunk alignment unit for ``cot_ids``.
        question_suffix: Optional token IDs appended to every ``question_ids``
            (e.g. ``[latent_start_id]``).
        append_eos: If True, append ``tokenizer.eos_token_id`` to
            ``answer_ids`` before truncating to ``max_answer_tokens``.
        wrap_think_tags: If True, idempotently wrap ``cot`` in
            ``<think>\\n...\\n</think>\\n\\n`` (for text SFT; leave False for
            CR-VAE, which encodes raw CoT).
        cot_required: If True, drop rows whose aligned ``cot_ids`` is empty.
        cot_floor_align: If True, truncate ``cot_ids`` down to a multiple of
            ``chunk_size``. If False, keep natural lengths so short sequences
            below ``chunk_size`` stay trainable (the collator ceil-pads and
            masks padding out of the loss).
    """
    suffix = list(question_suffix) if question_suffix else []
    if max_question_tokens <= len(suffix):
        raise ValueError(
            f"max_question_tokens ({max_question_tokens}) must exceed "
            f"len(question_suffix) ({len(suffix)})."
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    raw_max_q = max_question_tokens - len(suffix)
    eos_id = tokenizer.eos_token_id if append_eos else None
    cols = list(column_names)
    warned_already_tagged = False

    def tokenize_fn(examples: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        nonlocal warned_already_tagged
        n = len(examples[cols[0]])
        q_texts: list[str] = []
        cot_texts: list[str] = []
        a_texts: list[str] = []
        n_already_tagged = 0

        for i in range(n):
            row = {col: examples[col][i] for col in cols}
            q_text, cot_text, a_text = extract_fn(row)
            if wrap_think_tags:
                if cot_text.lstrip().startswith("<think>"):
                    n_already_tagged += 1
                else:
                    cot_text = f"<think>\n{cot_text}\n</think>\n\n"
            q_texts.append(q_text)
            cot_texts.append(cot_text)
            a_texts.append(a_text)

        if wrap_think_tags and n_already_tagged > 0 and not warned_already_tagged:
            logger.warning(
                "wrap_think_tags=True, but %d/%d examples already begin with <think>; "
                "skipping duplicate wrap (further warnings suppressed).",
                n_already_tagged,
                n,
            )
            warned_already_tagged = True

        q_batch = tokenizer(
            q_texts, truncation=True, max_length=raw_max_q, add_special_tokens=False
        )["input_ids"]
        cot_batch = tokenizer(cot_texts, add_special_tokens=False)["input_ids"]
        a_batch = tokenizer(a_texts, add_special_tokens=False)["input_ids"]

        q_out: list[list[int]] = []
        cot_out: list[list[int]] = []
        a_out: list[list[int]] = []
        for q_ids, cot_ids, a_ids_raw in zip(q_batch, cot_batch, a_batch, strict=True):
            if len(cot_ids) > max_cot_tokens:
                continue
            if cot_floor_align:
                cot_ids = cot_ids[: (len(cot_ids) // chunk_size) * chunk_size]
            if not cot_ids and cot_required:
                continue

            if suffix:
                q_ids = q_ids + suffix
            a_ids = (
                (a_ids_raw + [eos_id])[:max_answer_tokens]
                if eos_id is not None
                else a_ids_raw[:max_answer_tokens]
            )

            q_out.append(q_ids)
            cot_out.append(cot_ids)
            a_out.append(a_ids)

        return {"question_ids": q_out, "cot_ids": cot_out, "answer_ids": a_out}

    return tokenize_fn


def _ceil_multiple(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _pad_1d(seqs: Sequence[Sequence[int]], length: int, pad_id: int) -> tuple[Tensor, Tensor]:
    ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.long)
    for i, seq in enumerate(seqs):
        n = len(seq)
        if n > 0:
            ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            mask[i, :n] = 1
    return ids, mask


class ChunkedTextCollator:
    """Dynamic right-padding collator for unconditional ``input_ids`` batches.

    Pads to a multiple of ``pad_to_multiple_of`` and builds length-based
    ``labels`` with ``-100`` at padding positions (so a naturally occurring
    EOS token is preserved even when ``pad_token_id == eos_token_id``).
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 1) -> None:
        if pad_to_multiple_of <= 0:
            raise ValueError(f"pad_to_multiple_of must be positive, got {pad_to_multiple_of}.")
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Tensor]:
        seqs = [row["input_ids"] for row in batch]
        max_len = _ceil_multiple(max(len(s) for s in seqs), self.pad_to_multiple_of)
        input_ids, attention_mask = _pad_1d(seqs, max_len, self.pad_token_id)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class PrefixBatchCollator:
    """Dynamic right-padding collator for ``(question, cot, answer)`` batches.

    ``cot_ids`` is padded to the next multiple of ``chunk_size``. Label masks
    are length-based (not value-based) so ``pad_token_id == eos_token_id``
    never masks a legitimate EOS token.
    """

    def __init__(self, pad_token_id: int, chunk_size: int = 1) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        self.pad_token_id = pad_token_id
        self.chunk_size = chunk_size

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Tensor]:
        q_list = [row["question_ids"] for row in batch]
        c_list = [row["cot_ids"] for row in batch]
        a_list = [row["answer_ids"] for row in batch]

        max_q = max(len(q) for q in q_list)
        max_c = _ceil_multiple(max(len(c) for c in c_list), self.chunk_size)
        max_a = max(len(a) for a in a_list)

        question_ids, question_mask = _pad_1d(q_list, max_q, self.pad_token_id)
        cot_ids, cot_mask = _pad_1d(c_list, max_c, self.pad_token_id)
        answer_ids, answer_mask = _pad_1d(a_list, max_a, self.pad_token_id)

        cot_labels = cot_ids.clone()
        cot_labels[cot_mask == 0] = -100
        answer_labels = answer_ids.clone()
        answer_labels[answer_mask == 0] = -100

        return {
            "question_ids": question_ids,
            "question_mask": question_mask,
            "cot_ids": cot_ids,
            "cot_mask": cot_mask,
            "cot_labels": cot_labels,
            "answer_ids": answer_ids,
            "answer_mask": answer_mask,
            "answer_labels": answer_labels,
        }
