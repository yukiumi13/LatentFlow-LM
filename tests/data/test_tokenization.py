"""Tests for tokenization helpers and dynamic-padding collators."""

from __future__ import annotations

import pytest

from latentflow.data.tokenization import (
    ChunkedTextCollator,
    PrefixBatchCollator,
    make_cot_tokenize_fn,
    make_prefix_tokenize_fn,
)


def _identity_extract(row: dict) -> tuple[str, str, str]:
    return row["q"], row["c"], row["a"]


def test_prefix_tokenize_suffix_fits_inside_max_question_tokens(synthetic_tokenizer) -> None:
    fn = make_prefix_tokenize_fn(
        synthetic_tokenizer,
        _identity_extract,
        max_question_tokens=5,
        max_cot_tokens=8,
        max_answer_tokens=4,
        column_names=["q", "c", "a"],
        chunk_size=4,
        question_suffix=[99],
        append_eos=True,
    )
    batch = {
        "q": ["w3 w4 w5 w6 w7 w8 w9", "w3 w4"],
        "c": ["w10 w11 w12 w13 w14", "w10 w11 w12 w13"],
        "a": ["w20 w21", "w20 w21 w22 w23 w24"],
    }
    out = fn(batch)
    # 4 raw tokens + 1 suffix = 5 (never 6).
    assert len(out["question_ids"][0]) == 5
    assert out["question_ids"][0][-1] == 99
    assert len(out["question_ids"][1]) == 3
    # Floor-aligned from 5 -> 4.
    assert len(out["cot_ids"][0]) == 4
    # EOS appended and truncated to max_answer_tokens.
    assert out["answer_ids"][0][-1] == synthetic_tokenizer.eos_token_id
    assert len(out["answer_ids"][1]) == 4

    # Batched equals per-row.
    single = [fn({k: [v[i]] for k, v in batch.items()}) for i in range(2)]
    for key in ("question_ids", "cot_ids", "answer_ids"):
        assert out[key] == [single[0][key][0], single[1][key][0]]

    with pytest.raises(ValueError, match="max_question_tokens"):
        make_prefix_tokenize_fn(
            synthetic_tokenizer,
            _identity_extract,
            max_question_tokens=1,
            max_cot_tokens=8,
            max_answer_tokens=4,
            column_names=["q", "c", "a"],
            question_suffix=[99],
        )


def test_prefix_tokenize_drop_long_and_floor_align(synthetic_tokenizer) -> None:
    batch = {
        "q": ["w3", "w3", "w3"],
        "c": ["w4 w5", "w4 w5 w6 w7", "w4 w5 w6 w7 w8 w9 w10 w11 w12"],
        "a": ["w20", "w20", "w20"],
    }
    strict_fn = make_prefix_tokenize_fn(
        synthetic_tokenizer,
        _identity_extract,
        max_question_tokens=4,
        max_cot_tokens=8,
        max_answer_tokens=4,
        column_names=["q", "c", "a"],
        chunk_size=4,
        cot_floor_align=True,
    )
    assert len(strict_fn(batch)["cot_ids"]) == 1

    keep_short_fn = make_prefix_tokenize_fn(
        synthetic_tokenizer,
        _identity_extract,
        max_question_tokens=4,
        max_cot_tokens=8,
        max_answer_tokens=4,
        column_names=["q", "c", "a"],
        chunk_size=4,
        cot_floor_align=False,
    )
    kept = keep_short_fn(batch)["cot_ids"]
    assert [len(x) for x in kept] == [2, 4]


def test_cot_tokenize_drops_short_and_overlong(synthetic_tokenizer) -> None:
    fn = make_cot_tokenize_fn(
        synthetic_tokenizer, _identity_extract, field_idx=1, max_text_tokens=8, chunk_size=4
    )
    out = fn(
        {
            "q": ["", "", "", ""],
            "c": [
                "w3 w4",  # < 4 -> drop
                "w3 w4 w5 w6 w7",  # 5 -> floor to 4
                "w3 w4 w5 w6 w7 w8 w9 w10",  # 8 -> keep 8
                "w3 w4 w5 w6 w7 w8 w9 w10 w11",  # 9 > 8 -> drop (not truncated!)
            ],
            "a": ["", "", "", ""],
        }
    )
    assert [len(x) for x in out["input_ids"]] == [4, 8]
    assert out["labels"] == out["input_ids"]


def test_collators_use_length_based_masking_when_pad_equals_eos() -> None:
    eos_id = 1
    prefix_col = PrefixBatchCollator(pad_token_id=eos_id, chunk_size=4)
    batch = prefix_col(
        [
            {"question_ids": [5, 6], "cot_ids": [10, eos_id], "answer_ids": [20, eos_id]},
            {"question_ids": [5], "cot_ids": [10, 11, 12, 13, 14], "answer_ids": [20]},
        ]
    )
    assert batch["cot_ids"].shape == (2, 8)
    # Real EOS at index 1 must NOT be masked to -100; trailing pad at index 2+ MUST be.
    assert batch["cot_labels"][0, :3].tolist() == [10, eos_id, -100]
    assert batch["answer_labels"][0].tolist() == [20, eos_id]
    assert batch["answer_labels"][1].tolist() == [20, -100]

    text_col = ChunkedTextCollator(pad_token_id=eos_id, pad_to_multiple_of=4)
    tbatch = text_col([{"input_ids": [10, eos_id]}, {"input_ids": [10, 11, 12, 13, 14]}])
    assert tbatch["input_ids"].shape == (2, 8)
    assert tbatch["labels"][0, :3].tolist() == [10, eos_id, -100]
