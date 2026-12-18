"""Tests for sequence layout and RoPE position-ID helpers."""

from __future__ import annotations

import pytest
import torch

from latentflow.vae.layout import (
    build_prefix_position_ids,
    build_prefixed_position_ids,
    compute_layout,
    decoder_register_positions,
    decoder_text_position,
    interleaved_register_positions,
    resolve_text_offset,
)


def test_interleaved_register_positions_divisible() -> None:
    assert interleaved_register_positions(8, 2, 2) == (3, 7, 11, 15)
    assert interleaved_register_positions(4, 4, 1) == (0, 1, 2, 3)


def test_interleaved_register_positions_non_divisible_c22r4() -> None:
    # Matches the Llama-3.1-8B c22r4 geometry: stride = 22 // 4 = 5.
    assert interleaved_register_positions(22, 4, 2) == (4, 9, 14, 19, 26, 31, 36, 41)


def test_interleaved_register_positions_rejects_cs_lt_nr() -> None:
    with pytest.raises(ValueError, match="chunk_size >= num_registers"):
        interleaved_register_positions(2, 4, 1)


def test_compute_layout_interleaved_and_unified() -> None:
    lay = compute_layout(4, 2, 2, "interleaved")
    assert lay.seq_len == 12
    assert lay.total_text == 8
    assert lay.total_registers == 4
    assert lay.enc_text_pos == (0, 1, 2, 3, 6, 7, 8, 9)
    assert lay.enc_reg_pos == (4, 5, 10, 11)
    assert lay.dec_reg_pos == (0, 1, 6, 7)
    assert lay.dec_text_pos == (2, 3, 4, 5, 8, 9, 10, 11)
    # Last register of each chunk predicts t_0; t_0..t_2 predict t_1..t_3.
    assert lay.dec_logit_pos == (1, 2, 3, 4, 7, 8, 9, 10)
    assert lay.enc_position_ids == (0, 1, 2, 3, 1, 3, 4, 5, 6, 7, 5, 7)
    assert lay.dec_position_ids == (1, 3, 0, 1, 2, 3, 5, 7, 4, 5, 6, 7)
    # Cached identity.
    assert compute_layout(4, 2, 2, "interleaved") is lay

    uni = compute_layout(4, 2, 2, "unified")
    assert uni.enc_position_ids is None
    assert uni.dec_position_ids is None
    assert decoder_register_positions(4, 2, 2, "unified") == (0, 1, 6, 7)
    assert decoder_text_position(1, 2, 4, 2, "unified") == 10
    assert decoder_text_position(1, 2, 4, 2, "interleaved") == 6


def test_prefix_position_ids_right_and_left_padded() -> None:
    right = torch.tensor([[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    pos_r, len_r = build_prefix_position_ids(right)
    assert pos_r.tolist() == [[0, 1, 2, 2, 2], [0, 0, 0, 0, 0]]
    assert len_r.tolist() == [3, 1]

    left = torch.tensor([[0, 0, 1, 1, 1]])
    pos_l, len_l = build_prefix_position_ids(left)
    assert pos_l.tolist() == [[0, 0, 0, 1, 2]]
    assert len_l.tolist() == [3]


def test_resolve_text_offset_and_overflow_guard() -> None:
    lens = torch.tensor([3, 5])
    assert torch.equal(resolve_text_offset(lens, 0), lens)
    assert resolve_text_offset(lens, 5, padded_prefix_len=5).tolist() == [5, 5]
    # Padded length exceeds offset, but every real prefix fits -> allowed.
    assert resolve_text_offset(lens, 5, padded_prefix_len=8).tolist() == [5, 5]
    # Real prefix exceeds offset -> fail loudly.
    with pytest.raises(ValueError, match="exceeds prefix_offset"):
        resolve_text_offset(lens, 4, padded_prefix_len=5)


def test_build_prefixed_position_ids() -> None:
    prefix_pos = torch.tensor([[0, 1, 1], [0, 1, 2]])
    offset = torch.tensor([10, 10])
    out = build_prefixed_position_ids(prefix_pos, offset, (0, 1, 1), seq_len=3)
    assert out.tolist() == [[0, 1, 1, 10, 11, 11], [0, 1, 2, 10, 11, 11]]

    out_uni = build_prefixed_position_ids(prefix_pos, torch.tensor([2, 3]), None, seq_len=3)
    assert out_uni.tolist() == [[0, 1, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]]
