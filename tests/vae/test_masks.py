"""Tests for vectorized decoder masks against explicit loop-based oracles."""

from __future__ import annotations

import pytest
import torch

from latentflow.vae.masks import (
    build_decoder_bool_mask,
    build_decoder_mask,
    build_prefix_decoder_mask,
    make_decoder_mask_mod,
)


def _oracle_interleaved_mask(cs: int, nr: int, nc: int, mode: str) -> torch.Tensor:
    """Deliberately simple nested-loop reference implementation."""
    block = nr + cs
    s = nc * block
    allow = torch.zeros((s, s), dtype=torch.bool)
    if mode == "unmasked":
        for q in range(s):
            for kv in range(q + 1):
                allow[q, kv] = True
        return allow

    for i in range(nc):
        reg_i = i * block
        txt_i = reg_i + nr
        j_range = range(i + 1) if mode == "causal" else (i,)
        for j in j_range:
            reg_j = j * block
            for ri in range(nr):
                for rj in range(nr):
                    if j * nr + rj <= i * nr + ri:
                        allow[reg_i + ri, reg_j + rj] = True
            allow[txt_i : txt_i + cs, reg_j : reg_j + nr] = True
        for t in range(cs):
            allow[txt_i + t, txt_i : txt_i + t + 1] = True
    return allow


def _oracle_prefix_mask(
    prefix_mask: torch.Tensor, cs: int, nr: int, nc: int, mode: str
) -> torch.Tensor:
    bsz, p = prefix_mask.shape
    inter = _oracle_interleaved_mask(cs, nr, nc, mode)
    s = inter.size(0)
    out = torch.full((bsz, 1, p + s, p + s), float("-inf"))
    for b in range(bsz):
        for q in range(p):
            if not prefix_mask[b, q]:
                continue
            for kv in range(q + 1):
                if prefix_mask[b, kv]:
                    out[b, 0, q, kv] = 0.0
        for kv in range(p):
            if prefix_mask[b, kv]:
                out[b, 0, p:, kv] = 0.0
        out[b, 0, p:, p:] = torch.where(inter, 0.0, float("-inf"))
    return out


@pytest.mark.parametrize("mode", ["causal", "local", "unmasked"])
@pytest.mark.parametrize(("cs", "nr", "nc"), [(4, 2, 3), (1, 1, 4), (5, 3, 2), (22, 4, 2)])
def test_unprefixed_mask_matches_oracle(mode: str, cs: int, nr: int, nc: int) -> None:
    expected = _oracle_interleaved_mask(cs, nr, nc, mode)
    got_bool = build_decoder_bool_mask(cs, nr, nc, mode)
    assert torch.equal(got_bool, expected)

    got_add = build_decoder_mask(cs, nr, nc, mode, dtype=torch.bfloat16)
    assert got_add.shape == (1, 1, expected.size(0), expected.size(1))
    assert got_add.dtype == torch.bfloat16
    assert torch.equal(got_add[0, 0] == 0, expected)
    assert torch.equal(torch.isneginf(got_add[0, 0]), ~expected)


@pytest.mark.parametrize("mode", ["causal", "local", "unmasked"])
def test_prefix_mask_matches_oracle_right_and_left_pad(mode: str) -> None:
    prefix_mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],  # right-padded
            [0, 0, 1, 1, 1],  # left-padded
            [1, 1, 1, 1, 1],  # full
        ]
    )
    expected = _oracle_prefix_mask(prefix_mask, cs=4, nr=2, nc=3, mode=mode)
    got = build_prefix_decoder_mask(
        prefix_mask, chunk_size=4, num_registers=2, num_chunks=3, mask_mode=mode
    )
    assert torch.equal(got, expected)


def test_mask_mod_scalar_and_invalid_mode() -> None:
    mod = make_decoder_mask_mod(4, 2, "causal")
    # Reg 0 of chunk 1 (idx 6) sees reg 1 of chunk 0 (idx 1), not text 0 of chunk 0 (idx 2).
    assert bool(mod(0, 0, torch.tensor(6), torch.tensor(1))) is True
    assert bool(mod(0, 0, torch.tensor(6), torch.tensor(2))) is False
    # Text 0 of chunk 1 (idx 8) cannot see text 0 of chunk 0 (idx 2).
    assert bool(mod(0, 0, torch.tensor(8), torch.tensor(2))) is False

    with pytest.raises(ValueError, match="mask_mode"):
        make_decoder_mask_mod(4, 2, "invalid")
