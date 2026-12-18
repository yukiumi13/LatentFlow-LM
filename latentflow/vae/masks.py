"""Vectorized decoder attention masks for CR-VAE.

All dense masks and ``flex_attention`` ``mask_mod`` callables are derived from
the same boolean predicates over the decoder layout
``[reg_0 | text_0 | reg_1 | text_1 | ...]`` (optionally preceded by a padded
prefix ``[prefix | interleaved]``):

- ``"causal"`` (default CR-VAE):
    - Reg -> Reg: causal across all chunks (by global register index).
    - Text -> Reg: text in chunk ``i`` attends to registers in chunks ``0..i``.
    - Text -> Text: causal within the same chunk only (blocks cross-chunk
      ground-truth leakage past the latent bottleneck).
    - Reg -> Text: blocked.
- ``"local"`` (chunk-isolated ablation):
    - Same as ``"causal"``, except Reg -> Reg and Text -> Reg are restricted to
      the query's own chunk.
- ``"unmasked"`` (standard causal ablation):
    - Every position attends causally to all earlier positions (``q >= kv``).

When a prefix is present, valid prefix tokens attend causally to earlier valid
prefix tokens, all interleaved positions attend to all valid prefix tokens, and
prefix padding positions are masked out as both query and key/value.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from latentflow.vae.config import VALID_MASK_MODES

MaskMod = Callable[[Any, Any, Any, Any], Any]


def make_decoder_mask_mod(
    chunk_size: int,
    num_registers: int,
    mask_mode: str = "causal",
) -> MaskMod:
    """Return a ``mask_mod(b, h, q, kv) -> bool`` predicate for the decoder.

    Compatible with both ``torch.nn.attention.flex_attention.create_block_mask``
    and direct vectorized tensor evaluation.
    """
    if mask_mode not in VALID_MASK_MODES:
        raise ValueError(f"mask_mode must be one of {VALID_MASK_MODES}, got {mask_mode!r}.")

    block = num_registers + chunk_size

    if mask_mode == "unmasked":

        def unmasked_mod(_b: Any, _h: Any, q: Any, kv: Any) -> Any:
            return q >= kv

        return unmasked_mod

    if mask_mode == "local":

        def local_mod(_b: Any, _h: Any, q: Any, kv: Any) -> Any:
            q_ch, q_lo = q // block, q % block
            kv_ch, kv_lo = kv // block, kv % block
            q_reg = q_lo < num_registers
            kv_reg = kv_lo < num_registers
            same_chunk = q_ch == kv_ch
            rr = q_reg & kv_reg & same_chunk & (q_lo >= kv_lo)
            tr = (~q_reg) & kv_reg & same_chunk
            tt = (~q_reg) & (~kv_reg) & same_chunk & (q_lo >= kv_lo)
            return rr | tr | tt

        return local_mod

    def causal_mod(_b: Any, _h: Any, q: Any, kv: Any) -> Any:
        q_ch, q_lo = q // block, q % block
        kv_ch, kv_lo = kv // block, kv % block
        q_reg = q_lo < num_registers
        kv_reg = kv_lo < num_registers
        rr = q_reg & kv_reg & (q_ch * num_registers + q_lo >= kv_ch * num_registers + kv_lo)
        tr = (~q_reg) & kv_reg & (q_ch >= kv_ch)
        tt = (~q_reg) & (~kv_reg) & (q_ch == kv_ch) & (q_lo >= kv_lo)
        return rr | tr | tt

    return causal_mod


def _bool_to_additive(attend: Tensor, dtype: torch.dtype) -> Tensor:
    """Convert a boolean allow-mask to an additive ``0.0 / -inf`` mask."""
    zero = torch.zeros((), dtype=dtype, device=attend.device)
    neg_inf = torch.full((), float("-inf"), dtype=dtype, device=attend.device)
    return torch.where(attend, zero, neg_inf)


def build_decoder_bool_mask(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    mask_mode: str = "causal",
    *,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build a ``(S, S)`` boolean decoder mask (``True`` = may attend)."""
    seq_len = num_chunks * (num_registers + chunk_size)
    idx = torch.arange(seq_len, device=device)
    mask_mod = make_decoder_mask_mod(chunk_size, num_registers, mask_mode)
    return mask_mod(0, 0, idx[:, None], idx[None, :])


def build_decoder_mask(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    mask_mode: str = "causal",
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build a ``(1, 1, S, S)`` additive decoder mask (``0`` = attend, ``-inf`` = block)."""
    attend = build_decoder_bool_mask(
        chunk_size, num_registers, num_chunks, mask_mode, device=device
    )
    return _bool_to_additive(attend[None, None, :, :], dtype=dtype)


def build_prefix_decoder_mask(
    prefix_mask: Tensor,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    mask_mode: str = "causal",
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build a ``(B, 1, P + S, P + S)`` additive mask for ``[prefix | interleaved]``.

    Args:
        prefix_mask: ``(B, P)`` tensor (1/True = real prefix token, 0/False = pad).
        chunk_size: Text tokens per chunk.
        num_registers: Registers per chunk.
        num_chunks: Number of interleaved chunks.
        mask_mode: ``"causal"``, ``"local"``, or ``"unmasked"``.
        dtype: Output floating-point dtype.

    Returns:
        Additive attention mask of shape ``(B, 1, P + S, P + S)``.
    """
    if mask_mode not in VALID_MASK_MODES:
        raise ValueError(f"mask_mode must be one of {VALID_MASK_MODES}, got {mask_mode!r}.")

    batch_size, prefix_len = prefix_mask.shape
    seq_len = num_chunks * (num_registers + chunk_size)
    total = prefix_len + seq_len
    device = prefix_mask.device

    q = torch.arange(total, device=device)[:, None]
    kv = torch.arange(total, device=device)[None, :]
    q_pfx = q < prefix_len
    kv_pfx = kv < prefix_len

    # Clamp negative coordinates (prefix rows/cols) before evaluating the
    # interleaved predicate; they are gated out by (~q_pfx) & (~kv_pfx) below.
    q_i = (q - prefix_len).clamp(min=0)
    kv_i = (kv - prefix_len).clamp(min=0)
    inter_mod = make_decoder_mask_mod(chunk_size, num_registers, mask_mode)

    pp = q_pfx & kv_pfx & (q >= kv)
    ip = (~q_pfx) & kv_pfx
    ii = (~q_pfx) & (~kv_pfx) & inter_mod(0, 0, q_i, kv_i)
    attend_static = pp | ip | ii  # (total, total)

    real = torch.cat(
        [
            prefix_mask.bool(),
            torch.ones(batch_size, seq_len, dtype=torch.bool, device=device),
        ],
        dim=1,
    )  # (B, total)
    attend = attend_static[None, :, :] & real[:, None, :] & real[:, :, None]
    return _bool_to_additive(attend[:, None, :, :], dtype=dtype)


def build_decoder_block_mask(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    mask_mode: str,
    *,
    device: torch.device | str,
) -> Any:
    """Build a ``flex_attention`` ``BlockMask`` for unconditional decoding."""
    from torch.nn.attention.flex_attention import create_block_mask

    seq_len = num_chunks * (num_registers + chunk_size)
    mask_mod = make_decoder_mask_mod(chunk_size, num_registers, mask_mode)
    return create_block_mask(mask_mod, B=1, H=1, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
