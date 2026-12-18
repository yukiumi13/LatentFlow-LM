"""Sequence layout and RoPE position-ID helpers for CR-VAE.

This module is the single source of truth for how text chunks and latent
registers are interleaved and assigned RoPE positions across training,
autoregressive decoding, and parallel decoding:

- Encoder layout: ``[text_0 | reg_0 | text_1 | reg_1 | ...]``
- Decoder layout: ``[reg_0 | text_0 | reg_1 | text_1 | ...]``
- Optional prefix (both sides): ``[prefix | interleaved]``

In the decoder, the last register of chunk ``i`` predicts ``text_i[0]``, and
``text_i[j]`` predicts ``text_i[j + 1]`` for ``j = 0 .. chunk_size - 2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from latentflow.vae.config import VALID_POSITION_MODES


def interleaved_register_positions(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
) -> tuple[int, ...]:
    """Compute RoPE positions for registers under ``position_mode="interleaved"``.

    Register ``r`` in chunk ``i`` is placed at ``i * cs + (r + 1) * stride - 1``
    where ``stride = cs // nr``. Note that floor division intentionally allows
    non-divisible geometries such as ``chunk_size=22, num_registers=4``
    (``stride=5``, positions ``4, 9, 14, 19`` inside each chunk).

    Args:
        chunk_size: Text tokens per chunk (must be ``>= num_registers``).
        num_registers: Registers per chunk (must be positive).
        num_chunks: Number of chunks (must be non-negative).

    Returns:
        Flat tuple of length ``num_chunks * num_registers``.
    """
    if num_registers <= 0:
        raise ValueError(f"num_registers must be positive, got {num_registers}.")
    if chunk_size < num_registers:
        raise ValueError(
            f"interleaved register positions require chunk_size >= num_registers "
            f"(got {chunk_size} < {num_registers})."
        )
    if num_chunks < 0:
        raise ValueError(f"num_chunks must be >= 0, got {num_chunks}.")
    stride = chunk_size // num_registers
    return tuple(
        i * chunk_size + (r + 1) * stride - 1
        for i in range(num_chunks)
        for r in range(num_registers)
    )


def decoder_register_positions(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    position_mode: str,
) -> tuple[int, ...]:
    """Return static (pre-offset) RoPE positions for all decoder registers."""
    if position_mode == "interleaved":
        return interleaved_register_positions(chunk_size, num_registers, num_chunks)
    if position_mode == "unified":
        block = num_registers + chunk_size
        return tuple(i * block + r for i in range(num_chunks) for r in range(num_registers))
    raise ValueError(f"position_mode must be one of {VALID_POSITION_MODES}, got {position_mode!r}.")


def decoder_text_position(
    chunk_idx: int,
    token_idx: int,
    chunk_size: int,
    num_registers: int,
    position_mode: str,
) -> int:
    """Return the static (pre-offset) RoPE position of ``text[chunk_idx][token_idx]``."""
    if position_mode == "interleaved":
        return chunk_idx * chunk_size + token_idx
    if position_mode == "unified":
        return chunk_idx * (num_registers + chunk_size) + num_registers + token_idx
    raise ValueError(f"position_mode must be one of {VALID_POSITION_MODES}, got {position_mode!r}.")


@dataclass(frozen=True)
class SequenceLayout:
    """Precomputed slot indices and static RoPE positions for ``num_chunks`` chunks.

    All index tuples describe the interleaved (non-prefix) portion of the
    sequence. When a prefix of padded length ``P`` is prepended, sequence
    indices shift by ``P`` and RoPE positions shift by ``text_offset``.
    """

    chunk_size: int
    num_registers: int
    num_chunks: int
    position_mode: str

    enc_text_pos: tuple[int, ...]
    enc_reg_pos: tuple[int, ...]
    dec_text_pos: tuple[int, ...]
    dec_reg_pos: tuple[int, ...]
    dec_logit_pos: tuple[int, ...]

    # None in "unified" mode (models default to 0..seq_len-1 when unprefixed).
    enc_position_ids: tuple[int, ...] | None
    dec_position_ids: tuple[int, ...] | None

    @property
    def seq_len(self) -> int:
        """Total interleaved length ``num_chunks * (chunk_size + num_registers)``."""
        return self.num_chunks * (self.chunk_size + self.num_registers)

    @property
    def total_text(self) -> int:
        """Total text token slots ``num_chunks * chunk_size``."""
        return self.num_chunks * self.chunk_size

    @property
    def total_registers(self) -> int:
        """Total register slots ``num_chunks * num_registers``."""
        return self.num_chunks * self.num_registers


@lru_cache(maxsize=64)
def compute_layout(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    position_mode: str = "interleaved",
) -> SequenceLayout:
    """Build (and cache) the :class:`SequenceLayout` for a given geometry."""
    if position_mode not in VALID_POSITION_MODES:
        raise ValueError(
            f"position_mode must be one of {VALID_POSITION_MODES}, got {position_mode!r}."
        )
    if chunk_size <= 0 or num_registers <= 0 or num_chunks <= 0:
        raise ValueError(
            f"chunk_size, num_registers, and num_chunks must be positive, "
            f"got ({chunk_size}, {num_registers}, {num_chunks})."
        )

    block = chunk_size + num_registers
    enc_text_pos: list[int] = []
    enc_reg_pos: list[int] = []
    dec_text_pos: list[int] = []
    dec_reg_pos: list[int] = []
    dec_logit_pos: list[int] = []

    for i in range(num_chunks):
        base = i * block
        # Encoder: [text | reg]
        enc_text_pos.extend(range(base, base + chunk_size))
        enc_reg_pos.extend(range(base + chunk_size, base + block))
        # Decoder: [reg | text]; last reg predicts t_0, t_j predicts t_{j+1}
        dec_reg_pos.extend(range(base, base + num_registers))
        text_start = base + num_registers
        dec_text_pos.extend(range(text_start, base + block))
        dec_logit_pos.append(text_start - 1)
        dec_logit_pos.extend(range(text_start, base + block - 1))

    enc_pos_ids: tuple[int, ...] | None = None
    dec_pos_ids: tuple[int, ...] | None = None
    if position_mode == "interleaved":
        reg_pos = interleaved_register_positions(chunk_size, num_registers, num_chunks)
        seq_len = num_chunks * block
        enc_ids = [0] * seq_len
        dec_ids = [0] * seq_len
        for i in range(num_chunks):
            base = i * block
            for t in range(chunk_size):
                enc_ids[base + t] = i * chunk_size + t
                dec_ids[base + num_registers + t] = i * chunk_size + t
            for r in range(num_registers):
                rp = reg_pos[i * num_registers + r]
                enc_ids[base + chunk_size + r] = rp
                dec_ids[base + r] = rp
        enc_pos_ids = tuple(enc_ids)
        dec_pos_ids = tuple(dec_ids)

    return SequenceLayout(
        chunk_size=chunk_size,
        num_registers=num_registers,
        num_chunks=num_chunks,
        position_mode=position_mode,
        enc_text_pos=tuple(enc_text_pos),
        enc_reg_pos=tuple(enc_reg_pos),
        dec_text_pos=tuple(dec_text_pos),
        dec_reg_pos=tuple(dec_reg_pos),
        dec_logit_pos=tuple(dec_logit_pos),
        enc_position_ids=enc_pos_ids,
        dec_position_ids=dec_pos_ids,
    )


def build_prefix_position_ids(prefix_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Compute padding-direction-agnostic RoPE positions for a prefix.

    Works identically for right-padded (``[1, 1, 1, 0, 0] -> [0, 1, 2, 2, 2]``)
    and left-padded (``[0, 0, 1, 1, 1] -> [0, 0, 0, 1, 2]``) masks.

    Args:
        prefix_mask: ``(B, P)`` integer or boolean tensor (1/True = real token).

    Returns:
        ``(prefix_pos, prefix_len)`` of shapes ``(B, P)`` and ``(B,)`` (``int64``).
    """
    mask_i64 = prefix_mask.to(dtype=torch.long)
    prefix_len = mask_i64.sum(dim=-1)
    prefix_pos = (mask_i64.cumsum(dim=-1) - 1).clamp(min=0)
    return prefix_pos, prefix_len


def resolve_text_offset(
    prefix_len: Tensor,
    prefix_offset: int,
    *,
    padded_prefix_len: int | None = None,
) -> Tensor:
    """Return the ``(B,)`` RoPE offset applied to interleaved text and registers.

    When ``prefix_offset > 0``, every sample receives the same constant offset
    so text and register RoPE slots are invariant to question length. The
    overflow check inspects ``padded_prefix_len`` first to avoid a
    device-to-host sync on the common path.

    Raises:
        ValueError: If ``prefix_offset > 0`` and any sample's real prefix
            length exceeds ``prefix_offset`` (which would collide with text
            position 0).
    """
    if prefix_offset <= 0:
        return prefix_len
    if padded_prefix_len is None or padded_prefix_len > prefix_offset:
        max_len = int(prefix_len.max().item()) if prefix_len.numel() > 0 else 0
        if max_len > prefix_offset:
            raise ValueError(
                f"Prefix length ({max_len}) exceeds prefix_offset ({prefix_offset}); "
                "RoPE positions would overlap with interleaved text. Increase "
                "prefix_offset or truncate the prefix (including any <latent> suffix)."
            )
    return torch.full_like(prefix_len, prefix_offset)


def build_prefixed_position_ids(
    prefix_pos: Tensor,
    text_offset: Tensor,
    static_pos: tuple[int, ...] | None,
    seq_len: int,
) -> Tensor:
    """Concatenate prefix RoPE positions with offset interleaved positions.

    Args:
        prefix_pos: ``(B, P)`` prefix position IDs.
        text_offset: ``(B,)`` per-sample or constant offset.
        static_pos: Optional static interleaved position tuple of length
            ``seq_len``; ``None`` uses ``0..seq_len - 1`` (unified mode).
        seq_len: Interleaved sequence length ``S``.

    Returns:
        ``(B, P + S)`` ``int64`` position IDs.
    """
    device = text_offset.device
    if static_pos is not None:
        base = torch.tensor(static_pos, dtype=torch.long, device=device)
    else:
        base = torch.arange(seq_len, dtype=torch.long, device=device)
    inter_pos = base.unsqueeze(0) + text_offset.unsqueeze(1)
    return torch.cat([prefix_pos, inter_pos], dim=1)
