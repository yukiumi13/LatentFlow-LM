"""Autoregressive and parallel decoding helpers for CR-VAE.

Contains:
- :func:`sample_logits`: greedy / temperature / top-k sampling (non-mutating).
- :func:`resolve_decode_mode`: maps ``"auto"`` to ``"parallel"`` for
  ``parallel_decode=True`` models and guards against train/inference mismatch.
- :func:`slice_kv_cache`: isolated prefix slice over a Hugging Face KV cache.
- :func:`build_ar_prefill_inputs` / :func:`build_ar_step_inputs`: pure helpers
  for two-phase prefix-conditioned autoregressive generation.
- :func:`decode_ar_causal`, :func:`decode_ar_local`, :func:`decode_ar_unmasked`:
  KV-cached autoregressive decoders matching each ``mask_mode``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from latentflow.vae.config import VALID_DECODE_MODES
from latentflow.vae.layout import (
    build_prefix_position_ids,
    decoder_register_positions,
    decoder_text_position,
    resolve_text_offset,
)

logger = logging.getLogger(__name__)

ResolvedDecodeMode = Literal["ar", "parallel"]
RunDecoderFn = Callable[..., Any]
EmbedTokensFn = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class ARPrefillInputs:
    """Phase-1 inputs for causal AR decoding: ``[prefix | all_registers]``."""

    inputs_embeds: Tensor  # (B, P + total_regs, H)
    attention_mask: Tensor  # (B, P + total_regs)
    position_ids: Tensor  # (B, P + total_regs)
    prefix_len: Tensor  # (B,) real (non-pad) prefix length
    text_offset: Tensor  # (B,) RoPE offset for interleaved tokens
    padded_prefix_len: int
    total_registers: int


@dataclass(frozen=True)
class ARStepInputs:
    """Phase-2 per-step mask and RoPE position for one generated text token."""

    attention_mask: Tensor  # (B, total_kv_len_after_step)
    position_ids: Tensor  # (B, 1)


def resolve_decode_mode(
    mode: str,
    parallel_decode: bool,
    *,
    allow_mismatch: bool = False,
) -> ResolvedDecodeMode:
    """Resolve ``"auto"`` and validate ``mode`` against ``parallel_decode``.

    A decoder trained with ``parallel_decode=True`` has only ever seen
    ``pad_token_id`` at text input slots, so autoregressive feedback of real
    tokens is a train/inference mismatch. Conversely, a decoder trained with
    ``parallel_decode=False`` expects real previous tokens during decoding.

    Args:
        mode: ``"auto"``, ``"ar"``, or ``"parallel"``.
        parallel_decode: Whether the model was configured with ``parallel_decode=True``.
        allow_mismatch: If True, permit mismatched ``(mode, parallel_decode)``
            combinations (e.g. for diagnostic ablations).

    Returns:
        ``"ar"`` or ``"parallel"``.
    """
    if mode not in VALID_DECODE_MODES:
        raise ValueError(f"mode must be one of {VALID_DECODE_MODES}, got {mode!r}.")
    if mode == "auto":
        return "parallel" if parallel_decode else "ar"
    if mode == "ar" and parallel_decode and not allow_mismatch:
        raise ValueError(
            "mode='ar' is mismatched with parallel_decode=True (the decoder was "
            "trained on all-pad text inputs). Use mode='parallel' or "
            "mode='auto', or pass allow_mismatch=True to force AR decoding."
        )
    if mode == "parallel" and not parallel_decode and not allow_mismatch:
        logger.warning(
            "Running mode='parallel' on a model with parallel_decode=False; "
            "parallel decoding is matched to parallel_decode=True training."
        )
    return "parallel" if mode == "parallel" else "ar"


def sample_logits(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    """Sample token IDs from a ``(..., vocab_size)`` logits tensor.

    Uses greedy ``argmax`` when ``temperature <= 0``. Does not mutate
    ``logits`` in place.
    """
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits / temperature
    if top_k is not None and 0 < top_k < scaled.size(-1):
        topk_vals, _ = torch.topk(scaled, top_k, dim=-1)
        neg_inf = torch.full((), float("-inf"), dtype=scaled.dtype, device=scaled.device)
        scaled = torch.where(scaled < topk_vals[..., -1:], neg_inf, scaled)
    probs = F.softmax(scaled, dim=-1)
    flat = probs.reshape(-1, probs.size(-1))
    sampled = torch.multinomial(flat, num_samples=1).squeeze(-1)
    return sampled.view(logits.shape[:-1])


def slice_kv_cache(cache: Any, end_pos: int) -> Any:
    """Return a new KV cache holding only the first ``end_pos`` entries per layer.

    Subsequent ``update()`` calls during per-chunk generation append only to
    the returned cache and never mutate ``cache``.
    """
    new_cache = type(cache)()
    for layer_idx, layer in enumerate(cache.layers):
        new_cache.update(
            layer.keys[:, :, :end_pos, :],
            layer.values[:, :, :end_pos, :],
            layer_idx,
        )
    return new_cache


def _extend_prefix_mask(prefix_mask: Tensor, extra_len: int) -> Tensor:
    """Append ``extra_len`` ones to a ``(B, P)`` prefix attention mask."""
    ones = torch.ones(
        prefix_mask.size(0),
        extra_len,
        dtype=prefix_mask.dtype,
        device=prefix_mask.device,
    )
    return torch.cat([prefix_mask, ones], dim=1)


def build_ar_prefill_inputs(
    z: Tensor,
    prefix_emb: Tensor,
    prefix_mask: Tensor,
    *,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    position_mode: str,
    prefix_offset: int = 0,
) -> ARPrefillInputs:
    """Construct Phase-1 prefill tensors for ``[prefix | all_registers]``."""
    device = z.device
    padded_prefix_len = prefix_mask.size(1)
    total_regs = num_registers * num_chunks

    inputs_embeds = torch.cat([prefix_emb.to(z.dtype), z[:, :total_regs]], dim=1)
    prefix_pos, prefix_len = build_prefix_position_ids(prefix_mask)
    text_offset = resolve_text_offset(
        prefix_len, prefix_offset, padded_prefix_len=padded_prefix_len
    )

    reg_static = torch.tensor(
        decoder_register_positions(chunk_size, num_registers, num_chunks, position_mode),
        dtype=torch.long,
        device=device,
    )
    reg_pos = reg_static.unsqueeze(0) + text_offset.unsqueeze(1)
    position_ids = torch.cat([prefix_pos, reg_pos], dim=1)
    attention_mask = _extend_prefix_mask(prefix_mask, total_regs)

    return ARPrefillInputs(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        prefix_len=prefix_len,
        text_offset=text_offset,
        padded_prefix_len=padded_prefix_len,
        total_registers=total_regs,
    )


def build_ar_step_inputs(
    chunk_idx: int,
    step_idx: int,
    prefix_mask: Tensor,
    text_offset: Tensor,
    *,
    chunk_size: int,
    num_registers: int,
    position_mode: str,
    non_prefix_kv_len: int | None = None,
) -> ARStepInputs:
    """Construct Phase-2 mask and RoPE position for feeding ``text[chunk_idx][step_idx - 1]``.

    Args:
        chunk_idx: Zero-based chunk index ``i``.
        step_idx: Step index ``j`` in ``1 .. chunk_size - 1`` (predicts ``t_j``).
        prefix_mask: ``(B, P)`` prefix attention mask.
        text_offset: ``(B,)`` RoPE offset from :func:`resolve_text_offset`.
        chunk_size: Text tokens per chunk.
        num_registers: Registers per chunk.
        position_mode: ``"interleaved"`` or ``"unified"``.
        non_prefix_kv_len: Total non-prefix KV length *after* appending this
            token. Defaults to ``(chunk_idx + 1) * num_registers + step_idx``
            (the causal register-chain layout).
    """
    if non_prefix_kv_len is None:
        non_prefix_kv_len = (chunk_idx + 1) * num_registers + step_idx
    attention_mask = _extend_prefix_mask(prefix_mask, non_prefix_kv_len)
    static_pos = decoder_text_position(
        chunk_idx, step_idx - 1, chunk_size, num_registers, position_mode
    )
    position_ids = text_offset.unsqueeze(1) + static_pos
    return ARStepInputs(attention_mask=attention_mask, position_ids=position_ids)


@torch.no_grad()
def decode_ar_causal(
    run_decoder: RunDecoderFn,
    embed_tokens: EmbedTokensFn,
    z: Tensor,
    *,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    position_mode: str,
    prefix_emb: Tensor | None = None,
    prefix_mask: Tensor | None = None,
    prefix_offset: int = 0,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    """Two-phase AR decoding for ``mask_mode="causal"``.

    Phase 1 runs a single forward over ``[prefix | all_registers]`` (or
    ``[all_registers]`` without a prefix) to populate the register KV cache.
    Phase 2 slices that cache to ``prefix + registers[0 : (i + 1) * nr]`` for
    each chunk ``i`` and decodes ``chunk_size`` tokens autoregressively,
    matching the training mask with zero cross-chunk text leakage.
    """
    batch_size = z.size(0)
    device = z.device
    total_regs = num_registers * num_chunks
    generated = torch.zeros(batch_size, chunk_size * num_chunks, dtype=torch.long, device=device)

    has_prefix = prefix_emb is not None and prefix_mask is not None
    if has_prefix:
        assert prefix_emb is not None and prefix_mask is not None
        prefill = build_ar_prefill_inputs(
            z,
            prefix_emb,
            prefix_mask,
            chunk_size=chunk_size,
            num_registers=num_registers,
            num_chunks=num_chunks,
            position_mode=position_mode,
            prefix_offset=prefix_offset,
        )
        reg_out = run_decoder(
            inputs_embeds=prefill.inputs_embeds,
            attention_mask=prefill.attention_mask,
            position_ids=prefill.position_ids,
            use_cache=True,
        )
        p_len = prefill.padded_prefix_len
        text_offset: Tensor | None = prefill.text_offset
    else:
        reg_static = decoder_register_positions(
            chunk_size, num_registers, num_chunks, position_mode
        )
        reg_pos = torch.tensor([reg_static], dtype=torch.long, device=device).expand(batch_size, -1)
        reg_out = run_decoder(
            inputs_embeds=z[:, :total_regs],
            position_ids=reg_pos,
            use_cache=True,
        )
        p_len = 0
        text_offset = None

    full_reg_kv = reg_out.past_key_values

    for i in range(num_chunks):
        kv_end = p_len + (i + 1) * num_registers
        chunk_kv = slice_kv_cache(full_reg_kv, kv_end)

        # Last register of chunk i predicts text[i][0].
        next_token = sample_logits(reg_out.logits[:, kv_end - 1], temperature, top_k)
        generated[:, i * chunk_size] = next_token

        for j in range(1, chunk_size):
            cur_emb = embed_tokens(next_token.unsqueeze(-1))
            if has_prefix:
                assert prefix_mask is not None and text_offset is not None
                step = build_ar_step_inputs(
                    i,
                    j,
                    prefix_mask,
                    text_offset,
                    chunk_size=chunk_size,
                    num_registers=num_registers,
                    position_mode=position_mode,
                )
                out = run_decoder(
                    inputs_embeds=cur_emb,
                    past_key_values=chunk_kv,
                    attention_mask=step.attention_mask,
                    position_ids=step.position_ids,
                    use_cache=True,
                )
            else:
                static_pos = decoder_text_position(
                    i, j - 1, chunk_size, num_registers, position_mode
                )
                pos_ids = torch.full((batch_size, 1), static_pos, dtype=torch.long, device=device)
                out = run_decoder(
                    inputs_embeds=cur_emb,
                    past_key_values=chunk_kv,
                    position_ids=pos_ids,
                    use_cache=True,
                )
            chunk_kv = out.past_key_values
            next_token = sample_logits(out.logits[:, -1], temperature, top_k)
            generated[:, i * chunk_size + j] = next_token

    return generated


@torch.no_grad()
def decode_ar_local(
    run_decoder: RunDecoderFn,
    embed_tokens: EmbedTokensFn,
    z: Tensor,
    *,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    position_mode: str,
    prefix_emb: Tensor | None = None,
    prefix_mask: Tensor | None = None,
    prefix_offset: int = 0,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    """Chunk-isolated AR decoding for ``mask_mode="local"``."""
    batch_size = z.size(0)
    device = z.device
    generated = torch.zeros(batch_size, chunk_size * num_chunks, dtype=torch.long, device=device)
    all_reg_pos = decoder_register_positions(chunk_size, num_registers, num_chunks, position_mode)

    has_prefix = prefix_emb is not None and prefix_mask is not None
    prefix_kv = None
    p_len = 0
    text_offset: Tensor | None = None
    if has_prefix:
        assert prefix_emb is not None and prefix_mask is not None
        p_len = prefix_mask.size(1)
        prefix_pos, prefix_len = build_prefix_position_ids(prefix_mask)
        text_offset = resolve_text_offset(prefix_len, prefix_offset, padded_prefix_len=p_len)
        pfx_out = run_decoder(
            inputs_embeds=prefix_emb.to(z.dtype),
            attention_mask=prefix_mask,
            position_ids=prefix_pos,
            use_cache=True,
        )
        prefix_kv = pfx_out.past_key_values

    for i in range(num_chunks):
        chunk_regs = z[:, i * num_registers : (i + 1) * num_registers]
        reg_static = torch.tensor(
            all_reg_pos[i * num_registers : (i + 1) * num_registers],
            dtype=torch.long,
            device=device,
        )
        if has_prefix:
            assert prefix_mask is not None and text_offset is not None and prefix_kv is not None
            reg_out = run_decoder(
                inputs_embeds=chunk_regs,
                past_key_values=slice_kv_cache(prefix_kv, p_len),
                attention_mask=_extend_prefix_mask(prefix_mask, num_registers),
                position_ids=reg_static.unsqueeze(0) + text_offset.unsqueeze(1),
                use_cache=True,
            )
        else:
            reg_out = run_decoder(
                inputs_embeds=chunk_regs,
                position_ids=reg_static.unsqueeze(0).expand(batch_size, -1),
                use_cache=True,
            )
        chunk_kv = reg_out.past_key_values

        next_token = sample_logits(reg_out.logits[:, -1], temperature, top_k)
        generated[:, i * chunk_size] = next_token

        for j in range(1, chunk_size):
            cur_emb = embed_tokens(next_token.unsqueeze(-1))
            if has_prefix:
                assert prefix_mask is not None and text_offset is not None
                step = build_ar_step_inputs(
                    i,
                    j,
                    prefix_mask,
                    text_offset,
                    chunk_size=chunk_size,
                    num_registers=num_registers,
                    position_mode=position_mode,
                    non_prefix_kv_len=num_registers + j,
                )
                out = run_decoder(
                    inputs_embeds=cur_emb,
                    past_key_values=chunk_kv,
                    attention_mask=step.attention_mask,
                    position_ids=step.position_ids,
                    use_cache=True,
                )
            else:
                static_pos = decoder_text_position(
                    i, j - 1, chunk_size, num_registers, position_mode
                )
                pos_ids = torch.full((batch_size, 1), static_pos, dtype=torch.long, device=device)
                out = run_decoder(
                    inputs_embeds=cur_emb,
                    past_key_values=chunk_kv,
                    position_ids=pos_ids,
                    use_cache=True,
                )
            chunk_kv = out.past_key_values
            next_token = sample_logits(out.logits[:, -1], temperature, top_k)
            generated[:, i * chunk_size + j] = next_token

    return generated


@torch.no_grad()
def decode_ar_unmasked(
    run_decoder: RunDecoderFn,
    embed_tokens: EmbedTokensFn,
    z: Tensor,
    *,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    position_mode: str,
    prefix_emb: Tensor | None = None,
    prefix_mask: Tensor | None = None,
    prefix_offset: int = 0,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    """Standard sequential causal AR decoding for ``mask_mode="unmasked"``."""
    batch_size = z.size(0)
    device = z.device
    generated = torch.zeros(batch_size, chunk_size * num_chunks, dtype=torch.long, device=device)
    interleaved = position_mode == "interleaved"
    all_reg_pos = decoder_register_positions(chunk_size, num_registers, num_chunks, position_mode)

    has_prefix = prefix_emb is not None and prefix_mask is not None
    past_kv = None
    text_offset: Tensor | None = None
    non_prefix_len = 0
    if has_prefix:
        assert prefix_emb is not None and prefix_mask is not None
        prefix_pos, prefix_len = build_prefix_position_ids(prefix_mask)
        text_offset = resolve_text_offset(
            prefix_len, prefix_offset, padded_prefix_len=prefix_mask.size(1)
        )
        pfx_out = run_decoder(
            inputs_embeds=prefix_emb.to(z.dtype),
            attention_mask=prefix_mask,
            position_ids=prefix_pos,
            use_cache=True,
        )
        past_kv = pfx_out.past_key_values

    for i in range(num_chunks):
        reg_embeds = z[:, i * num_registers : (i + 1) * num_registers]
        non_prefix_len += num_registers
        kwargs: dict[str, Any] = {
            "inputs_embeds": reg_embeds,
            "past_key_values": past_kv,
            "use_cache": True,
        }
        if has_prefix:
            assert prefix_mask is not None and text_offset is not None
            reg_static = torch.tensor(
                all_reg_pos[i * num_registers : (i + 1) * num_registers],
                dtype=torch.long,
                device=device,
            )
            kwargs["attention_mask"] = _extend_prefix_mask(prefix_mask, non_prefix_len)
            kwargs["position_ids"] = reg_static.unsqueeze(0) + text_offset.unsqueeze(1)
        elif interleaved:
            reg_static = torch.tensor(
                all_reg_pos[i * num_registers : (i + 1) * num_registers],
                dtype=torch.long,
                device=device,
            )
            kwargs["position_ids"] = reg_static.unsqueeze(0).expand(batch_size, -1)

        out = run_decoder(**kwargs)
        past_kv = out.past_key_values
        next_token = sample_logits(out.logits[:, -1], temperature, top_k)
        generated[:, i * chunk_size] = next_token

        for j in range(1, chunk_size):
            cur_emb = embed_tokens(next_token.unsqueeze(-1))
            non_prefix_len += 1
            step_kwargs: dict[str, Any] = {
                "inputs_embeds": cur_emb,
                "past_key_values": past_kv,
                "use_cache": True,
            }
            if has_prefix:
                assert prefix_mask is not None and text_offset is not None
                step = build_ar_step_inputs(
                    i,
                    j,
                    prefix_mask,
                    text_offset,
                    chunk_size=chunk_size,
                    num_registers=num_registers,
                    position_mode=position_mode,
                    non_prefix_kv_len=non_prefix_len,
                )
                step_kwargs["attention_mask"] = step.attention_mask
                step_kwargs["position_ids"] = step.position_ids
            elif interleaved:
                static_pos = decoder_text_position(
                    i, j - 1, chunk_size, num_registers, position_mode
                )
                step_kwargs["position_ids"] = torch.full(
                    (batch_size, 1), static_pos, dtype=torch.long, device=device
                )
            out = run_decoder(**step_kwargs)
            past_kv = out.past_key_values
            next_token = sample_logits(out.logits[:, -1], temperature, top_k)
            generated[:, i * chunk_size + j] = next_token

    return generated
