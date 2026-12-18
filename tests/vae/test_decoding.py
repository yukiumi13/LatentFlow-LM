"""Tests for sampling, KV-cache slicing, AR decoding, and parallel decoding."""

from __future__ import annotations

import logging

import pytest
import torch
from transformers.cache_utils import DynamicCache

from latentflow.vae import CausalRegisterVAE, VAEConfig
from latentflow.vae.decoding import (
    build_ar_prefill_inputs,
    build_ar_step_inputs,
    resolve_decode_mode,
    sample_logits,
    slice_kv_cache,
)


def _make_vae(path: str, **overrides) -> CausalRegisterVAE:
    defaults = dict(
        model_name=path,
        chunk_size=4,
        num_registers=2,
        num_chunks=3,
        model_dtype="float32",
        freeze_decoder=False,
    )
    defaults.update(overrides)
    return CausalRegisterVAE(VAEConfig(**defaults)).eval()


def test_sample_logits_greedy_topk_and_non_mutating() -> None:
    logits = torch.tensor([[0.1, 5.0, -2.0, 1.0], [3.0, 0.0, 0.0, 0.0]])
    orig = logits.clone()
    assert sample_logits(logits, temperature=0.0).tolist() == [1, 0]
    assert sample_logits(logits, temperature=-1.0).tolist() == [1, 0]

    # top_k=1 with temperature > 0 must still pick the argmax without mutating.
    assert sample_logits(logits, temperature=0.7, top_k=1).tolist() == [1, 0]
    # top_k >= vocab_size is a safe no-op.
    out = sample_logits(logits, temperature=1.0, top_k=100)
    assert out.shape == (2,)
    assert torch.equal(logits, orig)

    # 3D logits (parallel decode).
    logits_3d = torch.randn(2, 5, 16)
    assert sample_logits(logits_3d, temperature=0.8, top_k=4).shape == (2, 5)


def test_resolve_decode_mode(caplog: pytest.LogCaptureFixture) -> None:
    assert resolve_decode_mode("auto", False) == "ar"
    assert resolve_decode_mode("auto", True) == "parallel"
    assert resolve_decode_mode("parallel", True) == "parallel"
    assert resolve_decode_mode("ar", False) == "ar"

    with pytest.raises(ValueError, match="mismatched with parallel_decode=True"):
        resolve_decode_mode("ar", True)
    assert resolve_decode_mode("ar", True, allow_mismatch=True) == "ar"

    with caplog.at_level(logging.WARNING, logger="latentflow.vae.decoding"):
        assert resolve_decode_mode("parallel", False) == "parallel"
    assert "parallel_decode=False" in caplog.text

    with pytest.raises(ValueError, match="mode must be one of"):
        resolve_decode_mode("beam", False)


def test_slice_kv_cache_isolated_update() -> None:
    cache = DynamicCache()
    k = torch.randn(2, 2, 6, 8)
    v = torch.randn(2, 2, 6, 8)
    cache.update(k, v, 0)

    sliced = slice_kv_cache(cache, 4)
    assert sliced.layers[0].keys.shape == (2, 2, 4, 8)
    assert torch.equal(sliced.layers[0].keys, k[:, :, :4, :])
    assert torch.equal(sliced.layers[0].values, v[:, :, :4, :])

    # Appending to the slice must not mutate the original cache.
    sliced.update(torch.ones(2, 2, 1, 8), torch.ones(2, 2, 1, 8), 0)
    assert cache.layers[0].keys.shape == (2, 2, 6, 8)
    assert torch.equal(cache.layers[0].keys, k)


def test_ar_prefill_and_step_inputs_shapes_and_positions() -> None:
    z = torch.randn(2, 4, 8)
    prefix_emb = torch.randn(2, 5, 8)
    prefix_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])

    prefill = build_ar_prefill_inputs(
        z,
        prefix_emb,
        prefix_mask,
        chunk_size=4,
        num_registers=2,
        num_chunks=2,
        position_mode="interleaved",
        prefix_offset=10,
    )
    assert prefill.inputs_embeds.shape == (2, 9, 8)
    assert prefill.attention_mask.tolist()[0] == [1, 1, 1, 0, 0, 1, 1, 1, 1]
    assert prefill.position_ids.tolist()[0] == [0, 1, 2, 2, 2, 11, 13, 15, 17]
    assert prefill.position_ids.tolist()[1] == [0, 1, 2, 3, 4, 11, 13, 15, 17]

    step = build_ar_step_inputs(
        chunk_idx=1,
        step_idx=2,
        prefix_mask=prefix_mask,
        text_offset=prefill.text_offset,
        chunk_size=4,
        num_registers=2,
        position_mode="interleaved",
    )
    # P=5 + (1+1)*2 regs + j=2 = 11
    assert step.attention_mask.shape == (2, 11)
    # Feeds text[1][1] -> static pos 5 + offset 10 = 15
    assert step.position_ids.tolist() == [[15], [15]]


@pytest.mark.parametrize("mask_mode", ["causal", "local"])
@pytest.mark.parametrize("position_mode", ["interleaved", "unified"])
@pytest.mark.parametrize("with_prefix", [False, True])
def test_greedy_ar_matches_teacher_forced_logits(
    tiny_qwen3_path: str, mask_mode: str, position_mode: str, with_prefix: bool
) -> None:
    """Feeding greedy AR outputs back into decode_train must yield identical argmaxes."""
    torch.manual_seed(7)
    vae = _make_vae(
        tiny_qwen3_path,
        mask_mode=mask_mode,
        position_mode=position_mode,
        use_prefix=with_prefix,
        prefix_offset=8 if with_prefix else 0,
    )
    z = torch.randn(2, 6, vae.latent_dim)
    if with_prefix:
        p_ids = torch.randint(3, 100, (2, 5))
        p_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    else:
        p_ids = p_mask = None

    gen = vae.decode(z, prefix_ids=p_ids, prefix_mask=p_mask, mode="ar", temperature=0.0)
    with torch.no_grad():
        logits, _ = vae.decode_train(z, gen, prefix_ids=p_ids, prefix_mask=p_mask)
    assert torch.equal(gen, logits.argmax(dim=-1))


@pytest.mark.parametrize("with_prefix", [False, True])
def test_parallel_decode_matches_all_pad_teacher_forcing(
    tiny_qwen3_path: str, with_prefix: bool
) -> None:
    torch.manual_seed(11)
    vae = _make_vae(
        tiny_qwen3_path,
        parallel_decode=True,
        use_prefix=with_prefix,
        prefix_offset=0,
    )
    text_ids = torch.randint(3, 100, (2, 12))
    if with_prefix:
        p_ids = torch.randint(3, 100, (2, 4))
        p_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    else:
        p_ids = p_mask = None

    # mode="auto" must pick parallel for parallel_decode=True.
    gen, post = vae.reconstruct(
        text_ids, prefix_ids=p_ids, prefix_mask=p_mask, mode="auto", temperature=0.0
    )
    pad_targets = torch.full_like(text_ids, vae.pad_token_id)
    with torch.no_grad():
        logits, _ = vae.decode_train(post.mu, pad_targets, prefix_ids=p_ids, prefix_mask=p_mask)
    assert torch.equal(gen, logits.argmax(dim=-1))

    # Explicit mode="ar" is rejected unless allow_mismatch=True.
    with pytest.raises(ValueError, match="mismatched"):
        vae.decode(post.mu, prefix_ids=p_ids, prefix_mask=p_mask, mode="ar")
    forced = vae.decode(
        post.mu, prefix_ids=p_ids, prefix_mask=p_mask, mode="ar", allow_mismatch=True
    )
    assert forced.shape == text_ids.shape


def test_unmasked_ar_decode_runs_with_and_without_prefix(tiny_qwen3_path: str) -> None:
    vae = _make_vae(tiny_qwen3_path, mask_mode="unmasked", position_mode="unified")
    z = torch.randn(2, 6, vae.latent_dim)
    assert vae.decode(z, mode="ar", temperature=0.0).shape == (2, 12)
    p_ids = torch.randint(3, 100, (2, 3))
    p_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    assert vae.decode(z, prefix_ids=p_ids, prefix_mask=p_mask, mode="ar").shape == (2, 12)


def test_decode_preserves_training_mode_and_frozen_decoder(tiny_qwen3_path: str) -> None:
    vae = _make_vae(tiny_qwen3_path, freeze_decoder=True)
    vae.train()
    assert vae.training is True
    assert vae.decoder_lm.training is False

    z = torch.randn(1, 6, vae.latent_dim)
    _ = vae.decode(z, temperature=0.0)
    assert vae.training is True
    assert vae.decoder_lm.training is False
