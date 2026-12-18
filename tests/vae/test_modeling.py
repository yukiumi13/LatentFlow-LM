"""Tests for CausalRegisterVAE modeling invariants, isolation, and inspection."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import AutoModelForCausalLM

from latentflow.vae import (
    CausalRegisterVAE,
    Posterior,
    VAEConfig,
    format_samples_html,
    plot_decoder_mask,
    reconstruct_batch,
)


def _cfg(path: str, **kwargs) -> VAEConfig:
    base = dict(
        model_name=path,
        chunk_size=4,
        num_registers=2,
        num_chunks=2,
        model_dtype="float32",
    )
    base.update(kwargs)
    return VAEConfig(**base)


def test_decoder_is_loaded_only_once(tiny_qwen3_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    orig = AutoModelForCausalLM.from_pretrained

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return orig(*args, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", spy)
    _ = CausalRegisterVAE(_cfg(tiny_qwen3_path, mask_mode="causal"))
    assert len(calls) == 2  # 1 encoder + 1 decoder (no delete-and-reload)
    assert calls[1].get("attn_implementation") == "sdpa"


def test_posterior_methods() -> None:
    mu = torch.zeros(2, 3, 4)
    logvar = torch.zeros(2, 3, 4)
    post = Posterior(mu=mu, logvar=logvar)
    assert torch.allclose(post.std, torch.ones_like(mu))
    assert post.kl("mean").item() == pytest.approx(0.0)
    assert post.kl("per_sample").shape == (2,)
    assert post.kl("none").shape == (2, 3, 4)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    assert torch.equal(post.sample(generator=g1), post.sample(generator=g2))


def test_cross_chunk_text_and_register_isolation(tiny_qwen3_path: str) -> None:
    torch.manual_seed(0)
    z = torch.randn(1, 4, 64)
    z_perturbed = z.clone()
    z_perturbed[:, :2] += 5.0  # change chunk 0 registers only

    t1 = torch.tensor([[10, 11, 12, 13, 20, 21, 22, 23]])
    t2 = torch.tensor([[90, 91, 92, 93, 20, 21, 22, 23]])  # change chunk 0 text only

    causal = CausalRegisterVAE(_cfg(tiny_qwen3_path, mask_mode="causal")).eval()
    with torch.no_grad():
        c1, _ = causal.decode_train(z, t1)
        c2, _ = causal.decode_train(z, t2)
        cz, _ = causal.decode_train(z_perturbed, t1)
    # Chunk 1 logits must ignore chunk 0 text, but depend on chunk 0 registers.
    assert torch.allclose(c1[:, 4:], c2[:, 4:], atol=1e-6)
    assert not torch.allclose(c1[:, 4:], cz[:, 4:], atol=1e-4)

    local = CausalRegisterVAE(_cfg(tiny_qwen3_path, mask_mode="local")).eval()
    with torch.no_grad():
        l1, _ = local.decode_train(z, t1)
        l2, _ = local.decode_train(z, t2)
        lz, _ = local.decode_train(z_perturbed, t1)
    # Local isolates chunk 1 from both chunk 0 text and chunk 0 registers.
    assert torch.allclose(l1[:, 4:], l2[:, 4:], atol=1e-6)
    assert torch.allclose(l1[:, 4:], lz[:, 4:], atol=1e-6)

    unmasked = CausalRegisterVAE(_cfg(tiny_qwen3_path, mask_mode="unmasked")).eval()
    with torch.no_grad():
        u1, _ = unmasked.decode_train(z, t1)
        u2, _ = unmasked.decode_train(z, t2)
    assert not torch.allclose(u1[:, 4:], u2[:, 4:], atol=1e-4)


def test_prefix_padding_invariance(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path, prefix_offset=8)).eval()
    text = torch.randint(3, 100, (1, 8))
    p1 = torch.tensor([[5, 6, 0, 0, 0]])
    p2 = torch.tensor([[5, 6, 77, 88, 99]])
    mask = torch.tensor([[1, 1, 0, 0, 0]])

    with torch.no_grad():
        post1 = vae.encode(text, prefix_ids=p1, prefix_mask=mask)
        post2 = vae.encode(text, prefix_ids=p2, prefix_mask=mask)
        logits1, _ = vae.decode_train(post1.mu, text, prefix_ids=p1, prefix_mask=mask)
        logits2, _ = vae.decode_train(post2.mu, text, prefix_ids=p2, prefix_mask=mask)

    assert torch.allclose(post1.mu, post2.mu, atol=1e-6)
    assert torch.allclose(logits1, logits2, atol=1e-6)


def test_decoder_token_dropout_semantics_and_rng(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path, decoder_token_dropout=0.0))
    text = torch.arange(10, 26).view(2, 8)
    p_ids = torch.tensor([[5, 6, 7], [8, 9, 0]])
    p_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])

    # Train mode: p=0.9 leaves encoder untouched, changes decoder CE.
    vae.train()
    torch.manual_seed(0)
    base = vae(text, prefix_ids=p_ids, prefix_mask=p_mask)
    vae.decoder_token_dropout = 0.9
    torch.manual_seed(0)
    dropped = vae(text, prefix_ids=p_ids, prefix_mask=p_mask)
    assert torch.equal(base.posterior.mu, dropped.posterior.mu)
    assert torch.equal(base.posterior.logvar, dropped.posterior.logvar)
    assert not torch.allclose(base.ce_loss, dropped.ce_loss)

    # Eval mode: p < 1.0 is a no-op.
    vae.eval()
    torch.manual_seed(0)
    ev_drop = vae(text, prefix_ids=p_ids, prefix_mask=p_mask)
    vae.decoder_token_dropout = 0.0
    torch.manual_seed(0)
    ev_base = vae(text, prefix_ids=p_ids, prefix_mask=p_mask)
    assert torch.equal(ev_drop.logits, ev_base.logits)

    # Eval mode: parallel_decode=True matches all-pad inputs AND does not consume RNG.
    z = torch.randn(2, 4, vae.latent_dim)
    vae.parallel_decode = True
    rng_before = torch.get_rng_state()
    with torch.no_grad():
        logits_p1, _ = vae.decode_train(z, text, prefix_ids=p_ids, prefix_mask=p_mask)
    assert torch.equal(rng_before, torch.get_rng_state())

    vae.parallel_decode = False
    all_pad = torch.full_like(text, vae.pad_token_id)
    with torch.no_grad():
        logits_pad, _ = vae.decode_train(
            z, all_pad, labels=text, prefix_ids=p_ids, prefix_mask=p_mask
        )
    assert torch.equal(logits_p1, logits_pad)


def test_forward_entropy_flag_and_all_masked_labels(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path)).eval()
    text = torch.randint(3, 100, (2, 8))
    out_no_h = vae(text, compute_entropy=False)
    assert out_no_h.token_entropy is None

    out_h = vae(text, compute_entropy=True)
    assert out_h.token_entropy is not None and out_h.token_entropy.item() > 0

    masked = torch.full_like(text, -100)
    out_m = vae(text, labels=masked, compute_entropy=True)
    assert out_m.token_entropy is not None and out_m.token_entropy.item() == 0.0


def test_setup_tokenizer_no_shrink_and_grow(
    tiny_qwen3_path: str, tiny_qwen3_unpadded_path: str
) -> None:
    # Padded vocab (160 > 129): must NOT shrink.
    padded = CausalRegisterVAE(_cfg(tiny_qwen3_path))
    tid1 = padded.setup_tokenizer()
    tid2 = padded.setup_tokenizer()
    assert tid1 == tid2
    assert padded.encoder_lm.get_input_embeddings().num_embeddings == 160
    assert padded.decoder_lm.get_input_embeddings().num_embeddings == 160

    # Unpadded vocab (128 -> 129): grows both encoder (no lm_head) and decoder.
    unpadded = CausalRegisterVAE(_cfg(tiny_qwen3_unpadded_path))
    tid = unpadded.setup_tokenizer()
    assert tid == 128
    assert unpadded.encoder_lm.get_input_embeddings().num_embeddings == 129
    assert unpadded.decoder_lm.get_input_embeddings().num_embeddings == 129


def test_encode_only_and_resize_chunks(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path, latent_dim=16), load_decoder=False)
    assert not vae.has_decoder
    assert not hasattr(vae, "fc_dec")
    assert not hasattr(vae, "decoder_lm")

    post = vae.encode(torch.randint(3, 100, (1, 8)))
    assert post.mu.shape == (1, 4, 16)

    with pytest.raises(RuntimeError, match="load_decoder=False"):
        vae.decode(post.mu)

    vae.resize_chunks(8, 2, 1)
    assert (vae.chunk_size, vae.num_registers, vae.num_chunks) == (8, 2, 1)
    with pytest.raises(ValueError, match="register_emb capacity"):
        vae.resize_chunks(8, 4, 1)


def test_asymmetric_towers_and_vocab_mismatch(
    tiny_qwen3_path: str, tiny_qwen3_wide_path: str, tiny_qwen3_mismatch_path: str
) -> None:
    cfg = _cfg(
        tiny_qwen3_path,
        encoder_model_name=tiny_qwen3_path,
        decoder_model_name=tiny_qwen3_wide_path,
    )
    vae = CausalRegisterVAE(cfg).eval()
    assert vae.hidden_size == 64 and vae.dec_hidden_size == 96
    assert hasattr(vae, "fc_dec")
    out = vae(torch.randint(3, 100, (1, 8)))
    assert out.logits.shape == (1, 8, 160)

    bad = _cfg(
        tiny_qwen3_path,
        encoder_model_name=tiny_qwen3_path,
        decoder_model_name=tiny_qwen3_mismatch_path,
    )
    with pytest.raises(ValueError, match="share a tokenizer"):
        CausalRegisterVAE(bad)


def test_forward_backward_updates_encoder_and_bottleneck(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path, freeze_decoder=True))
    out = vae(torch.randint(3, 100, (1, 8)))
    out.loss.backward()
    assert vae.fc_mu.weight.grad is not None
    assert vae.register_emb.weight.grad is not None
    assert all(p.grad is None for p in vae.decoder_lm.parameters())


def test_convenience_text_methods_and_validation(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path))
    vae.setup_tokenizer()
    z = vae.encode_text("w3 w4 w5 w6 w7", prefix="w8 w9")
    assert z.shape == (1, 4, 64)
    text = vae.reconstruct_text("w3 w4 w5 w6", prefix="w8")
    assert isinstance(text, str)
    assert vae.sample_prior(2).shape == (2, 8)

    with pytest.raises(ValueError, match="positive multiple of chunk_size"):
        vae.encode(torch.randint(3, 100, (1, 5)))
    with pytest.raises(ValueError, match="prefix_mask was provided without prefix_ids"):
        vae.encode(torch.randint(3, 100, (1, 8)), prefix_mask=torch.ones(1, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="prefix_mask shape"):
        vae.encode(
            torch.randint(3, 100, (1, 8)),
            prefix_ids=torch.ones(1, 2, dtype=torch.long),
            prefix_mask=torch.ones(1, 3, dtype=torch.long),
        )


def test_inspection_helpers(tiny_qwen3_path: str) -> None:
    vae = CausalRegisterVAE(_cfg(tiny_qwen3_path)).eval()
    ids = torch.tensor([[5, 6, 7, 8, 0, 0, 0, 0]])  # 1 content chunk + 1 pad chunk
    samples = reconstruct_batch(vae, ids, vae.tokenizer, pad_token_id=0)
    assert len(samples) == 1
    assert samples[0].num_content_chunks == 1
    assert samples[0].num_content_tokens == 4
    html = format_samples_html(
        samples,
        "Test",
        tokenizer=vae.tokenizer,
        chunk_size=4,
        num_registers=2,
        pad_token_id=0,
    )
    assert "Sample [0]" in html and "σ=[" in html

    fig = plot_decoder_mask(4, 2, 2, "causal")
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)


@pytest.mark.parametrize(
    ("use_prefix", "mask_mode"),
    [(False, "causal"), (False, "unmasked"), (True, "causal")],
)
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_interleaved_positions_not_treated_as_packed_under_gc(
    tiny_qwen3_path: str, use_prefix: bool, mask_mode: str, use_reentrant: bool
) -> None:
    """Regression: use_cache=False + interleaved position_ids must keep causal attention.

    Without an explicit 2D attention_mask, transformers' create_causal_mask
    treats ``diff(position_ids) != 1`` as packed-sequence boundaries whenever
    ``past_key_values is None`` (e.g. under gradient checkpointing), isolating
    every register token from preceding text.
    """
    cfg = _cfg(
        tiny_qwen3_path,
        use_prefix=use_prefix,
        mask_mode=mask_mode,
        position_mode="interleaved",
        prefix_offset=8 if use_prefix else 0,
    )
    base = CausalRegisterVAE(cfg).train()
    gc_model = copy.deepcopy(base).train()
    gc_model.encoder_lm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
    )
    gc_model.decoder_lm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
    )

    text = torch.arange(10, 26).view(2, 8)
    kw = (
        {
            "prefix_ids": torch.tensor([[4, 5, 6], [7, 8, 0]]),
            "prefix_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        }
        if use_prefix
        else {}
    )

    if not use_prefix:
        # Compare directly against the use_cache=True (DynamicCache) causal path
        # with attention_mask=None to confirm no packed-sequence masking occurs.
        enc = base.build_encoder_inputs(text)
        assert enc.attention_mask is not None
        assert enc.attention_mask.dtype == torch.long
        assert bool((enc.attention_mask == 1).all())
        with torch.no_grad():
            ref_hidden = base.encoder_lm.model(
                inputs_embeds=enc.inputs_embeds,
                position_ids=enc.position_ids,
                use_cache=True,
            ).last_hidden_state
            ref_mu = base.fc_mu(ref_hidden[:, enc.layout.enc_reg_pos])
            assert torch.equal(base.encode(text).mu, ref_mu)
            if mask_mode == "unmasked":
                dec = base.build_decoder_inputs(ref_mu, text)
                assert dec.attention_mask is not None and dec.attention_mask.dtype == torch.long
                ref_logits = base.decoder_lm(
                    inputs_embeds=dec.inputs_embeds,
                    position_ids=dec.position_ids,
                    use_cache=True,
                ).logits[:, dec.layout.dec_logit_pos]
                logits, _ = base.decode_train(ref_mu, text)
                assert torch.equal(logits, ref_logits)

    torch.manual_seed(123)
    out_base = base(text, **kw)
    out_base.loss.backward()

    torch.manual_seed(123)
    out_gc = gc_model(text, **kw)
    out_gc.loss.backward()

    assert torch.equal(out_base.posterior.mu, out_gc.posterior.mu)
    assert torch.equal(out_base.loss, out_gc.loss)

    emb_grad = gc_model.encoder_lm.model.embed_tokens.weight.grad
    assert emb_grad is not None and emb_grad.abs().max().item() > 0.0

    for (name, p_base), (_, p_gc) in zip(
        base.named_parameters(), gc_model.named_parameters(), strict=True
    ):
        assert (p_base.grad is None) == (p_gc.grad is None), name
        if p_base.grad is not None and p_gc.grad is not None:
            assert torch.equal(p_base.grad, p_gc.grad), f"grad mismatch on {name}"
