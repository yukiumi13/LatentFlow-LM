"""Tests for safetensors checkpoint I/O and legacy .pt conversion."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from latentflow.vae import CausalRegisterVAE, VAEConfig
from latentflow.vae.checkpoint import load_vae_state_dict


def _load_converter():
    script = Path(__file__).resolve().parents[2] / "tools" / "convert_checkpoint.py"
    spec = importlib.util.spec_from_file_location("convert_checkpoint", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_save_and_load_roundtrip_tied_weights_and_no_mask(
    tiny_qwen3_path: str, tmp_path: Path
) -> None:
    cfg = VAEConfig(
        model_name=tiny_qwen3_path,
        chunk_size=4,
        num_registers=2,
        num_chunks=2,
        latent_dim=32,
        model_dtype="float32",
        freeze_decoder=False,
    )
    vae = CausalRegisterVAE(cfg).eval()
    vae.setup_tokenizer()
    assert "decoder_mask" not in vae.state_dict()

    out_dir = tmp_path / "ckpt"
    vae.save_pretrained(out_dir, trainable_only=False)
    saved = load_file(str(out_dir / "model.safetensors"))
    assert "decoder_mask" not in saved
    # Tied lm_head is deduplicated against embed_tokens.
    assert "decoder_lm.model.embed_tokens.weight" in saved
    assert "decoder_lm.lm_head.weight" not in saved

    reloaded = CausalRegisterVAE.from_pretrained(out_dir).eval()
    assert (
        reloaded.decoder_lm.lm_head.weight.data_ptr()
        == reloaded.decoder_lm.model.embed_tokens.weight.data_ptr()
    )

    text = torch.randint(3, 100, (1, 8))
    p_ids = torch.tensor([[4, 5, 6]])
    with torch.no_grad():
        r1, post1 = vae.reconstruct(text, prefix_ids=p_ids, temperature=0.0)
        r2, post2 = reloaded.reconstruct(text, prefix_ids=p_ids, temperature=0.0)
    assert torch.equal(post1.mu, post2.mu)
    assert torch.equal(r1, r2)

    # Encode-only reload skips decoder_lm.* and fc_dec.* cleanly.
    enc_only = CausalRegisterVAE.from_pretrained(out_dir, load_decoder=False).eval()
    with torch.no_grad():
        assert torch.equal(enc_only.encode(text, prefix_ids=p_ids).mu, post1.mu)


def test_untied_lm_head_preserved_when_config_says_tied(
    tiny_qwen3_path: str, tmp_path: Path
) -> None:
    """Backbones like Qwen/Qwen3-1.7B set tie_word_embeddings=True yet keep lm_head untied."""
    cfg = VAEConfig(
        model_name=tiny_qwen3_path,
        chunk_size=4,
        num_registers=2,
        num_chunks=2,
        latent_dim=32,
        model_dtype="float32",
        freeze_decoder=False,
    )
    vae = CausalRegisterVAE(cfg).eval()
    vae.setup_tokenizer()
    assert vae.decoder_lm.config.tie_word_embeddings is True

    # Simulate an untied lm_head that diverged from embed_tokens during training.
    with torch.no_grad():
        diverged_head = vae.decoder_lm.lm_head.weight.detach().clone() + 0.25
    vae.decoder_lm.lm_head.weight = torch.nn.Parameter(diverged_head)
    expected_emb = vae.decoder_lm.model.embed_tokens.weight.detach().clone()
    expected_head = vae.decoder_lm.lm_head.weight.detach().clone()
    assert not torch.equal(expected_emb, expected_head)

    out_dir = tmp_path / "untied_ckpt"
    vae.save_pretrained(out_dir)
    saved = load_file(str(out_dir / "model.safetensors"))
    assert "decoder_lm.model.embed_tokens.weight" in saved
    assert "decoder_lm.lm_head.weight" in saved

    # 1) Loading into a model that starts untied (transformers>=5 on Qwen3-1.7B)
    #    must not call tie_weights() and overwrite lm_head.
    target_untied = CausalRegisterVAE(cfg).eval()
    target_untied.setup_tokenizer()
    target_untied.decoder_lm.lm_head.weight = torch.nn.Parameter(
        target_untied.decoder_lm.lm_head.weight.detach().clone()
    )
    load_vae_state_dict(target_untied, saved)
    assert (
        target_untied.decoder_lm.lm_head.weight.data_ptr()
        != target_untied.decoder_lm.model.embed_tokens.weight.data_ptr()
    )
    assert torch.equal(target_untied.decoder_lm.model.embed_tokens.weight, expected_emb)
    assert torch.equal(target_untied.decoder_lm.lm_head.weight, expected_head)

    # 2) Loading into a model that starts tied (tiny_qwen3 default) detaches
    #    lm_head before copying so neither tensor overwrites the other.
    reloaded = CausalRegisterVAE.from_pretrained(out_dir).eval()
    assert (
        reloaded.decoder_lm.lm_head.weight.data_ptr()
        != reloaded.decoder_lm.model.embed_tokens.weight.data_ptr()
    )
    assert torch.equal(reloaded.decoder_lm.model.embed_tokens.weight, expected_emb)
    assert torch.equal(reloaded.decoder_lm.lm_head.weight, expected_head)

    text = torch.randint(3, 100, (1, 8))
    p_ids = torch.tensor([[4, 5, 6]])
    with torch.no_grad():
        mu = vae.encode(text, prefix_ids=p_ids).mu
        logits_orig, _ = vae.decode_train(mu, text, prefix_ids=p_ids)
        logits_reload, _ = reloaded.decode_train(mu, text, prefix_ids=p_ids)
    assert torch.equal(logits_orig, logits_reload)

    # 3) Loading a deduplicated (tied) checkpoint into an initially untied model
    #    re-ties lm_head when tie_word_embeddings=True, and rejects when False.
    dedup = {k: v for k, v in saved.items() if k != "decoder_lm.lm_head.weight"}
    target_retie = CausalRegisterVAE(cfg).eval()
    target_retie.setup_tokenizer()
    target_retie.decoder_lm.lm_head.weight = torch.nn.Parameter(
        target_retie.decoder_lm.lm_head.weight.detach().clone()
    )
    load_vae_state_dict(target_retie, dedup)
    assert (
        target_retie.decoder_lm.lm_head.weight.data_ptr()
        == target_retie.decoder_lm.model.embed_tokens.weight.data_ptr()
    )

    target_strict = CausalRegisterVAE(cfg).eval()
    target_strict.setup_tokenizer()
    target_strict.decoder_lm.config.tie_word_embeddings = False
    target_strict.decoder_lm.lm_head.weight = torch.nn.Parameter(
        target_strict.decoder_lm.lm_head.weight.detach().clone()
    )
    with pytest.raises(RuntimeError, match="decoder_lm.lm_head.weight"):
        load_vae_state_dict(target_strict, dedup)


def test_curriculum_envelope_and_unpadded_vocab_roundtrip(
    tiny_qwen3_unpadded_path: str, tmp_path: Path
) -> None:
    cfg = VAEConfig(
        model_name=tiny_qwen3_unpadded_path,
        chunk_size=8,
        num_registers=4,
        num_chunks=2,
        model_dtype="float32",
    )
    vae = CausalRegisterVAE(cfg)
    vae.setup_tokenizer()  # 128 -> 129
    vae.resize_chunks(4, 2, 4)  # active stage differs from envelope

    out_dir = tmp_path / "curri"
    vae.save_pretrained(out_dir)

    reloaded = CausalRegisterVAE.from_pretrained(out_dir)
    assert reloaded.register_emb.num_embeddings == 4
    assert (reloaded.chunk_size, reloaded.num_registers, reloaded.num_chunks) == (4, 2, 4)
    assert reloaded.encoder_lm.get_input_embeddings().num_embeddings == 129


def test_frozen_decoder_and_model_root_remap(tiny_qwen3_path: str, tmp_path: Path) -> None:
    cfg = VAEConfig(
        model_name=tiny_qwen3_path,
        chunk_size=4,
        num_registers=2,
        num_chunks=2,
        model_dtype="float32",
        freeze_decoder=True,
    )
    vae = CausalRegisterVAE(cfg)
    out_dir = tmp_path / "frozen"
    vae.save_pretrained(out_dir, trainable_only=True)

    # Rewrite model_name to a non-existent prefix with matching basename.
    cfg_path = out_dir / "config.json"
    payload = json.loads(cfg_path.read_text())
    basename = Path(tiny_qwen3_path).name
    payload["config"]["model_name"] = f"org/{basename}"
    cfg_path.write_text(json.dumps(payload))

    reloaded = CausalRegisterVAE.from_pretrained(out_dir, model_root=Path(tiny_qwen3_path).parent)
    assert reloaded.has_decoder and reloaded.freeze_decoder


def test_load_state_dict_rejects_mismatch_and_legacy_pt(
    tiny_qwen3_path: str, tmp_path: Path
) -> None:
    vae = CausalRegisterVAE(
        VAEConfig(
            model_name=tiny_qwen3_path,
            chunk_size=4,
            num_registers=2,
            num_chunks=2,
            model_dtype="float32",
        )
    )
    with pytest.raises(RuntimeError, match="missing_trainable"):
        load_vae_state_dict(vae, {"fc_mu.weight": vae.fc_mu.weight.clone()})

    fake_pt = tmp_path / "old.pt"
    fake_pt.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="convert_checkpoint.py"):
        CausalRegisterVAE.from_pretrained(fake_pt)


def test_convert_legacy_checkpoint_and_pad_vocab(tiny_qwen3_path: str, tmp_path: Path) -> None:
    conv = _load_converter()
    cfg = VAEConfig(
        model_name=tiny_qwen3_path,
        chunk_size=4,
        num_registers=2,
        num_chunks=2,
        position_mode="unified",
        model_dtype="float32",
        freeze_decoder=False,
    )
    vae = CausalRegisterVAE(cfg).eval()
    vae.setup_tokenizer()

    # Simulate a legacy .pt with shrunken decoder embed (129 < 160), persisted
    # decoder_mask, and legacy _target_ / pos_ids_mode / latent_noise_aug_std.
    trainable = {n for n, p in vae.named_parameters() if p.requires_grad}
    state = {k: v.detach().clone() for k, v in vae.state_dict().items() if k in trainable}
    state["decoder_lm.model.embed_tokens.weight"] = state["decoder_lm.model.embed_tokens.weight"][
        :129
    ]
    state["decoder_mask"] = torch.zeros(1, 1, 12, 12)

    legacy_pt = tmp_path / "ckpt_000100.pt"
    torch.save(
        {
            "model": state,
            "iter_num": 100,
            "best_val_loss": 0.25,
            "config": {
                "model": {
                    "_target_": "vae.model_prefix.PrefixCausalRegisterTextInterleavedVAE",
                    "model_name": tiny_qwen3_path,
                    "chunk_size": 4,
                    "num_registers": 2,
                    "num_chunks": 2,
                    "pos_ids_mode": "uni",
                    "freeze_decoder": False,
                    "model_dtype": "float32",
                    "word_dropout": 1.0,
                    "latent_noise_aug_std": 0.2,
                }
            },
            "runtime_state": {"chunk_size": 4, "num_registers": 2, "num_chunks": 2},
        },
        legacy_pt,
    )

    out_dir = tmp_path / "exported"
    # Local absolute path must be rejected unless overridden or explicitly allowed.
    with pytest.raises(ValueError, match="Refusing to write local/URI path"):
        conv.convert_checkpoint(legacy_pt, out_dir)

    conv.convert_checkpoint(
        legacy_pt,
        out_dir,
        model_name=f"org/{Path(tiny_qwen3_path).name}",
        pad_decoder_vocab_from=tiny_qwen3_path,
    )

    # Verify SHA256SUMS matches written files.
    for line in (out_dir / "SHA256SUMS").read_text().splitlines():
        expected_hex, fname = line.split("  ", 1)
        actual_hex = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert actual_hex == expected_hex

    reloaded = CausalRegisterVAE.from_pretrained(
        out_dir, model_root=Path(tiny_qwen3_path).parent
    ).eval()
    assert reloaded.mask_mode == "causal"
    assert reloaded.position_mode == "unified"
    assert reloaded.config.use_prefix is True
    assert reloaded.parallel_decode is True
    assert reloaded.decoder_token_dropout == 0.0
    assert reloaded.decoder_lm.model.embed_tokens.weight.shape[0] == 160

    # Legacy partial word_dropout (< 1.0) maps to decoder_token_dropout.
    partial_cfg = conv.convert_legacy_config(
        {
            "model_name": "org/m",
            "chunk_size": 4,
            "num_registers": 2,
            "num_chunks": 2,
            "word_dropout": 0.3,
        }
    )
    assert partial_cfg.parallel_decode is False
    assert partial_cfg.decoder_token_dropout == pytest.approx(0.3)
