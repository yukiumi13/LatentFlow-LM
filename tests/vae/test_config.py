"""Tests for VAEConfig validation and zero-side-effect imports."""

from __future__ import annotations

import subprocess
import sys

import pytest

from latentflow.vae.config import VAEConfig


def test_defaults_and_properties() -> None:
    cfg = VAEConfig(model_name="org/model", chunk_size=22, num_registers=4, num_chunks=10)
    assert cfg.resolved_encoder_name == "org/model"
    assert cfg.resolved_decoder_name == "org/model"
    assert cfg.total_text_tokens == 220
    assert cfg.total_registers == 40
    assert cfg.compression_ratio == pytest.approx(5.5)
    assert cfg.parallel_decode is False
    assert cfg.decoder_token_dropout == 0.0


def test_asymmetric_name_resolution() -> None:
    cfg = VAEConfig(
        model_name="org/base",
        encoder_model_name="org/small",
        decoder_model_name="org/large",
    )
    assert cfg.resolved_encoder_name == "org/small"
    assert cfg.resolved_decoder_name == "org/large"


def test_dict_roundtrip_and_unknown_key() -> None:
    cfg = VAEConfig(model_name="org/m", chunk_size=16, num_registers=4, parallel_decode=True)
    restored = VAEConfig.from_dict(cfg.to_dict())
    assert restored == cfg
    assert restored.decoder_token_dropout == 0.0

    ar_drop = VAEConfig(model_name="org/m", decoder_token_dropout=0.3)
    assert ar_drop.parallel_decode is False
    assert VAEConfig.from_dict(ar_drop.to_dict()) == ar_drop

    bad = cfg.to_dict() | {"latent_noise_aug_std": 0.1}
    with pytest.raises(ValueError, match="Unknown VAEConfig field"):
        VAEConfig.from_dict(bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": ""},
        {"chunk_size": 0},
        {"num_registers": -1},
        {"num_chunks": 0},
        {"latent_dim": -4},
        {"kl_weight": -1e-4},
        {"mask_mode": "bidirectional"},
        {"position_mode": "uni"},
        {"position_mode": "interleaved", "chunk_size": 2, "num_registers": 4},
        {"prefix_offset": -1},
        {"decoder_token_dropout": -0.1},
        {"decoder_token_dropout": 1.0},
        {"decoder_token_dropout": 1.1},
        {"parallel_decode": True, "decoder_token_dropout": 0.3},
        {"model_dtype": "float64"},
        {"decoder_attn_impl": "eager"},
        {"use_prefix": True, "decoder_attn_impl": "flex_attention"},
    ],
)
def test_invalid_configs_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        VAEConfig(**kwargs)


def test_flex_attention_allowed_without_prefix() -> None:
    cfg = VAEConfig(use_prefix=False, decoder_attn_impl="flex_attention")
    assert cfg.decoder_attn_impl == "flex_attention"


def test_core_import_has_no_optional_dependencies_or_side_effects() -> None:
    import ast
    from pathlib import Path

    # 1. Static AST check: latentflow/vae never imports optional training/CLI
    #    packages at module top level (matplotlib is lazy-only).
    vae_dir = Path(__file__).resolve().parents[2] / "latentflow" / "vae"
    forbidden_top = {
        "hydra",
        "omegaconf",
        "wandb",
        "accelerate",
        "datasets",
        "peft",
        "matplotlib",
        "deepspeed",
    }
    for py_file in sorted(vae_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                continue
            assert not (names & forbidden_top), f"{py_file.name} imports {names & forbidden_top}"

    # 2. Runtime check: importing latentflow.vae does not pull in CLI/training/
    #    lazy-optional packages (note: transformers itself may import accelerate
    #    opportunistically when installed, so it is checked via AST above).
    code = (
        "import sys; import latentflow.vae; "
        "forbidden = {'hydra', 'omegaconf', 'wandb', 'datasets', 'peft', 'matplotlib', 'deepspeed'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpectedly imported: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
