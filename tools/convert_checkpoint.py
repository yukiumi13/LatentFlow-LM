"""Convert a legacy ``.pt`` CR-VAE checkpoint into a ``safetensors`` directory.

Outputs:
    <out>/
      config.json         # Sanitized VAEConfig + runtime_state (no local paths)
      model.safetensors   # Contiguous, shared-storage-safe weights
      trainer_state.json  # iter_num, best_val_loss, lr_offset (when present)
      SHA256SUMS          # Checksums for release verification

Also optionally restores shrunken decoder embedding/``lm_head`` padding rows
(e.g. 151,670 -> 151,936 on older Qwen3 checkpoints saved before no-shrink
``setup_tokenizer``) from the pretrained base model.

Example:
    python tools/convert_checkpoint.py \\
        --ckpt /path/to/ckpt_003000.pt \\
        --out ./exported/crvae-qwen3-1.7b-c512r4 \\
        --model-name Qwen/Qwen3-1.7B
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from latentflow import __version__
from latentflow._logging import configure_logging
from latentflow.training.checkpointing import TRAINER_STATE_FILENAME
from latentflow.vae.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    CONFIG_FILENAME,
    WEIGHTS_FILENAME,
    prepare_safetensors_dict,
)
from latentflow.vae.config import VAEConfig

logger = logging.getLogger(__name__)

_LEGACY_TARGETS: dict[str, tuple[str, bool]] = {
    "vae.model.RegisterTextInterleavedVAE": ("unmasked", False),
    "vae.model_local.LocalRegisterTextInterleavedVAE": ("local", False),
    "vae.model_causal.CausalRegisterTextInterleavedVAE": ("causal", False),
    "vae.model_prefix.PrefixCausalRegisterTextInterleavedVAE": ("causal", True),
}

_LEGACY_POS_MODES = {"uni": "unified", "unified": "unified", "interleaved": "interleaved"}
_EMBED_KEYS = ("decoder_lm.model.embed_tokens.weight", "decoder_lm.lm_head.weight")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_legacy_model_cfg(ckpt: dict[str, Any], config_path: Path | None) -> dict[str, Any]:
    if config_path is not None:
        from omegaconf import OmegaConf

        raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
        if not isinstance(raw, dict) or "model" not in raw:
            raise ValueError(f"{config_path} must contain a top-level 'model' mapping.")
        return dict(raw["model"])
    embedded = ckpt.get("config")
    if isinstance(embedded, dict) and isinstance(embedded.get("model"), dict):
        return dict(embedded["model"])
    raise ValueError("Checkpoint has no embedded config; pass --config <config.yaml>.")


def convert_legacy_config(
    raw_model: dict[str, Any],
    *,
    model_name: str | None = None,
    encoder_model_name: str | None = None,
    decoder_model_name: str | None = None,
    allow_local_paths: bool = False,
) -> VAEConfig:
    """Translate a legacy Hydra ``model`` mapping into a sanitized :class:`VAEConfig`."""
    target = raw_model.get("_target_")
    if target is not None:
        if target not in _LEGACY_TARGETS:
            raise ValueError(f"Unsupported legacy _target_: {target!r}.")
        mask_mode, use_prefix = _LEGACY_TARGETS[target]
    else:
        mask_mode = str(raw_model.get("mask_mode", "causal"))
        use_prefix = bool(raw_model.get("use_prefix", True))

    raw_pos = str(raw_model.get("position_mode", raw_model.get("pos_ids_mode", "unified")))
    if raw_pos not in _LEGACY_POS_MODES:
        raise ValueError(f"Unsupported legacy position mode: {raw_pos!r}.")

    if raw_model.get("use_lora"):
        raise ValueError(
            "Legacy encoder-LoRA checkpoints (use_lora=True) are not supported; "
            "merge the adapter into the encoder backbone before converting."
        )

    noise_std = float(raw_model.get("latent_noise_aug_std", 0.0) or 0.0)
    if noise_std > 0.0:
        logger.warning("Dropping deprecated train-only field latent_noise_aug_std=%s.", noise_std)

    if "parallel_decode" in raw_model:
        parallel_decode = bool(raw_model["parallel_decode"])
        decoder_token_dropout = float(raw_model.get("decoder_token_dropout", 0.0) or 0.0)
    else:
        raw_drop = float(
            raw_model.get("decoder_token_dropout", raw_model.get("word_dropout", 0.0)) or 0.0
        )
        parallel_decode = raw_drop == 1.0
        decoder_token_dropout = 0.0 if parallel_decode else raw_drop

    cfg = VAEConfig(
        model_name=model_name if model_name is not None else str(raw_model.get("model_name", "")),
        encoder_model_name=(
            encoder_model_name
            if encoder_model_name is not None
            else str(raw_model.get("encoder_model_name", "") or "")
        ),
        decoder_model_name=(
            decoder_model_name
            if decoder_model_name is not None
            else str(raw_model.get("decoder_model_name", "") or "")
        ),
        chunk_size=int(raw_model["chunk_size"]),
        num_registers=int(raw_model["num_registers"]),
        num_chunks=int(raw_model["num_chunks"]),
        latent_dim=int(raw_model.get("latent_dim", 0) or 0),
        kl_weight=float(raw_model.get("kl_weight", 1e-4)),
        mask_mode=mask_mode,
        position_mode=_LEGACY_POS_MODES[raw_pos],
        use_prefix=use_prefix,
        prefix_offset=int(raw_model.get("prefix_offset", 0) or 0),
        parallel_decode=parallel_decode,
        decoder_token_dropout=decoder_token_dropout,
        model_dtype=str(raw_model.get("model_dtype", "bfloat16")),
        decoder_attn_impl=str(raw_model.get("decoder_attn_impl", "sdpa")),
        freeze_decoder=bool(raw_model.get("freeze_decoder", True)),
    )

    if not allow_local_paths:
        for field_name in ("model_name", "encoder_model_name", "decoder_model_name"):
            val = getattr(cfg, field_name)
            if val and (val.startswith("/") or val.startswith("~") or "://" in val):
                raise ValueError(
                    f"Refusing to write local/URI path in config.{field_name}={val!r}. "
                    f"Override with --{field_name.replace('_', '-')} <org/repo>, "
                    "or pass --allow-local-paths for local-only exports."
                )
    return cfg


def _pad_decoder_embeddings(
    state: dict[str, torch.Tensor],
    base_model_name: str,
) -> dict[str, torch.Tensor]:
    """Restore shrunken decoder embedding / ``lm_head`` rows from ``base_model_name``."""
    from transformers import AutoModelForCausalLM

    present = [k for k in _EMBED_KEYS if k in state]
    if not present:
        logger.info("No decoder embedding keys in checkpoint; skipping vocab padding.")
        return state

    logger.info("Loading reference embeddings from %s...", base_model_name)
    ref_model = AutoModelForCausalLM.from_pretrained(base_model_name, low_cpu_mem_usage=True)
    ref_map = {
        "decoder_lm.model.embed_tokens.weight": ref_model.model.embed_tokens.weight.detach(),
        "decoder_lm.lm_head.weight": ref_model.lm_head.weight.detach(),
    }
    out = dict(state)
    for key in present:
        cur = out[key]
        ref = ref_map[key]
        if cur.shape[0] == ref.shape[0]:
            continue
        if cur.shape[0] > ref.shape[0]:
            raise ValueError(
                f"{key} has {cur.shape[0]} rows > reference {ref.shape[0]}; refusing to shrink."
            )
        pad = ref[cur.shape[0] :].to(dtype=cur.dtype, device=cur.device)
        out[key] = torch.cat([cur, pad], dim=0)
        logger.info("Padded %s: %d -> %d rows.", key, cur.shape[0], out[key].shape[0])
    return out


def convert_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    *,
    config_path: Path | None = None,
    model_name: str | None = None,
    encoder_model_name: str | None = None,
    decoder_model_name: str | None = None,
    pad_decoder_vocab_from: str | None = None,
    allow_local_paths: bool = False,
) -> Path:
    """Convert a single legacy ``.pt`` checkpoint to ``out_dir``."""
    logger.info("Loading legacy checkpoint: %s", ckpt_path)
    # Note: legacy training checkpoints contain Python dicts/configs, so only
    # run this converter on checkpoints you trust.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"{ckpt_path} does not look like a legacy CR-VAE checkpoint.")

    sibling_cfg = ckpt_path.parent / "config.yaml"
    resolved_cfg_path = config_path or (
        sibling_cfg if "config" not in ckpt and sibling_cfg.is_file() else None
    )
    raw_model = _load_legacy_model_cfg(ckpt, resolved_cfg_path)
    cfg = convert_legacy_config(
        raw_model,
        model_name=model_name,
        encoder_model_name=encoder_model_name,
        decoder_model_name=decoder_model_name,
        allow_local_paths=allow_local_paths,
    )

    raw_state = dict(ckpt["model"])
    raw_state.pop("decoder_mask", None)
    if pad_decoder_vocab_from:
        raw_state = _pad_decoder_embeddings(raw_state, pad_decoder_vocab_from)
    safe_state = prepare_safetensors_dict(raw_state)

    envelope_nr = (
        int(safe_state["register_emb.weight"].shape[0])
        if "register_emb.weight" in safe_state
        else cfg.num_registers
    )
    runtime = ckpt.get("runtime_state") or ckpt.get("curriculum_stage") or {}
    runtime_state = {
        "chunk_size": int(runtime.get("chunk_size", cfg.chunk_size)),
        "num_registers": int(runtime.get("num_registers", cfg.num_registers)),
        "num_chunks": int(runtime.get("num_chunks", cfg.num_chunks)),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / WEIGHTS_FILENAME
    save_file(safe_state, str(weights_path), metadata={"format": "pt", "latentflow": __version__})

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "latentflow_version": __version__,
        "architecture": "CausalRegisterVAE",
        "trainable_only": True,
        "envelope_num_registers": envelope_nr,
        "runtime_state": runtime_state,
        "config": cfg.to_dict(),
    }
    cfg_out = out_dir / CONFIG_FILENAME
    cfg_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    files_to_hash = [cfg_out, weights_path]
    if "iter_num" in ckpt or "best_val_loss" in ckpt:
        state_out = out_dir / TRAINER_STATE_FILENAME
        state_out.write_text(
            json.dumps(
                {
                    "iter_num": int(ckpt.get("iter_num", 0)),
                    "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
                    "lr_offset": int(ckpt.get("lr_offset", 0)),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        files_to_hash.append(state_out)

    sums = "".join(f"{_sha256_file(p)}  {p.name}\n" for p in files_to_hash)
    (out_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")
    logger.info("Converted checkpoint written to %s (%d tensors).", out_dir, len(safe_state))
    return out_dir


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", type=Path, required=True, help="Input legacy .pt checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--config", type=Path, default=None, help="Optional legacy config.yaml.")
    parser.add_argument("--model-name", type=str, default=None, help="Override model_name.")
    parser.add_argument("--encoder-model-name", type=str, default=None)
    parser.add_argument("--decoder-model-name", type=str, default=None)
    parser.add_argument(
        "--pad-decoder-vocab-from",
        type=str,
        default=None,
        help="HF model ID/path used to restore shrunken decoder embedding padding rows.",
    )
    parser.add_argument(
        "--allow-local-paths",
        action="store_true",
        help="Permit absolute/URI backbone paths in the exported config.json.",
    )
    args = parser.parse_args(argv)
    convert_checkpoint(
        args.ckpt,
        args.out,
        config_path=args.config,
        model_name=args.model_name,
        encoder_model_name=args.encoder_model_name,
        decoder_model_name=args.decoder_model_name,
        pad_decoder_vocab_from=args.pad_decoder_vocab_from,
        allow_local_paths=args.allow_local_paths,
    )


if __name__ == "__main__":
    main()
