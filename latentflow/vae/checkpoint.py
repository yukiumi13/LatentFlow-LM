"""Checkpoint serialization (``safetensors``) and embedding-resize helpers.

A saved CR-VAE directory contains:
- ``config.json``: serialized :class:`VAEConfig`, ``runtime_state`` (active
  ``chunk_size`` / ``num_registers`` / ``num_chunks`` at save time, which may
  differ from the curriculum envelope), ``envelope_num_registers``, and format
  metadata.
- ``model.safetensors``: model weights (trainable-only by default; frozen
  backbone weights reload from the configured Hugging Face model).

No ``pickle`` / ``torch.load`` is used anywhere in this module. To convert
legacy ``.pt`` checkpoints, use ``tools/convert_checkpoint.py``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from latentflow import __version__
from latentflow.vae.config import VAEConfig

if TYPE_CHECKING:
    from latentflow.vae.modeling import CausalRegisterVAE

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "config.json"
WEIGHTS_FILENAME = "model.safetensors"
CHECKPOINT_FORMAT_VERSION = 1

_DECODER_EMBED_KEY = "decoder_lm.model.embed_tokens.weight"
_DECODER_LM_HEAD_KEY = "decoder_lm.lm_head.weight"
_DECODER_KEY_PREFIXES = ("decoder_lm.", "fc_dec.")


def resize_input_embeddings_no_shrink(lm: nn.Module, new_vocab_size: int) -> None:
    """Grow ``lm``'s input embedding to ``new_vocab_size`` without touching ``lm_head``.

    Used for the encoder backbone whose ``lm_head`` is removed during full
    fine-tuning (calling Hugging Face's ``resize_token_embeddings`` would fail
    without ``lm_head``). Never shrinks an already-padded embedding table.
    """
    old_emb = lm.get_input_embeddings()  # type: ignore[operator]
    if old_emb.num_embeddings >= new_vocab_size:
        return

    new_emb = nn.Embedding(
        new_vocab_size,
        old_emb.embedding_dim,
        dtype=old_emb.weight.dtype,
        device=old_emb.weight.device,
    )
    with torch.no_grad():
        new_emb.weight[: old_emb.num_embeddings].copy_(old_emb.weight)
        nn.init.normal_(new_emb.weight[old_emb.num_embeddings :], mean=0.0, std=0.02)
    lm.set_input_embeddings(new_emb)  # type: ignore[operator]
    if hasattr(lm, "config"):
        lm.config.vocab_size = new_vocab_size  # type: ignore[union-attr]


def resize_decoder_embeddings_no_shrink(lm: nn.Module, new_vocab_size: int) -> None:
    """Grow ``lm``'s embeddings to ``new_vocab_size`` only if currently smaller.

    Some pretrained backbones pad their embedding table beyond
    ``len(tokenizer)`` for kernel alignment (e.g. Qwen3 pads to 151,936).
    Skipping resize when ``cur_vocab >= new_vocab_size`` avoids shrinking those
    padding rows and keeps checkpoint shapes consistent with a fresh init.
    """
    cur_vocab = lm.get_input_embeddings().num_embeddings  # type: ignore[operator]
    if cur_vocab < new_vocab_size:
        lm.resize_token_embeddings(new_vocab_size)  # type: ignore[operator]


def prepare_safetensors_dict(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Return a CPU-contiguous, shared-storage-safe copy of ``state_dict``.

    ``safetensors`` rejects tensors that alias the same underlying storage.
    When ``decoder_lm.lm_head.weight`` is tied to
    ``decoder_lm.model.embed_tokens.weight``, the duplicate ``lm_head`` entry
    is dropped (and re-tied on load). Any other unexpected alias is cloned.
    """
    out: dict[str, Tensor] = {}
    seen_ptrs: dict[int, str] = {}

    embed = state_dict.get(_DECODER_EMBED_KEY)
    head = state_dict.get(_DECODER_LM_HEAD_KEY)
    drop_tied_head = (
        embed is not None
        and head is not None
        and embed.data_ptr() == head.data_ptr()
        and embed.shape == head.shape
    )

    for key, tensor in state_dict.items():
        if drop_tied_head and key == _DECODER_LM_HEAD_KEY:
            continue
        t = tensor.detach()
        ptr = t.untyped_storage().data_ptr() if t.numel() > 0 else 0
        if ptr != 0 and ptr in seen_ptrs:
            t = t.clone()
        elif ptr != 0:
            seen_ptrs[ptr] = key
        out[key] = t.to("cpu").contiguous()
    return out


def extract_state_dict(model: nn.Module, *, trainable_only: bool = True) -> dict[str, Tensor]:
    """Extract a ``safetensors``-ready state dict from ``model``."""
    full_state = model.state_dict()
    if trainable_only:
        # named_parameters() deduplicates tied parameters by default.
        trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
        selected = {k: v for k, v in full_state.items() if k in trainable_names}
    else:
        selected = dict(full_state)
    selected.pop("decoder_mask", None)
    return prepare_safetensors_dict(selected)


def load_vae_state_dict(
    model: CausalRegisterVAE,
    state_dict: dict[str, Tensor],
    *,
    load_decoder: bool = True,
    allow_trim_registers: bool = False,
    context: str = "checkpoint",
) -> tuple[list[str], list[str]]:
    """Load weights into ``model``, rejecting silent trainable/unexpected mismatches.

    Args:
        model: Target :class:`CausalRegisterVAE`.
        state_dict: Parameter mapping to load.
        load_decoder: Whether ``model`` has its decoder loaded. When False,
            ``decoder_lm.*`` and ``fc_dec.*`` keys in ``state_dict`` are
            intentionally ignored.
        allow_trim_registers: If True and ``register_emb.weight`` has more rows
            than ``model.register_emb``, slice to the first ``model_nr`` rows.
        context: Label used in error messages.

    Returns:
        ``(missing_keys, ignored_unexpected_keys)``.

    Raises:
        RuntimeError: If any trainable parameter is missing or any unexpected
            key remains after filtering intentionally skipped decoder keys.
    """
    state = dict(state_dict)
    # Older checkpoints persisted the deterministic decoder_mask buffer.
    state.pop("decoder_mask", None)

    ckpt_reg = state.get("register_emb.weight")
    if ckpt_reg is not None:
        model_nr = model.register_emb.num_embeddings
        ckpt_nr = ckpt_reg.shape[0]
        if ckpt_nr != model_nr:
            if allow_trim_registers and ckpt_nr > model_nr:
                logger.warning(
                    "%s: trimming register_emb from %d to %d rows.",
                    context,
                    ckpt_nr,
                    model_nr,
                )
                state["register_emb.weight"] = ckpt_reg[:model_nr]
            else:
                raise RuntimeError(
                    f"{context}: register_emb shape mismatch (checkpoint has "
                    f"{ckpt_nr} rows, model expects {model_nr})."
                )

    if not load_decoder:
        state = {k: v for k, v in state.items() if not k.startswith(_DECODER_KEY_PREFIXES)}

    has_dec_embed = _DECODER_EMBED_KEY in state
    has_dec_head = _DECODER_LM_HEAD_KEY in state
    dec_cfg = (
        getattr(model.decoder_lm, "config", None) if (load_decoder and model.has_decoder) else None
    )

    # Some backbones (e.g. Qwen/Qwen3-1.7B) set tie_word_embeddings=True in
    # config.json yet ship separate embed_tokens and lm_head tensors, which
    # transformers>=5 keeps untied so they diverge during fine-tuning. If the
    # checkpoint provides both with distinct values while the target model
    # aliases them, detach lm_head first so load_state_dict cannot overwrite
    # embed_tokens.
    if load_decoder and model.has_decoder and has_dec_embed and has_dec_head:
        dec_embed = model.decoder_lm.get_input_embeddings()  # type: ignore[operator]
        dec_head = model.decoder_lm.get_output_embeddings()  # type: ignore[operator]
        emb_t = state[_DECODER_EMBED_KEY]
        head_t = state[_DECODER_LM_HEAD_KEY]
        if (
            dec_embed is not None
            and dec_head is not None
            and dec_embed.weight.data_ptr() == dec_head.weight.data_ptr()
            and emb_t.shape == head_t.shape
            and (
                emb_t.dtype != head_t.dtype
                or not torch.equal(emb_t.detach().cpu(), head_t.detach().cpu())
            )
        ):
            dec_head.weight = nn.Parameter(
                dec_head.weight.detach().clone(),
                requires_grad=dec_head.weight.requires_grad,
            )
            tied_map = getattr(model.decoder_lm, "all_tied_weights_keys", None)
            if isinstance(tied_map, dict):
                tied_map.pop("lm_head.weight", None)

    # Re-tie only when embed_tokens is loaded without a separate lm_head
    # (deduplicated by prepare_safetensors_dict). Calling tie_weights()
    # unconditionally would overwrite an independently trained lm_head when
    # config.tie_word_embeddings=True (e.g. Qwen/Qwen3-1.7B).
    will_tie_head = (
        load_decoder
        and model.has_decoder
        and has_dec_embed
        and not has_dec_head
        and bool(getattr(dec_cfg, "tie_word_embeddings", False))
        and hasattr(model.decoder_lm, "tie_weights")
    )

    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    missing_set = set(missing) & trainable_names
    if will_tie_head:
        missing_set.discard(_DECODER_LM_HEAD_KEY)
    missing_trainable = sorted(missing_set)
    unexpected_sorted = sorted(unexpected)
    if missing_trainable or unexpected_sorted:
        raise RuntimeError(
            f"{context} mismatch: missing_trainable={missing_trainable[:20]} "
            f"(n={len(missing_trainable)}), unexpected={unexpected_sorted[:20]} "
            f"(n={len(unexpected_sorted)}). Refusing to load with uninitialized "
            "or ignored weights."
        )

    if will_tie_head:
        model.decoder_lm.tie_weights()  # type: ignore[operator]

    return list(missing), unexpected_sorted


def remap_model_paths(cfg: VAEConfig, model_root: str | os.PathLike[str]) -> VAEConfig:
    """Return a copy of ``cfg`` with backbone names remapped under ``model_root``.

    Useful in offline or relocated environments where a checkpoint's recorded
    backbone paths live under a different directory (mapped by basename).
    """
    root = Path(model_root)
    updates: dict[str, str] = {}
    for field_name in ("model_name", "encoder_model_name", "decoder_model_name"):
        value = getattr(cfg, field_name)
        if value:
            updates[field_name] = str(root / Path(value.rstrip("/")).name)
    return replace(cfg, **updates)


def save_pretrained(
    model: CausalRegisterVAE,
    save_directory: str | os.PathLike[str],
    *,
    trainable_only: bool = True,
    save_tokenizer: bool = False,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a :class:`CausalRegisterVAE` to ``save_directory`` using ``safetensors``."""
    out_dir = Path(save_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    state = extract_state_dict(model, trainable_only=trainable_only)
    weights_path = out_dir / WEIGHTS_FILENAME
    save_file(state, str(weights_path), metadata={"format": "pt", "latentflow": __version__})

    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "latentflow_version": __version__,
        "architecture": "CausalRegisterVAE",
        "trainable_only": trainable_only,
        "envelope_num_registers": int(model.register_emb.num_embeddings),
        "runtime_state": {
            "chunk_size": int(model.chunk_size),
            "num_registers": int(model.num_registers),
            "num_chunks": int(model.num_chunks),
        },
        "config": model.config.to_dict(),
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata

    config_path = out_dir / CONFIG_FILENAME
    config_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if save_tokenizer:
        model.tokenizer.save_pretrained(str(out_dir))

    n_elems = sum(t.numel() for t in state.values())
    logger.info(
        "Saved CR-VAE to %s (%d tensors, %.2fM params, trainable_only=%s).",
        out_dir,
        len(state),
        n_elems / 1e6,
        trainable_only,
    )
    return out_dir


def read_checkpoint_config(
    save_directory: str | os.PathLike[str],
) -> tuple[VAEConfig, dict[str, Any]]:
    """Read ``config.json`` from a saved CR-VAE directory."""
    path = Path(save_directory)
    if path.is_file() and path.suffix == ".pt":
        raise ValueError(
            f"{path} is a legacy .pt checkpoint. Convert it to safetensors first "
            "with `python tools/convert_checkpoint.py --ckpt <in.pt> --out <dir>`."
        )
    config_path = path / CONFIG_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {CONFIG_FILENAME} in {path}.")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={version!r} in {config_path} "
            f"(expected {CHECKPOINT_FORMAT_VERSION})."
        )
    cfg = VAEConfig.from_dict(payload["config"])
    return cfg, payload


def load_pretrained(
    cls: type[CausalRegisterVAE],
    save_directory: str | os.PathLike[str],
    *,
    load_decoder: bool = True,
    model_root: str | os.PathLike[str] | None = None,
    device: torch.device | str | None = None,
    model_dtype: str | None = None,
) -> CausalRegisterVAE:
    """Instantiate and load a :class:`CausalRegisterVAE` from ``save_directory``."""
    ckpt_dir = Path(save_directory)
    cfg, payload = read_checkpoint_config(ckpt_dir)
    weights_path = ckpt_dir / WEIGHTS_FILENAME
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {WEIGHTS_FILENAME} in {ckpt_dir}.")

    if model_root is not None:
        cfg = remap_model_paths(cfg, model_root)
    if model_dtype is not None:
        cfg = replace(cfg, model_dtype=model_dtype)

    state = load_file(str(weights_path), device="cpu")
    envelope_nr = int(payload.get("envelope_num_registers", cfg.num_registers))
    if "register_emb.weight" in state:
        envelope_nr = int(state["register_emb.weight"].shape[0])

    # Initialize with the envelope register count so register_emb matches the
    # saved tensor, then resize to the saved runtime stage (for curriculum runs).
    init_cfg = cfg
    if envelope_nr != cfg.num_registers:
        init_cs = (
            max(cfg.chunk_size, envelope_nr)
            if cfg.position_mode == "interleaved"
            else cfg.chunk_size
        )
        init_cfg = replace(cfg, chunk_size=init_cs, num_registers=envelope_nr)

    model = cls(init_cfg, load_decoder=load_decoder)
    if cfg.use_prefix:
        model.setup_tokenizer(model.tokenizer)

    load_vae_state_dict(
        model,
        state,
        load_decoder=load_decoder,
        context=f"from_pretrained({ckpt_dir})",
    )

    runtime = payload.get("runtime_state") or {}
    rt_cs = int(runtime.get("chunk_size", cfg.chunk_size))
    rt_nr = int(runtime.get("num_registers", cfg.num_registers))
    rt_nc = int(runtime.get("num_chunks", cfg.num_chunks))
    if (rt_cs, rt_nr, rt_nc) != (model.chunk_size, model.num_registers, model.num_chunks):
        model.resize_chunks(rt_cs, rt_nr, rt_nc)
    model.config = cfg

    if device is not None:
        model = model.to(device)
    return model
