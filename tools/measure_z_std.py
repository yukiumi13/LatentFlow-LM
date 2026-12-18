"""Measure CR-VAE encoder latent statistics for downstream ``scale_factor``.

Loads the checkpoint in encode-only mode (``load_decoder=False``), encodes
validation examples, and computes statistics strictly over **non-padding
content-chunk registers** (empty padding chunks collapse toward the prior and
would otherwise bias ``std(z)`` and inflate ``scale_factor = 1 / std(z)``).

Example:
    python tools/measure_z_std.py path/to/ckpt_best \\
        --dataset-yaml configs/eval_vae/openr1.yaml --num-samples 512
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from latentflow._logging import configure_logging
from latentflow.cli.eval_vae import _load_run_config, _resolve_dataset_spec
from latentflow.data import (
    ChunkedTextCollator,
    PrefixBatchCollator,
    build_dataset,
    make_cot_tokenize_fn,
    make_prefix_tokenize_fn,
    prepare_vae_tokenizer,
    split_train_val,
)
from latentflow.vae import CausalRegisterVAE

logger = logging.getLogger(__name__)
_FIELD_INDEX = {"question": 0, "cot": 1, "answer": 2}


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path, help="CR-VAE checkpoint directory.")
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--max-raw", type=int, default=4000)
    parser.add_argument("--num-proc", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--num-registers", type=int, default=None)
    parser.add_argument("--num-chunks", type=int, default=None)
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args(argv)

    ckpt_dir = args.checkpoint.resolve()
    run_cfg = _load_run_config(ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CausalRegisterVAE.from_pretrained(
        ckpt_dir, load_decoder=False, model_root=args.model_root, device=device
    )
    model.eval()
    if any(v is not None for v in (args.chunk_size, args.num_registers, args.num_chunks)):
        model.resize_chunks(
            args.chunk_size or model.chunk_size,
            args.num_registers or model.num_registers,
            args.num_chunks or model.num_chunks,
        )

    use_prefix = model.config.use_prefix
    source_spec, tok_opts = _resolve_dataset_spec(run_cfg, args.dataset_yaml, args.data_root)
    tokenizer, pad_id, latent_start_id = prepare_vae_tokenizer(
        model.encoder_model_name, use_prefix=use_prefix
    )
    max_text = int(tok_opts["max_text_tokens"]) or model.total_text_tokens
    max_q = int(tok_opts["max_question_tokens"])
    if use_prefix and model.prefix_offset > 0:
        max_q = min(max_q, model.prefix_offset)

    source = build_dataset(source_spec)
    raw = source.load_raw()
    if args.max_raw is not None and len(raw) > args.max_raw:
        raw = raw.select(range(args.max_raw))

    if use_prefix:
        assert latent_start_id is not None
        tok_fn = make_prefix_tokenize_fn(
            tokenizer,
            source.extract,
            max_question_tokens=max_q,
            max_cot_tokens=max_text,
            max_answer_tokens=int(tok_opts["max_answer_tokens"]),
            column_names=raw.column_names,
            chunk_size=model.chunk_size,
            question_suffix=[latent_start_id],
            cot_floor_align=source.cot_floor_align,
        )
        collator: Any = PrefixBatchCollator(pad_id, model.chunk_size)
    else:
        tok_fn = make_cot_tokenize_fn(
            tokenizer,
            source.extract,
            _FIELD_INDEX[str(tok_opts["extract_field"])],
            max_text,
            model.chunk_size,
        )
        collator = ChunkedTextCollator(pad_id, pad_to_multiple_of=model.chunk_size)

    tokenized = raw.map(
        tok_fn,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=raw.column_names,
        desc="Tokenizing",
    )
    _, val_data = split_train_val(tokenized, int(tok_opts["val_size"]), seed=42)

    n_actual = min(args.num_samples, len(val_data))
    indices = np.random.default_rng(args.seed).choice(len(val_data), size=n_actual, replace=False)
    mb = max(1, args.micro_batch)

    mu_parts: list[torch.Tensor] = []
    logvar_parts: list[torch.Tensor] = []
    n_pad_regs = 0
    n_total_regs = 0

    for start in range(0, n_actual, mb):
        batch = collator([val_data[int(i)] for i in indices[start : start + mb]])
        if use_prefix:
            text_ids = batch["cot_ids"].to(device)
            text_mask = batch["cot_mask"].to(device)
            p_ids = batch["question_ids"].to(device)
            p_mask = batch["question_mask"].to(device)
        else:
            text_ids = batch["input_ids"].to(device)
            text_mask = batch["attention_mask"].to(device)
            p_ids = None
            p_mask = None

        with torch.no_grad():
            post = model.encode(text_ids, prefix_ids=p_ids, prefix_mask=p_mask)

        bsz, n_regs, dim = post.mu.shape
        nr = model.num_registers
        chunk_mask = text_mask.view(bsz, n_regs // nr, -1).any(dim=-1)
        reg_mask = chunk_mask.repeat_interleave(nr, dim=1)
        n_pad_regs += int((~reg_mask).sum().item())
        n_total_regs += int(reg_mask.numel())
        mu_parts.append(post.mu.float()[reg_mask].reshape(-1, dim).cpu())
        logvar_parts.append(post.logvar.float()[reg_mask].reshape(-1, dim).cpu())

    mu = torch.cat(mu_parts, dim=0)
    sigma = (0.5 * torch.cat(logvar_parts, dim=0)).exp()
    z_std = float(mu.std().item())
    scale_factor = 1.0 / max(z_std, 1e-6)
    per_dim_std = mu.std(dim=0)

    print(f"Content registers: {mu.shape[0]} (latent_dim={mu.shape[1]})")
    print(
        f"Dropped pad-chunk registers: {n_pad_regs}/{n_total_regs} "
        f"({100.0 * n_pad_regs / max(n_total_regs, 1):.1f}%)"
    )
    print(f"  mu |mean|         : {mu.abs().mean().item():.6f}")
    print(f"  mu marginal std   : {z_std:.6f}")
    print(
        f"  mu per-dim std    : mean={per_dim_std.mean().item():.6f} "
        f"min={per_dim_std.min().item():.6f} max={per_dim_std.max().item():.6f}"
    )
    print(f"  mu DC offset (rms): {mu.mean(dim=0).pow(2).mean().sqrt().item():.6f}")
    print(f"  mu rms            : {mu.pow(2).mean().sqrt().item():.6f}")
    print(f"  posterior sigma   : mean={sigma.mean().item():.6f} std={sigma.std().item():.6f}")
    print(f"Recommended scale_factor = 1 / std = {scale_factor:.4f}")


if __name__ == "__main__":
    main()
