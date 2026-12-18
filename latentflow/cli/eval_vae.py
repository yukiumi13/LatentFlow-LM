"""CLI entrypoint for evaluating CR-VAE reconstruction fidelity.

Supports both autoregressive (``parallel_decode=False``) and single-forward
parallel (``parallel_decode=True``) decoding; ``--decode-mode auto`` (default)
selects the mode matching the checkpoint's ``parallel_decode`` setting.

Examples:
    # Evaluate a training checkpoint on its own validation split
    latentflow-eval-vae outputs/vae/my_run/ckpt_best --num-samples 512

    # Evaluate a standalone checkpoint on an explicit dataset YAML
    latentflow-eval-vae path/to/crvae_ckpt \\
        --dataset-yaml configs/eval_vae/openmathreasoning.yaml \\
        --num-samples 512 --max-raw 20000 --dump-jsonl recon.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from latentflow._logging import configure_logging
from latentflow.data import (
    ChunkedTextCollator,
    PrefixBatchCollator,
    build_dataset,
    make_cot_tokenize_fn,
    make_prefix_tokenize_fn,
    prepare_vae_tokenizer,
    split_train_val,
)
from latentflow.training.checkpointing import read_trainer_state
from latentflow.vae import (
    CausalRegisterVAE,
    ReconstructionSample,
    format_samples_html,
    plot_decoder_mask,
    reconstruct_batch,
)
from latentflow.vae.decoding import resolve_decode_mode

logger = logging.getLogger(__name__)

_FIELD_INDEX = {"question": 0, "cot": 1, "answer": 2}
_HTML_SAMPLE_CAP = 32


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latentflow-eval-vae",
        description="Evaluate reconstruction accuracy and latent statistics of a CR-VAE checkpoint.",
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Path to a CR-VAE checkpoint directory (config.json + model.safetensors).",
    )
    parser.add_argument(
        "--dataset-yaml",
        type=Path,
        default=None,
        help="Explicit dataset YAML (must define 'kind' and 'name'). Required "
        "when the checkpoint has no sibling/parent training config.yaml.",
    )
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument(
        "--max-raw",
        type=int,
        default=None,
        help="Optional cap on raw rows before tokenization (speeds up small evals).",
    )
    parser.add_argument("--num-proc", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--decode-mode",
        choices=("auto", "ar", "parallel"),
        default="auto",
        help="Decoding path ('auto' uses 'parallel' when parallel_decode=True, else 'ar').",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Allow --decode-mode mismatched with the checkpoint's parallel_decode setting.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (<= 0 for greedy decoding).",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--sample-latent",
        action="store_true",
        help="Sample z ~ q(z | x) instead of using the posterior mean mu.",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=1,
        help="Number of reconstruction rounds (used when --sample-latent is set).",
    )
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--num-registers", type=int, default=None)
    parser.add_argument("--num-chunks", type=int, default=None)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Remap backbone names in config.json to <model-root>/<basename> "
        "for offline or relocated model directories.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Remap dataset.name to <data-root>/<basename>.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for optional HTML/mask outputs (defaults to <checkpoint>/eval).",
    )
    parser.add_argument(
        "--dump-jsonl",
        type=Path,
        default=None,
        help="Write per-sample {src, recon, token_acc, n_chunks, n_content, decode_mode} JSONL.",
    )
    parser.add_argument("--save-html", action="store_true", help="Write an HTML diff report.")
    parser.add_argument(
        "--plot-mask", action="store_true", help="Save decoder_mask.png (needs [viz])."
    )
    parser.add_argument("--wandb", action="store_true", help="Log summary metrics to W&B.")
    parser.add_argument("--wandb-project", type=str, default=None)
    return parser


def _load_run_config(ckpt_dir: Path) -> dict[str, Any]:
    """Load an adjacent training ``config.yaml`` if present (else ``{}``)."""
    for candidate in (ckpt_dir / "config.yaml", ckpt_dir.parent / "config.yaml"):
        if candidate.is_file():
            loaded = OmegaConf.to_container(OmegaConf.load(candidate), resolve=True)
            if isinstance(loaded, dict):
                return loaded
    return {}


def _resolve_dataset_spec(
    run_cfg: dict[str, Any],
    dataset_yaml: Path | None,
    data_root: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(source_spec, tokenize_opts)`` without leaking training dataset identity."""
    base_ds = dict(run_cfg.get("dataset") or {})
    tok_opts = {
        "extract_field": base_ds.get("extract_field", "cot"),
        "max_text_tokens": int(base_ds.get("max_text_tokens", 0) or 0),
        "max_question_tokens": int(base_ds.get("max_question_tokens", 256)),
        "max_answer_tokens": int(base_ds.get("max_answer_tokens", 256)),
        "val_size": int(base_ds.get("val_size", 2000)),
    }

    if dataset_yaml is not None:
        override = OmegaConf.to_container(OmegaConf.load(dataset_yaml), resolve=True)
        if not isinstance(override, dict):
            raise ValueError(f"{dataset_yaml} must contain a YAML mapping.")
        if not override.get("kind") or not override.get("name"):
            raise ValueError(
                f"{dataset_yaml} must explicitly specify both 'kind' and 'name' "
                "to avoid silently evaluating the checkpoint's training dataset."
            )
        source_spec = dict(override)
        for key in tok_opts:
            if key in override:
                tok_opts[key] = override[key]
    else:
        if not base_ds.get("kind"):
            raise ValueError(
                "No training config.yaml found next to the checkpoint; "
                "pass --dataset-yaml explicitly."
            )
        source_spec = base_ds

    if data_root is not None and source_spec.get("name"):
        source_spec["name"] = str(data_root / Path(str(source_spec["name"]).rstrip("/")).name)
    return source_spec, tok_opts


def _write_jsonl(
    path: Path,
    samples: list[ReconstructionSample],
    tokenizer: Any,
    pad_token_id: int,
    decode_mode: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            # Strip trailing padding only so interior occurrences of
            # pad_token_id never desynchronize src and recon.
            nonpad = (s.orig_ids != pad_token_id).nonzero(as_tuple=False)
            n_tok = int(nonpad[-1].item()) + 1 if nonpad.numel() > 0 else 0
            record = {
                "src": tokenizer.decode(s.orig_ids[:n_tok]),
                "recon": tokenizer.decode(s.recon_ids[:n_tok]),
                "token_acc": s.token_acc,
                "n_chunks": s.num_content_chunks,
                "n_content": s.num_content_tokens,
                "kl": s.kl,
                "std_mean": s.std_mean,
                "content_std_mean": s.content_std_mean,
                "decode_mode": decode_mode,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Run CR-VAE reconstruction evaluation."""
    configure_logging()
    args = _build_parser().parse_args(argv)
    torch.manual_seed(args.seed)

    ckpt_dir = args.checkpoint.resolve()
    run_cfg = _load_run_config(ckpt_dir)
    trainer_state = read_trainer_state(ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CausalRegisterVAE.from_pretrained(
        ckpt_dir, load_decoder=True, model_root=args.model_root, device=device
    )
    model.eval()

    if any(v is not None for v in (args.chunk_size, args.num_registers, args.num_chunks)):
        model.resize_chunks(
            args.chunk_size or model.chunk_size,
            args.num_registers or model.num_registers,
            args.num_chunks or model.num_chunks,
        )

    decode_mode = resolve_decode_mode(
        args.decode_mode, model.parallel_decode, allow_mismatch=args.allow_mismatch
    )
    use_prefix = model.config.use_prefix
    logger.info(
        "Loaded %s (iter=%d) | c%dr%dx%d mask=%s pos=%s prefix=%s parallel=%s dec_drop=%.2f decode=%s",
        ckpt_dir,
        trainer_state.iter_num,
        model.chunk_size,
        model.num_registers,
        model.num_chunks,
        model.mask_mode,
        model.position_mode,
        use_prefix,
        model.parallel_decode,
        model.decoder_token_dropout,
        decode_mode,
    )

    source_spec, tok_opts = _resolve_dataset_spec(run_cfg, args.dataset_yaml, args.data_root)
    tokenizer, pad_id, latent_start_id = prepare_vae_tokenizer(
        model.encoder_model_name, use_prefix=use_prefix
    )
    max_text_tokens = int(tok_opts["max_text_tokens"]) or model.total_text_tokens
    max_q = int(tok_opts["max_question_tokens"])
    if use_prefix and model.prefix_offset > 0 and max_q > model.prefix_offset:
        logger.warning(
            "Clamping max_question_tokens from %d to model.prefix_offset=%d.",
            max_q,
            model.prefix_offset,
        )
        max_q = model.prefix_offset

    source = build_dataset(source_spec)
    raw = source.load_raw()
    if args.max_raw is not None and len(raw) > args.max_raw:
        raw = raw.select(range(args.max_raw))
        logger.info("Capped raw dataset to %d rows (--max-raw).", args.max_raw)

    if use_prefix:
        assert latent_start_id is not None
        tok_fn = make_prefix_tokenize_fn(
            tokenizer,
            source.extract,
            max_question_tokens=max_q,
            max_cot_tokens=max_text_tokens,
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
            max_text_tokens,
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

    n_samples = min(args.num_samples, len(val_data))
    if n_samples < args.num_samples:
        logger.warning(
            "Requested %d samples, val pool has %d; clamping.", args.num_samples, n_samples
        )
    indices = np.random.default_rng(args.seed).choice(len(val_data), size=n_samples, replace=False)

    out_dir = args.output_dir or (ckpt_dir / "eval")
    if args.plot_mask:
        import matplotlib.pyplot as plt

        out_dir.mkdir(parents=True, exist_ok=True)
        fig = plot_decoder_mask(
            model.chunk_size, model.num_registers, model.num_chunks, model.mask_mode
        )
        mask_path = out_dir / "decoder_mask.png"
        fig.savefig(mask_path, dpi=150)
        plt.close(fig)
        logger.info("Saved decoder mask plot to %s", mask_path)

    mb = max(1, args.micro_batch)
    n_batches = (n_samples + mb - 1) // mb
    num_rounds = args.num_rounds if args.sample_latent else 1
    all_rounds: list[list[ReconstructionSample]] = []

    for r in range(num_rounds):
        label = f"sample #{r + 1}" if args.sample_latent else "mu"
        round_samples: list[ReconstructionSample] = []
        for bi in range(n_batches):
            sub = indices[bi * mb : (bi + 1) * mb]
            batch = collator([val_data[int(i)] for i in sub])
            if use_prefix:
                input_ids = batch["cot_ids"].to(device)
                p_ids = batch["question_ids"].to(device)
                p_mask = batch["question_mask"].to(device)
            else:
                input_ids = batch["input_ids"].to(device)
                p_ids = None
                p_mask = None

            round_samples.extend(
                reconstruct_batch(
                    model,
                    input_ids,
                    tokenizer,
                    pad_token_id=pad_id,
                    prefix_ids=p_ids,
                    prefix_mask=p_mask,
                    mode=decode_mode,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    sample_latent=args.sample_latent,
                    allow_mismatch=args.allow_mismatch,
                )
            )
            running = float(np.mean([s.token_acc for s in round_samples]))
            logger.info(
                "Round %d/%d batch %d/%d (%d/%d) running_acc=%.2f%%",
                r + 1,
                num_rounds,
                bi + 1,
                n_batches,
                len(round_samples),
                n_samples,
                100.0 * running,
            )

        all_rounds.append(round_samples)
        accs = [s.token_acc for s in round_samples]
        kls = [s.kl for s in round_samples]
        stds = [s.std_mean for s in round_samples]
        cstds = [s.content_std_mean for s in round_samples]
        print(
            f"Round {r + 1}/{num_rounds} ({label}, decode={decode_mode}, n={len(round_samples)}): "
            f"token_acc={100 * np.mean(accs):.2f}% ± {100 * np.std(accs):.2f}% | "
            f"kl={np.mean(kls):.4f} ± {np.std(kls):.4f} | "
            f"std={np.mean(stds):.4f} | content_std={np.mean(cstds):.4f}"
        )

    last_round = all_rounds[-1]
    if args.dump_jsonl is not None:
        _write_jsonl(args.dump_jsonl, last_round, tokenizer, pad_id, decode_mode)
        logger.info("Wrote %d records to %s", len(last_round), args.dump_jsonl)

    html_body: str | None = None
    if args.save_html or args.wandb:
        capped = [rs[:_HTML_SAMPLE_CAP] for rs in all_rounds]
        title = (
            f"CR-VAE @ iter {trainer_state.iter_num} "
            f"(decode={decode_mode}, showing {len(capped[0])}/{len(last_round)})"
        )
        html_body = format_samples_html(
            capped,
            title,
            tokenizer=tokenizer,
            chunk_size=model.chunk_size,
            num_registers=model.num_registers,
            pad_token_id=pad_id,
        )

    if args.save_html and html_body is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        html_path = out_dir / f"samples_{trainer_state.iter_num:06d}_{decode_mode}_{ts}.html"
        html_path.write_text(
            f"<!doctype html><html><head><meta charset='utf-8'></head>"
            f"<body>{html_body}</body></html>\n",
            encoding="utf-8",
        )
        logger.info("Saved HTML report to %s", html_path)

    if args.wandb:
        import wandb

        env_cfg = run_cfg.get("env") or {}
        project = args.wandb_project or env_cfg.get("wandb_project", "latentflow-vae")
        run = wandb.init(project=project, name=f"eval-{ckpt_dir.name}", dir=str(out_dir))
        run.summary["eval/decode_mode"] = decode_mode
        run.summary["eval/token_acc"] = float(np.mean([s.token_acc for s in last_round]))
        run.summary["eval/kl"] = float(np.mean([s.kl for s in last_round]))
        run.summary["eval/std_mean"] = float(np.mean([s.std_mean for s in last_round]))
        run.summary["eval/content_std_mean"] = float(
            np.mean([s.content_std_mean for s in last_round])
        )
        if html_body is not None:
            run.summary["eval/samples"] = wandb.Html(html_body)
        wandb.finish()


if __name__ == "__main__":
    main()
