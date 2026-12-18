"""Distributed CR-VAE training loop built on Hugging Face Accelerate."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from latentflow.data import (
    ChunkedTextCollator,
    PrefixBatchCollator,
    build_dataset,
    make_cot_tokenize_fn,
    make_prefix_tokenize_fn,
    prepare_vae_tokenizer,
    split_train_val,
)
from latentflow.training.checkpointing import (
    CheckpointManager,
    TrainerState,
    resume_model_weights,
)
from latentflow.training.config import RunConfig
from latentflow.training.schedules import CurriculumSchedule, cosine_lr
from latentflow.vae import CausalRegisterVAE, format_samples_html, reconstruct_batch

logger = logging.getLogger(__name__)

_MP_MAP = {"bfloat16": "bf16", "float16": "fp16", "no": "no"}
_FIELD_INDEX = {"question": 0, "cot": 1, "answer": 2}


def _cycle_dataloader(dataloader: DataLoader[Any]) -> Iterator[dict[str, Any]]:
    """Yield batches indefinitely, advancing ``set_epoch`` when supported."""
    epoch = 0
    while True:
        sampler = getattr(dataloader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        yield from dataloader
        epoch += 1


def _build_optimizer(model: CausalRegisterVAE, cfg: RunConfig) -> torch.optim.AdamW:
    """Build AdamW applying weight decay only to >= 2D trainable tensors."""
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim >= 2 else no_decay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.learning_rate,
        betas=(cfg.train.beta1, cfg.train.beta2),
    )


def _forward_kwargs(batch: dict[str, Any], *, use_prefix: bool) -> dict[str, Any]:
    if use_prefix:
        return {
            "input_ids": batch["cot_ids"],
            "labels": batch["cot_labels"],
            "prefix_ids": batch["question_ids"],
            "prefix_mask": batch["question_mask"],
        }
    return {"input_ids": batch["input_ids"], "labels": batch["labels"]}


def _auto_tags(cfg: RunConfig) -> list[str]:
    if cfg.env.wandb_tags:
        return [t.strip() for t in cfg.env.wandb_tags.split(",") if t.strip()]
    tags = [
        f"c{cfg.model.chunk_size}-r{cfg.model.num_registers}-x{cfg.model.num_chunks}",
        cfg.model.mask_mode,
        "frozen-dec" if cfg.model.freeze_decoder else "train-dec",
        cfg.dataset.name.rsplit("/", 1)[-1],
    ]
    if cfg.model.latent_dim:
        tags.append(f"dz{cfg.model.latent_dim}")
    if cfg.model.parallel_decode:
        tags.append("parallel")
    elif cfg.model.decoder_token_dropout > 0:
        tags.append(f"dec-drop{cfg.model.decoder_token_dropout:g}")
    return tags


class VAETrainer:
    """Orchestrates dataset preparation, training, evaluation, and checkpointing."""

    def __init__(self, cfg: RunConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.use_prefix = cfg.model.use_prefix
        self.max_text_tokens = cfg.dataset.max_text_tokens or cfg.model.total_text_tokens

        # Validate curriculum before spending time loading data or weights.
        if cfg.train.curriculum:
            CurriculumSchedule.from_specs(
                cfg.train.curriculum_stages,
                total_text_tokens=cfg.model.total_text_tokens,
                max_num_registers=cfg.model.num_registers,
            )

        pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=cfg.env.dist_timeout_minutes))
        self.accelerator = Accelerator(
            gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
            mixed_precision=_MP_MAP[cfg.train.mixed_precision],
            log_with="wandb" if cfg.env.wandb_log else None,
            kwargs_handlers=[pg_kwargs],
        )
        set_seed(cfg.train.seed)
        self.out_dir = Path(cfg.env.output_dir)
        self.ckpt_mgr = CheckpointManager(
            self.out_dir,
            max_checkpoints=cfg.eval.max_checkpoints,
            use_symlinks=cfg.env.ckpt_symlinks,
        )

    def _prepare_data(self) -> tuple[Any, int, DataLoader[Any], DataLoader[Any], Any, Any, int]:
        cfg = self.cfg
        tokenizer, pad_id, latent_start_id = prepare_vae_tokenizer(
            cfg.model.resolved_encoder_name, use_prefix=self.use_prefix
        )
        if self.use_prefix and self.accelerator.is_main_process:
            logger.info(
                "Registered %s token (id=%s).", CausalRegisterVAE.LATENT_START, latent_start_id
            )

        # Rank 0 populates the on-disk HF dataset cache first; peers then reuse it.
        with self.accelerator.main_process_first():
            source = build_dataset(asdict(cfg.dataset))
            raw = source.load_raw()
            if self.use_prefix:
                assert latent_start_id is not None
                tok_fn = make_prefix_tokenize_fn(
                    tokenizer,
                    source.extract,
                    max_question_tokens=cfg.dataset.max_question_tokens,
                    max_cot_tokens=self.max_text_tokens,
                    max_answer_tokens=cfg.dataset.max_answer_tokens,
                    column_names=raw.column_names,
                    chunk_size=cfg.model.chunk_size,
                    question_suffix=[latent_start_id],
                    cot_floor_align=source.cot_floor_align,
                )
            else:
                tok_fn = make_cot_tokenize_fn(
                    tokenizer,
                    source.extract,
                    _FIELD_INDEX[cfg.dataset.extract_field],
                    self.max_text_tokens,
                    cfg.model.chunk_size,
                )
            tokenized = raw.map(
                tok_fn,
                batched=True,
                num_proc=cfg.dataset.num_proc,
                remove_columns=raw.column_names,
                desc="Tokenizing",
            )

        train_ds, val_ds = split_train_val(tokenized, cfg.dataset.val_size)
        if self.use_prefix:
            collator: Any = PrefixBatchCollator(pad_id, cfg.model.chunk_size)
        else:
            pad_bucket = cfg.model.chunk_size * cfg.dataset.pad_bucket_chunks
            collator = ChunkedTextCollator(pad_id, pad_to_multiple_of=pad_bucket)

        pin_mem = torch.cuda.is_available()
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            pin_memory=pin_mem,
            drop_last=True,
            collate_fn=collator,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            pin_memory=pin_mem,
            collate_fn=collator,
        )
        if self.accelerator.is_main_process:
            logger.info(
                "Dataset %s: %s raw -> %s tokenized (train=%s, val=%s).",
                cfg.dataset.name,
                f"{len(raw):,}",
                f"{len(tokenized):,}",
                f"{len(train_ds):,}",
                f"{len(val_ds):,}",
            )
        return tokenizer, pad_id, train_loader, val_loader, val_ds, collator, len(train_ds)

    def _init_tracking(self) -> None:
        cfg = self.cfg
        if not cfg.env.wandb_log:
            return
        self.accelerator.init_trackers(
            project_name=cfg.env.wandb_project,
            config=asdict(cfg),
            init_kwargs={
                "wandb": {
                    "name": cfg.env.run_name,
                    "tags": _auto_tags(cfg),
                    "dir": str(self.out_dir.resolve()),
                }
            },
        )

    @torch.no_grad()
    def _estimate_loss(
        self,
        model: Any,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
    ) -> dict[str, dict[str, float]]:
        model.eval()
        out: dict[str, dict[str, float]] = {}
        try:
            for split_name, loader in (("train", train_loader), ("val", val_loader)):
                buckets: dict[str, list[float]] = {
                    "total": [],
                    "ce": [],
                    "kl": [],
                    "acc": [],
                    "std_mean": [],
                    "token_entropy": [],
                }
                for step, batch in enumerate(loader):
                    if step >= self.cfg.eval.eval_iters:
                        break
                    kwargs = _forward_kwargs(batch, use_prefix=self.use_prefix)
                    result = model(**kwargs, compute_entropy=True)
                    preds = result.logits.argmax(dim=-1)
                    valid = kwargs["labels"] != -100
                    n_valid = int(valid.sum().item())
                    n_correct = int(((preds == kwargs["input_ids"]) & valid).sum().item())

                    buckets["total"].append(float(result.loss.item()))
                    buckets["ce"].append(float(result.ce_loss.item()))
                    buckets["kl"].append(float(result.kl_loss.item()))
                    buckets["acc"].append(n_correct / n_valid if n_valid > 0 else 0.0)
                    buckets["std_mean"].append(float(result.std_mean.item()))
                    if result.token_entropy is not None:
                        buckets["token_entropy"].append(float(result.token_entropy.item()))
                out[split_name] = {k: float(np.mean(v)) if v else 0.0 for k, v in buckets.items()}
        finally:
            model.train()
        return out

    def _log_samples(
        self,
        raw_model: CausalRegisterVAE,
        val_ds: Any,
        collator: Any,
        tokenizer: Any,
        pad_id: int,
        iter_num: int,
    ) -> None:
        # Read from the unwrapped val_ds to avoid triggering distributed RNG
        # synchronization inside the Accelerate-wrapped DataLoader on rank 0.
        n = min(self.cfg.eval.num_samples, len(val_ds))
        indices = torch.randperm(len(val_ds))[:n].tolist()
        batch = collator([val_ds[int(i)] for i in indices])
        device = self.accelerator.device
        if self.use_prefix:
            input_ids = batch["cot_ids"].to(device)
            prefix_ids = batch["question_ids"].to(device)
            prefix_mask = batch["question_mask"].to(device)
        else:
            input_ids = batch["input_ids"].to(device)
            prefix_ids = None
            prefix_mask = None

        samples = reconstruct_batch(
            raw_model,
            input_ids,
            tokenizer,
            pad_token_id=pad_id,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            mode="auto",
            temperature=0.0,
        )
        logger.info(
            "[Samples] iter %d (mean acc=%.2f%%)",
            iter_num,
            100.0 * np.mean([s.token_acc for s in samples]),
        )
        for idx, s in enumerate(samples):
            logger.info("  [%d] orig : %s", idx, s.orig_text[:200])
            logger.info("  [%d] recon: %s", idx, s.recon_text[:200])

        if self.cfg.env.wandb_log:
            import wandb

            html = format_samples_html(
                samples,
                f"Samples @ iter {iter_num}",
                tokenizer=tokenizer,
                chunk_size=raw_model.chunk_size,
                num_registers=raw_model.num_registers,
                pad_token_id=pad_id,
            )
            self.accelerator.log({"samples": wandb.Html(html)}, step=iter_num)

    def run(self) -> Path:
        """Execute the full training run and return the output directory."""
        cfg = self.cfg
        acc = self.accelerator

        if acc.is_main_process:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(OmegaConf.create(asdict(cfg)), self.out_dir / "config.yaml")
            logger.info(
                "CR-VAE training: model=%s c%dr%dx%d mask=%s pos=%s parallel=%s dec_drop=%.2f procs=%d out=%s",
                cfg.model.resolved_encoder_name,
                cfg.model.chunk_size,
                cfg.model.num_registers,
                cfg.model.num_chunks,
                cfg.model.mask_mode,
                cfg.model.position_mode,
                cfg.model.parallel_decode,
                cfg.model.decoder_token_dropout,
                acc.num_processes,
                self.out_dir,
            )

        tokenizer, pad_id, train_loader, val_loader, val_ds, collator, num_train = (
            self._prepare_data()
        )
        self._init_tracking()

        model = CausalRegisterVAE(cfg.model, load_decoder=True)
        if self.use_prefix:
            model.setup_tokenizer(tokenizer)

        state = TrainerState()
        if cfg.env.resume_from:
            state = resume_model_weights(model, cfg.env.resume_from)
        iter_num = state.iter_num
        best_val_loss = state.best_val_loss
        lr_offset = iter_num if cfg.env.resume_reset_lr else state.lr_offset

        schedule = CurriculumSchedule()
        if cfg.train.curriculum:
            sched_offset = iter_num if cfg.train.curriculum_resume_restart else 0
            schedule = CurriculumSchedule.from_specs(
                cfg.train.curriculum_stages,
                total_text_tokens=cfg.model.total_text_tokens,
                max_num_registers=cfg.model.num_registers,
                start_offset=sched_offset,
            )
            if schedule:
                stage = schedule.stage_at(iter_num)
                model.resize_chunks(stage.chunk_size, stage.num_registers, stage.num_chunks)
                if acc.is_main_process:
                    for s in schedule.stages:
                        logger.info(
                            "  curriculum iter %6d -> c%dr%dx%d",
                            s.start_iter,
                            s.chunk_size,
                            s.num_registers,
                            s.num_chunks,
                        )

        optimizer = _build_optimizer(model, cfg)
        model, optimizer, train_loader, val_loader = acc.prepare(
            model, optimizer, train_loader, val_loader
        )

        eff_batch = cfg.train.batch_size * cfg.train.gradient_accumulation_steps * acc.num_processes
        iters_per_epoch = max(1, (num_train + eff_batch - 1) // eff_batch)
        epoch_iters = cfg.train.num_epochs * iters_per_epoch + lr_offset
        max_iters = max(epoch_iters, schedule.last_start_iter)
        if acc.is_main_process:
            logger.info(
                "Schedule: %d epoch(s), max_iters=%s, effective_batch=%d, lr_offset=%d.",
                cfg.train.num_epochs,
                f"{max_iters:,}",
                eff_batch,
                lr_offset,
            )

        start_iter = iter_num
        transition_saves = schedule.transition_saves()
        train_iter = _cycle_dataloader(train_loader)
        t_start = t_prev = time.perf_counter()

        while iter_num <= max_iters:
            if schedule:
                if (
                    cfg.eval.save_curriculum_ckpts
                    and iter_num > start_iter
                    and iter_num in transition_saves
                    and acc.is_main_process
                ):
                    self.ckpt_mgr.save_curriculum_stage(
                        acc.unwrap_model(model),
                        TrainerState(iter_num, best_val_loss, lr_offset),
                        transition_saves[iter_num],
                    )
                raw = acc.unwrap_model(model)
                stage = schedule.stage_at(iter_num)
                if (stage.chunk_size, stage.num_registers, stage.num_chunks) != (
                    raw.chunk_size,
                    raw.num_registers,
                    raw.num_chunks,
                ):
                    raw.resize_chunks(stage.chunk_size, stage.num_registers, stage.num_chunks)
                    if acc.is_main_process:
                        logger.info(
                            "[Curriculum] iter %d -> c%dr%dx%d",
                            iter_num,
                            stage.chunk_size,
                            stage.num_registers,
                            stage.num_chunks,
                        )
                        if cfg.env.wandb_log:
                            acc.log(
                                {
                                    "curriculum/chunk_size": stage.chunk_size,
                                    "curriculum/num_registers": stage.num_registers,
                                    "curriculum/num_chunks": stage.num_chunks,
                                },
                                step=iter_num,
                            )

            lr = cosine_lr(
                iter_num - lr_offset,
                warmup_iters=cfg.train.warmup_iters,
                max_iters=max_iters - lr_offset,
                max_lr=cfg.train.learning_rate,
                min_lr=cfg.train.min_lr,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            if iter_num % cfg.eval.eval_interval == 0:
                losses = self._estimate_loss(model, train_loader, val_loader)
                if acc.is_main_process:
                    epoch = iter_num // iters_per_epoch + 1
                    tr, va = losses["train"], losses["val"]
                    logger.info(
                        "[Eval] iter %d/%d (ep %d, %.1fm) | "
                        "train loss=%.4f ce=%.4f kl=%.4f acc=%.2f%% | "
                        "val loss=%.4f ce=%.4f kl=%.4f acc=%.2f%% std=%.4f H=%.4f",
                        iter_num,
                        max_iters,
                        epoch,
                        (time.perf_counter() - t_start) / 60.0,
                        tr["total"],
                        tr["ce"],
                        tr["kl"],
                        100.0 * tr["acc"],
                        va["total"],
                        va["ce"],
                        va["kl"],
                        100.0 * va["acc"],
                        va["std_mean"],
                        va["token_entropy"],
                    )
                    if cfg.env.wandb_log:
                        acc.log(
                            {
                                "iter": iter_num,
                                "epoch": epoch,
                                "lr": lr,
                                **{f"eval/train_{k}": v for k, v in tr.items()},
                                **{f"eval/val_{k}": v for k, v in va.items()},
                            },
                            step=iter_num,
                        )
                    if va["total"] < best_val_loss:
                        best_val_loss = va["total"]
                        self.ckpt_mgr.save(
                            acc.unwrap_model(model),
                            TrainerState(iter_num, best_val_loss, lr_offset),
                            is_best=True,
                        )

            if (
                cfg.eval.sample_interval > 0
                and iter_num > 0
                and iter_num % cfg.eval.sample_interval == 0
                and acc.is_main_process
            ):
                self._log_samples(
                    acc.unwrap_model(model), val_ds, collator, tokenizer, pad_id, iter_num
                )

            acc.wait_for_everyone()

            is_log_step = iter_num % cfg.eval.log_interval == 0
            grad_norm = None
            last_result = None
            for micro in range(cfg.train.gradient_accumulation_steps):
                batch = next(train_iter)
                want_entropy = is_log_step and (micro == cfg.train.gradient_accumulation_steps - 1)
                with acc.accumulate(model):
                    last_result = model(
                        **_forward_kwargs(batch, use_prefix=self.use_prefix),
                        compute_entropy=want_entropy,
                    )
                    acc.backward(last_result.loss)
                    if cfg.train.grad_clip > 0.0 and acc.sync_gradients:
                        grad_norm = acc.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()

            now = time.perf_counter()
            dt_ms = (now - t_prev) * 1000.0
            t_prev = now

            if is_log_step and acc.is_main_process and last_result is not None:
                loss_f = float(last_result.loss.item())
                gnorm_f = float(grad_norm) if grad_norm is not None else 0.0
                logger.info(
                    "iter %d/%d | loss=%.4f ce=%.4f kl=%.4f | lr=%.2e | gnorm=%.2f | %.0fms",
                    iter_num,
                    max_iters,
                    loss_f,
                    float(last_result.ce_loss.item()),
                    float(last_result.kl_loss.item()),
                    lr,
                    gnorm_f,
                    dt_ms,
                )
                if cfg.env.wandb_log:
                    metrics: dict[str, float] = {
                        "train/loss": loss_f,
                        "train/ce": float(last_result.ce_loss.item()),
                        "train/kl": float(last_result.kl_loss.item()),
                        "train/std": float(last_result.std_mean.item()),
                        "train/lr": lr,
                        "train/grad_norm": gnorm_f,
                        "train/iter_time_ms": dt_ms,
                    }
                    if last_result.token_entropy is not None:
                        metrics["train/entropy"] = float(last_result.token_entropy.item())
                    acc.log(metrics, step=iter_num)

            if iter_num > 0 and iter_num % cfg.eval.checkpoint_interval == 0:
                if acc.is_main_process:
                    self.ckpt_mgr.save(
                        acc.unwrap_model(model),
                        TrainerState(iter_num, best_val_loss, lr_offset),
                    )
                acc.wait_for_everyone()

            iter_num += 1

        if acc.is_main_process:
            final_state = TrainerState(iter_num, best_val_loss, lr_offset)
            final_dir = self.ckpt_mgr.save(acc.unwrap_model(model), final_state)
            if schedule and cfg.eval.save_curriculum_ckpts:
                self.ckpt_mgr.save_curriculum_stage(
                    acc.unwrap_model(model),
                    final_state,
                    schedule.stages[-1],
                    link_from=final_dir,
                )
            logger.info(
                "Training complete in %.1f min (best val loss=%.4f).",
                (time.perf_counter() - t_start) / 60.0,
                best_val_loss,
            )

        if cfg.env.wandb_log:
            acc.end_training()
        return self.out_dir
