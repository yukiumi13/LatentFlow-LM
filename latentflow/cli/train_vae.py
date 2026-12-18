"""CLI entrypoint for training a Causal-Register VAE (CR-VAE).

Examples:
    # Single GPU with default schema (from repo root)
    latentflow-train-vae +vae=qwen3_1p7b_c512r4

    # Multi-GPU with DeepSpeed ZeRO-2
    accelerate launch --config_file configs/dist/accelerate_ds_zero2.yaml \\
        -m latentflow.cli.train_vae +vae=qwen3_1p7b_c512r4

    # Override to train a parallel decoder
    latentflow-train-vae model.parallel_decode=true model.chunk_size=64 model.num_registers=4

    # Custom config directory from outside the repository root
    latentflow-train-vae --config-dir /path/to/configs +vae=my_run
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

from latentflow._logging import configure_logging
from latentflow.cli._hydra import SCHEMA_NAME, register_configs, to_run_config


def _has_config_dir_flag(argv: list[str]) -> bool:
    return any(arg in ("--config-dir", "-cd") or arg.startswith("--config-dir=") for arg in argv)


def _run(cfg: DictConfig) -> None:
    from latentflow.training.vae_trainer import VAETrainer

    configure_logging()
    run_cfg = to_run_config(cfg)
    VAETrainer(run_cfg).run()


def main() -> None:
    """Register configs and launch the Hydra-managed CR-VAE trainer."""
    register_configs()
    cwd_configs = (Path.cwd() / "configs").resolve()
    if not _has_config_dir_flag(sys.argv[1:]) and (cwd_configs / "base.yaml").is_file():
        config_path: str | None = str(cwd_configs)
        config_name = "base"
    else:
        config_path = None
        config_name = SCHEMA_NAME

    decorated = hydra.main(version_base=None, config_path=config_path, config_name=config_name)(
        _run
    )
    decorated()


if __name__ == "__main__":
    main()
