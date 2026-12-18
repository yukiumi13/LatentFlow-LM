"""Explicit, idempotent Hydra / OmegaConf registration for CLI entrypoints.

Keeping registration here ensures importing ``latentflow.vae`` or
``latentflow.training`` never mutates global OmegaConf resolvers or Hydra's
``ConfigStore``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from latentflow.training.config import RunConfig

SCHEMA_NAME = "vae_schema"


def register_configs() -> None:
    """Register OmegaConf resolvers and the ``vae_schema`` structured config."""
    OmegaConf.register_new_resolver(
        "timestamp",
        lambda: datetime.now().strftime("%Y%m%d_%H%M%S"),
        use_cache=True,
        replace=True,
    )
    OmegaConf.register_new_resolver(
        "slug",
        lambda s: str(s).replace("/", "-").replace(" ", "-"),
        replace=True,
    )
    OmegaConf.register_new_resolver(
        "if",
        lambda cond, t, f="": t if cond else f,
        replace=True,
    )
    OmegaConf.register_new_resolver(
        "basename",
        lambda s: str(s).rstrip("/").rsplit("/", 1)[-1],
        replace=True,
    )
    ConfigStore.instance().store(name=SCHEMA_NAME, node=RunConfig)


def to_run_config(cfg: DictConfig) -> RunConfig:
    """Resolve interpolations and convert a Hydra ``DictConfig`` into a validated ``RunConfig``."""
    OmegaConf.resolve(cfg)
    obj: Any = OmegaConf.to_object(cfg)
    if not isinstance(obj, RunConfig):
        raise TypeError(f"Expected resolved RunConfig, got {type(obj).__name__}.")
    obj.validate()
    return obj
