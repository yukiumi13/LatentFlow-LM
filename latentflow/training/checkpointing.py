"""Training checkpoint management built on ``safetensors`` directories.

Each saved checkpoint is a self-contained directory loadable directly via
:meth:`CausalRegisterVAE.from_pretrained`:

.. code-block:: text

    ckpt_002000/
      config.json
      model.safetensors
      trainer_state.json

Periodic checkpoints follow ``ckpt_<iter:06d>`` and are rotated to keep at most
``max_checkpoints`` (never deleting the current ``ckpt_best``). Curriculum
stage snapshots use ``curri_r<ratio>_nr<nr>_cs<cs>_<iter:06d>`` and are exempt
from rotation.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors.torch import load_file

from latentflow.training.schedules import CurriculumStage
from latentflow.vae.checkpoint import WEIGHTS_FILENAME, load_vae_state_dict

if TYPE_CHECKING:
    from latentflow.vae.modeling import CausalRegisterVAE

logger = logging.getLogger(__name__)

TRAINER_STATE_FILENAME = "trainer_state.json"


@dataclass(frozen=True)
class TrainerState:
    """Scalar metadata saved alongside each training checkpoint."""

    iter_num: int = 0
    best_val_loss: float = float("inf")
    lr_offset: int = 0


def _update_pointer(out_dir: Path, name: str, target_name: str, *, use_symlinks: bool) -> None:
    """Point ``name`` at ``target_name`` via symlink or ``<name>.txt`` marker."""
    if use_symlinks:
        link = out_dir / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target_name)
    else:
        (out_dir / f"{name}.txt").write_text(f"{target_name}\n", encoding="utf-8")


def _resolve_pointer(out_dir: Path, name: str) -> Path | None:
    link = out_dir / name
    if link.is_symlink():
        return link.resolve()
    marker = out_dir / f"{name}.txt"
    if marker.is_file():
        target = marker.read_text(encoding="utf-8").strip()
        if target:
            return (out_dir / target).resolve()
    return None


def _write_trainer_state(ckpt_dir: Path, state: TrainerState) -> None:
    (ckpt_dir / TRAINER_STATE_FILENAME).write_text(
        json.dumps(asdict(state), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_trainer_state(ckpt_dir: str | os.PathLike[str]) -> TrainerState:
    """Read ``trainer_state.json`` if present, else return default state."""
    path = Path(ckpt_dir) / TRAINER_STATE_FILENAME
    if not path.is_file():
        return TrainerState()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return TrainerState(
        iter_num=int(raw.get("iter_num", 0)),
        best_val_loss=float(raw.get("best_val_loss", float("inf"))),
        lr_offset=int(raw.get("lr_offset", 0)),
    )


class CheckpointManager:
    """Manages periodic, best, and curriculum-stage CR-VAE checkpoints."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        *,
        max_checkpoints: int = 3,
        use_symlinks: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.max_checkpoints = max_checkpoints
        self.use_symlinks = use_symlinks

    def save(
        self,
        model: CausalRegisterVAE,
        state: TrainerState,
        *,
        is_best: bool = False,
    ) -> Path:
        """Save a periodic checkpoint, update pointers, and prune old ones."""
        ckpt_dir = self.output_dir / f"ckpt_{state.iter_num:06d}"
        model.save_pretrained(ckpt_dir, trainable_only=True)
        _write_trainer_state(ckpt_dir, state)

        if is_best:
            _update_pointer(
                self.output_dir, "ckpt_best", ckpt_dir.name, use_symlinks=self.use_symlinks
            )
            logger.info("Updated ckpt_best -> %s", ckpt_dir.name)
        _update_pointer(self.output_dir, "ckpt_last", ckpt_dir.name, use_symlinks=self.use_symlinks)
        self._prune()
        return ckpt_dir

    def save_curriculum_stage(
        self,
        model: CausalRegisterVAE,
        state: TrainerState,
        stage: CurriculumStage,
        *,
        link_from: Path | None = None,
    ) -> Path:
        """Save a retention-exempt snapshot for a finished curriculum stage.

        When ``link_from`` is provided (e.g. the final periodic checkpoint),
        files are hardlinked to avoid duplicating weights on disk, falling
        back to a regular copy if hardlinks are unsupported.
        """
        name = (
            f"curri_r{stage.ratio_label}_nr{stage.num_registers}"
            f"_cs{stage.chunk_size}_{state.iter_num:06d}"
        )
        dest = self.output_dir / name
        if link_from is not None and link_from.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            for src_file in link_from.iterdir():
                if not src_file.is_file():
                    continue
                dst_file = dest / src_file.name
                if dst_file.exists():
                    dst_file.unlink()
                try:
                    os.link(src_file, dst_file)
                except OSError:
                    shutil.copy2(src_file, dst_file)
            logger.info("[Curriculum] Linked stage checkpoint: %s", dest)
            return dest

        model.save_pretrained(
            dest,
            trainable_only=True,
            extra_metadata={
                "curriculum_stage": {
                    "chunk_size": stage.chunk_size,
                    "num_registers": stage.num_registers,
                    "num_chunks": stage.num_chunks,
                }
            },
        )
        _write_trainer_state(dest, state)
        logger.info("[Curriculum] Saved stage checkpoint: %s", dest)
        return dest

    def _prune(self) -> None:
        ckpts = sorted(
            p
            for p in self.output_dir.glob("ckpt_*")
            if p.is_dir() and not p.is_symlink() and p.name.removeprefix("ckpt_").isdigit()
        )
        best_target = _resolve_pointer(self.output_dir, "ckpt_best")
        remaining = len(ckpts)
        for candidate in ckpts:
            if remaining <= self.max_checkpoints:
                break
            if best_target is not None and candidate.resolve() == best_target:
                continue
            shutil.rmtree(candidate)
            remaining -= 1
            logger.info("Pruned old checkpoint: %s", candidate.name)


def resume_model_weights(
    model: CausalRegisterVAE,
    resume_dir: str | os.PathLike[str],
) -> TrainerState:
    """Load trainable weights and :class:`TrainerState` from ``resume_dir``.

    Raises:
        FileNotFoundError: If ``resume_dir`` or its ``model.safetensors`` does
            not exist (never silently starts from scratch on a typo).
    """
    path = Path(resume_dir)
    if path.is_file() and path.suffix == ".pt":
        raise ValueError(
            f"{path} is a legacy .pt checkpoint. Convert it first with "
            "`python tools/convert_checkpoint.py --ckpt <in.pt> --out <dir>`."
        )
    weights_path = path / WEIGHTS_FILENAME
    if not weights_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {weights_path}")

    state = load_file(str(weights_path), device="cpu")
    missing, unexpected = load_vae_state_dict(
        model,
        state,
        load_decoder=model.has_decoder,
        allow_trim_registers=True,
        context=f"resume({path})",
    )
    logger.info(
        "Resumed weights from %s (missing_frozen=%d, unexpected=%d).",
        path,
        len(missing),
        len(unexpected),
    )
    return read_trainer_state(path)
