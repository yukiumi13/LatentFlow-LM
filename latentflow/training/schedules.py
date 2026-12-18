"""Learning-rate and progressive compression-curriculum schedules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def cosine_lr(
    step: int,
    *,
    warmup_iters: int,
    max_iters: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay to ``min_lr``."""
    if step < warmup_iters and warmup_iters > 0:
        return max_lr * (step + 1) / warmup_iters
    if step >= max_iters or max_iters <= warmup_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@dataclass(frozen=True)
class CurriculumStage:
    """One active compression geometry in a :class:`CurriculumSchedule`."""

    start_iter: int
    chunk_size: int
    num_registers: int
    num_chunks: int

    @property
    def ratio_label(self) -> str:
        """Compact string label for checkpoint naming (e.g. ``'16'`` or ``'5p5'``)."""
        if self.chunk_size % self.num_registers == 0:
            return str(self.chunk_size // self.num_registers)
        return f"{self.chunk_size / self.num_registers:.1f}".replace(".", "p")


@dataclass(frozen=True)
class CurriculumSchedule:
    """Validated, ordered list of progressive CR-VAE compression stages."""

    stages: tuple[CurriculumStage, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.stages)

    def __len__(self) -> int:
        return len(self.stages)

    @property
    def last_start_iter(self) -> int:
        """Iteration at which the final stage begins (``0`` if empty)."""
        return self.stages[-1].start_iter if self.stages else 0

    def stage_at(self, iter_num: int) -> CurriculumStage:
        """Return the active :class:`CurriculumStage` at ``iter_num``."""
        if not self.stages:
            raise ValueError("CurriculumSchedule is empty.")
        active = self.stages[0]
        for stage in self.stages:
            if stage.start_iter <= iter_num:
                active = stage
            else:
                break
        return active

    def transition_saves(self) -> dict[int, CurriculumStage]:
        """Map each stage-transition iteration to the *just-finished* stage."""
        return {self.stages[i].start_iter: self.stages[i - 1] for i in range(1, len(self.stages))}

    @classmethod
    def from_specs(
        cls,
        specs: Sequence[Mapping[str, Any]],
        *,
        total_text_tokens: int,
        max_num_registers: int,
        start_offset: int = 0,
    ) -> CurriculumSchedule:
        """Build and validate a schedule from ``{cs, nr, iters}`` mappings.

        ``num_chunks`` is derived as ``total_text_tokens // cs`` so every stage
        spans the same maximum text envelope. ``iters`` is required on every
        stage except the last (which runs until training finishes).
        """
        if not specs:
            return cls(())
        stages: list[CurriculumStage] = []
        cur_iter = start_offset
        for i, raw in enumerate(specs):
            cs = int(raw["cs"])
            nr = int(raw["nr"])
            if cs <= 0 or nr <= 0:
                raise ValueError(f"Curriculum stage {i}: cs and nr must be positive.")
            if total_text_tokens % cs != 0:
                raise ValueError(
                    f"Curriculum stage {i}: cs={cs} does not divide "
                    f"total_text_tokens={total_text_tokens}."
                )
            if nr > max_num_registers:
                raise ValueError(
                    f"Curriculum stage {i}: nr={nr} exceeds "
                    f"model.num_registers={max_num_registers}."
                )
            if cs < nr:
                raise ValueError(
                    f"Curriculum stage {i}: cs={cs} < nr={nr} (compression ratio must be >= 1)."
                )
            stages.append(
                CurriculumStage(
                    start_iter=cur_iter,
                    chunk_size=cs,
                    num_registers=nr,
                    num_chunks=total_text_tokens // cs,
                )
            )
            if i < len(specs) - 1:
                if "iters" not in raw:
                    raise ValueError(f"Curriculum stage {i} (non-final) requires 'iters'.")
                iters = int(raw["iters"])
                if iters <= 0:
                    raise ValueError(f"Curriculum stage {i}: iters must be positive, got {iters}.")
                cur_iter += iters
        return cls(tuple(stages))
