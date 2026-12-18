"""Structured training, dataset, evaluation, and runtime configs.

Pure standard-library dataclasses (compatible with OmegaConf structured
configs; no ``Literal`` or PEP 604 ``|`` unions on dataclass fields).
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from latentflow.vae.config import VAEConfig

VALID_MIXED_PRECISION: tuple[str, ...] = ("bfloat16", "float16", "no")
VALID_EXTRACT_FIELDS: tuple[str, ...] = ("question", "cot", "answer")


@dataclass
class TrainConfig:
    """Optimizer, batching, and curriculum settings for CR-VAE training."""

    seed: int = 1337
    learning_rate: float = 3e-5
    min_lr: float = 1e-6
    warmup_iters: int = 500
    num_epochs: int = 1
    batch_size: int = 4  # per process
    gradient_accumulation_steps: int = 4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    mixed_precision: str = "bfloat16"

    # Progressive compression curriculum. Each entry is {"cs": int, "nr": int,
    # "iters": int}; "iters" is optional/ignored on the final stage.
    curriculum: bool = False
    curriculum_stages: list[Any] = field(default_factory=list)
    curriculum_resume_restart: bool = False

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.min_lr < 0:
            raise ValueError("learning_rate must be > 0 and min_lr must be >= 0.")
        if self.warmup_iters < 0:
            raise ValueError(f"warmup_iters must be >= 0, got {self.warmup_iters}.")
        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}.")
        if self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("batch_size and gradient_accumulation_steps must be positive.")
        if self.mixed_precision not in VALID_MIXED_PRECISION:
            raise ValueError(
                f"mixed_precision must be one of {VALID_MIXED_PRECISION}, "
                f"got {self.mixed_precision!r}."
            )


@dataclass
class DatasetConfig:
    """Dataset selection and tokenization settings."""

    kind: str = "openr1"
    name: str = "open-r1/OpenR1-Math-220k"
    config: str = ""
    split: str = "train"
    extract_field: str = "cot"
    max_text_tokens: int = 0  # 0 -> model.chunk_size * model.num_chunks
    pad_bucket_chunks: int = 1
    max_question_tokens: int = 256
    max_answer_tokens: int = 256
    val_size: int = 2000
    num_proc: int = 8
    append_eos: bool = False
    cot_floor_align: bool = True
    sub_datasets: Optional[list[Any]] = None

    def __post_init__(self) -> None:
        if self.extract_field not in VALID_EXTRACT_FIELDS:
            raise ValueError(
                f"extract_field must be one of {VALID_EXTRACT_FIELDS}, got {self.extract_field!r}."
            )
        if self.max_text_tokens < 0:
            raise ValueError(f"max_text_tokens must be >= 0, got {self.max_text_tokens}.")
        if self.pad_bucket_chunks <= 0:
            raise ValueError(f"pad_bucket_chunks must be positive, got {self.pad_bucket_chunks}.")
        if self.num_proc <= 0:
            raise ValueError(f"num_proc must be positive, got {self.num_proc}.")


@dataclass
class EvalConfig:
    """Periodic evaluation, sample logging, and checkpoint retention settings."""

    eval_interval: int = 500
    eval_iters: int = 20
    log_interval: int = 10
    sample_interval: int = 0  # 0 disables mid-training reconstruction samples
    num_samples: int = 4
    checkpoint_interval: int = 2000
    max_checkpoints: int = 3
    save_curriculum_ckpts: bool = False

    def __post_init__(self) -> None:
        if self.eval_interval <= 0 or self.log_interval <= 0 or self.checkpoint_interval <= 0:
            raise ValueError("eval_interval, log_interval, and checkpoint_interval must be > 0.")
        if self.eval_iters <= 0:
            raise ValueError(f"eval_iters must be positive, got {self.eval_iters}.")
        if self.sample_interval < 0:
            raise ValueError(f"sample_interval must be >= 0, got {self.sample_interval}.")
        if self.max_checkpoints <= 0:
            raise ValueError(f"max_checkpoints must be positive, got {self.max_checkpoints}.")


@dataclass
class EnvConfig:
    """Output paths, experiment tracking, and resume settings."""

    output_dir: str = "outputs/vae/${env.run_name}"
    run_name: str = (
        "crvae-${basename:${model.model_name}}"
        "-c${model.chunk_size}r${model.num_registers}"
        "-${model.mask_mode}-${model.position_mode}"
        "${if:${train.curriculum},-curr,''}/${timestamp:}"
    )
    wandb_log: bool = False
    wandb_project: str = "latentflow-vae"
    wandb_tags: str = ""
    resume_from: str = ""
    resume_reset_lr: bool = False
    # Set False on filesystems without symlink support to write .txt markers.
    ckpt_symlinks: bool = True
    # Generous process-group timeout for rank-0 tokenization of large corpora.
    dist_timeout_minutes: int = 180


@dataclass
class RunConfig:
    """Top-level configuration for ``latentflow-train-vae``."""

    model: VAEConfig = field(default_factory=VAEConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    env: EnvConfig = field(default_factory=EnvConfig)

    def validate(self) -> None:
        """Run cross-section validation before loading data or weights."""
        self.model.validate()
        if (
            self.model.use_prefix
            and self.model.prefix_offset > 0
            and self.dataset.max_question_tokens > self.model.prefix_offset
        ):
            raise ValueError(
                f"dataset.max_question_tokens ({self.dataset.max_question_tokens}) "
                f"exceeds model.prefix_offset ({self.model.prefix_offset}); "
                "prefix RoPE positions would overlap with interleaved text."
            )
