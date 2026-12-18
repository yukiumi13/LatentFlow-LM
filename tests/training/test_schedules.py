"""Tests for schedules, CheckpointManager, Hydra configs, and eval CLI helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from latentflow.cli._hydra import register_configs, to_run_config
from latentflow.cli.eval_vae import _resolve_dataset_spec
from latentflow.training import (
    CheckpointManager,
    CurriculumSchedule,
    DatasetConfig,
    RunConfig,
    TrainerState,
    cosine_lr,
    resume_model_weights,
)
from latentflow.vae import CausalRegisterVAE, VAEConfig

REPO_CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")


def test_cosine_lr_edge_cases() -> None:
    assert cosine_lr(0, warmup_iters=10, max_iters=100, max_lr=1e-3, min_lr=1e-5) == pytest.approx(
        1e-4
    )
    assert cosine_lr(9, warmup_iters=10, max_iters=100, max_lr=1e-3, min_lr=1e-5) == pytest.approx(
        1e-3
    )
    assert cosine_lr(10, warmup_iters=10, max_iters=100, max_lr=1e-3, min_lr=1e-5) == pytest.approx(
        1e-3
    )
    assert cosine_lr(
        100, warmup_iters=10, max_iters=100, max_lr=1e-3, min_lr=1e-5
    ) == pytest.approx(1e-5)
    assert cosine_lr(
        200, warmup_iters=10, max_iters=100, max_lr=1e-3, min_lr=1e-5
    ) == pytest.approx(1e-5)
    # Degenerate max_iters <= warmup_iters never divides by zero.
    assert cosine_lr(10, warmup_iters=10, max_iters=10, max_lr=1e-3, min_lr=1e-5) == pytest.approx(
        1e-5
    )
    # Zero warmup starts at max_lr.
    assert cosine_lr(0, warmup_iters=0, max_iters=10, max_lr=1e-3, min_lr=0.0) == pytest.approx(
        1e-3
    )


def test_curriculum_schedule_and_validation() -> None:
    specs = [
        {"cs": 64, "nr": 4, "iters": 100},
        {"cs": 128, "nr": 4, "iters": 50},
        {"cs": 256, "nr": 4},
    ]
    sched = CurriculumSchedule.from_specs(
        specs, total_text_tokens=1024, max_num_registers=4, start_offset=10
    )
    assert [s.start_iter for s in sched.stages] == [10, 110, 160]
    assert [s.num_chunks for s in sched.stages] == [16, 8, 4]
    assert sched.stage_at(109).chunk_size == 64
    assert sched.stage_at(110).chunk_size == 128
    assert sched.stage_at(999).chunk_size == 256
    assert set(sched.transition_saves()) == {110, 160}
    assert sched.transition_saves()[110].chunk_size == 64

    with pytest.raises(ValueError, match="does not divide"):
        CurriculumSchedule.from_specs(
            [{"cs": 100, "nr": 4}], total_text_tokens=1024, max_num_registers=4
        )
    with pytest.raises(ValueError, match="exceeds"):
        CurriculumSchedule.from_specs(
            [{"cs": 64, "nr": 8}], total_text_tokens=1024, max_num_registers=4
        )
    with pytest.raises(ValueError, match="requires 'iters'"):
        CurriculumSchedule.from_specs(
            [{"cs": 64, "nr": 4}, {"cs": 128, "nr": 4}],
            total_text_tokens=1024,
            max_num_registers=4,
        )


@pytest.mark.parametrize("use_symlinks", [True, False])
def test_checkpoint_manager_rotation_keeps_best_and_curriculum(
    tiny_qwen3_path: str, tmp_path: Path, use_symlinks: bool
) -> None:
    real_out = tmp_path / "real_out"
    real_out.mkdir()
    # Access through a symlinked parent to verify resolve()-based comparison.
    link_out = tmp_path / "link_out"
    link_out.symlink_to(real_out)

    vae = CausalRegisterVAE(
        VAEConfig(
            model_name=tiny_qwen3_path,
            chunk_size=4,
            num_registers=2,
            num_chunks=2,
            model_dtype="float32",
            freeze_decoder=True,
        )
    )
    mgr = CheckpointManager(link_out, max_checkpoints=2, use_symlinks=use_symlinks)
    mgr.save(vae, TrainerState(iter_num=1, best_val_loss=0.1, lr_offset=5), is_best=True)
    mgr.save(vae, TrainerState(iter_num=2, best_val_loss=0.1, lr_offset=5))
    d3 = mgr.save(vae, TrainerState(iter_num=3, best_val_loss=0.1, lr_offset=5))

    kept = sorted(p.name for p in real_out.glob("ckpt_*") if p.is_dir() and not p.is_symlink())
    assert kept == ["ckpt_000001", "ckpt_000003"]

    sched = CurriculumSchedule.from_specs(
        [{"cs": 4, "nr": 2}], total_text_tokens=8, max_num_registers=2
    )
    curri = mgr.save_curriculum_stage(
        vae, TrainerState(iter_num=3, best_val_loss=0.1, lr_offset=5), sched.stages[0], link_from=d3
    )
    assert (curri / "model.safetensors").is_file()

    state = resume_model_weights(vae, real_out / "ckpt_000001")
    assert state == TrainerState(iter_num=1, best_val_loss=0.1, lr_offset=5)

    with pytest.raises(FileNotFoundError):
        resume_model_weights(vae, real_out / "does_not_exist")


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["+vae=qwen3_1p7b_c512r4"],
        ["+vae=llama3_8b_c22r4"],
        ["+vae=qwen3_1p7b_c512r4", "model.parallel_decode=true"],
        ["+vae=qwen3_1p7b_c512r4", "model.decoder_token_dropout=0.3"],
    ],
)
def test_hydra_configs_compose_and_validate(overrides: list[str]) -> None:
    GlobalHydra.instance().clear()
    # Calling twice verifies idempotency.
    register_configs()
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=REPO_CONFIGS):
        raw = compose(config_name="base", overrides=overrides)
        cfg = to_run_config(raw)
    assert isinstance(cfg, RunConfig)
    assert cfg.env.wandb_log is False
    assert not cfg.env.output_dir.startswith("/")


def test_run_config_catches_prefix_offset_overlap() -> None:
    cfg = RunConfig(
        model=VAEConfig(use_prefix=True, prefix_offset=128),
        dataset=DatasetConfig(max_question_tokens=256),
    )
    with pytest.raises(ValueError, match="exceeds model.prefix_offset"):
        cfg.validate()


def test_eval_dataset_override_requires_explicit_identity(tmp_path: Path) -> None:
    run_cfg = {
        "dataset": {
            "kind": "combined",
            "name": "mix",
            "sub_datasets": [{"kind": "openr1", "name": "open-r1/OpenR1-Math-220k"}],
            "max_question_tokens": 512,
        }
    }
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("split: test\n")
    with pytest.raises(ValueError, match="both 'kind' and 'name'"):
        _resolve_dataset_spec(run_cfg, bad_yaml, None)

    good_yaml = Path(REPO_CONFIGS) / "eval_vae" / "openmathreasoning.yaml"
    spec, opts = _resolve_dataset_spec(run_cfg, good_yaml, None)
    assert spec["kind"] == "openmathreasoning"
    assert "sub_datasets" not in spec
    assert opts["max_question_tokens"] == 512
