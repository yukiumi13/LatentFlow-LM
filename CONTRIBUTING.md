# Contributing

`LatentFlow-LM` is an incremental research release. Bug reports, reproduction
questions, and focused bug-fix or documentation pull requests are welcome. For
larger design changes, please open an issue first so we can coordinate with
upcoming releases.

## Development Setup

```bash
uv sync --extra dev --extra viz
source .venv/bin/activate
```

## Checks Before Submitting

All unit tests run offline on CPU using tiny randomly initialized models:

```bash
ruff check .
ruff format --check .
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 pytest
```

## Conventions

- Keep `latentflow.vae` free of `hydra`, `omegaconf`, `wandb`, `accelerate`,
  and `datasets` imports, and free of import-time global state mutations.
- Use `logging.getLogger(__name__)` in library code; reserve `print()` and
  logging configuration for `latentflow.cli`, `tools/`, and `examples/`.
- Follow Google-style docstrings and document tensor shapes (e.g. `(B, T)`).
- Keep `CausalRegisterVAE` parameter names (`encoder_lm`, `decoder_lm`,
  `register_emb`, `fc_mu`, `fc_logvar`, `fc_dec`) stable for checkpoint
  compatibility.
