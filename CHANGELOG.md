# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

### Added

- **CR-VAE core library (`latentflow.vae`)**:
  - Unified `CausalRegisterVAE` supporting `causal`, `local`, and `unmasked`
    decoder attention modes, optional prefix conditioning (`<latent>` boundary
    token), symmetric or asymmetric encoder/decoder backbones (shared
    tokenizer), and encode-only loading (`load_decoder=False`).
  - Vectorized predicate attention masks (`masks.py`) with optional
    `flex_attention` `BlockMask` support for unconditional models.
  - Single-source-of-truth sequence layout and RoPE helpers (`layout.py`),
    supporting `interleaved` (including non-divisible `chunk_size / num_registers`
    such as `c22r4`) and `unified` position modes, plus fixed `prefix_offset`
    and dynamic per-sample offsets.
  - Two-phase KV-cached autoregressive decoding with per-chunk register-cache
    slicing (plus optional training-only `decoder_token_dropout` in `[0, 1)`),
    and single-forward position-conditioned parallel decoding
    (`parallel_decode=True`; `mode="auto"` selects automatically and guards
    against train/inference mismatch).
  - Pickle-free `safetensors` + `config.json` checkpoint format via
    `save_pretrained` / `from_pretrained`, preserving curriculum
    `envelope_num_registers` and `runtime_state`, and handling tied decoder
    embeddings cleanly.
  - Reconstruction inspection helpers (`reconstruct_batch`, HTML diff renderer,
    and optional `matplotlib` decoder mask visualization).
- **Data pipeline (`latentflow.data`)**: explicit dataset registry
  (`openr1`, `openmathreasoning`, `dartmath`, `combined`), deterministic cache
  fingerprinting, batched tokenization, and length-masked dynamic collators.
- **Training & CLIs (`latentflow.training`, `latentflow.cli`)**:
  `VAETrainer` (Accelerate + DeepSpeed ZeRO-2), cosine LR and
  progressive compression curriculum schedules, `CheckpointManager` with
  rotation and symlink/marker pointers, and `latentflow-train-vae` /
  `latentflow-eval-vae` console scripts.
- **Configs & tools**: ATF CR-VAE presets (`qwen3_1p7b_c512r4`,
  `llama3_8b_c22r4`), `tools/convert_checkpoint.py` (legacy `.pt` migration,
  path sanitization, optional decoder embedding padding, `SHA256SUMS`), and
  `tools/measure_z_std.py` (content-only latent statistics).
- **Tests & CI**: hermetic offline CPU `pytest` suite, `ruff` lint/format,
  wheel-contents verification, and repository hygiene checks.
