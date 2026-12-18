# Sharp Bits

## CR-VAE

- **Gradient checkpointing + interleaved `position_ids`.** Enabling GC sets
  `use_cache=False`. In `transformers 5.3.0`, `position_ids` without an
  `attention_mask` or KV cache triggers `find_packed_sequence_indices`, splitting
  on `diff != 1` and blinding registers to preceding text (loss stalls at `4–5`).
  `CausalRegisterVAE` now passes a 2D all-ones mask to avoid this; `VAETrainer`
  still omits a GC flag since multi-GPU `GC + ZeRO-2` is untested.

- **No latent noise augmentation.** On `Llama-3.1-8B` (`c22r4`,
  `freeze_decoder=False`), adding `~0.3 * std(z)` Gaussian noise kept
  `99.8–99.9%` AR accuracy without noise training; 800 extra noisy steps gained
  `<= 0.1 pp`. Only tested at `5.5:1` with a trainable decoder.
