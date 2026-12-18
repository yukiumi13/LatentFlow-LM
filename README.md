# LatentFlow-LM

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://arxiv.org/abs/2609.33271)
[![arXiv](https://img.shields.io/badge/arXiv-2609.33271-b31b1b.svg)](https://arxiv.org/abs/2609.33271)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A PyTorch library for flow-based latent language models, originally developed for
Autoregressive Thought Flow (ATF). Currently includes the Causal-Register VAE (CR-VAE),
which compresses text chunks into continuous latent registers with autoregressive or
parallel decoding.

## Current Module Tree

```text
latentflow/
├── vae/        # CR-VAE model, masks, layout, AR/parallel decoding, safetensors I/O
├── data/       # dataset adapters, tokenization, collators
├── training/   # VAETrainer, LR/curriculum schedules, checkpointing
└── cli/        # train_vae, eval_vae
configs/        # CR-VAE, dataset, and DeepSpeed ZeRO-2 configs (Hydra)
tools/          # convert_checkpoint.py, measure_z_std.py
examples/       # vae_quickstart.py
docs/           # sharp_bits.md
tests/          # offline CPU unit tests
```

## Install

```bash
uv sync                # core library
uv sync --extra train  # training and eval (Accelerate, DeepSpeed, Datasets, Hydra, W&B)
source .venv/bin/activate
```

Optional extras: `viz` (matplotlib), `dev` (pytest, ruff, build), or `--all-extras`.
Tested with Python 3.12, torch 2.9, transformers 5.3.0.

## Quickstart

```python
from latentflow.vae import CausalRegisterVAE, VAEConfig

cfg = VAEConfig(model_name="Qwen/Qwen3-1.7B", chunk_size=64, num_registers=4, num_chunks=8)
vae = CausalRegisterVAE(cfg).cuda()
vae.setup_tokenizer()

post = vae.encode(text_ids, prefix_ids=prefix_ids, prefix_mask=prefix_mask)
recon = vae.decode(post.mu, prefix_ids=prefix_ids, prefix_mask=prefix_mask)

vae.save_pretrained("outputs/my_crvae")
enc = CausalRegisterVAE.from_pretrained("outputs/my_crvae", load_decoder=False)
```

Offline CPU smoke test: `python examples/vae_quickstart.py --tiny` (add `--parallel-decode` for parallel decoding).

## Train

8 GPUs with DeepSpeed ZeRO-2:

```bash
accelerate launch --config_file configs/dist/accelerate_ds_zero2.yaml -m latentflow.cli.train_vae +vae=qwen3_1p7b_c512r4
accelerate launch --config_file configs/dist/accelerate_ds_zero2.yaml -m latentflow.cli.train_vae +vae=llama3_8b_c22r4
```

`qwen3_1p7b_c512r4` runs the 128:1 curriculum (16:1 -> 32:1 -> 64:1 -> 128:1) on
[`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) and
[`nvidia/OpenMathReasoning`](https://huggingface.co/datasets/nvidia/OpenMathReasoning).
`llama3_8b_c22r4` trains 5.5:1 (`latent_dim=512`) on
[`YukinoshitaYukino/dart-math-hard-boxed`](https://huggingface.co/datasets/YukinoshitaYukino/dart-math-hard-boxed).
Add `model.parallel_decode=true` for parallel decoding, or `env.wandb_log=true` for W&B.

## Evaluate

```bash
latentflow-eval-vae <checkpoint> --dataset-yaml configs/eval_vae/openr1.yaml --num-samples 512 --dump-jsonl recon.jsonl
python tools/measure_z_std.py <checkpoint> --dataset-yaml configs/eval_vae/openr1.yaml --num-samples 512
```

`latentflow-eval-vae` defaults to greedy decoding and picks `parallel` when `parallel_decode=true`, else `ar`
(prefer decoded accuracy over teacher-forced loss when selecting checkpoints).
`measure_z_std.py` computes `scale_factor = 1 / std` over non-padding chunks.
Convert legacy `.pt` checkpoints to `safetensors` with `tools/convert_checkpoint.py`.

## Gotchas

See [docs/sharp_bits.md](docs/sharp_bits.md) for non-obvious pitfalls and caveats.

## TODO

- [x] CR-VAE (`latentflow.vae`, `v0.1.0`)
- [ ] Autoregressive latent LM and flow heads (ATF SFT, math eval)
- [ ] Latent-space RL (ATF-RL)
- [ ] Pretrained checkpoints and full reproduction configs
- [ ] Release VAE v2

## Citation

```bibtex
@inproceedings{li2027next,
  title     = {Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space},
  author    = {Li, Yang and Wang, Yi and Huang, Shiyuan and Liu, Yang and Wang, Hao and Mao, Chengzhi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.33271}
}
```

## License

Code: Apache-2.0 (see [`LICENSE`](LICENSE)). Pretrained backbones and datasets keep their original licenses.
