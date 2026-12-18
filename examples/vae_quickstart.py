"""Minimal CR-VAE encode / decode / save / reload quickstart.

Run completely offline on CPU with a tiny randomly initialized backbone:
    python examples/vae_quickstart.py --tiny

Or against a saved CR-VAE checkpoint directory:
    python examples/vae_quickstart.py --checkpoint path/to/ckpt_best
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from latentflow.vae import CausalRegisterVAE, VAEConfig


def _make_tiny_backbone(directory: Path) -> str:
    """Create a 1-layer random Qwen3 model and synthetic tokenizer (no network)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for i in range(3, 128):
        vocab[f"w{i}"] = i
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    cfg = Qwen3Config(
        vocab_size=160,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    Qwen3ForCausalLM(cfg).save_pretrained(directory)
    tok.save_pretrained(directory)
    return str(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description="CR-VAE quickstart example.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Saved CR-VAE directory.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B", help="HF backbone ID.")
    parser.add_argument("--tiny", action="store_true", help="Use an offline random tiny model.")
    parser.add_argument(
        "--parallel-decode",
        action="store_true",
        help="Use single-forward parallel decoding instead of AR teacher forcing.",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if args.checkpoint:
            vae = CausalRegisterVAE.from_pretrained(args.checkpoint, device=device)
        else:
            backbone = _make_tiny_backbone(tmp_path / "backbone") if args.tiny else args.model
            cfg = VAEConfig(
                model_name=backbone,
                chunk_size=8 if args.tiny else 64,
                num_registers=2 if args.tiny else 4,
                num_chunks=2 if args.tiny else 4,
                mask_mode="causal",
                position_mode="interleaved",
                prefix_offset=16 if args.tiny else 256,
                parallel_decode=args.parallel_decode,
                model_dtype="float32" if args.tiny else "bfloat16",
            )
            vae = CausalRegisterVAE(cfg).to(device)
            vae.setup_tokenizer()

        vae.eval()
        text_ids = torch.randint(3, 100, (1, vae.total_text_tokens), device=device)
        prefix_ids = torch.randint(3, 100, (1, 4), device=device)
        prefix_mask = torch.ones_like(prefix_ids)

        posterior = vae.encode(text_ids, prefix_ids=prefix_ids, prefix_mask=prefix_mask)
        # mode="auto" selects "parallel" when parallel_decode=True, else "ar".
        recon_ids = vae.decode(
            posterior.mu,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            mode="auto",
            temperature=0.0,
        )
        print(
            f"Encoded {tuple(text_ids.shape)} -> latents {tuple(posterior.mu.shape)} "
            f"(KL={posterior.kl().item():.4f}) -> decoded {tuple(recon_ids.shape)}"
        )

        if args.tiny:
            ckpt_dir = tmp_path / "saved_vae"
            vae.save_pretrained(ckpt_dir)
            reloaded = CausalRegisterVAE.from_pretrained(ckpt_dir, device=device).eval()
            recon_again = reloaded.decode(
                posterior.mu, prefix_ids=prefix_ids, prefix_mask=prefix_mask, mode="auto"
            )
            assert torch.equal(recon_ids, recon_again), "Reloaded reconstruction mismatch!"
            print("safetensors save/reload roundtrip verified.")


if __name__ == "__main__":
    main()
