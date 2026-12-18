"""Causal-Register VAE (CR-VAE) over pretrained causal LLM backbones.

Compresses ordered chunks of text tokens into a causal stream of continuous
Gaussian latent registers, optionally conditioned on a prompt/question prefix:

- Encoder: ``q(z_t | prefix, x_{<=t}, z_{<t})`` over
  ``[prefix | text_0 | reg_0 | text_1 | reg_1 | ...]``.
- Decoder: ``p(x | prefix, z)`` over
  ``[prefix | reg_0 | text_0 | reg_1 | text_1 | ...]`` with configurable
  ``mask_mode`` (``"causal"``, ``"local"``, or ``"unmasked"``).

Supports both autoregressive reconstruction (``parallel_decode=False``) and
single-forward position-conditioned parallel decoding (``parallel_decode=True``).

Note on gradient checkpointing:
    ``VAETrainer`` does not enable gradient checkpointing by default; use
    DeepSpeed ZeRO-2 (``configs/dist/accelerate_ds_zero2.yaml``) for the tested
    memory-saving setup. Unprefixed calls with ``position_mode="interleaved"``
    pass an explicit 2D all-ones ``attention_mask`` so ``transformers`` does not
    misclassify non-contiguous ``position_ids`` as packed-sequence boundaries
    when ``use_cache=False`` (including under gradient checkpointing).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from latentflow.vae import checkpoint as ckpt_io
from latentflow.vae.config import VAEConfig
from latentflow.vae.decoding import (
    decode_ar_causal,
    decode_ar_local,
    decode_ar_unmasked,
    resolve_decode_mode,
    sample_logits,
)
from latentflow.vae.layout import (
    SequenceLayout,
    build_prefix_position_ids,
    build_prefixed_position_ids,
    compute_layout,
    resolve_text_offset,
)
from latentflow.vae.masks import (
    build_decoder_block_mask,
    build_decoder_mask,
    build_prefix_decoder_mask,
)

logger = logging.getLogger(__name__)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_FLEX_KERNEL_OPTIONS: dict[str, int] = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}


def _config_attr(config: Any, name: str) -> Any:
    """Read an attribute from a Hugging Face config (or nested ``text_config``)."""
    val = getattr(config, name, None)
    if val is None and getattr(config, "text_config", None) is not None:
        val = getattr(config.text_config, name, None)
    if val is None:
        raise AttributeError(f"Model config has no {name!r} attribute.")
    return val


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def _count_parameters(module: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total


@dataclass(frozen=True)
class Posterior:
    """Diagonal Gaussian posterior ``q(z | x, prefix)`` over latent registers."""

    mu: Tensor  # (B, nc * nr, latent_dim)
    logvar: Tensor  # (B, nc * nr, latent_dim)

    @property
    def std(self) -> Tensor:
        """Elementwise standard deviation ``exp(0.5 * logvar)``."""
        return torch.exp(0.5 * self.logvar)

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        """Draw a reparameterized sample ``mu + eps * std``."""
        std = self.std
        if generator is None:
            noise = torch.randn_like(std)
        else:
            noise = torch.randn(std.shape, dtype=std.dtype, device=std.device, generator=generator)
        return self.mu + noise * std

    def kl(self, reduction: Literal["mean", "per_sample", "none"] = "mean") -> Tensor:
        """KL divergence ``D_KL(q || N(0, I))``."""
        elem = -0.5 * (1.0 + self.logvar - self.mu.pow(2) - self.logvar.exp())
        if reduction == "mean":
            return elem.mean()
        if reduction == "per_sample":
            return elem.mean(dim=(-1, -2))
        if reduction == "none":
            return elem
        raise ValueError(f"Unknown KL reduction: {reduction!r}.")


@dataclass(frozen=True)
class VAEOutput:
    """Output of :meth:`CausalRegisterVAE.forward`."""

    loss: Tensor
    ce_loss: Tensor
    kl_loss: Tensor
    logits: Tensor  # (B, nc * cs, vocab_size)
    posterior: Posterior
    std_mean: Tensor
    token_entropy: Tensor | None = None


@dataclass(frozen=True)
class EncoderInputs:
    """Prepared tensors for the encoder forward pass (exposed for testing)."""

    inputs_embeds: Tensor  # (B, P + S, H_enc)
    attention_mask: Tensor | None  # (B, P + S) when prefixed or interleaved, else None
    position_ids: Tensor | None  # (B, P + S) or None (unprefixed unified)
    prefix_len: Tensor | None  # (B,) real prefix lengths when prefixed
    padded_prefix_len: int
    layout: SequenceLayout


@dataclass(frozen=True)
class DecoderInputs:
    """Prepared tensors for the decoder forward pass (exposed for testing)."""

    inputs_embeds: Tensor  # (B, P + S, H_dec)
    attention_mask: Any  # 4D additive Tensor, BlockMask, 2D ones (unmasked interleaved), or None
    position_ids: Tensor | None  # (B, P + S) or None (unprefixed unified)
    padded_prefix_len: int
    layout: SequenceLayout


class CausalRegisterVAE(nn.Module):
    """Causal-Register VAE with optional prefix conditioning and parallel decode.

    Parameter names (``encoder_lm``, ``decoder_lm``, ``register_emb``,
    ``fc_mu``, ``fc_logvar``, and optional ``fc_dec``) are stable across all
    ``mask_mode`` settings so checkpoints remain directly compatible.

    Args:
        config: Validated :class:`VAEConfig`.
        load_decoder: If False, skip loading the decoder backbone and
            ``fc_dec`` (encode-only mode, e.g. for offline latent extraction
            or downstream latent LM training).
    """

    LATENT_START = "<latent>"

    def __init__(self, config: VAEConfig, *, load_decoder: bool = True) -> None:
        super().__init__()
        if not isinstance(config, VAEConfig):
            raise TypeError(f"Expected VAEConfig, got {type(config).__name__}.")
        config.validate()

        self.config = config
        self.chunk_size = config.chunk_size
        self.num_registers = config.num_registers
        self.num_chunks = config.num_chunks
        self.kl_weight = config.kl_weight
        self.mask_mode = config.mask_mode
        self.position_mode = config.position_mode
        self.prefix_offset = config.prefix_offset
        self.parallel_decode = config.parallel_decode
        self.decoder_token_dropout = config.decoder_token_dropout
        self.freeze_decoder = config.freeze_decoder
        self.model_dtype = _DTYPE_MAP[config.model_dtype]
        self._has_decoder = load_decoder
        self._use_block_mask = (
            config.mask_mode != "unmasked" and config.decoder_attn_impl == "flex_attention"
        )
        self._block_mask: Any = None
        self._block_mask_device: torch.device | None = None

        enc_name = config.resolved_encoder_name
        dec_name = config.resolved_decoder_name
        self.encoder_model_name = enc_name
        self.decoder_model_name = dec_name

        # ---- Encoder tower ----
        logger.info("Loading encoder backbone: %s (dtype=%s)", enc_name, self.model_dtype)
        self.encoder_lm = AutoModelForCausalLM.from_pretrained(enc_name, dtype=self.model_dtype)
        # Encoder only produces hidden states; drop unused lm_head.
        del self.encoder_lm.lm_head

        self.hidden_size: int = int(_config_attr(self.encoder_lm.config, "hidden_size"))
        self.latent_dim: int = config.latent_dim or self.hidden_size

        # ---- Decoder tower (loaded once with the target attention backend) ----
        self.dec_hidden_size: int | None = None
        if load_decoder:
            dec_cfg = (
                self.encoder_lm.config
                if dec_name == enc_name
                else AutoConfig.from_pretrained(dec_name)
            )
            self.dec_hidden_size = int(_config_attr(dec_cfg, "hidden_size"))
            if dec_name != enc_name:
                enc_vocab = int(_config_attr(self.encoder_lm.config, "vocab_size"))
                dec_vocab = int(_config_attr(dec_cfg, "vocab_size"))
                if enc_vocab != dec_vocab:
                    raise ValueError(
                        f"Asymmetric encoder/decoder must share a tokenizer: "
                        f"encoder {enc_name!r} vocab_size={enc_vocab} != "
                        f"decoder {dec_name!r} vocab_size={dec_vocab}."
                    )
            dec_load_kwargs: dict[str, Any] = {"dtype": self.model_dtype}
            if self.mask_mode != "unmasked":
                dec_load_kwargs["attn_implementation"] = config.decoder_attn_impl
            logger.info(
                "Loading decoder backbone: %s (frozen=%s, attn=%s)",
                dec_name,
                self.freeze_decoder,
                dec_load_kwargs.get("attn_implementation", "default"),
            )
            self.decoder_lm = AutoModelForCausalLM.from_pretrained(dec_name, **dec_load_kwargs)
            if self.freeze_decoder:
                _freeze_module(self.decoder_lm)
                self.decoder_lm.eval()

        # ---- Latent bottleneck ----
        self.register_emb = nn.Embedding(
            config.num_registers, self.hidden_size, dtype=self.model_dtype
        )
        nn.init.normal_(self.register_emb.weight, mean=0.0, std=0.02)

        self.fc_mu = nn.Linear(self.hidden_size, self.latent_dim, dtype=self.model_dtype)
        self.fc_logvar = nn.Linear(self.hidden_size, self.latent_dim, dtype=self.model_dtype)
        if load_decoder and self.latent_dim != self.dec_hidden_size:
            assert self.dec_hidden_size is not None
            self.fc_dec = nn.Linear(self.latent_dim, self.dec_hidden_size, dtype=self.model_dtype)

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

        # Non-persistent cached dense mask for the default unconditional shape.
        if load_decoder and self.mask_mode != "unmasked" and not self._use_block_mask:
            mask = build_decoder_mask(
                self.chunk_size, self.num_registers, self.num_chunks, self.mask_mode
            )
            self.register_buffer("decoder_mask", mask, persistent=False)

        # ---- Shared tokenizer ----
        self.tokenizer = AutoTokenizer.from_pretrained(enc_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.pad_token_id: int = int(self.tokenizer.pad_token_id)

        trainable, total = _count_parameters(self)
        logger.info(
            "CR-VAE ready: mask=%s pos=%s c%dr%dx%d (%.2fx) dz=%d | trainable=%s / %s (%.2f%%)",
            self.mask_mode,
            self.position_mode,
            self.chunk_size,
            self.num_registers,
            self.num_chunks,
            self.chunk_size / self.num_registers,
            self.latent_dim,
            f"{trainable:,}",
            f"{total:,}",
            100.0 * trainable / max(total, 1),
        )

    # ------------------------------------------------------------------
    # Properties & lifecycle
    # ------------------------------------------------------------------

    @property
    def has_decoder(self) -> bool:
        """Whether the decoder backbone is loaded."""
        return self._has_decoder

    @property
    def total_text_tokens(self) -> int:
        """Current default text length ``chunk_size * num_chunks``."""
        return self.chunk_size * self.num_chunks

    @property
    def total_registers(self) -> int:
        """Current default register count ``num_registers * num_chunks``."""
        return self.num_registers * self.num_chunks

    @property
    def decoder_seq_len(self) -> int:
        """Current default interleaved decoder length (excluding prefix)."""
        return self.num_chunks * (self.num_registers + self.chunk_size)

    def train(self, mode: bool = True) -> CausalRegisterVAE:
        """Set training mode while keeping a frozen decoder in eval mode."""
        super().train(mode)
        if mode and self.freeze_decoder and self._has_decoder:
            self.decoder_lm.eval()
        return self

    def setup_tokenizer(self, tokenizer: Any | None = None) -> int:
        """Register the ``<latent>`` boundary token and grow embeddings if needed.

        Idempotent and never shrinks an already-padded embedding table.

        Args:
            tokenizer: Tokenizer to update. Defaults to ``self.tokenizer``.

        Returns:
            Token ID assigned to ``<latent>``.
        """
        tok = self.tokenizer if tokenizer is None else tokenizer
        tok.add_special_tokens({"additional_special_tokens": [self.LATENT_START]})
        latent_start_id = int(tok.convert_tokens_to_ids(self.LATENT_START))
        new_vocab = len(tok)

        ckpt_io.resize_input_embeddings_no_shrink(self.encoder_lm, new_vocab)
        if self._has_decoder:
            ckpt_io.resize_decoder_embeddings_no_shrink(self.decoder_lm, new_vocab)
        if tok is not self.tokenizer:
            self.tokenizer = tok
        return latent_start_id

    def resize_chunks(self, chunk_size: int, num_registers: int, num_chunks: int) -> None:
        """Update active chunk geometry (e.g. across curriculum stages).

        Requires ``num_registers <= register_emb.num_embeddings`` (the
        pre-allocated envelope).
        """
        if chunk_size <= 0 or num_registers <= 0 or num_chunks <= 0:
            raise ValueError(
                f"chunk_size, num_registers, and num_chunks must be positive, "
                f"got ({chunk_size}, {num_registers}, {num_chunks})."
            )
        if num_registers > self.register_emb.num_embeddings:
            raise ValueError(
                f"num_registers={num_registers} exceeds pre-allocated "
                f"register_emb capacity ({self.register_emb.num_embeddings})."
            )
        if self.position_mode == "interleaved" and chunk_size < num_registers:
            raise ValueError(
                f"position_mode='interleaved' requires chunk_size >= num_registers "
                f"(got {chunk_size} < {num_registers})."
            )

        self.chunk_size = chunk_size
        self.num_registers = num_registers
        self.num_chunks = num_chunks

        if not self._has_decoder or self.mask_mode == "unmasked":
            return
        if self._use_block_mask:
            self._block_mask = None
            self._block_mask_device = None
        else:
            device = self.decoder_mask.device
            mask = build_decoder_mask(
                chunk_size, num_registers, num_chunks, self.mask_mode, device=device
            )
            self.register_buffer("decoder_mask", mask, persistent=False)

    def save_pretrained(
        self,
        save_directory: str | os.PathLike[str],
        *,
        trainable_only: bool = True,
        save_tokenizer: bool = False,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save ``config.json`` and ``model.safetensors`` to ``save_directory``."""
        return ckpt_io.save_pretrained(
            self,
            save_directory,
            trainable_only=trainable_only,
            save_tokenizer=save_tokenizer,
            extra_metadata=extra_metadata,
        )

    @classmethod
    def from_pretrained(
        cls,
        save_directory: str | os.PathLike[str],
        *,
        load_decoder: bool = True,
        model_root: str | os.PathLike[str] | None = None,
        device: torch.device | str | None = None,
        model_dtype: str | None = None,
    ) -> CausalRegisterVAE:
        """Load a saved CR-VAE directory created by :meth:`save_pretrained`."""
        return ckpt_io.load_pretrained(
            cls,
            save_directory,
            load_decoder=load_decoder,
            model_root=model_root,
            device=device,
            model_dtype=model_dtype,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_decoder(self) -> None:
        if not self._has_decoder:
            raise RuntimeError(
                "Decoder is not loaded (model was initialized with load_decoder=False)."
            )

    def _infer_num_chunks(self, text_ids: Tensor) -> int:
        if text_ids.ndim != 2:
            raise ValueError(f"Expected 2D text_ids (B, T), got shape {tuple(text_ids.shape)}.")
        seq_len = text_ids.size(1)
        if seq_len == 0 or seq_len % self.chunk_size != 0:
            raise ValueError(
                f"text_ids length ({seq_len}) must be a positive multiple of "
                f"chunk_size ({self.chunk_size})."
            )
        return seq_len // self.chunk_size

    @staticmethod
    def _normalize_prefix(
        prefix_ids: Tensor | None,
        prefix_mask: Tensor | None,
        batch_size: int,
    ) -> tuple[Tensor | None, Tensor | None]:
        if prefix_ids is None:
            if prefix_mask is not None:
                raise ValueError("prefix_mask was provided without prefix_ids.")
            return None, None
        if prefix_ids.ndim != 2 or prefix_ids.size(0) != batch_size:
            raise ValueError(
                f"Expected prefix_ids of shape ({batch_size}, P), got {tuple(prefix_ids.shape)}."
            )
        if prefix_mask is None:
            prefix_mask = torch.ones_like(prefix_ids, dtype=torch.long)
        elif prefix_mask.shape != prefix_ids.shape:
            raise ValueError(
                f"prefix_mask shape {tuple(prefix_mask.shape)} != "
                f"prefix_ids shape {tuple(prefix_ids.shape)}."
            )
        return prefix_ids, prefix_mask

    def _encoder_embed_tokens(self, token_ids: Tensor) -> Tensor:
        return self.encoder_lm.model.embed_tokens(token_ids)

    def _decoder_embed_tokens(self, token_ids: Tensor) -> Tensor:
        self._require_decoder()
        return self.decoder_lm.model.embed_tokens(token_ids)

    def _run_decoder(self, **kwargs: Any) -> Any:
        self._require_decoder()
        return self.decoder_lm(**kwargs)

    def _project_to_decoder(self, z: Tensor) -> Tensor:
        self._require_decoder()
        if self.latent_dim != self.dec_hidden_size:
            return self.fc_dec(z)
        return z

    def _get_unprefixed_decoder_mask(self, num_chunks: int, device: torch.device) -> Any:
        if self.mask_mode == "unmasked":
            return None
        if self._use_block_mask:
            if num_chunks == self.num_chunks:
                if self._block_mask is None or self._block_mask_device != device:
                    self._block_mask = build_decoder_block_mask(
                        self.chunk_size,
                        self.num_registers,
                        num_chunks,
                        self.mask_mode,
                        device=device,
                    )
                    self._block_mask_device = device
                return self._block_mask
            return build_decoder_block_mask(
                self.chunk_size, self.num_registers, num_chunks, self.mask_mode, device=device
            )
        if num_chunks == self.num_chunks:
            return self.decoder_mask
        return build_decoder_mask(
            self.chunk_size, self.num_registers, num_chunks, self.mask_mode, device=device
        )

    def _build_interleaved_encoder_emb(self, text_ids: Tensor, layout: SequenceLayout) -> Tensor:
        batch_size = text_ids.size(0)
        device = text_ids.device
        text_emb = self._encoder_embed_tokens(text_ids)

        reg_ids = torch.arange(layout.num_registers, device=device)
        reg_emb = self.register_emb(reg_ids).to(text_emb.dtype)
        reg_emb = reg_emb.repeat(layout.num_chunks, 1).unsqueeze(0).expand(batch_size, -1, -1)

        seq = torch.zeros(
            batch_size, layout.seq_len, self.hidden_size, device=device, dtype=text_emb.dtype
        )
        text_idx = torch.tensor(layout.enc_text_pos, dtype=torch.long, device=device)
        reg_idx = torch.tensor(layout.enc_reg_pos, dtype=torch.long, device=device)
        seq[:, text_idx] = text_emb
        seq[:, reg_idx] = reg_emb
        return seq

    def _build_interleaved_decoder_emb(
        self,
        z_dec: Tensor,
        layout: SequenceLayout,
        targets: Tensor,
    ) -> Tensor:
        assert self.dec_hidden_size is not None
        batch_size = z_dec.size(0)
        device = z_dec.device

        seq = torch.zeros(
            batch_size, layout.seq_len, self.dec_hidden_size, device=device, dtype=z_dec.dtype
        )
        reg_idx = torch.tensor(layout.dec_reg_pos, dtype=torch.long, device=device)
        seq[:, reg_idx] = z_dec[:, : layout.total_registers]

        # Replace decoder text *inputs* with pad_token_id while leaving loss
        # labels intact. parallel_decode applies deterministically in both train
        # and eval so metrics match single-forward parallel decoding;
        # decoder_token_dropout is training-only AR regularization.
        if self.parallel_decode:
            dec_targets = torch.full_like(targets, self.pad_token_id)
        elif self.decoder_token_dropout > 0.0 and self.training:
            drop = torch.rand(targets.shape, device=targets.device) < self.decoder_token_dropout
            dec_targets = targets.masked_fill(drop, self.pad_token_id)
        else:
            dec_targets = targets

        text_emb = self._decoder_embed_tokens(dec_targets).to(seq.dtype)
        text_idx = torch.tensor(layout.dec_text_pos, dtype=torch.long, device=device)
        seq[:, text_idx] = text_emb
        return seq

    def build_encoder_inputs(
        self,
        text_ids: Tensor,
        *,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        layout: SequenceLayout | None = None,
    ) -> EncoderInputs:
        """Assemble encoder embeddings, attention mask, and RoPE position IDs."""
        batch_size = text_ids.size(0)
        device = text_ids.device
        nc = self._infer_num_chunks(text_ids)
        if layout is None:
            layout = compute_layout(self.chunk_size, self.num_registers, nc, self.position_mode)
        prefix_ids, prefix_mask = self._normalize_prefix(prefix_ids, prefix_mask, batch_size)

        inter_emb = self._build_interleaved_encoder_emb(text_ids, layout)
        if prefix_ids is None or prefix_mask is None:
            pos_ids = (
                torch.tensor([layout.enc_position_ids], dtype=torch.long, device=device).expand(
                    batch_size, -1
                )
                if layout.enc_position_ids is not None
                else None
            )
            # Pass an explicit 2D all-ones mask when position_ids is set so
            # transformers' create_causal_mask does not treat non-contiguous
            # interleaved positions (diff != 1) as packed-sequence boundaries
            # when use_cache=False (e.g. under gradient checkpointing).
            attn_mask = (
                torch.ones((batch_size, layout.seq_len), dtype=torch.long, device=device)
                if pos_ids is not None
                else None
            )
            return EncoderInputs(
                inputs_embeds=inter_emb,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                prefix_len=None,
                padded_prefix_len=0,
                layout=layout,
            )

        p_len = prefix_ids.size(1)
        prefix_emb = self._encoder_embed_tokens(prefix_ids)
        full_emb = torch.cat([prefix_emb, inter_emb], dim=1)
        inter_mask = torch.ones(batch_size, layout.seq_len, device=device, dtype=prefix_mask.dtype)
        attn_mask = torch.cat([prefix_mask, inter_mask], dim=1)

        prefix_pos, prefix_len = build_prefix_position_ids(prefix_mask)
        text_offset = resolve_text_offset(prefix_len, self.prefix_offset, padded_prefix_len=p_len)
        pos_ids = build_prefixed_position_ids(
            prefix_pos, text_offset, layout.enc_position_ids, layout.seq_len
        )
        return EncoderInputs(
            inputs_embeds=full_emb,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            prefix_len=prefix_len,
            padded_prefix_len=p_len,
            layout=layout,
        )

    def build_decoder_inputs(
        self,
        z_dec: Tensor,
        targets: Tensor,
        *,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        layout: SequenceLayout | None = None,
    ) -> DecoderInputs:
        """Assemble decoder embeddings, attention mask, and RoPE position IDs."""
        self._require_decoder()
        batch_size = z_dec.size(0)
        device = z_dec.device
        nc = self._infer_num_chunks(targets)
        if layout is None:
            layout = compute_layout(self.chunk_size, self.num_registers, nc, self.position_mode)
        prefix_ids, prefix_mask = self._normalize_prefix(prefix_ids, prefix_mask, batch_size)

        inter_emb = self._build_interleaved_decoder_emb(z_dec, layout, targets)
        if prefix_ids is None or prefix_mask is None:
            mask = self._get_unprefixed_decoder_mask(nc, device)
            if isinstance(mask, Tensor):
                mask = mask.to(dtype=inter_emb.dtype)
            pos_ids = (
                torch.tensor([layout.dec_position_ids], dtype=torch.long, device=device).expand(
                    batch_size, -1
                )
                if layout.dec_position_ids is not None
                else None
            )
            if mask is None and pos_ids is not None:
                # Same packed-sequence guard as build_encoder_inputs for
                # unprefixed mask_mode="unmasked" with interleaved positions.
                mask = torch.ones((batch_size, layout.seq_len), dtype=torch.long, device=device)
            return DecoderInputs(
                inputs_embeds=inter_emb,
                attention_mask=mask,
                position_ids=pos_ids,
                padded_prefix_len=0,
                layout=layout,
            )

        if self._use_block_mask:
            raise ValueError(
                "Prefix-conditioned decoding is not supported with "
                "decoder_attn_impl='flex_attention'; use 'sdpa'."
            )

        p_len = prefix_ids.size(1)
        prefix_emb = self._decoder_embed_tokens(prefix_ids).to(z_dec.dtype)
        full_emb = torch.cat([prefix_emb, inter_emb], dim=1)

        prefix_pos, prefix_len = build_prefix_position_ids(prefix_mask)
        text_offset = resolve_text_offset(prefix_len, self.prefix_offset, padded_prefix_len=p_len)
        pos_ids = build_prefixed_position_ids(
            prefix_pos, text_offset, layout.dec_position_ids, layout.seq_len
        )
        dec_mask = build_prefix_decoder_mask(
            prefix_mask,
            self.chunk_size,
            self.num_registers,
            nc,
            self.mask_mode,
            dtype=full_emb.dtype,
        )
        return DecoderInputs(
            inputs_embeds=full_emb,
            attention_mask=dec_mask,
            position_ids=pos_ids,
            padded_prefix_len=p_len,
            layout=layout,
        )

    def _forward_decoder_logits(self, dec: DecoderInputs) -> Tensor:
        kwargs: dict[str, Any] = {"inputs_embeds": dec.inputs_embeds, "use_cache": False}
        if dec.attention_mask is not None:
            kwargs["attention_mask"] = dec.attention_mask
        if dec.position_ids is not None:
            kwargs["position_ids"] = dec.position_ids
        if self._use_block_mask and dec.padded_prefix_len == 0:
            kwargs["kernel_options"] = _FLEX_KERNEL_OPTIONS

        outputs = self._run_decoder(**kwargs)
        logit_pos = (
            torch.tensor(
                dec.layout.dec_logit_pos, dtype=torch.long, device=dec.inputs_embeds.device
            )
            + dec.padded_prefix_len
        )
        return outputs.logits[:, logit_pos]

    # ------------------------------------------------------------------
    # Public forward / encode / decode API
    # ------------------------------------------------------------------

    def encode(
        self,
        text_ids: Tensor,
        *,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        layout: SequenceLayout | None = None,
    ) -> Posterior:
        """Encode chunk-aligned ``text_ids`` into a diagonal Gaussian :class:`Posterior`.

        Args:
            text_ids: ``(B, nc * chunk_size)`` token IDs.
            prefix_ids: Optional ``(B, P)`` conditioning prefix token IDs.
            prefix_mask: Optional ``(B, P)`` mask (1 = real, 0 = pad). Defaults
                to all ones when ``prefix_ids`` is provided.
            layout: Optional precomputed :class:`SequenceLayout`.

        Returns:
            :class:`Posterior` with ``mu`` and ``logvar`` of shape
            ``(B, nc * num_registers, latent_dim)``.
        """
        enc = self.build_encoder_inputs(
            text_ids, prefix_ids=prefix_ids, prefix_mask=prefix_mask, layout=layout
        )
        enc_kwargs: dict[str, Any] = {"inputs_embeds": enc.inputs_embeds, "use_cache": False}
        if enc.attention_mask is not None:
            enc_kwargs["attention_mask"] = enc.attention_mask
        if enc.position_ids is not None:
            enc_kwargs["position_ids"] = enc.position_ids

        outputs = self.encoder_lm.model(**enc_kwargs)
        hidden = outputs.last_hidden_state

        reg_idx = (
            torch.tensor(enc.layout.enc_reg_pos, dtype=torch.long, device=text_ids.device)
            + enc.padded_prefix_len
        )
        reg_hidden = hidden[:, reg_idx]
        return Posterior(mu=self.fc_mu(reg_hidden), logvar=self.fc_logvar(reg_hidden))

    def decode_train(
        self,
        z: Tensor,
        targets: Tensor,
        *,
        labels: Tensor | None = None,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        layout: SequenceLayout | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Single-pass decoder forward for training/evaluation.

        Args:
            z: Latent registers of shape ``(B, nc * num_registers, latent_dim)``.
            targets: ``(B, nc * chunk_size)`` decoder input token IDs (replaced
                with ``pad_token_id`` under ``parallel_decode`` or
                ``decoder_token_dropout``).
            labels: ``(B, nc * chunk_size)`` target token IDs with ``-100`` at
                ignored padding positions. Defaults to ``targets``.
            prefix_ids: Optional ``(B, P)`` conditioning prefix token IDs.
            prefix_mask: Optional ``(B, P)`` mask (1 = real, 0 = pad).
            layout: Optional precomputed :class:`SequenceLayout`.

        Returns:
            ``(logits, ce_loss)`` where ``logits`` has shape
            ``(B, nc * chunk_size, vocab_size)``.
        """
        if labels is None:
            labels = targets
        z_dec = self._project_to_decoder(z)
        dec = self.build_decoder_inputs(
            z_dec, targets, prefix_ids=prefix_ids, prefix_mask=prefix_mask, layout=layout
        )
        logits = self._forward_decoder_logits(dec)
        ce_loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return logits, ce_loss

    def forward(
        self,
        input_ids: Tensor,
        *,
        labels: Tensor | None = None,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        compute_entropy: bool = True,
    ) -> VAEOutput:
        """Full ELBO forward pass: encode, reparameterize, and decode.

        Args:
            input_ids: ``(B, nc * chunk_size)`` token IDs.
            labels: Optional ``(B, nc * chunk_size)`` loss targets (``-100``
                masked). Defaults to ``input_ids``.
            prefix_ids: Optional ``(B, P)`` prefix token IDs.
            prefix_mask: Optional ``(B, P)`` prefix mask (1 = real, 0 = pad).
            compute_entropy: If True, compute mean token entropy over valid
                (``labels != -100``) positions. Set False on non-logging
                training steps to skip the full-vocabulary float32 softmax.
        """
        if labels is None:
            labels = input_ids
        nc = self._infer_num_chunks(input_ids)
        layout = compute_layout(self.chunk_size, self.num_registers, nc, self.position_mode)

        posterior = self.encode(
            input_ids, prefix_ids=prefix_ids, prefix_mask=prefix_mask, layout=layout
        )
        z = posterior.sample()
        logits, ce_loss = self.decode_train(
            z,
            input_ids,
            labels=labels,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            layout=layout,
        )
        kl_loss = posterior.kl(reduction="mean")
        total_loss = ce_loss + self.kl_weight * kl_loss

        token_entropy: Tensor | None = None
        if compute_entropy:
            with torch.no_grad():
                valid = labels != -100
                if valid.any():
                    log_probs = torch.log_softmax(logits[valid].float(), dim=-1)
                    token_entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
                else:
                    token_entropy = logits.new_zeros((), dtype=torch.float32)

        return VAEOutput(
            loss=total_loss,
            ce_loss=ce_loss,
            kl_loss=kl_loss,
            logits=logits,
            posterior=posterior,
            std_mean=posterior.std.mean(),
            token_entropy=token_entropy,
        )

    @torch.no_grad()
    def decode(
        self,
        z: Tensor,
        *,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        mode: str = "auto",
        temperature: float = 0.0,
        top_k: int | None = None,
        num_chunks: int | None = None,
        allow_mismatch: bool = False,
    ) -> Tensor:
        """Decode latent registers ``z`` back into token IDs.

        Preserves the caller's ``training`` mode on return.

        Args:
            z: ``(B, nc * num_registers, latent_dim)`` latent registers.
            prefix_ids: Optional ``(B, P)`` conditioning prefix token IDs.
            prefix_mask: Optional ``(B, P)`` prefix mask (1 = real, 0 = pad).
            mode: ``"auto"`` (default: ``"parallel"`` when
                ``parallel_decode=True``, else ``"ar"``), ``"ar"``, or
                ``"parallel"``.
            temperature: Sampling temperature (``<= 0`` for greedy decoding).
            top_k: Optional top-k truncation when ``temperature > 0``.
            num_chunks: Optional chunk count override (defaults to
                ``z.size(1) // num_registers``).
            allow_mismatch: Permit decoding modes mismatched with
                ``parallel_decode`` (e.g. for ablations).

        Returns:
            ``(B, num_chunks * chunk_size)`` reconstructed token IDs.
        """
        self._require_decoder()
        if z.ndim != 3:
            raise ValueError(f"Expected 3D latent z (B, R, D), got shape {tuple(z.shape)}.")
        if num_chunks is None:
            if z.size(1) == 0 or z.size(1) % self.num_registers != 0:
                raise ValueError(
                    f"z register count ({z.size(1)}) must be a positive multiple of "
                    f"num_registers ({self.num_registers})."
                )
            num_chunks = z.size(1) // self.num_registers
        elif num_chunks <= 0 or num_chunks * self.num_registers > z.size(1):
            raise ValueError(
                f"num_chunks={num_chunks} requires {num_chunks * self.num_registers} "
                f"registers, but z has {z.size(1)}."
            )

        resolved_mode = resolve_decode_mode(
            mode, self.parallel_decode, allow_mismatch=allow_mismatch
        )
        prefix_ids, prefix_mask = self._normalize_prefix(prefix_ids, prefix_mask, z.size(0))

        was_training = self.training
        self.eval()
        try:
            z_dec = self._project_to_decoder(z)
            if resolved_mode == "parallel":
                pad_targets = torch.full(
                    (z.size(0), num_chunks * self.chunk_size),
                    self.pad_token_id,
                    dtype=torch.long,
                    device=z.device,
                )
                dec = self.build_decoder_inputs(
                    z_dec, pad_targets, prefix_ids=prefix_ids, prefix_mask=prefix_mask
                )
                logits = self._forward_decoder_logits(dec)
                return sample_logits(logits, temperature=temperature, top_k=top_k)

            prefix_emb = self._decoder_embed_tokens(prefix_ids) if prefix_ids is not None else None
            ar_fn = {
                "causal": decode_ar_causal,
                "local": decode_ar_local,
                "unmasked": decode_ar_unmasked,
            }[self.mask_mode]
            return ar_fn(
                self._run_decoder,
                self._decoder_embed_tokens,
                z_dec,
                chunk_size=self.chunk_size,
                num_registers=self.num_registers,
                num_chunks=num_chunks,
                position_mode=self.position_mode,
                prefix_emb=prefix_emb,
                prefix_mask=prefix_mask,
                prefix_offset=self.prefix_offset,
                temperature=temperature,
                top_k=top_k,
            )
        finally:
            if was_training:
                self.train()
                if self.freeze_decoder and self._has_decoder:
                    self.decoder_lm.eval()

    @torch.no_grad()
    def reconstruct(
        self,
        text_ids: Tensor,
        *,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        sample_latent: bool = False,
        mode: str = "auto",
        temperature: float = 0.0,
        top_k: int | None = None,
        allow_mismatch: bool = False,
    ) -> tuple[Tensor, Posterior]:
        """Encode ``text_ids`` and decode back to token IDs.

        Returns:
            ``(reconstructed_ids, posterior)``.
        """
        self._require_decoder()
        nc = self._infer_num_chunks(text_ids)
        was_training = self.training
        self.eval()
        try:
            posterior = self.encode(text_ids, prefix_ids=prefix_ids, prefix_mask=prefix_mask)
            z = posterior.sample() if sample_latent else posterior.mu
            recon_ids = self.decode(
                z,
                prefix_ids=prefix_ids,
                prefix_mask=prefix_mask,
                mode=mode,
                temperature=temperature,
                top_k=top_k,
                num_chunks=nc,
                allow_mismatch=allow_mismatch,
            )
            return recon_ids, posterior
        finally:
            if was_training:
                self.train()
                if self.freeze_decoder and self._has_decoder:
                    self.decoder_lm.eval()

    @torch.no_grad()
    def sample_prior(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        prefix_ids: Tensor | None = None,
        prefix_mask: Tensor | None = None,
        mode: str = "auto",
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Tensor:
        """Sample ``z ~ N(0, I)`` and decode ``total_text_tokens`` tokens."""
        target_device = self.register_emb.weight.device if device is None else torch.device(device)
        z = torch.randn(
            batch_size,
            self.total_registers,
            self.latent_dim,
            device=target_device,
            dtype=self.model_dtype,
        )
        return self.decode(
            z,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            mode=mode,
            temperature=temperature,
            top_k=top_k,
        )

    @torch.no_grad()
    def encode_text(
        self,
        text: str,
        *,
        prefix: str | None = None,
        sample: bool = False,
    ) -> Tensor:
        """Convenience helper: tokenize and encode a single string."""
        device = self.register_emb.weight.device
        input_ids, prefix_ids, prefix_mask = self._tokenize_single(text, prefix, device)
        was_training = self.training
        self.eval()
        try:
            posterior = self.encode(input_ids, prefix_ids=prefix_ids, prefix_mask=prefix_mask)
            return posterior.sample() if sample else posterior.mu
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def reconstruct_text(
        self,
        text: str,
        *,
        prefix: str | None = None,
        mode: str = "auto",
        temperature: float = 0.0,
        top_k: int | None = 50,
    ) -> str:
        """Convenience helper: encode and reconstruct a single string."""
        device = self.register_emb.weight.device
        input_ids, prefix_ids, prefix_mask = self._tokenize_single(text, prefix, device)
        recon_ids, _ = self.reconstruct(
            input_ids,
            prefix_ids=prefix_ids,
            prefix_mask=prefix_mask,
            mode=mode,
            temperature=temperature,
            top_k=top_k,
        )
        return str(self.tokenizer.decode(recon_ids[0], skip_special_tokens=True))

    def _tokenize_single(
        self,
        text: str,
        prefix: str | None,
        device: torch.device,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        ids = self.tokenizer(
            text,
            truncation=True,
            max_length=self.total_text_tokens,
            add_special_tokens=False,
        )["input_ids"]
        padded_len = max(
            self.chunk_size,
            ((len(ids) + self.chunk_size - 1) // self.chunk_size) * self.chunk_size,
        )
        ids = ids + [self.pad_token_id] * (padded_len - len(ids))
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)

        if prefix is None:
            return input_ids, None, None
        p_ids = self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
        if self.config.use_prefix and self.LATENT_START in self.tokenizer.get_vocab():
            p_ids = p_ids + [int(self.tokenizer.convert_tokens_to_ids(self.LATENT_START))]
        if not p_ids:
            raise ValueError("prefix must tokenize to at least one token.")
        prefix_ids = torch.tensor([p_ids], dtype=torch.long, device=device)
        prefix_mask = torch.ones_like(prefix_ids)
        return input_ids, prefix_ids, prefix_mask
