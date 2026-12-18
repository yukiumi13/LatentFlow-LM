"""Configuration schema for the Causal-Register VAE (CR-VAE).

This module intentionally depends only on the Python standard library and has
no import-time side effects. Hydra/OmegaConf registration lives in
``latentflow.cli._hydra``.
"""

from dataclasses import asdict, dataclass
from typing import Any, Literal

MaskMode = Literal["causal", "local", "unmasked"]
PositionMode = Literal["interleaved", "unified"]
DecodeMode = Literal["auto", "ar", "parallel"]
ModelDType = Literal["bfloat16", "float16", "float32"]
AttnImpl = Literal["sdpa", "flex_attention"]

VALID_MASK_MODES: tuple[str, ...] = ("causal", "local", "unmasked")
VALID_POSITION_MODES: tuple[str, ...] = ("interleaved", "unified")
VALID_DECODE_MODES: tuple[str, ...] = ("auto", "ar", "parallel")
VALID_MODEL_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
VALID_ATTN_IMPLS: tuple[str, ...] = ("sdpa", "flex_attention")


@dataclass
class VAEConfig:
    """Architecture and objective configuration for :class:`CausalRegisterVAE`.

    String fields are typed as ``str`` (rather than ``Literal``) so the
    dataclass remains directly compatible with OmegaConf structured configs;
    values are strictly validated in :meth:`__post_init__`.

    Attributes:
        model_name: Default Hugging Face model ID or local path for both
            encoder and decoder backbones.
        encoder_model_name: Optional override for the encoder backbone. When
            empty, falls back to ``model_name``. Both towers must share a
            tokenizer (verified via ``vocab_size`` when loading the decoder).
        decoder_model_name: Optional override for the decoder backbone. When
            empty, falls back to ``model_name``.
        chunk_size: Number of text tokens compressed per chunk.
        num_registers: Number of latent register tokens emitted per chunk.
            During curriculum training, this also sets the pre-allocated
            ``register_emb`` capacity (the maximum across stages).
        num_chunks: Default number of chunks (defines the maximum sequence
            envelope ``chunk_size * num_chunks``; runtime batches may pass
            fewer chunks).
        latent_dim: Bottleneck dimension per register. ``0`` uses the encoder
            ``hidden_size`` without changing width.
        kl_weight: Weight ``beta`` on the KL divergence term in the ELBO.
        mask_mode: Decoder attention pattern:
            - ``"causal"``: registers chain causally across chunks; text in
              chunk ``i`` attends to registers in chunks ``0..i`` and causally
              to text within chunk ``i`` only (no cross-chunk text leakage).
            - ``"local"``: each chunk is isolated to its own registers and text.
            - ``"unmasked"``: standard causal attention over the interleaved
              sequence (kept for ablation; allows cross-chunk text attention).
        position_mode: RoPE position assignment:
            - ``"interleaved"``: text tokens receive contiguous positions
              ``0..T-1``; register ``r`` in chunk ``i`` sits at
              ``i * cs + (r + 1) * (cs // nr) - 1``. Requires
              ``chunk_size >= num_registers``.
            - ``"unified"``: sequential positions ``0..S-1`` over the
              interleaved sequence.
        use_prefix: Whether the model is configured for prefix-conditioned
            training/evaluation (registers the ``<latent>`` boundary token and
            selects the question-conditioned data pipeline).
        prefix_offset: Fixed RoPE offset added to all interleaved text and
            register positions when a prefix is supplied. ``0`` uses each
            sample's actual non-pad prefix length instead. When positive,
            every sample's prefix length must be ``<= prefix_offset``.
        parallel_decode: If True, deterministically replace all decoder text
            input tokens with ``pad_token_id`` in both train and eval (labels
            are unchanged), enabling single-forward position-conditioned
            ``mode="parallel"`` decoding. Cannot be combined with
            ``decoder_token_dropout > 0``.
        decoder_token_dropout: Training-only probability in ``[0.0, 1.0)`` of
            replacing each decoder teacher-forced text input token with
            ``pad_token_id`` (labels are unchanged) during autoregressive
            training. Use ``parallel_decode=True`` for full-mask parallel
            decoding instead of ``1.0``.
        model_dtype: Parameter dtype (``"bfloat16"``, ``"float16"``, or
            ``"float32"``), independent of AMP autocast.
        decoder_attn_impl: Attention backend for the decoder when
            ``mask_mode != "unmasked"`` (``"sdpa"`` or ``"flex_attention"``).
            Prefix-conditioned decoding requires ``"sdpa"``.
        freeze_decoder: If True, freeze all decoder backbone parameters.
    """

    model_name: str = "Qwen/Qwen3-1.7B"
    encoder_model_name: str = ""
    decoder_model_name: str = ""

    chunk_size: int = 64
    num_registers: int = 4
    num_chunks: int = 8
    latent_dim: int = 0
    kl_weight: float = 1e-4

    mask_mode: str = "causal"
    position_mode: str = "interleaved"
    use_prefix: bool = True
    prefix_offset: int = 0
    parallel_decode: bool = False
    decoder_token_dropout: float = 0.0

    model_dtype: str = "bfloat16"
    decoder_attn_impl: str = "sdpa"
    freeze_decoder: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all configuration fields, raising ``ValueError`` on error."""
        if not self.resolved_encoder_name:
            raise ValueError("model_name or encoder_model_name must be non-empty.")
        if not self.resolved_decoder_name:
            raise ValueError("model_name or decoder_model_name must be non-empty.")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}.")
        if self.num_registers <= 0:
            raise ValueError(f"num_registers must be positive, got {self.num_registers}.")
        if self.num_chunks <= 0:
            raise ValueError(f"num_chunks must be positive, got {self.num_chunks}.")
        if self.latent_dim < 0:
            raise ValueError(f"latent_dim must be >= 0, got {self.latent_dim}.")
        if self.kl_weight < 0:
            raise ValueError(f"kl_weight must be >= 0, got {self.kl_weight}.")
        if self.mask_mode not in VALID_MASK_MODES:
            raise ValueError(
                f"mask_mode must be one of {VALID_MASK_MODES}, got {self.mask_mode!r}."
            )
        if self.position_mode not in VALID_POSITION_MODES:
            raise ValueError(
                f"position_mode must be one of {VALID_POSITION_MODES}, got {self.position_mode!r}."
            )
        if self.position_mode == "interleaved" and self.chunk_size < self.num_registers:
            raise ValueError(
                f"position_mode='interleaved' requires chunk_size >= num_registers "
                f"(got chunk_size={self.chunk_size}, num_registers={self.num_registers})."
            )
        if self.prefix_offset < 0:
            raise ValueError(f"prefix_offset must be >= 0, got {self.prefix_offset}.")
        if self.decoder_token_dropout == 1.0:
            raise ValueError(
                "decoder_token_dropout must be in [0.0, 1.0); "
                "set parallel_decode=True instead of decoder_token_dropout=1.0."
            )
        if not (0.0 <= self.decoder_token_dropout < 1.0):
            raise ValueError(
                f"decoder_token_dropout must be in [0.0, 1.0), got {self.decoder_token_dropout}."
            )
        if self.parallel_decode and self.decoder_token_dropout > 0.0:
            raise ValueError(
                "parallel_decode=True cannot be combined with decoder_token_dropout > 0 "
                f"(got {self.decoder_token_dropout}); parallel_decode already replaces "
                "all decoder text inputs with pad_token_id."
            )
        if self.model_dtype not in VALID_MODEL_DTYPES:
            raise ValueError(
                f"model_dtype must be one of {VALID_MODEL_DTYPES}, got {self.model_dtype!r}."
            )
        if self.decoder_attn_impl not in VALID_ATTN_IMPLS:
            raise ValueError(
                f"decoder_attn_impl must be one of {VALID_ATTN_IMPLS}, "
                f"got {self.decoder_attn_impl!r}."
            )
        if self.use_prefix and self.decoder_attn_impl == "flex_attention":
            raise ValueError(
                "decoder_attn_impl='flex_attention' is only supported for "
                "unconditional (use_prefix=False) models; use 'sdpa' with prefixes."
            )

    @property
    def resolved_encoder_name(self) -> str:
        """Backbone identifier for the encoder (and the shared data tokenizer)."""
        return self.encoder_model_name or self.model_name

    @property
    def resolved_decoder_name(self) -> str:
        """Backbone identifier for the decoder."""
        return self.decoder_model_name or self.model_name

    @property
    def total_text_tokens(self) -> int:
        """Default maximum text sequence length ``chunk_size * num_chunks``."""
        return self.chunk_size * self.num_chunks

    @property
    def total_registers(self) -> int:
        """Default total register count ``num_registers * num_chunks``."""
        return self.num_registers * self.num_chunks

    @property
    def compression_ratio(self) -> float:
        """Text tokens per latent register (``chunk_size / num_registers``)."""
        return self.chunk_size / self.num_registers

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VAEConfig":
        """Construct and validate a :class:`VAEConfig` from a dictionary.

        Raises:
            ValueError: If unknown keys are present or any field is invalid.
        """
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Unknown VAEConfig field(s): {unknown}.")
        return cls(**data)
