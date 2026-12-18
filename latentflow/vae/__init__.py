"""Causal-Register VAE (CR-VAE) public API."""

from latentflow.vae.config import (
    AttnImpl,
    DecodeMode,
    MaskMode,
    ModelDType,
    PositionMode,
    VAEConfig,
)
from latentflow.vae.inspection import (
    ReconstructionSample,
    format_samples_html,
    plot_decoder_mask,
    reconstruct_batch,
)
from latentflow.vae.layout import SequenceLayout, compute_layout, interleaved_register_positions
from latentflow.vae.masks import (
    build_decoder_bool_mask,
    build_decoder_mask,
    build_prefix_decoder_mask,
    make_decoder_mask_mod,
)
from latentflow.vae.modeling import (
    CausalRegisterVAE,
    DecoderInputs,
    EncoderInputs,
    Posterior,
    VAEOutput,
)

__all__ = [
    "AttnImpl",
    "CausalRegisterVAE",
    "DecodeMode",
    "DecoderInputs",
    "EncoderInputs",
    "MaskMode",
    "ModelDType",
    "PositionMode",
    "Posterior",
    "ReconstructionSample",
    "SequenceLayout",
    "VAEConfig",
    "VAEOutput",
    "build_decoder_bool_mask",
    "build_decoder_mask",
    "build_prefix_decoder_mask",
    "compute_layout",
    "format_samples_html",
    "interleaved_register_positions",
    "make_decoder_mask_mod",
    "plot_decoder_mask",
    "reconstruct_batch",
]
