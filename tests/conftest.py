"""Hermetic, offline-only pytest fixtures using tiny random-init Qwen3 models."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

TOKENIZER_VOCAB_SIZE = 128
PADDED_VOCAB_SIZE = 160


def build_synthetic_tokenizer(*, eos_as_pad: bool = False) -> PreTrainedTokenizerFast:
    """Create a deterministic in-memory fast tokenizer with zero network calls."""
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for i in range(3, TOKENIZER_VOCAB_SIZE):
        vocab[f"w{i}"] = i
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<eos>" if eos_as_pad else "<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def _save_tiny_qwen3(
    directory: Path,
    *,
    vocab_size: int,
    hidden_size: int = 64,
    num_heads: int = 2,
    tie_word_embeddings: bool = True,
    seed: int = 0,
) -> str:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=1,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=hidden_size // num_heads,
        max_position_embeddings=256,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen3ForCausalLM(cfg)
    model.save_pretrained(directory)
    build_synthetic_tokenizer().save_pretrained(directory)
    return str(directory)


@pytest.fixture(scope="session")
def tiny_qwen3_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Tiny Qwen3 with padded vocab (160 > 128) and tied embeddings."""
    return _save_tiny_qwen3(
        tmp_path_factory.mktemp("tiny_qwen3_padded"),
        vocab_size=PADDED_VOCAB_SIZE,
        hidden_size=64,
        tie_word_embeddings=True,
        seed=1,
    )


@pytest.fixture(scope="session")
def tiny_qwen3_unpadded_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Tiny Qwen3 with exact vocab (128 == len(tokenizer)), like Llama 3.1."""
    return _save_tiny_qwen3(
        tmp_path_factory.mktemp("tiny_qwen3_unpadded"),
        vocab_size=TOKENIZER_VOCAB_SIZE,
        hidden_size=64,
        tie_word_embeddings=False,
        seed=2,
    )


@pytest.fixture(scope="session")
def tiny_qwen3_wide_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Tiny Qwen3 with matching padded vocab (160) and wider hidden_size (96)."""
    return _save_tiny_qwen3(
        tmp_path_factory.mktemp("tiny_qwen3_wide"),
        vocab_size=PADDED_VOCAB_SIZE,
        hidden_size=96,
        num_heads=3,
        tie_word_embeddings=True,
        seed=3,
    )


@pytest.fixture(scope="session")
def tiny_qwen3_mismatch_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Tiny Qwen3 with mismatched vocab_size (200 != 160)."""
    return _save_tiny_qwen3(
        tmp_path_factory.mktemp("tiny_qwen3_mismatch"),
        vocab_size=200,
        hidden_size=64,
        tie_word_embeddings=True,
        seed=4,
    )


@pytest.fixture()
def synthetic_tokenizer() -> PreTrainedTokenizerFast:
    return build_synthetic_tokenizer()
