"""Reconstruction inspection, HTML diff rendering, and mask visualization."""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from latentflow.vae.masks import build_decoder_bool_mask

if TYPE_CHECKING:
    from latentflow.vae.modeling import CausalRegisterVAE

_REG_STYLE = (
    "background:#e3f2fd;color:#1565c0;padding:2px 6px;"
    "border-radius:3px;font-weight:bold;font-size:0.85em;"
)
_ROUND_COLORS = ("#fff3e0", "#e8f5e9", "#e3f2fd", "#fce4ec", "#f3e5f5")


@dataclass(frozen=True)
class ReconstructionSample:
    """Per-example reconstruction result and latent diagnostics."""

    orig_text: str
    recon_text: str
    orig_ids: Tensor  # (T,) CPU tensor
    recon_ids: Tensor  # (T,) CPU tensor (padding positions masked to pad_token_id)
    num_content_chunks: int
    num_content_tokens: int
    token_acc: float
    kl: float
    std_mean: float
    content_std_mean: float
    sigma_per_reg: list[float]


def count_content_chunks(
    token_ids: Tensor,
    chunk_size: int,
    num_chunks: int,
    pad_token_id: int,
) -> int:
    """Return the count of leading chunks containing at least one non-pad token."""
    count = 0
    for i in range(num_chunks):
        chunk = token_ids[i * chunk_size : (i + 1) * chunk_size]
        if chunk.numel() == 0 or bool((chunk == pad_token_id).all()):
            break
        count += 1
    return count


def decode_with_chunks(
    token_ids: Tensor,
    tokenizer: Any,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    pad_token_id: int,
    *,
    reg_position: str = "after",
) -> str:
    """Decode ``token_ids`` chunk-by-chunk with ``[REG×N]`` boundary markers."""
    marker = f" [REG×{num_registers}] "
    parts: list[str] = []
    for i in range(num_chunks):
        chunk = token_ids[i * chunk_size : (i + 1) * chunk_size]
        non_pad = [t for t in chunk.tolist() if t != pad_token_id]
        if not non_pad:
            break
        if reg_position == "before":
            parts.append(marker)
        parts.append(tokenizer.decode(non_pad, skip_special_tokens=True))
        if reg_position == "after":
            parts.append(marker)
    return "".join(parts)


@torch.no_grad()
def reconstruct_batch(
    model: CausalRegisterVAE,
    input_ids: Tensor,
    tokenizer: Any,
    *,
    pad_token_id: int,
    prefix_ids: Tensor | None = None,
    prefix_mask: Tensor | None = None,
    mode: str = "auto",
    temperature: float = 0.0,
    top_k: int | None = 50,
    sample_latent: bool = False,
    allow_mismatch: bool = False,
) -> list[ReconstructionSample]:
    """Reconstruct a batch and compute per-sample token accuracy and KL/sigma stats."""
    cs = model.chunk_size
    nr = model.num_registers
    batch_nc = input_ids.size(1) // cs

    generated, posterior = model.reconstruct(
        input_ids,
        prefix_ids=prefix_ids,
        prefix_mask=prefix_mask,
        sample_latent=sample_latent,
        mode=mode,
        temperature=temperature,
        top_k=top_k,
        allow_mismatch=allow_mismatch,
    )
    sigma = posterior.std  # (B, batch_nc * nr, D)
    sigma_per_reg = sigma.mean(dim=-1)
    kl_per_sample = posterior.kl(reduction="per_sample")

    samples: list[ReconstructionSample] = []
    for i in range(input_ids.size(0)):
        orig_ids = input_ids[i].detach().cpu()
        recon_ids = generated[i].detach().cpu().clone()
        n_chunks = count_content_chunks(orig_ids, cs, batch_nc, pad_token_id)

        pad_mask = orig_ids == pad_token_id
        recon_ids[pad_mask] = pad_token_id
        content_mask = ~pad_mask
        n_content = int(content_mask.sum().item())
        n_match = int(((recon_ids == orig_ids) & content_mask).sum().item())
        token_acc = n_match / n_content if n_content > 0 else 0.0

        n_content_regs = n_chunks * nr
        content_std = float(sigma[i, :n_content_regs].mean().item()) if n_content_regs > 0 else 0.0

        samples.append(
            ReconstructionSample(
                orig_text=decode_with_chunks(
                    orig_ids, tokenizer, cs, nr, batch_nc, pad_token_id, reg_position="after"
                ),
                recon_text=decode_with_chunks(
                    recon_ids, tokenizer, cs, nr, n_chunks, pad_token_id, reg_position="before"
                ),
                orig_ids=orig_ids,
                recon_ids=recon_ids,
                num_content_chunks=n_chunks,
                num_content_tokens=n_content,
                token_acc=token_acc,
                kl=float(kl_per_sample[i].item()),
                std_mean=float(sigma[i].mean().item()),
                content_std_mean=content_std,
                sigma_per_reg=[float(v) for v in sigma_per_reg[i].tolist()],
            )
        )
    return samples


def _highlight_reg(text: str) -> str:
    escaped = html_lib.escape(text)
    return re.sub(
        r"\[REG×(\d+)\]",
        rf'<span style="{_REG_STYLE}">[REG×\1]</span>',
        escaped,
    )


def _decode_per_chunk(
    token_ids: Tensor,
    tokenizer: Any,
    chunk_size: int,
    num_chunks: int,
    pad_token_id: int,
) -> list[str]:
    chunks: list[str] = []
    for i in range(num_chunks):
        chunk = token_ids[i * chunk_size : (i + 1) * chunk_size]
        non_pad = [t for t in chunk.tolist() if t != pad_token_id]
        if not non_pad:
            break
        chunks.append(tokenizer.decode(non_pad, skip_special_tokens=True))
    return chunks


def _render_tokens_html(
    token_ids: Tensor,
    tokenizer: Any,
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    pad_token_id: int,
    *,
    reg_position: str,
) -> str:
    tok_box = (
        "display:inline-block;border:1px solid #ccc;border-radius:3px;"
        "padding:1px 3px;margin:1px;text-align:center;vertical-align:top;"
        "line-height:1.3;background:#fafafa;"
    )
    tok_idx = "display:block;font-size:0.6em;color:#aaa;border-top:1px solid #eee;margin-top:1px;"
    reg_box = f"display:inline-block;{_REG_STYLE}margin:1px 4px;vertical-align:top;line-height:2.4;"
    reg_span = f'<span style="{reg_box}">[REG×{num_registers}]</span>'

    parts: list[str] = []
    pos = 0
    for i in range(num_chunks):
        chunk = token_ids[i * chunk_size : (i + 1) * chunk_size]
        non_pad = [t for t in chunk.tolist() if t != pad_token_id]
        if not non_pad:
            break
        if reg_position == "before":
            parts.append(reg_span)
        for tid in non_pad:
            text = html_lib.escape(tokenizer.decode([tid]))
            text = text.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥") or "∅"
            parts.append(
                f'<span style="{tok_box}">'
                f'<span style="display:block;white-space:pre;">{text}</span>'
                f'<span style="{tok_idx}">{pos}</span>'
                f"</span>"
            )
            pos += 1
        if reg_position == "after":
            parts.append(reg_span)
    return "".join(parts)


def format_samples_html(
    rounds: list[list[ReconstructionSample]] | list[ReconstructionSample],
    title: str,
    *,
    tokenizer: Any | None = None,
    chunk_size: int | None = None,
    num_registers: int | None = None,
    pad_token_id: int | None = None,
) -> str:
    """Render one or more rounds of :class:`ReconstructionSample` as HTML.

    Accepts either a flat ``list[ReconstructionSample]`` (single round) or
    ``list[list[ReconstructionSample]]`` (``rounds[round_idx][sample_idx]``).
    """
    if not rounds:
        return f"<h3>{html_lib.escape(title)}</h3>"
    if isinstance(rounds[0], ReconstructionSample):
        all_rounds: list[list[ReconstructionSample]] = [rounds]  # type: ignore[list-item]
    else:
        all_rounds = rounds  # type: ignore[assignment]

    num_rounds = len(all_rounds)
    num_samples = len(all_rounds[0])
    per_chunk = (
        tokenizer is not None
        and chunk_size is not None
        and num_registers is not None
        and pad_token_id is not None
    )
    orig_style = "background:#f0f0f0;padding:4px 8px;margin:0;white-space:pre-wrap;"

    parts = [f"<h3>{html_lib.escape(title)}</h3>"]
    for idx in range(num_samples):
        s0 = all_rounds[0][idx]
        n_ch = s0.num_content_chunks
        round_note = f", {num_rounds} rounds" if num_rounds > 1 else ""
        block = [
            "<div style='margin-bottom:20px;font-family:monospace;"
            "border:1px solid #ddd;padding:12px;border-radius:6px;'>",
            f"<b>Sample [{idx}]</b> ({n_ch} chunks{round_note}, "
            f"acc={s0.token_acc:.2%}, kl={s0.kl:.4f}, "
            f"σ_content={s0.content_std_mean:.4f})<br><br>",
        ]

        if per_chunk:
            assert chunk_size is not None and num_registers is not None and pad_token_id is not None
            orig_chunks = _decode_per_chunk(s0.orig_ids, tokenizer, chunk_size, n_ch, pad_token_id)
            round_chunks = [
                _decode_per_chunk(
                    all_rounds[r][idx].recon_ids, tokenizer, chunk_size, n_ch, pad_token_id
                )
                for r in range(num_rounds)
            ]
            for ci, orig_text in enumerate(orig_chunks):
                sigmas = s0.sigma_per_reg[ci * num_registers : (ci + 1) * num_registers]
                sigma_str = ", ".join(f"{v:.3f}" for v in sigmas)
                block.append(
                    "<div style='margin-top:4px;'>"
                    f"<span style='font-size:0.75em;color:#999;float:right;'>σ=[{sigma_str}]</span>"
                    "</div>"
                    f"<pre style='{orig_style}'>{html_lib.escape(orig_text)}</pre>"
                )
                for r in range(num_rounds):
                    bg = _ROUND_COLORS[r % len(_ROUND_COLORS)]
                    rc = round_chunks[r][ci] if ci < len(round_chunks[r]) else ""
                    label = (
                        f"<span style='font-size:0.75em;color:#888;'>#{r + 1}</span> "
                        if num_rounds > 1
                        else ""
                    )
                    block.append(
                        f"<pre style='background:{bg};padding:4px 8px;margin:0;"
                        f"white-space:pre-wrap;'>{label}{html_lib.escape(rc)}</pre>"
                    )

            block.append(
                "<details style='margin:4px 0 8px 0;'>"
                "<summary style='cursor:pointer;font-size:0.85em;color:#666;'>"
                "token view (original)</summary>"
                "<div style='background:#f0f0f0;padding:8px;overflow-x:auto;'>"
                f"{_render_tokens_html(s0.orig_ids, tokenizer, chunk_size, num_registers, n_ch, pad_token_id, reg_position='after')}"
                "</div></details>"
            )
            for r in range(num_rounds):
                bg = _ROUND_COLORS[r % len(_ROUND_COLORS)]
                tag = f"recon #{r + 1}" if num_rounds > 1 else "reconstructed"
                block.append(
                    "<details style='margin:4px 0 8px 0;'>"
                    f"<summary style='cursor:pointer;font-size:0.85em;color:#666;'>"
                    f"token view ({tag})</summary>"
                    f"<div style='background:{bg};padding:8px;overflow-x:auto;'>"
                    f"{_render_tokens_html(all_rounds[r][idx].recon_ids, tokenizer, chunk_size, num_registers, n_ch, pad_token_id, reg_position='before')}"
                    "</div></details>"
                )
        else:
            block.append(f"<pre style='{orig_style}'>{_highlight_reg(s0.orig_text)}</pre>")
            for r in range(num_rounds):
                bg = _ROUND_COLORS[r % len(_ROUND_COLORS)]
                label = (
                    f"<span style='font-size:0.75em;color:#888;'>#{r + 1}</span> "
                    if num_rounds > 1
                    else ""
                )
                block.append(
                    f"<pre style='background:{bg};padding:4px 8px;margin:0;"
                    f"white-space:pre-wrap;'>{label}"
                    f"{_highlight_reg(all_rounds[r][idx].recon_text)}</pre>"
                )

        block.append("</div>")
        parts.append("".join(block))
    return "".join(parts)


def plot_decoder_mask(
    chunk_size: int,
    num_registers: int,
    num_chunks: int,
    mask_mode: str = "causal",
) -> Any:
    """Render the interleaved decoder attention mask as a matplotlib Figure.

    Requires the optional ``matplotlib`` dependency (``pip install 'latentflow-lm[viz]'``).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise ImportError(
            "plot_decoder_mask requires `matplotlib`. Install with: "
            "pip install 'latentflow-lm[viz]'"
        ) from exc

    bool_mask = build_decoder_bool_mask(chunk_size, num_registers, num_chunks, mask_mode).numpy()
    block = num_registers + chunk_size
    seq_len = num_chunks * block

    kv_is_reg = (np.arange(seq_len) % block) < num_registers
    img = np.where(bool_mask, np.where(kv_is_reg[None, :], 1, 2), 0).astype(np.int8)

    cmap = ListedColormap(["#ffffff", "#bbdefb", "#ffe0b2"])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap=cmap, vmin=0, vmax=2, aspect="equal", interpolation="none", origin="upper")

    for i in range(1, num_chunks):
        pos = i * block - 0.5
        ax.axhline(pos, color="#666", linewidth=0.8, linestyle="--")
        ax.axvline(pos, color="#666", linewidth=0.8, linestyle="--")
    for i in range(num_chunks):
        pos = i * block + num_registers - 0.5
        ax.axhline(pos, color="#aaa", linewidth=0.4, linestyle=":")
        ax.axvline(pos, color="#aaa", linewidth=0.4, linestyle=":")

    ticks: list[float] = []
    labels: list[str] = []
    for i in range(num_chunks):
        ticks.extend(
            [i * block + (num_registers - 1) / 2, i * block + num_registers + (chunk_size - 1) / 2]
        )
        labels.extend([f"R{i}", f"T{i}"])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Key / Value position")
    ax.set_ylabel("Query position")
    ax.set_title(
        f"CR-VAE decoder mask (mode={mask_mode}, "
        f"cs={chunk_size}, nr={num_registers}, nc={num_chunks})"
    )
    ax.legend(
        handles=[
            Patch(facecolor="#bbdefb", edgecolor="#666", label="attend to register"),
            Patch(facecolor="#ffe0b2", edgecolor="#666", label="attend to text"),
            Patch(facecolor="#ffffff", edgecolor="#666", label="masked"),
        ],
        loc="upper right",
        fontsize=8,
    )
    fig.tight_layout()
    return fig
