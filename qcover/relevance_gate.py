"""CLIP EoT relevance scalar + min-max gate (Section 4.2, relevance gate).

Given:
    clip_image_joint_final : (N, D_clip)  — per-patch CLIP joint features
    clip_text_eot          : (D_clip,)    — CLIP pooled-EoT text projection

    r_i = cos(x_i, t_eot)                                (per-patch relevance)
    g_i = (r_i - min r) / (max r - min r)  in [0, 1]     (min-max gate)
"""

from __future__ import annotations

import torch


@torch.no_grad()
def compute_eot_relevance(
    clip_image_joint_final: torch.Tensor,    # (N, D_clip)
    clip_text_eot: torch.Tensor,             # (D_clip,)
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return per-patch CLIP-EoT cosine relevance r in R^N (raw, unnormalized)."""
    if clip_image_joint_final.dim() != 2:
        raise RuntimeError(
            f"compute_eot_relevance: expected (N, D_clip) image, got {tuple(clip_image_joint_final.shape)}"
        )
    if clip_text_eot.dim() != 1:
        raise RuntimeError(
            f"compute_eot_relevance: expected (D_clip,) text_eot, got {tuple(clip_text_eot.shape)}"
        )
    if clip_image_joint_final.shape[1] != clip_text_eot.shape[0]:
        raise RuntimeError(
            f"compute_eot_relevance: dim mismatch — image D={clip_image_joint_final.shape[1]} "
            f"vs text D={clip_text_eot.shape[0]}"
        )
    img = clip_image_joint_final.float()
    txt = clip_text_eot.float()
    img_n = img / (img.norm(dim=-1, keepdim=True) + eps)
    txt_n = txt / (txt.norm() + eps)
    return img_n @ txt_n                                                 # (N,)


@torch.no_grad()
def compute_eot_gate(relevance: torch.Tensor) -> torch.Tensor:
    """Per-sample min-max normalization of relevance to a gate g in [0, 1].

    The gate is multiplied (via sqrt(g)) into the query-axis descriptor, so
    relevance re-weights the coverage objective without hard-discarding any
    token.
    """
    if relevance.dim() != 1:
        raise RuntimeError(
            f"compute_eot_gate: relevance must be 1D, got shape {tuple(relevance.shape)}"
        )
    r = relevance.float()
    rmin = r.min()
    rmax = r.max()
    g = (r - rmin) / (rmax - rmin).clamp_min(1e-6)
    return g.clamp(min=0.0, max=1.0)
