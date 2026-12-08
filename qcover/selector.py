"""Q-Cover selector — relevance-gated query-axis descriptors + greedy log-det.

Pipeline (Section 4):
    (1) r_i = -cos(clip_joint_i, clip_text_eot)      CLIP EoT relevance
    (2) Z   = query-axis descriptor with whitening   (N, M)
    (3) g_i = minmax(r) in [0, 1]                    relevance gate
    (4) Z_i <- sqrt(g_i) * Z_i
    (5) S*  = greedy argmax log det(lambda I + sum_{i in S} z_i z_i^T)

Inputs (all keyword-only, validated here):
    final_image_features    : (N, D_llm)    post-projector, spatial-merged
    llm_text_embeds         : (M, D_llm)    LM input embeddings of the question
    clip_image_joint_final  : (N, D_clip)   CLIP joint visual features, same order
    clip_text_eot           : (D_clip,)     CLIP pooled EoT text embedding

Output: sorted long tensor of B retained image-token indices
(B = config.target_retained_image_tokens).
"""

from __future__ import annotations

import torch

from .config import PruningConfig
from .relevance_gate import compute_eot_gate, compute_eot_relevance
from .logdet_selection import greedy_logdet_select
from .query_axis_descriptor import build_k0_descriptor


@torch.no_grad()
def qcover_select(
    config: PruningConfig,
    *,
    final_image_features: torch.Tensor,    # (N, D_llm)
    llm_text_embeds: torch.Tensor,         # (M_text, D_llm)
    clip_image_joint_final: torch.Tensor,  # (N, D_clip)
    clip_text_eot: torch.Tensor,           # (D_clip,)
) -> torch.Tensor:
    """Returns sorted long tensor of B retained image-token indices."""

    N, _ = final_image_features.shape
    if clip_image_joint_final.shape[0] != N:
        raise RuntimeError(
            f"qcover: clip_image_joint_final length {clip_image_joint_final.shape[0]} "
            f"!= final_image_features length {N}."
        )
    if clip_text_eot.dim() != 1:
        if clip_text_eot.dim() == 2 and clip_text_eot.shape[0] == 1:
            clip_text_eot = clip_text_eot.squeeze(0)
        else:
            raise RuntimeError(
                f"qcover: clip_text_eot must be 1D (D_clip,), got {tuple(clip_text_eot.shape)}"
            )
    if llm_text_embeds.dim() != 2:
        raise RuntimeError(
            f"qcover: llm_text_embeds must be 2D (M, D_llm), got {tuple(llm_text_embeds.shape)}"
        )

    B = int(config.target_retained_image_tokens)
    if B >= N:
        return torch.arange(N, device=final_image_features.device, dtype=torch.long)
    if B <= 0:
        return torch.empty(0, device=final_image_features.device, dtype=torch.long)

    # (1) CLIP EoT relevance. The negation corrects CLIP's joint-space
    # per-patch anti-correlation so that high score = query-relevant.
    relevance = -compute_eot_relevance(clip_image_joint_final, clip_text_eot)   # (N,)

    # (2) Query-axis descriptor Z.
    Z = build_k0_descriptor(
        final_image_features=final_image_features,
        llm_text_embeds=llm_text_embeds,
        whitening_shrinkage=float(config.k0_whitening_shrinkage),
        eps=float(config.k0_eps),
        dtype=torch.float32,
    )                                                                            # (N, M_text)

    # (3)+(4) Relevance gate, folded into the descriptor via sqrt(g).
    gate = compute_eot_gate(relevance)                                           # (N,) in [0, 1]
    sqrt_g = torch.sqrt(gate.clamp_min(0.0)).to(dtype=torch.float32)
    Z = Z * sqrt_g.unsqueeze(-1)

    if not torch.isfinite(Z).all():
        bad = (~torch.isfinite(Z)).sum().item()
        raise RuntimeError(
            f"qcover: descriptor has {bad} non-finite values (shape={tuple(Z.shape)})."
        )

    # (5) Greedy log-det selection.
    selected = greedy_logdet_select(Z, B, lam=float(config.k0_lambda), dtype=torch.float32)

    if selected.numel() != B:
        raise RuntimeError(f"qcover: returned {selected.numel()} != B={B}")
    if selected.unique().numel() != B:
        raise RuntimeError("qcover: duplicate indices in selection")
    if int(selected.min()) < 0 or int(selected.max()) >= N:
        raise RuntimeError(f"qcover: indices out of range, N={N}")
    return selected
