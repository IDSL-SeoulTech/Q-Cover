"""Query-axis descriptor with shrinkage whitening (Section 4.1).

Given:
    final_image_features : (N, D_llm)  post-projector image features
    llm_text_embeds      : (M, D_llm)  LM input embeddings of the question tokens

Build:
    X        = center(l2_normalize(final_image_features))     (N, D_llm)
    T        = l2_normalize(llm_text_embeds)                  (M, D_llm)
    T_w      = T / sqrt(M)                                    (M, D_llm)
    G        = T_w T_w^T                                      (M, M)
    G_rho    = (1-rho) G + rho * trace(G)/M * I               Ledoit-Wolf shrinkage
    W        = G_rho^{-1/2}                                   (M, M)
    T_tilde  = W T_w                                          (M, D_llm)
    Z        = X T_tilde^T                                    (N, M)

Each row z_i is the signed response of visual token i along the (whitened)
query axes. The caller applies the sqrt(gate) scaling and runs greedy log-det
selection on Z.

Whitening is skipped when M == 1 (G is a scalar).
"""

from __future__ import annotations

import torch


@torch.no_grad()
def build_k0_descriptor(
    *,
    final_image_features: torch.Tensor,    # (N, D_llm)
    llm_text_embeds: torch.Tensor,         # (M, D_llm)
    whitening_shrinkage: float = 0.15,
    eps: float = 1e-6,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the per-token query-axis descriptor Z in R^{N x M}."""
    if final_image_features.dim() != 2:
        raise RuntimeError(
            f"build_k0_descriptor: expected (N, D_llm) image, got {tuple(final_image_features.shape)}"
        )
    if llm_text_embeds.dim() != 2:
        raise RuntimeError(
            f"build_k0_descriptor: expected (M, D_llm) text, got {tuple(llm_text_embeds.shape)}"
        )
    if final_image_features.shape[1] != llm_text_embeds.shape[1]:
        raise RuntimeError(
            f"build_k0_descriptor: D mismatch — image={final_image_features.shape[1]} "
            f"vs text={llm_text_embeds.shape[1]}"
        )
    X = final_image_features.to(dtype)
    T = llm_text_embeds.to(dtype)

    X = X / (X.norm(dim=-1, keepdim=True) + eps)
    T = T / (T.norm(dim=-1, keepdim=True) + eps)

    # Subtract the image-wide patch mean: uniform background patches get a
    # near-zero residual and are naturally suppressed by the log-det objective.
    X = X - X.mean(dim=0, keepdim=True)

    M, _ = T.shape

    # Uniform query weighting.
    w = torch.full((M,), 1.0 / float(M), device=T.device, dtype=dtype)
    T_w = torch.sqrt(w).unsqueeze(-1) * T                                 # (M, D_llm)

    if M >= 2:
        G = T_w @ T_w.T                                                   # (M, M)
        # Ledoit-Wolf shrinkage toward scaled identity.
        trace_per_dim = torch.diagonal(G).sum() / float(M)
        I_m = torch.eye(M, device=T.device, dtype=dtype)
        G_shr = (1.0 - whitening_shrinkage) * G + whitening_shrinkage * trace_per_dim * I_m
        # Add eps floor for numerical PSD safety.
        G_shr = G_shr + eps * I_m
        # Symmetrize before eigendecomp (defensive).
        G_shr = 0.5 * (G_shr + G_shr.T)
        evals, evecs = torch.linalg.eigh(G_shr)
        evals = evals.clamp_min(eps)
        # G_shr^{-1/2} = V diag(1/sqrt(lambda)) V^T
        inv_sqrt = evecs * (evals.rsqrt().unsqueeze(0))                   # (M, M)
        W = inv_sqrt @ evecs.T                                            # (M, M), symmetric
        T_tilde = W @ T_w                                                 # (M, D_llm)
    else:
        T_tilde = T_w

    return X @ T_tilde.T                                                  # (N, M)
