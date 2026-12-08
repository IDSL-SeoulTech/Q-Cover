"""Greedy log-det maximization with Sherman-Morrison rank-1 inverse update.

Selects S, |S| = B that greedily maximizes (Section 4.2):
    log det(lambda I_M + sum_{i in S} z_i z_i^T)

Each step picks argmax_i z_i^T A^{-1} z_i (the marginal log-det gain), then
updates A^{-1} with the Sherman-Morrison rank-1 formula. Cost O(B * N * M^2).

Invariants:
- Always returns exactly B unique, sorted indices in [0, N).
- Raises RuntimeError on PSD violation (denom <= 0). No silent break.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def greedy_logdet_select(
    Z: torch.Tensor,                # (N, M) descriptor
    B: int,
    *,
    lam: float = 1e-3,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Greedy log-det maximization. Returns sorted B distinct indices in [0, N)."""
    if Z.dim() != 2:
        raise RuntimeError(f"greedy_logdet_select: expected 2D Z, got {tuple(Z.shape)}")
    n, m = Z.shape
    if B < 1:
        raise RuntimeError(f"greedy_logdet_select: B={B} must be >= 1")
    if B > n:
        raise RuntimeError(f"greedy_logdet_select: B={B} > N={n}")

    Z = Z.to(dtype)
    device = Z.device
    M_inv = (1.0 / float(lam)) * torch.eye(m, device=device, dtype=dtype)
    selected_mask = torch.zeros(n, dtype=torch.bool, device=device)
    selected: list[int] = []

    for step in range(B):
        # Marginal gain of every candidate: s_i = z_i^T M_inv z_i.
        gain = (Z @ M_inv * Z).sum(dim=-1)                                # (n,)
        best = int(gain.masked_fill(selected_mask, float("-inf")).argmax().item())
        selected.append(best)
        selected_mask[best] = True

        a = Z[best]                                                       # (m,)
        Mz_a = M_inv @ a                                                  # (m,)
        denom = 1.0 + float(a @ Mz_a)
        if denom <= 0:
            raise RuntimeError(
                f"greedy_logdet_select: Sherman-Morrison denom={denom:g} <= 0 "
                f"at step {step}/{B}. PSD invariant violated."
            )
        # Rank-1 inverse update: M_inv -= (Mz_a outer Mz_a) / denom.
        M_inv = M_inv - (Mz_a.unsqueeze(1) @ Mz_a.unsqueeze(0)) / denom

    out = torch.tensor(selected, dtype=torch.long, device=device).sort().values

    if out.numel() != B:
        raise RuntimeError(f"greedy_logdet_select: expected {B} selected, got {out.numel()}")
    if out.unique().numel() != B:
        raise RuntimeError("greedy_logdet_select: duplicate indices in selection")
    if int(out.min().item()) < 0 or int(out.max().item()) >= n:
        raise RuntimeError(
            f"greedy_logdet_select: indices out of range — min={int(out.min())}, max={int(out.max())}, N={n}"
        )
    return out
