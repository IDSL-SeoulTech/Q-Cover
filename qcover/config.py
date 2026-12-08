"""PruningConfig — single source of truth for the Q-Cover selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


VALID_PRUNING_METHODS = {"none", "qcover"}


@dataclass
class PruningConfig:
    method: str = "none"

    # Retained visual-token budget B.
    target_retained_image_tokens: int = 64

    # Ledoit-Wolf shrinkage rho for query-axis whitening (Section 4.1).
    k0_whitening_shrinkage: float = 0.15
    # Ridge lambda in log det(lambda I + M_S) (Section 4.2).
    k0_lambda: float = 1e-3
    # Numerical floor for normalization / eigenvalue clamping.
    k0_eps: float = 1e-6

    # --- runtime stashes: plugin -> hook data channel ---
    # Populated by the eval plugin / encode_images before each generate call;
    # consumed by the pre-LLM hook in prepare_inputs_labels_for_multimodal.
    # Per-tile CLIP joint features, stashed BEFORE spatial reorder:
    # (n_tiles, n_patches_per_tile, 768).
    runtime_eot_k0_clip_image_joint_per_tile_raw: Any = None
    runtime_eot_k0_clip_text_eot: Any = None           # (768,) CLIP pooled EoT
    runtime_eot_k0_llm_text_embeds: Any = None         # (M, D_llm) question embeddings
    runtime_eot_k0_question_text: Any = None           # str, question-only text

    def validate_method(self) -> None:
        if self.method not in VALID_PRUNING_METHODS:
            raise ValueError(
                f"Unknown pruning method: {self.method!r} (valid: {sorted(VALID_PRUNING_METHODS)})"
            )
        if not (0.0 <= self.k0_whitening_shrinkage <= 1.0):
            raise ValueError(
                f"k0_whitening_shrinkage must be in [0, 1]; got {self.k0_whitening_shrinkage}"
            )
        if self.k0_lambda <= 0:
            raise ValueError(f"k0_lambda must be > 0; got {self.k0_lambda}")
