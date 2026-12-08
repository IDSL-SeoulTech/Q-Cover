"""Dispatch visual-token selection to exactly one method.

Called by the LLaVA arch hook in prepare_inputs_labels_for_multimodal
(post spatial reshape, before the LLM forward). Baselines run from their
own official repositories.
"""

from __future__ import annotations

import torch

from .config import PruningConfig


def select_visual_tokens(
    config: PruningConfig,
    *,
    final_image_features: torch.Tensor,        # (N, D_llm)
    llm_text_embeds: torch.Tensor,             # (M, D_llm)
    clip_image_joint_final: torch.Tensor,      # (N, D_clip)
    clip_text_eot: torch.Tensor,               # (D_clip,)
) -> torch.Tensor:
    """Returns sorted retained image-token indices of length B."""
    config.validate_method()

    if config.method != "qcover":
        raise ValueError(
            f"select_visual_tokens called with method {config.method!r}; "
            "baselines run from their own repositories."
        )

    from .selector import qcover_select

    return qcover_select(
        config,
        final_image_features=final_image_features,
        llm_text_embeds=llm_text_embeds,
        clip_image_joint_final=clip_image_joint_final,
        clip_text_eot=clip_text_eot,
    )
