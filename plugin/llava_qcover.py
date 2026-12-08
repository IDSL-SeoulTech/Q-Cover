"""lmms-eval plugin for Q-Cover on LLaVA-1.5 / LLaVA-NeXT.

Per-request runtime stash protocol (set in the patched generate before super):
    cfg.runtime_eot_k0_question_text   <- str (question only — no <image>, USER:, ASSISTANT:)
    cfg.runtime_eot_k0_llm_text_embeds <- (M, 4096) LLaMA embed_tokens(question_input_ids)

llava_arch.py::encode_images sees question_text and forwards it to the vision
tower with texts=...; the tower returns (image_features, image_joint, text_eot).
encode_images stashes the raw per-tile image_joint + text_eot on cfg.
prepare_inputs_labels_for_multimodal then replays the spatial reorder on
image_joint and dispatches to qcover.registry.select_visual_tokens.

The CLIP text tower is loaded at __init__ via vision_tower.load_text_tower();
without it the encode_images path raises (strict, no fallback).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
from loguru import logger as eval_logger
from lmms_eval.api.registry import register_model
from lmms_eval.models.llava import Llava as LmmsEvalLlava

from qcover.config import PruningConfig


def _extract_user_question(decoded: str) -> str:
    """Recover the user-side question text from a vicuna_v1 prompt.

    Strips the system preamble + USER:/ASSISTANT:/<image> markers and returns
    the bare question. Used as the CLIP text encoder input.
    """
    s = decoded
    user_idx = s.rfind("USER:")
    assi_idx = s.rfind("ASSISTANT:")
    if user_idx < 0:
        return s.strip()
    user_chunk = s[user_idx + len("USER:"):]
    if assi_idx > user_idx:
        user_chunk = s[user_idx + len("USER:"): assi_idx]
    user_chunk = user_chunk.replace("<image>", "").strip()
    return user_chunk if user_chunk else s.strip()


def _embed_question_text(
    question_text: str,
    *,
    tokenizer,
    embed_tokens_module,
    device,
    drop_special: bool = True,
) -> torch.Tensor:
    """Tokenize question_text via the LLaMA tokenizer, then embed_tokens(...) → (M, 4096).

    Excludes special tokens (BOS/EOS/PAD) by default — they are not part of
    the question content and would dilute the descriptor.
    """
    enc = tokenizer(question_text, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"][0]   # (M,)
    if drop_special and getattr(tokenizer, "all_special_ids", None):
        special = set(tokenizer.all_special_ids)
        keep = torch.tensor(
            [i for i, t in enumerate(ids.tolist()) if t not in special],
            dtype=torch.long,
        )
        if keep.numel() > 0:
            ids = ids[keep]
    if ids.numel() == 0:
        # Edge case (empty question after stripping) — embed a single PAD token.
        ids = torch.tensor([tokenizer.pad_token_id or tokenizer.eos_token_id], dtype=torch.long)
    ids = ids.to(device)
    with torch.no_grad():
        emb = embed_tokens_module(ids)   # (M, 4096)
    return emb


@register_model("llava_qcover")
class LlavaQCover(LmmsEvalLlava):
    """Q-Cover plugin for LLaVA-1.5 / LLaVA-NeXT."""

    def __init__(
        self,
        # --- lmms-eval Llava base ---
        pretrained: str = "liuhaotian/llava-v1.5-7b",
        truncation: Optional[bool] = True,
        device: Optional[str] = "cuda:0",
        batch_size: Optional[Union[int, str]] = 1,
        model_name=None,
        attn_implementation: Optional[str] = None,
        device_map: str = "cuda:0",
        conv_template: str = "vicuna_v1",
        use_cache: bool = True,
        truncate_context: bool = False,
        customized_config: Optional[str] = None,
        # --- Q-Cover (defaults = paper configuration) ---
        target_retained_image_tokens: int = 64,
        k0_whitening_shrinkage: float = 0.15,
        k0_lambda: float = 1e-3,
    ) -> None:
        super().__init__(
            pretrained=pretrained,
            truncation=truncation,
            device=device,
            batch_size=batch_size,
            model_name=model_name,
            attn_implementation=attn_implementation,
            device_map=device_map,
            conv_template=conv_template,
            use_cache=use_cache,
            truncate_context=truncate_context,
            customized_config=customized_config,
        )

        # Build PruningConfig.
        self.pruning_config = PruningConfig(
            method="qcover",
            target_retained_image_tokens=target_retained_image_tokens,
            k0_whitening_shrinkage=k0_whitening_shrinkage,
            k0_lambda=k0_lambda,
        )
        self.pruning_config.validate_method()

        # Wire pruning_config into the LlavaLlamaModel (so encode_images +
        # prepare_inputs_labels_for_multimodal both see it).
        target_module = self.model.model if hasattr(self.model, "model") else self.model
        if not hasattr(target_module, "set_pruning_config"):
            raise RuntimeError(
                "Loaded LLaVA model does not expose set_pruning_config. "
                "Confirm llava/model/language_model/llava_llama.py imports "
                "LlamaModel from .modeling_llama_self."
            )
        target_module.set_pruning_config(self.pruning_config)

        # Load CLIP text tower (required for the encode_images texts= path).
        vt = target_module.get_vision_tower() if hasattr(target_module, "get_vision_tower") else self.model.get_vision_tower()
        if not hasattr(vt, "load_text_tower"):
            raise RuntimeError(
                "Vision tower lacks load_text_tower(); cannot run Q-Cover."
            )
        # Co-locate the CLIP text tower + visual_projection with the CLIP vision
        # model. Under device_map="auto" (model-parallel) accelerate may put the
        # vision tower on a GPU other than `device`, and clip_encoder.py runs
        # visual_projection on the vision model's own output. Resolves to
        # "cuda:0" on every single-GPU run.
        _vt_device = str(next(vt.vision_tower.parameters()).device)
        vt.load_text_tower(device_map=_vt_device)
        # Force text_tower to float32 to avoid the transformers 4.37
        # _make_causal_mask overflow bug.
        vt.text_tower.float()
        # visual_projection: clip_encoder.py forward casts input to .float(),
        # so visual_projection.weight must be float32 to match. The vision
        # model itself stays fp16.
        try:
            vt.vision_tower.visual_projection.to(torch.float32)
            eval_logger.info(
                f"visual_projection.weight dtype={vt.vision_tower.visual_projection.weight.dtype}"
            )
        except Exception as e:
            eval_logger.warning(f"Could not cast visual_projection to float32: {e}")
        _orig_text_forward = vt.text_tower.forward

        def _text_forward_safe(*a, **kw):
            saved = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float32)
                return _orig_text_forward(*a, **kw)
            finally:
                torch.set_default_dtype(saved)

        vt.text_tower.forward = _text_forward_safe

        # Patch generate to set per-request runtime stashes BEFORE forward.
        _orig_generate = self._model.generate
        _tokenizer = self._tokenizer
        _embed_module = self._model.get_input_embeddings()
        _device = self._model.device
        _cfg = self.pruning_config

        def patched_generate(input_ids, *args, **kw):
            # 1) Decode question text from input_ids (skip image tokens).
            ids = input_ids
            if hasattr(ids, "clone"):
                ids = ids.clone()
            ids[ids < 0] = _tokenizer.pad_token_id or _tokenizer.eos_token_id
            decoded = _tokenizer.batch_decode(ids, skip_special_tokens=True)
            questions = [_extract_user_question(d) for d in decoded]
            # Single-sample assumption (lmms-eval batch=1 default).
            q_text = questions[0] if questions else ""
            _cfg.runtime_eot_k0_question_text = q_text
            # 2) Tokenize the question via the LLaMA tokenizer + embed_tokens → (M, 4096).
            llm_emb = _embed_question_text(
                q_text,
                tokenizer=_tokenizer,
                embed_tokens_module=_embed_module,
                device=_device,
            )
            _cfg.runtime_eot_k0_llm_text_embeds = llm_emb.detach()
            try:
                return _orig_generate(input_ids, *args, **kw)
            finally:
                # Clear per-request stashes to avoid stale data across requests.
                _cfg.runtime_eot_k0_question_text = None
                _cfg.runtime_eot_k0_llm_text_embeds = None
                _cfg.runtime_eot_k0_clip_image_joint_per_tile_raw = None
                _cfg.runtime_eot_k0_clip_text_eot = None

        self._model.generate = patched_generate

        eval_logger.info(
            f"Loaded LlavaQCover with target={target_retained_image_tokens}, "
            f"shrinkage={k0_whitening_shrinkage}, lam={k0_lambda}"
        )

    def generate_until(self, requests):
        return super().generate_until(requests)

    def loglikelihood(self, requests):
        return super().loglikelihood(requests)
