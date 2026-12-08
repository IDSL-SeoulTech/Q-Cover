#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from llava.mm_utils import get_anyres_image_grid_shape


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            if 'unpad' in getattr(config, 'mm_patch_merge_type', ''):
                self.image_newline = nn.Parameter(
                    torch.empty(config.hidden_size, dtype=self.dtype)
                )

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter
        mm_patch_merge_type = model_args.mm_patch_merge_type

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)

            if 'unpad' in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.image_newline = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding:current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding:current_width - padding]

    return unpadded_tensor


def _spatial_merge_one_image_clip_joint(
    *,
    clip_tiles: torch.Tensor,        # (n_tiles, n_patches_per_tile, 768)
    target_len: int,                  # final_image_features.shape[0] for this image
    is_multitile: bool,
    image_size,                       # (W, H) PIL size; required when is_multitile
    self_arch,                        # the LlavaMetaForCausalLM (for config / vision_tower)
    mm_patch_merge_type: str,
    image_aspect_ratio: str,
) -> torch.Tensor:
    """[qcover] Replay LLaVA-NeXT spatial merge on the CLIP joint feature.

    Mirrors the per-image branch in `prepare_inputs_labels_for_multimodal`
    (lines beginning with `if mm_patch_merge_type.startswith('spatial')`).
    The output token order MUST match the post-merge image_features token
    order so that selected indices map to the same patches.

    For LLaVA-1.5 single-tile (is_multitile=False): just clip_tiles[0].
    For LLaVA-NeXT multi-tile (is_multitile=True): replicate the same
    flatten/permute/cat dance with image_newline replaced by zero rows
    (image_newline is added in the LLM input space, not CLIP joint space —
    we add same-shape zero rows so output length matches target_len).

    Args:
        clip_tiles: (n_tiles, n_patches, 768).
        target_len: expected output length (for invariant check).
        is_multitile: True for LLaVA-NeXT (n_tiles>1), False for LLaVA-1.5.
        image_size: PIL (W, H) for unpad in 'unpad' merge mode.
        self_arch: the LlavaMetaForCausalLM instance (for vision_tower config).
        mm_patch_merge_type: 'spatial' | 'spatial_unpad' | 'flat'.
        image_aspect_ratio: 'pad' | 'anyres' | 'square'.

    Returns:
        (target_len, 768) tensor — same token order as final image_features.

    Raises:
        RuntimeError on shape / config mismatch.
    """
    import os as _os
    n_tiles, n_patches_per_tile, d_clip = clip_tiles.shape
    if not is_multitile or n_tiles == 1:
        out = clip_tiles[0]
        if out.shape[0] != target_len:
            raise RuntimeError(
                f"_spatial_merge_one_image_clip_joint single-tile: "
                f"clip_tile.shape[0]={out.shape[0]} != target_len={target_len}"
            )
        return out
    # Multi-tile (LLaVA-NeXT). Apply same logic as image_features branch.
    eff_merge_type = mm_patch_merge_type
    if _os.environ.get("QCOVER_LLAVA_NEXT_FIX2880") == "1":
        eff_merge_type = eff_merge_type.replace('_unpad', '')
    if not eff_merge_type.startswith('spatial'):
        raise RuntimeError(
            f"_spatial_merge_one_image_clip_joint: multi-tile but "
            f"mm_patch_merge_type={mm_patch_merge_type!r} not 'spatial[_unpad]'."
        )
    base_clip_feat = clip_tiles[0]                          # (n_patches_per_tile, 768)
    local_tiles = clip_tiles[1:]                            # (n_tiles-1, n_patches_per_tile, 768)
    height = width = self_arch.get_vision_tower().num_patches_per_side
    if height * width != base_clip_feat.shape[0]:
        raise RuntimeError(
            f"_spatial_merge_one_image_clip_joint: height*width={height*width} "
            f"!= base_clip_feat.shape[0]={base_clip_feat.shape[0]}"
        )
    if image_aspect_ratio == 'anyres':
        num_patch_width, num_patch_height = get_anyres_image_grid_shape(
            image_size, self_arch.config.image_grid_pinpoints,
            self_arch.get_vision_tower().config.image_size,
        )
        clip_grid = local_tiles.view(num_patch_height, num_patch_width, height, width, d_clip)
    else:
        raise NotImplementedError(
            f"_spatial_merge_one_image_clip_joint: image_aspect_ratio={image_aspect_ratio!r} "
            "not implemented for multi-tile."
        )
    if 'unpad' in eff_merge_type:
        clip_grid = clip_grid.permute(4, 0, 2, 1, 3).contiguous()    # (768, NPH, H, NPW, W)
        clip_grid = clip_grid.flatten(1, 2).flatten(2, 3)             # (768, NPH*H, NPW*W)
        clip_grid = unpad_image(clip_grid, image_size)
        # image_newline is in LLM input space — for CLIP joint, append zero rows
        # of same shape so token order is preserved. The selector treats them
        # like patches; zero rows have ‖z‖=0 so logdet won't pick them.
        newline_pad = torch.zeros(
            d_clip, clip_grid.shape[1], 1,
            device=clip_grid.device, dtype=clip_grid.dtype,
        )
        clip_grid = torch.cat((clip_grid, newline_pad), dim=-1)
        clip_grid = clip_grid.flatten(1, 2).transpose(0, 1)           # (target_local_len, 768)
    else:
        clip_grid = clip_grid.permute(0, 2, 1, 3, 4).contiguous()    # (NPH, H, NPW, W, 768)
        clip_grid = clip_grid.flatten(0, 3)                          # (NPH*H*NPW*W, 768)
    out = torch.cat((base_clip_feat, clip_grid), dim=0)
    if out.shape[0] != target_len:
        raise RuntimeError(
            f"_spatial_merge_one_image_clip_joint multi-tile: "
            f"output length={out.shape[0]} != target_len={target_len} "
            f"(merge_type={eff_merge_type})"
        )
    return out


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def encode_images(self, images, texts=None):
        # [qcover] CLIP forward + mm_projector. Two paths:
        #
        # (a) Vanilla / baselines: vision_tower(images) → raw CLIP
        #     image_features → mm_projector → post-projector image_features.
        #     `texts` arg is not used; vision tower returns a single tensor.
        #
        # (b) qcover: plugin populates
        #     cfg.runtime_eot_k0_question_text. We forward (images, texts=...)
        #     to the vision tower which returns a 3-tuple
        #         (image_features_raw, clip_image_joint_per_tile, clip_text_eot)
        #     We compute mm_projector(image_features_raw) for the LLM input,
        #     and stash the CLIP joint per-tile + EOT on cfg for the post-spatial
        #     selection hook in prepare_inputs_labels_for_multimodal.
        cfg = getattr(self.get_model(), "pruning_config", None)
        # Source `texts` from cfg if not explicitly provided (qcover path).
        if texts is None and cfg is not None:
            texts = getattr(cfg, "runtime_eot_k0_question_text", None)
        is_qcover = (
            cfg is not None
            and cfg.method == "qcover"
            and texts is not None
        )

        if is_qcover:
            vt_out = self.get_model().get_vision_tower()(images, texts=texts)
            if isinstance(vt_out, tuple) and len(vt_out) == 3:
                image_features_raw, clip_image_joint_per_tile, clip_text_eot = vt_out
            else:
                # Vision tower didn't honor the qcover contract — strict raise.
                raise RuntimeError(
                    "qcover: CLIP vision tower expected to return 3-tuple "
                    "(image_features, image_joint, text_eot) when called with "
                    "texts!=None. Got a single tensor — text_tower not loaded? "
                    "Plugin must call get_vision_tower().load_text_tower() at init."
                )
        else:
            image_features_raw = self.get_model().get_vision_tower()(images)
            clip_image_joint_per_tile = None
            clip_text_eot = None

        image_features = self.get_model().mm_projector(image_features_raw)

        # [qcover] Stash CLIP joint per-tile + EOT for the prepare_inputs
        # selection hook. The hook must reorder clip_image_joint_per_tile to
        # match the FINAL post-spatial-reshape image_features token order.
        if is_qcover:
            try:
                cfg.runtime_eot_k0_clip_image_joint_per_tile_raw = (
                    clip_image_joint_per_tile.detach()
                )
                # Note: text_eot may be (M, 768) for single-question M==1.
                cfg.runtime_eot_k0_clip_text_eot = clip_text_eot.detach()
            except Exception as e:
                raise RuntimeError(
                    f"qcover: failed to stash CLIP joint / EOT on cfg: {e}"
                ) from e

        return image_features

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        images, image_sizes=None
    ):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
            concat_images = torch.cat([image for image in images], dim=0)
            image_features = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
            image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
            # [qcover patch — LLaVA-NeXT fixed-resolution 2880]
            # When env var QCOVER_LLAVA_NEXT_FIX2880=1 is set, strip the
            # `_unpad` suffix so that anyres tile features are merged via the
            # plain `spatial` branch (no aspect-ratio-dependent unpad, no
            # image_newline insertion). Combined with the
            # mm_utils.select_best_resolution = [(672, 672)] patch, this gives
            # exactly 5 tiles × 576 = 2880 image tokens per image regardless
            # of input aspect ratio. Same pattern as CDPruner (NeurIPS 2025)
            # llava_arch.py:215 for fair pruning comparison. INACTIVE for
            # LLaVA-1.5 (image_aspect_ratio="pad" never enters this branch).
            import os as _os
            if _os.environ.get("QCOVER_LLAVA_NEXT_FIX2880") == "1":
                mm_patch_merge_type = mm_patch_merge_type.replace('_unpad', '')
            if mm_patch_merge_type == 'flat':
                image_features = [x.flatten(0, 1) for x in image_features]
            elif mm_patch_merge_type.startswith('spatial'):
                new_image_features = []
                for image_idx, image_feature in enumerate(image_features):
                    if image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        image_feature = image_feature[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]
                        if image_aspect_ratio == 'anyres':
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, self.get_vision_tower().config.image_size)
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                        else:
                            raise NotImplementedError
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)
                            ), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                    else:
                        image_feature = image_feature[0]
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[None].to(image_feature.device)
                            ), dim=0)
                    new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features = self.encode_images(images)

        # [qcover] Pre-LLM selection — runs AFTER the per-image flat
        # sequence is constructed (post spatial reshape for LLaVA-NeXT
        # multi-tile; pass-through for LLaVA-1.5 single-tile).
        # The CLIP joint feature is replayed through the SAME spatial
        # reorder so that token order matches `image_features` exactly.
        # Strict: any shape mismatch / missing stash → RuntimeError, no
        # fallback to vanilla.
        cfg2 = getattr(self.get_model(), "pruning_config", None)
        if cfg2 is not None and cfg2.method == "qcover":
            from qcover.registry import select_visual_tokens as _select_tokens

            # Required runtime stashes from encode_images + plugin.
            clip_per_tile_raw = getattr(cfg2, "runtime_eot_k0_clip_image_joint_per_tile_raw", None)
            clip_text_eot = getattr(cfg2, "runtime_eot_k0_clip_text_eot", None)
            llm_text_embeds = getattr(cfg2, "runtime_eot_k0_llm_text_embeds", None)
            if clip_per_tile_raw is None:
                raise RuntimeError(
                    "qcover: runtime_eot_k0_clip_image_joint_per_tile_raw is None — "
                    "encode_images path didn't run with texts!=None. Plugin must populate "
                    "runtime_eot_k0_question_text BEFORE forward."
                )
            if clip_text_eot is None:
                raise RuntimeError(
                    "qcover: runtime_eot_k0_clip_text_eot is None — CLIP text tower "
                    "didn't return text_embeds. Verify load_text_tower() was called."
                )
            if llm_text_embeds is None:
                raise RuntimeError(
                    "qcover: runtime_eot_k0_llm_text_embeds is None — plugin must "
                    "populate it from LLaMA embed_tokens(question_input_ids) BEFORE forward."
                )

            # Normalize image_features into a per-image list (uniform iteration
            # for LLaVA-1.5 tensor / LLaVA-NeXT list paths).
            if isinstance(image_features, torch.Tensor):
                per_image_feats = [image_features[i] for i in range(image_features.shape[0])]
                was_tensor = True
            else:
                per_image_feats = list(image_features)
                was_tensor = False

            n_images = len(per_image_feats)
            # clip_per_tile_raw shape: (sum_tiles_across_images, n_patches_per_tile, 768).
            # For LLaVA-1.5 batch of n_images, sum_tiles == n_images (one tile each).
            # For LLaVA-NeXT, sum_tiles == sum(images_split_sizes) — may differ per image.
            # We need to recover per-image tile slices. Rely on `images` shape:
            # the same `concat_images` (line 241) was passed to encode_images, so
            # tile counts per image == split_sizes.
            if type(images) is list or images.ndim == 5:
                if type(images) is list:
                    split_sizes = [
                        (x.unsqueeze(0) if x.ndim == 3 else x).shape[0] for x in images
                    ]
                else:  # 5D (B, num_tiles, C, H, W)
                    split_sizes = [images.shape[1]] * images.shape[0]
            else:
                split_sizes = [1] * n_images
            # Sanity: sum_tiles == clip_per_tile_raw.shape[0].
            if sum(split_sizes) != clip_per_tile_raw.shape[0]:
                raise RuntimeError(
                    f"qcover: sum(split_sizes)={sum(split_sizes)} but "
                    f"clip_per_tile_raw.shape[0]={clip_per_tile_raw.shape[0]}. "
                    "Image-tile dispatch mismatch."
                )

            # Per-image: replay spatial reorder on CLIP joint, then dispatch selector.
            tile_offset = 0
            pruned = []
            for img_idx, img_feat in enumerate(per_image_feats):
                ntile = split_sizes[img_idx]
                clip_tiles = clip_per_tile_raw[tile_offset:tile_offset + ntile]
                tile_offset += ntile
                # Replay spatial merge on CLIP joint to match img_feat token order.
                clip_joint_final = _spatial_merge_one_image_clip_joint(
                    clip_tiles=clip_tiles,
                    target_len=img_feat.shape[0],
                    is_multitile=(ntile > 1),
                    image_size=image_sizes[img_idx] if (image_sizes is not None and ntile > 1) else None,
                    self_arch=self,
                    mm_patch_merge_type=getattr(self.config, 'mm_patch_merge_type', 'flat'),
                    image_aspect_ratio=getattr(self.config, 'image_aspect_ratio', 'square'),
                )
                if clip_joint_final.shape[0] != img_feat.shape[0]:
                    raise RuntimeError(
                        f"qcover: spatial-reorder produced clip_joint length "
                        f"{clip_joint_final.shape[0]} != image_features length "
                        f"{img_feat.shape[0]} for image {img_idx}. NeXT reorder mismatch."
                    )
                # CLIP text EOT: take the row matching this image (or only row).
                t_eot = clip_text_eot
                if t_eot.dim() == 2:
                    t_eot = t_eot[min(img_idx, t_eot.shape[0] - 1)]
                # LLM text embeds: shape (M_text, 4096).
                t_emb = llm_text_embeds
                if t_emb.dim() == 3:
                    t_emb = t_emb[min(img_idx, t_emb.shape[0] - 1)]

                # [qcover 13B model-parallel] With device_map="auto" the
                # mm_projector can be dispatched to a different GPU than the
                # CLIP text tower / embed_tokens that produced the text stashes,
                # so img_feat and the query tensors may live on separate devices
                # (the selector itself only casts dtype, never device). Realign
                # onto the image-feature device. Guarded by an explicit device
                # comparison → single-GPU runs are untouched and bit-exact.
                _sel_dev = img_feat.device
                if t_emb is not None and t_emb.device != _sel_dev:
                    t_emb = t_emb.to(_sel_dev)
                if t_eot is not None and t_eot.device != _sel_dev:
                    t_eot = t_eot.to(_sel_dev)
                if clip_joint_final is not None and clip_joint_final.device != _sel_dev:
                    clip_joint_final = clip_joint_final.to(_sel_dev)

                keep = _select_tokens(
                    cfg2,
                    final_image_features=img_feat,
                    llm_text_embeds=t_emb,
                    clip_image_joint_final=clip_joint_final,
                    clip_text_eot=t_eot,
                )
                pruned.append(img_feat[keep])

            # Restore container shape (all pruned images now have same length B).
            if was_tensor:
                image_features = torch.stack(pruned, dim=0)
            else:
                image_features = pruned

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
                embed_tokens_weight = mm_projector_weights['model.embed_tokens.weight']
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
