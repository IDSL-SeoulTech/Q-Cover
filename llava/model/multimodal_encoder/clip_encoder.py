import torch
import torch.nn as nn

from transformers import (
    CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig,
    CLIPVisionModelWithProjection,
    CLIPTokenizerFast, CLIPTextModelWithProjection,
)


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

        if not delay_load:
            self.load_model()
        elif getattr(args, 'unfreeze_mm_vision_tower', False):
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)


    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

        self.is_loaded = True

    # [qcover] Opt-in CLIP text tower load (CDPruner pattern). The default
    # path does not call this; the eval plugin invokes it once after model
    # load. Attaches text_tower + text_tokenizer + visual_projection without
    # affecting `forward(images)` behavior.
    def load_text_tower(self, device_map=None):
        # Reuse CLIPVisionModelWithProjection's visual_projection so that
        # post-layernorm image features can be mapped into the shared joint
        # space used by the CLIP text tower.
        CLIPVisionModelWithProjection._no_split_modules = ['CLIPEncoderLayer']
        vproj = CLIPVisionModelWithProjection.from_pretrained(
            self.vision_tower_name, device_map=device_map
        )
        self.vision_tower.visual_projection = vproj.visual_projection

        self.text_tokenizer = CLIPTokenizerFast.from_pretrained(self.vision_tower_name)
        self.text_tower = CLIPTextModelWithProjection.from_pretrained(
            self.vision_tower_name, device_map=device_map
        )
        self.text_tower.requires_grad_(False)
        self.max_position_embeddings = self.text_tower.config.max_position_embeddings

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return image_features

    @torch.no_grad()
    def forward(self, images, texts=None):
        # When `texts` is provided AND text_tower is loaded, this call returns
        # a 3-tuple (image_features, image_embeds, text_eot) for the qcover
        # selector. When texts is None (default), behavior is unchanged.
        want_joint_outputs = texts is not None and getattr(self, "text_tower", None) is not None

        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(
                    image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                    output_hidden_states=True,
                )
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
            # Joint outputs on the `list` images path: not supported (unused).
            return image_features
        else:
            image_forward_outs = self.vision_tower(
                images.to(device=self.device, dtype=self.dtype),
                output_hidden_states=True,
            )
            image_outputs_raw = self.feature_select(image_forward_outs)
            image_features = image_outputs_raw.to(images.dtype)

            if not want_joint_outputs:
                return image_features

            # [qcover] Compute CLIP joint-space outputs for the
            # selector hook. Two outputs:
            #   image_embeds : per-patch in joint 768D space
            #                  = visual_projection(post_layernorm(image_outputs))
            #                  shape (B_tile, n_patches_per_tile, 768)
            #   text_eot     : EOT-pooled & projected text representation
            #                  = CLIPTextModelWithProjection(...).text_embeds
            #                  shape (M_text_strings, 768) — typically M=1 (one question)
            #
            # NOTE: per-token CLIP text projection is INTENTIONALLY NOT exposed.
            # text_projection was contrastively trained on the EOT token only;
            # using per-token output as a query basis lacks alignment guarantee.
            image_embeds = self.vision_tower.vision_model.post_layernorm(image_outputs_raw)
            image_embeds = self.vision_tower.visual_projection(image_embeds.float())

            text_inputs = self.text_tokenizer(text=texts, return_tensors="pt", padding=True, truncation=True)
            ids = text_inputs.input_ids
            if ids.shape[1] > self.max_position_embeddings:
                ids = ids[:, : self.max_position_embeddings]
                text_inputs["input_ids"] = ids
                if "attention_mask" in text_inputs:
                    text_inputs["attention_mask"] = text_inputs["attention_mask"][:, : self.max_position_embeddings]
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            text_out = self.text_tower(**text_inputs)
            text_eot = text_out.text_embeds                                # (M, 768) pooled-EOT projection

            return image_features, image_embeds, text_eot

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2



class CLIPVisionTowerS2(CLIPVisionTower):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__(vision_tower, args, delay_load)

        self.s2_scales = getattr(args, 's2_scales', '336,672,1008')
        self.s2_scales = list(map(int, self.s2_scales.split(',')))
        self.s2_scales.sort()
        self.s2_split_size = self.s2_scales[0]
        self.s2_image_size = self.s2_scales[-1]

        try:
            from s2wrapper import forward as multiscale_forward
        except ImportError:
            raise ImportError('Package s2wrapper not found! Please install by running: \npip install git+https://github.com/bfshi/scaling_on_scales.git')
        self.multiscale_forward = multiscale_forward

        # change resize/crop size in preprocessing to the largest image size in s2_scale
        if not delay_load or getattr(args, 'unfreeze_mm_vision_tower', False):
            self.image_processor.size['shortest_edge'] = self.s2_image_size
            self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

        self.image_processor.size['shortest_edge'] = self.s2_image_size
        self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

        self.is_loaded = True

    @torch.no_grad()
    def forward_feature(self, images):
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        image_features = self.feature_select(image_forward_outs).to(images.dtype)
        return image_features

    @torch.no_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_feature = self.multiscale_forward(self.forward_feature, image.unsqueeze(0), img_sizes=self.s2_scales, max_split_size=self.s2_split_size)
                image_features.append(image_feature)
        else:
            image_features = self.multiscale_forward(self.forward_feature, images, img_sizes=self.s2_scales, max_split_size=self.s2_split_size)

        return image_features

    @property
    def hidden_size(self):
        return self.config.hidden_size * len(self.s2_scales)
