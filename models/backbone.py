import torch
import torch.nn as nn
from typing import Optional, List


class DINOBackbone(nn.Module):
    def __init__(
        self,
        model_name: str = "dinov3_vits16",
        dinov3_repo: str = "./dinov3",
        dinov3_weights: str = "./weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        frozen: bool = True,
        output_layers: Optional[List[int]] = None,
    ):
        super().__init__()
        self.frozen = frozen
        self.output_layers = output_layers
        self.backbone = torch.hub.load(
            dinov3_repo,
            model_name,
            source="local",
            weights=dinov3_weights,
            pretrained=True,
        )

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        self.num_heads = self.backbone.num_heads

        if frozen:
            self._freeze()

    def _freeze(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def _extract_features(self, x):
        if self.output_layers is not None:
            outputs = self.backbone.get_intermediate_layers(
                x, n=self.output_layers, reshape=False
            )
            return list(outputs)

        out = self.backbone.forward_features(x)
        patch_tokens = out["x_norm_patchtokens"]
        return patch_tokens

    def _tokens_to_feature_map(self, tokens, h, w):
        B, N, C = tokens.shape
        h_feat = h // self.patch_size
        w_feat = w // self.patch_size
        return tokens.reshape(B, h_feat, w_feat, C).permute(0, 3, 1, 2)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, (
            f"Input size ({H}, {W}) must be divisible by patch_size={self.patch_size}"
        )

        with torch.no_grad() if self.frozen else torch.enable_grad():
            features = self._extract_features(x)

        if isinstance(features, list):
            return [self._tokens_to_feature_map(f, H, W) for f in features]
        return self._tokens_to_feature_map(features, H, W)
