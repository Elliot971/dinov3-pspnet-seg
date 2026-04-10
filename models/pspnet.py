"""
PSPNet (Pyramid Scene Parsing Network) segmentation head.

Reference: Zhao et al., "Pyramid Scene Parsing Network", CVPR 2017.
https://arxiv.org/abs/1612.01105

The key component is the Pyramid Pooling Module (PPM), which applies
adaptive average pooling at multiple scales (1x1, 2x2, 3x3, 6x6),
reduces channel dimensions, then concatenates with the original features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PyramidPoolingModule(nn.Module):
    """
    Pyramid Pooling Module (PPM).

    Pools the input feature map at multiple spatial scales, applies a 1x1 conv
    to reduce channels, upsamples back, and concatenates with the original input.

    Args:
        in_channels: Number of input feature channels.
        pool_channels: Number of channels after each pooling branch's 1x1 conv.
        pool_sizes: Tuple of spatial sizes for adaptive average pooling.
                    Default is (1, 2, 3, 6) as in the original paper.
    """

    def __init__(self, in_channels, pool_channels, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        self.pool_sizes = pool_sizes

        self.pool_branches = nn.ModuleList()
        for size in pool_sizes:
            branch = nn.Sequential(
                nn.AdaptiveAvgPool2d(output_size=size),
                nn.Conv2d(in_channels, pool_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(pool_channels),
                nn.ReLU(inplace=True),
            )
            self.pool_branches.append(branch)

        # Output channels = original + pool_channels * num_scales
        self.out_channels = in_channels + pool_channels * len(pool_sizes)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input feature map.

        Returns:
            (B, C + pool_channels * num_scales, H, W) concatenated features.
        """
        h, w = x.shape[2], x.shape[3]
        pooled = [x]

        for branch in self.pool_branches:
            p = branch(x)
            p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=True)
            pooled.append(p)

        return torch.cat(pooled, dim=1)


class PSPHead(nn.Module):
    """
    PSPNet segmentation head.

    Architecture:
        1. (Optional) Project backbone features to a common dimension.
        2. Pyramid Pooling Module to capture multi-scale context.
        3. Convolution layer to fuse the concatenated features.
        4. Final 1x1 conv classifier.

    Args:
        in_channels: Input feature channels from backbone (e.g. 384 for ViT-S).
        num_classes: Number of output segmentation classes.
        pool_channels: Channel reduction per PPM branch. Default 128.
        pool_sizes: PPM pooling sizes. Default (1, 2, 3, 6).
        hidden_dim: Hidden dimension of the fusion conv. Default 512.
        dropout: Dropout rate before the final classifier. Default 0.1.
    """

    def __init__(
        self,
        in_channels,
        num_classes,
        pool_channels=128,
        pool_sizes=(1, 2, 3, 6),
        hidden_dim=512,
        dropout=0.1,
    ):
        super().__init__()

        # Pyramid Pooling Module
        self.ppm = PyramidPoolingModule(in_channels, pool_channels, pool_sizes)

        # Fusion: reduce concatenated channels to hidden_dim
        ppm_out_channels = self.ppm.out_channels
        self.fusion = nn.Sequential(
            nn.Conv2d(
                ppm_out_channels, hidden_dim, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
        )

        # Final classifier
        self.classifier = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, C, H_feat, W_feat) backbone feature map.

        Returns:
            (B, num_classes, H_feat, W_feat) logits at feature resolution.
        """
        x = self.ppm(x)
        x = self.fusion(x)
        x = self.classifier(x)
        return x


class DINOPSPNet(nn.Module):
    """
    Full segmentation model: DINO backbone + PSPNet head.

    Combines a frozen/trainable DINO ViT backbone with the PSPNet decoder,
    and upsamples the output to the original input resolution.

    Args:
        backbone: A DINOBackbone instance.
        num_classes: Number of segmentation classes (21 for VOC).
        pool_channels: PPM pool channels. Default 128.
        hidden_dim: Fusion hidden dim. Default 512.
        dropout: Dropout rate. Default 0.1.
    """

    def __init__(
        self,
        backbone,
        num_classes=21,
        pool_channels=128,
        hidden_dim=512,
        dropout=0.1,
    ):
        super().__init__()
        self.backbone = backbone

        self.head = PSPHead(
            in_channels=backbone.embed_dim,
            num_classes=num_classes,
            pool_channels=pool_channels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input images.

        Returns:
            (B, num_classes, H, W) segmentation logits at original resolution.
        """
        input_h, input_w = x.shape[2], x.shape[3]

        # Extract backbone features: (B, C, H/patch, W/patch)
        features = self.backbone(x)

        # PSPNet head: (B, num_classes, H/patch, W/patch)
        logits = self.head(features)

        # Upsample to original resolution
        logits = F.interpolate(
            logits, size=(input_h, input_w), mode="bilinear", align_corners=True
        )
        return logits
