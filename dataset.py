"""
Pascal VOC 2012 dataset for semantic segmentation with DINOv3.

Handles:
- Loading images and segmentation masks from VOCdevkit.
- Data augmentation (random crop, flip, color jitter) for training.
- Proper handling of VOC's 255 (ignore) label.
- Resizing images to be compatible with ViT patch sizes.
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import random


# VOC 2012 class names (21 classes including background)
VOC_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

NUM_CLASSES = 21
IGNORE_LABEL = 255


class VOCSegDataset(Dataset):
    """
    Pascal VOC 2012 Segmentation Dataset.

    Args:
        root: Path to VOCdevkit/VOC2012 directory.
        split: 'train' or 'val'.
        crop_size: Crop size for training. Images are resized/cropped to
                   (crop_size, crop_size). Must be divisible by patch_size.
        patch_size: ViT patch size.
        augment: Whether to apply data augmentation (for training).
    """

    def __init__(
        self,
        root,
        split="train",
        crop_size=518,
        patch_size=16,
        augment=True,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.crop_size = crop_size
        self.patch_size = patch_size
        self.augment = augment and (split == "train")

        # Ensure crop_size is divisible by patch_size
        assert crop_size % patch_size == 0, (
            f"crop_size ({crop_size}) must be divisible by patch_size ({patch_size})"
        )

        # Read file list
        split_file = os.path.join(root, "ImageSets", "Segmentation", f"{split}.txt")
        with open(split_file, "r") as f:
            self.file_ids = [line.strip() for line in f.readlines() if line.strip()]

        self.img_dir = os.path.join(root, "JPEGImages")
        self.mask_dir = os.path.join(root, "SegmentationClass")

        # ImageNet normalization (used by DINO models)
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __len__(self):
        return len(self.file_ids)

    def _load_image_and_mask(self, idx):
        """Load an RGB image and its segmentation mask."""
        file_id = self.file_ids[idx]
        img_path = os.path.join(self.img_dir, f"{file_id}.jpg")
        mask_path = os.path.join(self.mask_dir, f"{file_id}.png")

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)  # palette mode, pixel values = class indices

        return image, mask

    def _train_transform(self, image, mask):
        """Apply training augmentation: resize, random crop, flip, color jitter."""
        # 1. Random scale (0.5 to 2.0)
        scale = random.uniform(0.5, 2.0)
        w, h = image.size
        new_h, new_w = int(h * scale), int(w * scale)
        image = TF.resize(
            image, [new_h, new_w], interpolation=TF.InterpolationMode.BILINEAR
        )
        mask = TF.resize(
            mask, [new_h, new_w], interpolation=TF.InterpolationMode.NEAREST
        )

        # 2. Pad if needed (pad to at least crop_size)
        pad_h = max(self.crop_size - new_h, 0)
        pad_w = max(self.crop_size - new_w, 0)
        if pad_h > 0 or pad_w > 0:
            image = TF.pad(image, [0, 0, pad_w, pad_h], fill=0)
            mask = TF.pad(mask, [0, 0, pad_w, pad_h], fill=IGNORE_LABEL)

        # 3. Random crop
        i, j, th, tw = T.RandomCrop.get_params(image, (self.crop_size, self.crop_size))
        image = TF.crop(image, i, j, th, tw)
        mask = TF.crop(mask, i, j, th, tw)

        # 4. Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # 5. Color jitter (only on image)
        if random.random() > 0.5:
            image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
            image = TF.adjust_contrast(image, random.uniform(0.8, 1.2))
            image = TF.adjust_saturation(image, random.uniform(0.8, 1.2))

        return image, mask

    def _val_transform(self, image, mask):
        """Validation: resize to crop_size maintaining aspect ratio, then center crop."""
        # Simple resize to fixed size for validation
        image = TF.resize(
            image,
            [self.crop_size, self.crop_size],
            interpolation=TF.InterpolationMode.BILINEAR,
        )
        mask = TF.resize(
            mask,
            [self.crop_size, self.crop_size],
            interpolation=TF.InterpolationMode.NEAREST,
        )
        return image, mask

    def __getitem__(self, idx):
        image, mask = self._load_image_and_mask(idx)

        if self.augment:
            image, mask = self._train_transform(image, mask)
        else:
            image, mask = self._val_transform(image, mask)

        # Convert to tensor
        image = TF.to_tensor(image)  # type: ignore[arg-type]  # (3, H, W) float [0, 1]
        image = self.normalize(image)  # ImageNet normalize

        mask = torch.from_numpy(np.array(mask)).long()  # (H, W) int64

        return image, mask
