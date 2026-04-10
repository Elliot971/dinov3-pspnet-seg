"""
Evaluation and visualization script for DINOv3 + PSPNet semantic segmentation.

Usage:
    conda activate dinov3_seg

    # Evaluate on VOC val set and print mIoU
    python evaluate.py --checkpoint output_dinov3_vits16/best_model.pth

    # Evaluate and save prediction visualizations
    python evaluate.py --checkpoint output_dinov3_vits16/best_model.pth --visualize --num_vis 10

    # Evaluate a specific image
    python evaluate.py --checkpoint output_dinov3_vits16/best_model.pth --image path/to/image.jpg
"""

import os
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from models.backbone import DINOBackbone
from models.pspnet import DINOPSPNet
from dataset import VOCSegDataset, VOC_CLASSES, NUM_CLASSES, IGNORE_LABEL
from utils import SegmentationMetrics


# VOC palette: 21 classes + background
VOC_PALETTE = [
    (0, 0, 0),  # background
    (128, 0, 0),  # aeroplane
    (0, 128, 0),  # bicycle
    (128, 128, 0),  # bird
    (0, 0, 128),  # boat
    (128, 0, 128),  # bottle
    (0, 128, 128),  # bus
    (128, 128, 128),  # car
    (64, 0, 0),  # cat
    (192, 0, 0),  # chair
    (64, 128, 0),  # cow
    (192, 128, 0),  # diningtable
    (64, 0, 128),  # dog
    (192, 0, 128),  # horse
    (64, 128, 128),  # motorbike
    (192, 128, 128),  # person
    (0, 64, 0),  # pottedplant
    (128, 64, 0),  # sheep
    (0, 192, 0),  # sofa
    (128, 192, 0),  # train
    (0, 64, 128),  # tvmonitor
]


def colorize_mask(mask, palette=VOC_PALETTE):
    """Convert a class index mask (H, W) to an RGB image (H, W, 3)."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in enumerate(palette):
        color_mask[mask == cls_id] = color
    return color_mask


def load_model(checkpoint_path, device):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = argparse.Namespace(**checkpoint["args"])

    patch_size = 16

    backbone = DINOBackbone(
        model_name=args.backbone,
        dinov3_repo=getattr(args, "dinov3_repo", "./dinov3"),
        dinov3_weights=getattr(
            args,
            "dinov3_weights",
            "./weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        ),
        frozen=True,
    )

    model = DINOPSPNet(
        backbone=backbone,
        num_classes=NUM_CLASSES,
        pool_channels=args.pool_channels,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    if "miou" in checkpoint:
        print(f"Checkpoint mIoU: {checkpoint['miou']:.4f}")

    return model, patch_size, args


@torch.no_grad()
def evaluate_val(
    model,
    checkpoint_path,
    device,
    crop_size,
    patch_size,
    data_root,
    batch_size=4,
    num_workers=2,
):
    """Run full evaluation on VOC val set."""
    from torch.utils.data import DataLoader

    val_dataset = VOCSegDataset(
        root=data_root,
        split="val",
        crop_size=crop_size,
        patch_size=patch_size,
        augment=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    metrics = SegmentationMetrics(NUM_CLASSES, IGNORE_LABEL)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)
    total_loss = 0.0
    count = 0

    print(f"\nEvaluating on {len(val_dataset)} validation images...")

    for images, masks in val_loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item() * images.size(0)
        count += images.size(0)

        preds = logits.argmax(dim=1)
        metrics.update(preds, masks)

    results = metrics.get_results()
    avg_loss = total_loss / count

    print(f"\n{'=' * 50}")
    print(f"Validation Results")
    print(f"{'=' * 50}")
    print(f"Val Loss:    {avg_loss:.4f}")
    print(f"mIoU:        {results['miou']:.4f}")
    print(f"Pixel Acc:   {results['pixel_acc']:.4f}")
    print(f"\nPer-class IoU:")
    print(f"{'Class':20s} {'IoU':>8s}")
    print(f"{'-' * 28}")
    for cls_name, iou_val in zip(VOC_CLASSES, results["per_class_iou"]):
        print(f"{cls_name:20s} {iou_val:8.4f}")
    print(f"{'-' * 28}")
    print(f"{'Mean':20s} {results['miou']:8.4f}")

    return results


@torch.no_grad()
def predict_single_image(model, image_path, device, crop_size, patch_size):
    """Run inference on a single image and return the prediction mask."""
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    # Preprocess: resize to crop_size, normalize
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img_resized = TF.resize(
        image,
        [crop_size, crop_size],
        interpolation=TF.InterpolationMode.BILINEAR,  # type: ignore[arg-type]
    )
    img_tensor = TF.to_tensor(img_resized)  # type: ignore[arg-type]
    img_tensor = normalize(img_tensor).unsqueeze(0).to(device)

    logits = model(img_tensor)  # (1, 21, crop_size, crop_size)

    # Upsample back to original size
    logits = F.interpolate(
        logits, size=(orig_h, orig_w), mode="bilinear", align_corners=True
    )
    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()  # (H, W)

    return pred, image


def visualize_prediction(image, pred, gt_mask=None, save_path=None):
    """
    Create a visualization with the original image, prediction, and optionally GT.

    Args:
        image: PIL Image (original).
        pred: (H, W) numpy array of predicted class indices.
        gt_mask: (H, W) numpy array of ground truth class indices (optional).
        save_path: Path to save the figure (optional).
    """
    pred_color = colorize_mask(pred)

    ncols = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(pred_color)
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    if gt_mask is not None:
        gt_color = colorize_mask(gt_mask)
        axes[2].imshow(gt_color)
        axes[2].set_title("Ground Truth")
        axes[2].axis("off")

    # Add legend for classes present in prediction
    unique_classes = np.unique(pred)
    if gt_mask is not None:
        unique_classes = np.unique(np.concatenate([unique_classes, np.unique(gt_mask)]))
    unique_classes = unique_classes[unique_classes < NUM_CLASSES]  # exclude ignore

    patches = []
    for cls_id in unique_classes:
        color = (np.array(VOC_PALETTE[cls_id]) / 255.0).tolist()
        patches.append(mpatches.Patch(color=color, label=VOC_CLASSES[cls_id]))

    if patches:
        fig.legend(
            handles=patches,
            loc="lower center",
            ncol=min(len(patches), 7),
            fontsize=8,
            bbox_to_anchor=(0.5, -0.02),
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()

    plt.close()


def visualize_val_samples(
    model,
    device,
    crop_size,
    patch_size,
    data_root,
    num_vis=10,
    output_dir="output_dinov3_vits16/visualizations",
):
    """Visualize predictions on random validation samples."""
    os.makedirs(output_dir, exist_ok=True)

    # Load val image IDs
    split_file = os.path.join(data_root, "ImageSets", "Segmentation", "val.txt")
    with open(split_file) as f:
        file_ids = [line.strip() for line in f if line.strip()]

    # Pick random samples (or first N if fewer)
    indices = np.random.choice(
        len(file_ids), min(num_vis, len(file_ids)), replace=False
    )

    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    print(f"\nGenerating {len(indices)} visualizations...")

    for i, idx in enumerate(indices):
        file_id = file_ids[idx]
        img_path = os.path.join(data_root, "JPEGImages", f"{file_id}.jpg")
        mask_path = os.path.join(data_root, "SegmentationClass", f"{file_id}.png")

        image = Image.open(img_path).convert("RGB")
        gt_mask = np.array(Image.open(mask_path))

        # Predict
        pred, _ = predict_single_image(model, img_path, device, crop_size, patch_size)

        # Visualize
        save_path = os.path.join(output_dir, f"vis_{file_id}.png")
        visualize_prediction(image, pred, gt_mask=gt_mask, save_path=save_path)

    print(f"All visualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DINOv3 + PSPNet")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data/VOCdevkit/VOC2012",
        help="Path to VOCdevkit/VOC2012",
    )
    parser.add_argument(
        "--batch_size", type=int, default=4, help="Batch size for evaluation"
    )
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument(
        "--visualize", action="store_true", help="Save prediction visualizations"
    )
    parser.add_argument(
        "--num_vis", type=int, default=10, help="Number of visualizations to generate"
    )
    parser.add_argument(
        "--vis_dir",
        type=str,
        default="output_dinov3_vits16/visualizations",
        help="Directory to save visualizations",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to a single image for inference (skips val evaluation)",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    model, patch_size, train_args = load_model(args.checkpoint, device)
    crop_size = train_args.crop_size

    if args.image:
        # Single image inference
        print(f"\nRunning inference on: {args.image}")
        pred, image = predict_single_image(
            model, args.image, device, crop_size, patch_size
        )

        # Print detected classes
        unique = np.unique(pred)
        print("Detected classes:")
        for cls_id in unique:
            if cls_id < NUM_CLASSES:
                pixel_count = (pred == cls_id).sum()
                pct = pixel_count / pred.size * 100
                print(f"  {VOC_CLASSES[cls_id]:20s} ({pct:.1f}%)")

        save_path = os.path.splitext(args.image)[0] + "_prediction.png"
        visualize_prediction(image, pred, save_path=save_path)
    else:
        # Full val set evaluation
        results = evaluate_val(
            model,
            args.checkpoint,
            device,
            crop_size,
            patch_size,
            args.data_root,
            args.batch_size,
            args.num_workers,
        )

        # Visualize
        if args.visualize:
            visualize_val_samples(
                model,
                device,
                crop_size,
                patch_size,
                args.data_root,
                num_vis=args.num_vis,
                output_dir=args.vis_dir,
            )


if __name__ == "__main__":
    main()
