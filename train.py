"""
Training script for DINOv3 + PSPNet semantic segmentation on Pascal VOC 2012.

Usage:
    conda activate dinov3_seg
    python train.py [options]

Example:
    python train.py --epochs 50 --batch_size 8 --lr 0.001 --crop_size 518
"""

import os
import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.backbone import DINOBackbone
from models.pspnet import DINOPSPNet
from dataset import VOCSegDataset, VOC_CLASSES, NUM_CLASSES, IGNORE_LABEL
from utils import AverageMeter, SegmentationMetrics, poly_lr_scheduler


def parse_args():
    parser = argparse.ArgumentParser(description="DINOv3 + PSPNet Segmentation")

    # Data
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data/VOCdevkit/VOC2012",
        help="Path to VOCdevkit/VOC2012",
    )
    parser.add_argument(
        "--crop_size",
        type=int,
        default=518,
        help="Training crop size (must be divisible by patch_size)",
    )

    # Model
    parser.add_argument(
        "--backbone", type=str, default="dinov3_vits16", help="Backbone model name"
    )
    parser.add_argument(
        "--dinov3_repo", type=str, default="./dinov3", help="Path to DINOv3 repo"
    )
    parser.add_argument(
        "--dinov3_weights",
        type=str,
        default="./weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        help="Path to DINOv3 weights",
    )
    parser.add_argument(
        "--frozen_backbone",
        action="store_true",
        default=True,
        help="Freeze backbone (linear probing)",
    )
    parser.add_argument(
        "--no_freeze", action="store_true", help="Do not freeze backbone (fine-tuning)"
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=512, help="PSPNet fusion hidden dim"
    )
    parser.add_argument(
        "--pool_channels", type=int, default=128, help="PPM pool channels per branch"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1, help="Dropout rate in PSPNet head"
    )

    # Training
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs"
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")

    # Output
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output_dinov3_vits16",
        help="Directory to save checkpoints and logs",
    )
    parser.add_argument(
        "--save_interval", type=int, default=10, help="Save checkpoint every N epochs"
    )
    parser.add_argument(
        "--val_interval", type=int, default=5, help="Validate every N epochs"
    )

    args = parser.parse_args()

    if args.no_freeze:
        args.frozen_backbone = False

    return args


def build_model(args, device):
    """Build the DINOv3 + PSPNet model."""
    patch_size = 16

    # Adjust crop_size to be divisible by patch_size
    if args.crop_size % patch_size != 0:
        args.crop_size = (args.crop_size // patch_size) * patch_size
        print(f"Adjusted crop_size to {args.crop_size} (divisible by {patch_size})")

    backbone = DINOBackbone(
        model_name=args.backbone,
        dinov3_repo=args.dinov3_repo,
        dinov3_weights=args.dinov3_weights,
        frozen=args.frozen_backbone,
    )

    model = DINOPSPNet(
        backbone=backbone,
        num_classes=NUM_CLASSES,
        pool_channels=args.pool_channels,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params / 1e6:.1f}M")
    print(f"Trainable parameters: {trainable_params / 1e6:.1f}M")

    return model, patch_size


def build_dataloaders(args, patch_size):
    """Build training and validation dataloaders."""
    train_dataset = VOCSegDataset(
        root=args.data_root,
        split="train",
        crop_size=args.crop_size,
        patch_size=patch_size,
        augment=True,
    )

    val_dataset = VOCSegDataset(
        root=args.data_root,
        split="val",
        crop_size=args.crop_size,
        patch_size=patch_size,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Train: {len(train_dataset)} images, {len(train_loader)} batches")
    print(f"Val:   {len(val_dataset)} images, {len(val_loader)} batches")

    return train_loader, val_loader


def train_one_epoch(
    model, loader, criterion, optimizer, device, epoch, args, max_iter, cur_iter
):
    """Train for one epoch."""
    model.train()
    loss_meter = AverageMeter()

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        # Forward
        logits = model(images)
        loss = criterion(logits, masks)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Poly LR schedule
        cur_iter += 1
        lr = poly_lr_scheduler(optimizer, args.lr, cur_iter, max_iter)

        loss_meter.update(loss.item(), images.size(0))

        if batch_idx % 10 == 0:
            print(
                f"  Epoch {epoch} [{batch_idx}/{len(loader)}] "
                f"loss={loss_meter.avg:.4f} lr={lr:.6f}"
            )

    return loss_meter.avg, cur_iter


@torch.no_grad()
def validate(model, loader, device):
    """Validate and compute mIoU."""
    model.eval()
    metrics = SegmentationMetrics(NUM_CLASSES, IGNORE_LABEL)
    loss_meter = AverageMeter()
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        loss_meter.update(loss.item(), images.size(0))

        preds = logits.argmax(dim=1)  # (B, H, W)
        metrics.update(preds, masks)

    results = metrics.get_results()
    return results, loss_meter.avg


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Build model
    print("\n=== Building Model ===")
    model, patch_size = build_model(args, device)

    # Build data
    print("\n=== Loading Data ===")
    train_loader, val_loader = build_dataloaders(args, patch_size)

    # Loss
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)

    # Optimizer — only trainable params
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # LR schedule
    max_iter = args.epochs * len(train_loader)
    cur_iter = 0

    # Training loop
    print(f"\n=== Training for {args.epochs} epochs ===")
    best_miou = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, cur_iter = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            args,
            max_iter,
            cur_iter,
        )

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch}/{args.epochs} - train_loss={train_loss:.4f} "
            f"time={elapsed:.1f}s"
        )

        # Validation
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            print(f"\n--- Validation at epoch {epoch} ---")
            results, val_loss = validate(model, val_loader, device)
            miou = results["miou"]
            pixel_acc = results["pixel_acc"]

            print(f"Val loss={val_loss:.4f} mIoU={miou:.4f} PixelAcc={pixel_acc:.4f}")

            # Per-class IoU
            print("Per-class IoU:")
            for i, (cls_name, iou_val) in enumerate(
                zip(VOC_CLASSES, results["per_class_iou"])
            ):
                print(f"  {cls_name:15s}: {iou_val:.4f}")

            # Save best model
            if miou > best_miou:
                best_miou = miou
                save_path = os.path.join(args.output_dir, "best_model.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "miou": miou,
                        "args": vars(args),
                    },
                    save_path,
                )
                print(f"New best model saved! mIoU={miou:.4f}")

            print()

        # Periodic checkpoint
        if epoch % args.save_interval == 0:
            save_path = os.path.join(args.output_dir, f"checkpoint_epoch{epoch}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "cur_iter": cur_iter,
                    "args": vars(args),
                },
                save_path,
            )

    print(f"\n=== Training Complete ===")
    print(f"Best mIoU: {best_miou:.4f}")
    print(f"Checkpoints saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
