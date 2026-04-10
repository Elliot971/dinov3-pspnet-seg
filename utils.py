"""
Utility functions for training and evaluation.
"""

import torch
import numpy as np


class AverageMeter:
    """Tracks the running average of a metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class SegmentationMetrics:
    """
    Computes mean Intersection over Union (mIoU) for semantic segmentation.

    Maintains a confusion matrix and computes per-class IoU from it.
    """

    def __init__(self, num_classes, ignore_label=255):
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(self, pred, target):
        """
        Update confusion matrix with a batch of predictions and targets.

        Args:
            pred: (B, H, W) predicted class indices.
            target: (B, H, W) ground truth class indices.
        """
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.cpu().numpy()

        # Mask out ignore labels
        valid = target != self.ignore_label
        pred = pred[valid]
        target = target[valid]

        # Compute confusion matrix entries
        indices = self.num_classes * target.astype(np.int64) + pred.astype(np.int64)
        cm = np.bincount(indices, minlength=self.num_classes**2)
        self.confusion_matrix += cm.reshape(self.num_classes, self.num_classes)

    def get_results(self):
        """
        Compute per-class IoU and mIoU from the confusion matrix.

        Returns:
            dict with 'per_class_iou', 'miou', 'pixel_acc'.
        """
        cm = self.confusion_matrix
        # Per-class IoU
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        # Avoid division by zero
        valid_classes = union > 0
        iou = np.zeros(self.num_classes)
        iou[valid_classes] = intersection[valid_classes] / union[valid_classes]

        miou = iou[valid_classes].mean()
        pixel_acc = intersection.sum() / cm.sum() if cm.sum() > 0 else 0

        return {
            "per_class_iou": iou,
            "miou": miou,
            "pixel_acc": pixel_acc,
        }


def poly_lr_scheduler(optimizer, base_lr, iter_count, max_iter, power=0.9):
    """
    Polynomial learning rate decay, commonly used in segmentation.

    lr = base_lr * (1 - iter/max_iter) ^ power
    """
    lr = base_lr * ((1 - iter_count / max_iter) ** power)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr
