"""Classification, focal, and class-conditional subject-invariant loss functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss weighting hard examples higher than easy ones."""

    def __init__(self, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class ClassConditionalSubjectInvariantLoss(nn.Module):
    """Penalize variance among subject feature centroids within each gesture class."""

    def __init__(self, lambda_ccsi: float = 0.2) -> None:
        super().__init__()
        self.lambda_ccsi = float(lambda_ccsi)

    def forward(
        self,
        features: torch.Tensor,
        gesture_targets: torch.Tensor,
        subject_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.lambda_ccsi == 0.0:
            return features.new_zeros(())

        class_variances = []
        for cls in torch.unique(gesture_targets):
            cls_mask = gesture_targets == cls
            cls_feats = features[cls_mask]
            cls_subjs = subject_ids[cls_mask]

            unique_subjs = torch.unique(cls_subjs)
            if unique_subjs.numel() < 2:
                continue

            centroids = [cls_feats[cls_subjs == s].mean(dim=0) for s in unique_subjs]
            subj_centroids = torch.stack(centroids, dim=0)
            class_centroid = subj_centroids.mean(dim=0, keepdim=True)
            var_cls = ((subj_centroids - class_centroid) ** 2).mean()
            class_variances.append(var_cls)

        if not class_variances:
            return features.new_zeros(())

        mean_ccsi = torch.stack(class_variances).mean()
        return self.lambda_ccsi * mean_ccsi