"""Lightweight DANN architecture, gradient reversal layer, and GRL warm-up schedule."""

import numpy as np
import torch
import torch.nn as nn


class GradientReversalFn(torch.autograd.Function):
    """Identity forward pass with sign-flipped, scaled gradients on backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    """Module wrapper around GradientReversalFn."""

    def forward(self, x: torch.Tensor, lambd: float = 0.0) -> torch.Tensor:
        return GradientReversalFn.apply(x, float(lambd))


class LightweightEMGFeatureExtractor(nn.Module):
    """Two-stage 1D convolutional encoder for multi-channel EMG windows."""

    def __init__(
        self,
        in_channels: int,
        c1: int = 64,
        c2: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.GELU(),
            nn.Conv1d(c1, c1, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(c1),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(c1, c2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
        )
        self.out_dim = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.block1(x)
        return self.block2(hidden)


class GestureClassifierHead(nn.Module):
    """MLP head predicting gesture class logits from encoder features."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        n_classes: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class DomainDiscriminatorHead(nn.Module):
    """MLP head predicting subject domain logits from reversed features."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        n_domains: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        out_classes = max(n_domains, 1)
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_classes),
        )

    def forward(self, reversed_features: torch.Tensor) -> torch.Tensor:
        return self.net(reversed_features)


class LightweightDANN(nn.Module):
    """Domain-adversarial network with shared 1D CNN encoder and dual heads."""

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        n_domains: int,
        cfg: dict,
    ) -> None:
        super().__init__()
        self.feature_extractor = LightweightEMGFeatureExtractor(
            in_channels=in_channels,
            c1=cfg["feat_channels_1"],
            c2=cfg["feat_channels_2"],
            dropout=cfg["feature_dropout"],
        )
        feat_dim = self.feature_extractor.out_dim

        self.gesture_classifier = GestureClassifierHead(
            feat_dim=feat_dim,
            hidden_dim=cfg["hidden_dim"],
            n_classes=n_classes,
            dropout=cfg["classifier_dropout"],
        )
        self.grl = GradientReversalLayer()
        self.domain_discriminator = DomainDiscriminatorHead(
            feat_dim=feat_dim,
            hidden_dim=cfg["hidden_dim"],
            n_domains=n_domains,
            dropout=cfg["discriminator_dropout"],
        )

    def forward(self, x: torch.Tensor, grl_lambda: float = 0.0):
        features = self.feature_extractor(x)
        gesture_logits = self.gesture_classifier(features)
        reversed_features = self.grl(features, lambd=grl_lambda)
        domain_logits = self.domain_discriminator(reversed_features)
        return gesture_logits, domain_logits, features


def compute_grl_lambda(epoch_idx: int, cfg: dict) -> float:
    """Compute logistic warm-up schedule for the gradient reversal factor."""
    max_lambda = float(cfg["grl_max_lambda"])
    if max_lambda == 0.0 or float(cfg["lambda_domain"]) == 0.0:
        return 0.0

    warmup_epochs = max(int(cfg["grl_warmup_epochs"]), 1)
    progress = min(float(epoch_idx + 1) / float(warmup_epochs), 1.0)
    schedule = 2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0
    return float(max_lambda * schedule)