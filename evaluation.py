"""Evaluation helpers, confusion matrices, loss curves, and post-DANN t-SNE plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    gesture_criterion: nn.Module,
    device: torch.device,
    n_classes: int,
    collect_features: bool = False,
) -> dict:
    """Evaluate a DataLoader and optionally return post-DANN encoder embeddings."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_preds = []
    all_targets = []
    all_raw_subjs = []
    all_features = []

    with torch.no_grad():
        for x, y, _, subj_raw in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            gesture_logits, _, features = model(x, grl_lambda=0.0)
            loss = gesture_criterion(gesture_logits, y)
            total_loss += float(loss.item())
            n_batches += 1

            preds = gesture_logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.cpu().numpy())
            all_raw_subjs.append(subj_raw.numpy())

            if collect_features:
                all_features.append(features.cpu().numpy())

    preds = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    targets = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    raw_subjs = np.concatenate(all_raw_subjs) if all_raw_subjs else np.array([], dtype=np.int64)

    mean_loss = total_loss / max(n_batches, 1)
    overall_acc = float(accuracy_score(targets, preds)) if len(targets) > 0 else 0.0
    cm = confusion_matrix(targets, preds, labels=list(range(n_classes)))

    per_class_acc = {}
    for c in range(n_classes):
        denom = int(cm[c].sum())
        per_class_acc[c] = float(cm[c, c] / denom) if denom > 0 else np.nan

    result = {
        "loss": mean_loss,
        "acc": overall_acc,
        "per_class_acc": per_class_acc,
        "cm": cm,
        "preds": preds,
        "targets": targets,
        "subjects": raw_subjs,
    }

    if collect_features:
        features_arr = np.concatenate(all_features, axis=0) if all_features else np.empty((0, 0))
        result["features"] = features_arr

    return result


def _subsample_embeddings(
    features: np.ndarray,
    targets: np.ndarray,
    subjects: np.ndarray,
    max_samples: int,
    seed: int,
):
    """Draw a deterministic subset of embeddings to keep t-SNE runtimes tractable."""
    n_total = len(targets)
    if n_total <= max_samples:
        return features, targets, subjects

    rng = np.random.default_rng(seed)
    indices = rng.choice(n_total, size=max_samples, replace=False)
    indices = np.sort(indices)
    return features[indices], targets[indices], subjects[indices]


def plot_post_dann_tsne(
    fold_idx: int,
    eval_res: dict,
    out_dir: Path,
    max_samples: int = 3000,
    perplexity: float = 30.0,
    seed: int = 42,
) -> None:
    """Render side-by-side post-DANN t-SNE projections colored by gesture and subject ID."""
    test_res = eval_res["test"]
    features = test_res.get("features")
    targets = test_res.get("targets")
    subjects = test_res.get("subjects")

    if features is None or len(features) < 5:
        return

    feat_sub, y_sub, subj_sub = _subsample_embeddings(
        features,
        targets,
        subjects,
        max_samples=max_samples,
        seed=seed + fold_idx,
    )

    n_samples = len(y_sub)
    effective_perplexity = min(float(perplexity), max(float(n_samples - 1) / 3.0, 1.0))

    tsne = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed + fold_idx,
    )
    coords = tsne.fit_transform(feat_sub)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # 1. Gesture clustering in post-DANN feature space
    unique_gestures = np.unique(y_sub)
    gesture_palette = sns.color_palette("tab20", n_colors=max(len(unique_gestures), 1))
    for idx, gesture in enumerate(unique_gestures):
        mask = y_sub == gesture
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.72,
            color=gesture_palette[idx % len(gesture_palette)],
            label=f"Gesture {int(gesture)}",
        )
    axes[0].set_title(f"Fold {fold_idx} Post-DANN t-SNE by Gesture (Test)")
    axes[0].set_xlabel("t-SNE Dimension 1")
    axes[0].set_ylabel("t-SNE Dimension 2")
    axes[0].legend(markerscale=1.8, fontsize=8, ncol=2, loc="best", frameon=True)
    axes[0].grid(True, alpha=0.25)

    # 2. Subject-ID clustering in post-DANN feature space
    unique_subjects = np.unique(subj_sub)
    subject_palette = sns.color_palette("husl", n_colors=max(len(unique_subjects), 1))
    for idx, subj in enumerate(unique_subjects):
        mask = subj_sub == subj
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.72,
            color=subject_palette[idx % len(subject_palette)],
            label=f"Subject {int(subj)}",
        )
    axes[1].set_title(f"Fold {fold_idx} Post-DANN t-SNE by Subject ID (Test)")
    axes[1].set_xlabel("t-SNE Dimension 1")
    axes[1].set_ylabel("t-SNE Dimension 2")
    axes[1].legend(markerscale=1.8, fontsize=8, ncol=2, loc="best", frameon=True)
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    out_path = out_dir / f"fold_{fold_idx}_post_dann_tsne.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_single_fold_diagnostics(
    fold_idx: int,
    history: dict,
    eval_res: dict,
    class_labels: list[int],
    out_dir: Path,
    tsne_max_samples: int = 3000,
    tsne_perplexity: float = 30.0,
    seed: int = 42,
) -> None:
    """Save loss curves, confusion matrices, and post-DANN t-SNE plots for one fold."""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs_ran = np.arange(1, len(history["train_gesture_loss"]) + 1)

    # 1. Loss and GRL trajectories
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs_ran, history["train_gesture_loss"], label="Train Gesture Loss", linewidth=2)
    axes[0].plot(epochs_ran, history["val_gesture_loss"], label="Val Gesture Loss", linewidth=2)
    axes[0].plot(
        epochs_ran,
        history["train_ccsi_loss"],
        label="Train CCSI Loss",
        linestyle="--",
        linewidth=1.8,
    )
    axes[0].set_title(f"Fold {fold_idx} - Gesture and CCSI Loss Trajectory")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        epochs_ran,
        history["train_domain_loss"],
        label="Train Domain Loss",
        color="tab:red",
        linewidth=2,
    )
    axes[1].plot(
        epochs_ran,
        history["grl_lambda"],
        label="GRL Lambda",
        color="tab:purple",
        linestyle=":",
        linewidth=2,
    )
    axes[1].set_title(f"Fold {fold_idx} - Domain Loss and GRL Warm-Up")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Value")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    loss_plot_path = out_dir / f"fold_{fold_idx}_loss_trajectories.png"
    plt.savefig(loss_plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # 2. Confusion matrices across splits
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    splits_info = [
        ("Train", eval_res["train"]["cm"], eval_res["train"]["acc"], "Blues"),
        ("Val", eval_res["val"]["cm"], eval_res["val"]["acc"], "Greens"),
        ("Test", eval_res["test"]["cm"], eval_res["test"]["acc"], "Oranges"),
    ]
    tick_names = [str(c) for c in class_labels]

    for ax, (split_name, cm, acc, cmap) in zip(axes, splits_info):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            ax=ax,
            xticklabels=tick_names,
            yticklabels=tick_names,
        )
        ax.set_title(f"Fold {fold_idx} {split_name} CM (Acc={acc:.4f})")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")

    plt.tight_layout()
    cm_plot_path = out_dir / f"fold_{fold_idx}_confusion_matrices.png"
    plt.savefig(cm_plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # 3. Post-DANN t-SNE projections (gestures and subject IDs)
    plot_post_dann_tsne(
        fold_idx=fold_idx,
        eval_res=eval_res,
        out_dir=out_dir,
        max_samples=tsne_max_samples,
        perplexity=tsne_perplexity,
        seed=seed,
    )