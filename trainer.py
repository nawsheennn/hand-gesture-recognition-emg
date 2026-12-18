"""Fold training loop, checkpoint restoration, and across-fold result aggregation."""

import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentation import EMGAugmentor, write_fold_hdf5_to_drive
from dataset import HDF5EMGDataset, build_standardizer
from evaluation import evaluate_loader
from losses import ClassConditionalSubjectInvariantLoss, FocalLoss
from model import LightweightDANN, compute_grl_lambda


def _build_optimizer(model: LightweightDANN, cfg: dict) -> torch.optim.Optimizer:
    param_groups = [
        {
            "params": model.feature_extractor.parameters(),
            "lr": cfg["lr_feature_extractor"],
        },
        {
            "params": model.gesture_classifier.parameters(),
            "lr": cfg["lr_gesture_classifier"],
        },
        {
            "params": model.domain_discriminator.parameters(),
            "lr": cfg["lr_domain_discriminator"],
        },
    ]
    return torch.optim.AdamW(param_groups, weight_decay=cfg["weight_decay"])


def run_single_fold(
    fold_info: dict,
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    class_labels: list[int],
    cfg: dict,
    device: torch.device,
    collect_test_features: bool = False,
):
    """Train, checkpoint, early-stop, and evaluate one cross-validation fold."""
    fold_idx = fold_info["fold_idx"]
    fold_dir = Path(cfg["work_dir"]) / f"fold_{fold_idx}"
    ckpt_dir = fold_dir / "checkpoints"
    h5_dir = fold_dir / "hdf5"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    h5_dir.mkdir(parents=True, exist_ok=True)

    train_idx = fold_info["train_idx"]
    val_idx = fold_info["val_idx"]
    test_idx = fold_info["test_idx"]

    train_subjs = sorted(np.unique(subjects[train_idx]).tolist())
    subj_to_idx = {int(s): i for i, s in enumerate(train_subjs)}

    augmentor = (
        EMGAugmentor(
            noise_std=cfg["gaussian_noise_std"],
            time_warp_sigma=cfg["time_warp_sigma"],
            mag_warp_sigma=cfg["mag_warp_sigma"],
            smoothing_window=cfg["smoothing_window"],
            seed=cfg["seed"] + fold_idx * 100,
        )
        if cfg["augment_train"]
        else None
    )

    write_batch = cfg.get("hdf5_write_batch_size", 256)
    train_h5 = write_fold_hdf5_to_drive(
        h5_dir / "train.h5",
        X[train_idx],
        y[train_idx],
        subjects[train_idx],
        augmentor=augmentor,
        batch_size=write_batch,
    )
    val_h5 = write_fold_hdf5_to_drive(
        h5_dir / "val.h5",
        X[val_idx],
        y[val_idx],
        subjects[val_idx],
        augmentor=None,
        batch_size=write_batch,
    )
    test_h5 = write_fold_hdf5_to_drive(
        h5_dir / "test.h5",
        X[test_idx],
        y[test_idx],
        subjects[test_idx],
        augmentor=None,
        batch_size=write_batch,
    )

    standardizer = build_standardizer(cfg["standardization_mode"])
    train_ds = HDF5EMGDataset(
        train_h5,
        transform=standardizer,
        subject_to_idx=subj_to_idx,
        allow_unseen_subjects=False,
    )
    val_ds = HDF5EMGDataset(
        val_h5,
        transform=standardizer,
        subject_to_idx=subj_to_idx,
        allow_unseen_subjects=True,
    )
    test_ds = HDF5EMGDataset(
        test_h5,
        transform=standardizer,
        subject_to_idx=subj_to_idx,
        allow_unseen_subjects=True,
    )

    pin_mem = device.type == "cuda"
    batch_size = cfg["batch_size"]
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
    )

    n_channels = int(X.shape[1])
    n_classes = len(class_labels)
    n_domains = max(len(train_subjs), 1)

    model = LightweightDANN(
        in_channels=n_channels,
        n_classes=n_classes,
        n_domains=n_domains,
        cfg=cfg,
    ).to(device)

    optimizer = _build_optimizer(model, cfg)
    gesture_criterion = (
        FocalLoss(gamma=cfg["focal_gamma"]) if cfg["use_focal_loss"] else nn.CrossEntropyLoss()
    )
    ccsi_criterion = ClassConditionalSubjectInvariantLoss(lambda_ccsi=cfg["lambda_ccsi"])
    domain_criterion = nn.CrossEntropyLoss()

    history = {
        "train_gesture_loss": [],
        "train_ccsi_loss": [],
        "train_domain_loss": [],
        "train_total_loss": [],
        "train_gesture_acc": [],
        "val_gesture_loss": [],
        "val_gesture_acc": [],
        "grl_lambda": [],
    }

    best_val_loss = float("inf")
    prev_val_loss = float("inf")
    best_ckpt_path = ckpt_dir / "min_val_loss_model.pth"

    print(
        f"\n--- Fold {fold_idx} | val_subj={fold_info['val_subject']} "
        f"| test_subj={fold_info['test_subject']} | train_samples_h5={len(train_ds)} ---"
    )

    for epoch_idx in range(cfg["epochs"]):
        t0 = time.time()
        grl_lambda = compute_grl_lambda(epoch_idx, cfg)

        model.train()
        sum_g_loss = 0.0
        sum_c_loss = 0.0
        sum_d_loss = 0.0
        sum_tot_loss = 0.0
        correct_g = 0
        total_g = 0
        n_batches = 0

        for x_b, y_b, s_mapped_b, _ in train_loader:
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            s_mapped_b = s_mapped_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            gesture_logits, domain_logits, features = model(x_b, grl_lambda=grl_lambda)
            g_loss = gesture_criterion(gesture_logits, y_b)
            c_loss = ccsi_criterion(features, y_b, s_mapped_b)
            d_loss = float(cfg["lambda_domain"]) * domain_criterion(domain_logits, s_mapped_b)

            total_loss = g_loss + c_loss + d_loss
            total_loss.backward()

            clip_norm = cfg.get("grad_clip_norm")
            if clip_norm is not None and clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

            optimizer.step()

            sum_g_loss += float(g_loss.item())
            sum_c_loss += float(c_loss.item())
            sum_d_loss += float(d_loss.item())
            sum_tot_loss += float(total_loss.item())
            n_batches += 1

            preds = gesture_logits.argmax(dim=1)
            correct_g += int((preds == y_b).sum().item())
            total_g += int(y_b.size(0))

        train_g_loss = sum_g_loss / max(n_batches, 1)
        train_c_loss = sum_c_loss / max(n_batches, 1)
        train_d_loss = sum_d_loss / max(n_batches, 1)
        train_tot_loss = sum_tot_loss / max(n_batches, 1)
        train_g_acc = correct_g / max(total_g, 1)

        val_metrics = evaluate_loader(model, val_loader, gesture_criterion, device, n_classes)
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["acc"]

        history["train_gesture_loss"].append(train_g_loss)
        history["train_ccsi_loss"].append(train_c_loss)
        history["train_domain_loss"].append(train_d_loss)
        history["train_total_loss"].append(train_tot_loss)
        history["train_gesture_acc"].append(train_g_acc)
        history["val_gesture_loss"].append(val_loss)
        history["val_gesture_acc"].append(val_acc)
        history["grl_lambda"].append(grl_lambda)

        ckpt_payload = {
            "epoch": epoch_idx,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "grl_lambda": grl_lambda,
        }
        if cfg["save_all_epoch_checkpoints"]:
            torch.save(ckpt_payload, ckpt_dir / f"epoch_{epoch_idx + 1:03d}.pth")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt_payload, best_ckpt_path)

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch_idx + 1:02d}/{cfg['epochs']} ({elapsed:.1f}s) "
            f"| grl={grl_lambda:.3f} | tr_g_loss={train_g_loss:.4f} "
            f"tr_ccsi={train_c_loss:.4f} tr_d_loss={train_d_loss:.4f} "
            f"tr_acc={train_g_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        single_step_increase = epoch_idx > 0 and (val_loss > prev_val_loss)
        if cfg["stop_on_single_val_loss_increase"] and single_step_increase:
            print(
                f"  [EARLY STOP] Val loss increased ({prev_val_loss:.4f} -> {val_loss:.4f}). "
                f"Restoring min val_loss checkpoint ({best_val_loss:.4f})."
            )
            break

        prev_val_loss = val_loss

    best_ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    print(
        f"  Restored min val_loss checkpoint from epoch {best_ckpt['epoch'] + 1} "
        f"(val_loss={best_ckpt['val_loss']:.4f})"
    )

    train_eval = evaluate_loader(model, train_loader, gesture_criterion, device, n_classes)
    val_eval = evaluate_loader(model, val_loader, gesture_criterion, device, n_classes)
    test_eval = evaluate_loader(
        model,
        test_loader,
        gesture_criterion,
        device,
        n_classes,
        collect_features=collect_test_features,
    )

    fold_record = {
        "fold_idx": fold_idx,
        "val_subject": fold_info["val_subject"],
        "test_subject": fold_info["test_subject"],
        "restored_epoch": int(best_ckpt["epoch"] + 1),
        "best_val_loss": float(best_ckpt["val_loss"]),
        "train_acc": train_eval["acc"],
        "val_acc": val_eval["acc"],
        "test_acc": test_eval["acc"],
        "train_per_class_acc": train_eval["per_class_acc"],
        "val_per_class_acc": val_eval["per_class_acc"],
        "test_per_class_acc": test_eval["per_class_acc"],
        "history": history,
    }

    metrics_to_save = {k: v for k, v in fold_record.items() if k != "history"}
    with open(fold_dir / "fold_metrics.json", "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    eval_bundle = {"train": train_eval, "val": val_eval, "test": test_eval}

    train_ds.close()
    val_ds.close()
    test_ds.close()
    del train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fold_record, eval_bundle


def build_subjects_by_classes_table(
    fold_records: list[dict],
    class_labels: list[int],
) -> pd.DataFrame:
    """Build a held-out subject-by-gesture-class accuracy table prior to averaging."""
    rows = []
    for rec in fold_records:
        for split_key, subj_val in [("val", rec["val_subject"]), ("test", rec["test_subject"])]:
            subject_label = (
                subj_val if subj_val is not None else f"fold_{rec['fold_idx']}_{split_key}"
            )
            row = {
                "fold": rec["fold_idx"],
                "split": split_key,
                "subject": subject_label,
                "overall_acc": rec[f"{split_key}_acc"],
            }
            for c in class_labels:
                row[f"class_{c}_acc"] = rec[f"{split_key}_per_class_acc"].get(c, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_and_save_results(
    fold_records: list[dict],
    class_labels: list[int],
    counts_before: dict,
    counts_after: dict,
    cfg: dict,
):
    """Compute across-fold mean accuracies and write CSV and JSON summaries."""
    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    mean_train_acc = float(np.mean([r["train_acc"] for r in fold_records]))
    mean_val_acc = float(np.mean([r["val_acc"] for r in fold_records]))
    mean_test_acc = float(np.mean([r["test_acc"] for r in fold_records]))

    mean_per_class = {"train": {}, "val": {}, "test": {}}
    for split_key in ["train", "val", "test"]:
        for c in class_labels:
            vals = [r[f"{split_key}_per_class_acc"].get(c, np.nan) for r in fold_records]
            vals_clean = [v for v in vals if not np.isnan(v)]
            mean_per_class[split_key][int(c)] = float(np.mean(vals_clean)) if vals_clean else None

    subj_cls_df = build_subjects_by_classes_table(fold_records, class_labels)
    subj_cls_csv_path = work_dir / "subjects_by_classes_before_averaging.csv"
    subj_cls_df.to_csv(subj_cls_csv_path, index=False)

    summary = {
        "config": cfg,
        "class_labels": class_labels,
        "class_counts_before_balancing": counts_before,
        "class_counts_after_balancing": counts_after,
        "n_folds": len(fold_records),
        "averaged_overall_accuracy": {
            "train": mean_train_acc,
            "val": mean_val_acc,
            "test": mean_test_acc,
        },
        "averaged_per_class_accuracy": mean_per_class,
        "per_fold": [{k: v for k, v in r.items() if k != "history"} for r in fold_records],
    }

    summary_json_path = work_dir / "evaluation_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print("AVERAGED EVALUATION RESULTS ACROSS FOLDS")
    print("=" * 78)
    print(f"Averaged Overall Train Accuracy : {mean_train_acc:.4f} ({mean_train_acc * 100:.2f}%)")
    print(f"Averaged Overall Val Accuracy   : {mean_val_acc:.4f} ({mean_val_acc * 100:.2f}%)")
    print(f"Averaged Overall Test Accuracy  : {mean_test_acc:.4f} ({mean_test_acc * 100:.2f}%)")

    for split_key in ["train", "val", "test"]:
        print(f"\nAveraged Per-Class {split_key.upper()} Accuracy:")
        for c in class_labels:
            val = mean_per_class[split_key][int(c)]
            formatted = f"{val:.4f}" if val is not None else "N/A"
            print(f"  Class {c}: {formatted}")

    print("\nSubjects x Classes Table (Before Averaging):")
    print(subj_cls_df.to_string(index=False))
    print(f"\nSaved Subjects x Classes CSV : {subj_cls_csv_path}")
    print(f"Saved Summary JSON           : {summary_json_path}")
    print("=" * 78)

    return summary, subj_cls_df