"""Entry point for the Ninapro DB2 E1 lightweight DANN training and evaluation pipeline."""

import gc
from pathlib import Path

import numpy as np

from config import CONFIG, set_global_seed, verify_gpu
from evaluation import plot_single_fold_diagnostics
from preprocessing import load_ninapro_dataset
from splits import build_splits
from trainer import aggregate_and_save_results, run_single_fold


def mount_drive_if_colab() -> None:
    """Mount Google Drive when running inside a Colab runtime."""
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
    except ImportError:
        pass


def main(cfg: dict = CONFIG) -> tuple[dict, object]:
    """Run preprocessing, fold splitting, DANN training, diagnostics, and aggregation."""
    set_global_seed(cfg["seed"])
    device = verify_gpu()

    X_bal, y_bal, subj_bal, rep_bal, _, counts_before, counts_after = load_ninapro_dataset(cfg)
    del rep_bal
    gc.collect()

    class_labels = sorted(np.unique(y_bal).tolist())
    folds = build_splits(X_bal, y_bal, subj_bal, cfg)
    print(f"\nBuilt {len(folds)} fold(s) using split_mode='{cfg['split_mode']}'.")

    ref_fold_idx = int(cfg["reference_plot_fold"])
    if ref_fold_idx >= len(folds):
        ref_fold_idx = 0

    diagnostics_dir = Path(cfg["work_dir"]) / "single_fold_diagnostics"
    fold_records = []

    for fold_info in folds:
        is_ref_fold = fold_info["fold_idx"] == ref_fold_idx
        rec, eval_bundle = run_single_fold(
            fold_info=fold_info,
            X=X_bal,
            y=y_bal,
            subjects=subj_bal,
            class_labels=class_labels,
            cfg=cfg,
            device=device,
            collect_test_features=is_ref_fold,
        )
        fold_records.append(rec)

        if is_ref_fold:
            plot_single_fold_diagnostics(
                fold_idx=fold_info["fold_idx"],
                history=rec["history"],
                eval_res=eval_bundle,
                class_labels=class_labels,
                out_dir=diagnostics_dir,
                tsne_max_samples=cfg["tsne_max_samples"],
                tsne_perplexity=cfg["tsne_perplexity"],
                seed=cfg["seed"],
            )

        del eval_bundle
        gc.collect()

    del X_bal, y_bal, subj_bal
    gc.collect()

    summary, subj_cls_df = aggregate_and_save_results(
        fold_records=fold_records,
        class_labels=class_labels,
        counts_before=counts_before,
        counts_after=counts_after,
        cfg=cfg,
    )
    return summary, subj_cls_df


if __name__ == "__main__":
    mount_drive_if_colab()
    main(CONFIG)