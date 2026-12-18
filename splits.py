"""Cross-validation and stratified split builders for EMG subject evaluation."""

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def build_splits(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, cfg: dict) -> list[dict]:
    """Build fold index dictionaries for cyclic LOSO or stratified random splits."""
    mode = cfg["split_mode"].lower()
    folds = []

    if mode == "loso":
        unique_subjs = sorted(np.unique(subjects).tolist())
        n_subjs = len(unique_subjs)
        if n_subjs < 3:
            raise ValueError("At least 3 subjects are required for 1 val, 1 test, and >=1 train.")

        max_folds = cfg["max_loso_folds"]
        n_folds = n_subjs if max_folds is None else min(max_folds, n_subjs)

        for f_idx in range(n_folds):
            val_subj = unique_subjs[f_idx % n_subjs]
            test_subj = unique_subjs[(f_idx + 1) % n_subjs]

            val_mask = subjects == val_subj
            test_mask = subjects == test_subj
            train_mask = ~(val_mask | test_mask)

            folds.append({
                "fold_idx": f_idx,
                "val_subject": int(val_subj),
                "test_subject": int(test_subj),
                "train_idx": np.where(train_mask)[0],
                "val_idx": np.where(val_mask)[0],
                "test_idx": np.where(test_mask)[0],
            })
        return folds

    if mode == "stratified":
        all_indices = np.arange(len(y))
        test_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=cfg["stratified_test_size"],
            random_state=cfg["seed"],
        )
        train_val_idx, test_idx = next(test_splitter.split(all_indices, y))

        val_rel_size = cfg["stratified_val_size"] / (1.0 - cfg["stratified_test_size"])
        val_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_rel_size,
            random_state=cfg["seed"],
        )
        train_rel_idx, val_rel_idx = next(val_splitter.split(train_val_idx, y[train_val_idx]))

        folds.append({
            "fold_idx": 0,
            "val_subject": None,
            "test_subject": None,
            "train_idx": train_val_idx[train_rel_idx],
            "val_idx": train_val_idx[val_rel_idx],
            "test_idx": test_idx,
        })
        return folds

    raise ValueError(
        f"Unsupported split_mode: {cfg['split_mode']} (expected 'loso' or 'stratified')"
    )