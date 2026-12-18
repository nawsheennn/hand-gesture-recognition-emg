"""Signal filtering, window segmentation, class balancing, and Ninapro DB2 loading."""

import gc
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt


def bandpass_filter_emg(
    emg: np.ndarray,
    fs: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter along the time axis."""
    nyquist = 0.5 * fs
    low = max(low_hz / nyquist, 1e-4)
    high = min(high_hz / nyquist, 0.999)

    if low >= high:
        raise ValueError(
            f"Invalid bandpass cutoffs: low_hz={low_hz}, high_hz={high_hz} for fs={fs}"
        )

    b, a = butter(order, [low, high], btype="band")
    filtered = filtfilt(b, a, emg.astype(np.float64), axis=0)
    return filtered.astype(np.float32)


def rectify_emg(emg: np.ndarray) -> np.ndarray:
    """Compute full-wave rectification of an EMG array."""
    return np.abs(emg).astype(np.float32)


def load_ninapro_subject(filepath: Path, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one subject .mat file, filter/rectify if enabled, and downsample."""
    mat = loadmat(filepath)
    emg = np.asarray(mat["emg"], dtype=np.float32)
    stimulus = np.asarray(mat["restimulus"]).flatten()
    repetition = np.asarray(mat["rerepetition"]).flatten()

    if cfg["use_bandpass"]:
        emg = bandpass_filter_emg(
            emg,
            fs=cfg["original_fs"],
            low_hz=cfg["bandpass_low_hz"],
            high_hz=cfg["bandpass_high_hz"],
            order=cfg["bandpass_order"],
        )

    if cfg["use_rectification"]:
        emg = rectify_emg(emg)

    original_fs = cfg["original_fs"]
    target_fs = cfg["target_fs"]
    if original_fs % target_fs != 0:
        raise ValueError(
            f"original_fs ({original_fs}) must be divisible by target_fs ({target_fs})"
        )

    factor = original_fs // target_fs
    emg_ds = emg[::factor, :]
    stimulus_ds = stimulus[::factor]
    repetition_ds = repetition[::factor]
    return emg_ds, stimulus_ds, repetition_ds


def segment_emg_data(
    emg: np.ndarray,
    labels: np.ndarray,
    repetitions: np.ndarray,
    window_length: int = 200,
    stride: int = 50,
    exclude_rest: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice continuous EMG into windows shaped (n_windows, n_channels, window_length)."""
    X_segments = []
    y_segments = []
    r_segments = []
    n_samples = len(labels)

    for start_idx in range(0, n_samples - window_length + 1, stride):
        end_idx = start_idx + window_length
        window_emg = emg[start_idx:end_idx, :]
        window_labels = labels[start_idx:end_idx]
        window_reps = repetitions[start_idx:end_idx]

        label = int(np.bincount(window_labels.astype(np.int64)).argmax())
        rep = int(np.bincount(window_reps.astype(np.int64)).argmax())

        if exclude_rest and label == 0:
            continue

        X_segments.append(window_emg.T.astype(np.float32))
        y_segments.append(label)
        r_segments.append(rep)

    X = np.asarray(X_segments, dtype=np.float32)
    y = np.asarray(y_segments, dtype=np.int64)
    r = np.asarray(r_segments, dtype=np.int64)

    if exclude_rest:
        y = y - 1

    return X, y, r


def balance_classes_to_minimum(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    repetitions: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, int], dict[int, int]]:
    """Undersample every gesture class to the minimum class count across loaded subjects."""
    rng = np.random.default_rng(seed)
    unique_classes = sorted(np.unique(y).tolist())
    counts_before = {int(c): int(np.sum(y == c)) for c in unique_classes}

    print("\nClass sample counts BEFORE undersampling:")
    for c in unique_classes:
        print(f"  Class {c}: {counts_before[c]} samples")

    min_count = min(counts_before.values())
    print(f"\nMinimum class count: {min_count} (undersampling all classes to match)")

    selected_indices = []
    for c in unique_classes:
        class_idx = np.where(y == c)[0]
        chosen = rng.choice(class_idx, size=min_count, replace=False)
        selected_indices.append(chosen)

    balanced_idx = np.concatenate(selected_indices)
    rng.shuffle(balanced_idx)

    X_bal = X[balanced_idx]
    y_bal = y[balanced_idx]
    subj_bal = subjects[balanced_idx]
    rep_bal = repetitions[balanced_idx]

    counts_after = {int(c): int(np.sum(y_bal == c)) for c in unique_classes}
    print("Class sample counts AFTER undersampling:")
    for c in unique_classes:
        print(f"  Class {c}: {counts_after[c]} samples")

    return X_bal, y_bal, subj_bal, rep_bal, counts_before, counts_after


def load_ninapro_dataset(cfg: dict):
    """Load, preprocess, segment, and balance all configured Ninapro DB2 subjects."""
    data_path = Path(cfg["data_dir"])
    X_list = []
    y_list = []
    subj_list = []
    rep_list = []
    loaded_subjects = []

    for subj_id in cfg["subject_ids"]:
        filename = cfg["file_pattern"].format(subject_id=subj_id)
        filepath = data_path / filename

        if not filepath.exists():
            print(f"[WARN] Missing subject file: {filepath} (skipping)")
            continue

        emg, labels, reps = load_ninapro_subject(filepath, cfg)
        X_s, y_s, r_s = segment_emg_data(
            emg,
            labels,
            reps,
            window_length=cfg["window_length"],
            stride=cfg["stride"],
            exclude_rest=cfg["exclude_rest"],
        )

        X_list.append(X_s)
        y_list.append(y_s)
        subj_list.append(np.full(len(y_s), subj_id, dtype=np.int64))
        rep_list.append(r_s)
        loaded_subjects.append(subj_id)

        classes_present = sorted(np.unique(y_s).tolist())
        print(f"  Loaded Subject {subj_id}: {len(y_s)} windows | classes={classes_present}")

    if not X_list:
        raise FileNotFoundError(f"No subject .mat files found in {data_path}")

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    subj_all = np.concatenate(subj_list, axis=0)
    rep_all = np.concatenate(rep_list, axis=0)

    del X_list, y_list, subj_list, rep_list
    gc.collect()

    X_bal, y_bal, subj_bal, rep_bal, counts_before, counts_after = balance_classes_to_minimum(
        X_all,
        y_all,
        subj_all,
        rep_all,
        seed=cfg["balance_random_seed"],
    )

    del X_all, y_all, subj_all, rep_all
    gc.collect()

    return X_bal, y_bal, subj_bal, rep_bal, loaded_subjects, counts_before, counts_after