"""Configuration, seeding, and hardware verification for the Ninapro DB2 E1 pipeline."""

import random
import numpy as np
import torch


CONFIG = {
    # Paths & Subjects (Subjects 1..20)
    "data_dir": "/content/drive/MyDrive/ninapro_data",
    "work_dir": "/content/drive/MyDrive/ninapro_e1_consolidated_run",
    "subject_ids": list(range(1, 21)),
    "file_pattern": "S{subject_id}_E1_A1.mat",

    # Signal Preprocessing & Windowing
    "original_fs": 2000,
    "target_fs": 200,
    "use_bandpass": True,
    "bandpass_low_hz": 20.0,
    "bandpass_high_hz": 450.0,
    "bandpass_order": 4,
    "use_rectification": True,
    "window_length": 200,          # 1.0 s at 200 Hz
    "stride": 50,                  # 0.25 s step at 200 Hz
    "exclude_rest": False,
    "balance_random_seed": 42,

    # Data Splitting ('loso' or 'stratified')
    "split_mode": "loso",          # 'loso': 1 val subject + 1 test subject per fold
    "max_loso_folds": None,        # None = all cyclic (val, test) pairs
    "stratified_test_size": 0.2,
    "stratified_val_size": 0.2,

    # Train-Only Augmentation (5 versions per sample: original + 4 transforms)
    "augment_train": True,
    "gaussian_noise_std": 0.05,
    "time_warp_sigma": 0.15,
    "mag_warp_sigma": 0.15,
    "smoothing_window": 5,
    "hdf5_write_batch_size": 256,

    # Standardization (applied after augmentation)
    "standardization_mode": "per_sample",  # 'per_sample' or 'per_sample_per_channel'

    # Lightweight DANN Architecture & Regularization
    "feat_channels_1": 64,
    "feat_channels_2": 128,
    "hidden_dim": 128,
    "feature_dropout": 0.3,
    "classifier_dropout": 0.3,
    "discriminator_dropout": 0.3,
    "weight_decay": 1e-4,
    "grad_clip_norm": 1.0,

    # Learning Rates
    "lr_feature_extractor": 2e-4,
    "lr_gesture_classifier": 2e-4,
    "lr_domain_discriminator": 2e-4,

    # Loss Multipliers & GRL Warm-Up
    "lambda_ccsi": 0.2,
    "lambda_domain": 0.2,
    "grl_max_lambda": 0.5,
    "grl_warmup_epochs": 15,

    # Optional Focal Loss
    "use_focal_loss": False,
    "focal_gamma": 2.0,

    # Training, Early Stopping & Checkpointing
    "epochs": 60,
    "batch_size": 64,
    "stop_on_single_val_loss_increase": True,
    "save_all_epoch_checkpoints": True,
    "reference_plot_fold": 0,
    "tsne_max_samples": 3000,
    "tsne_perplexity": 30.0,
    "seed": 42,
}


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_gpu() -> torch.device:
    """Print CUDA device diagnostics and return the active execution device."""
    print("=" * 70)
    print("CHECKING GPU AVAILABILITY")
    print("=" * 70)

    if torch.cuda.is_available():
        device_idx = 0
        props = torch.cuda.get_device_properties(device_idx)
        memory_gb = props.total_memory / 1e9
        print("GPU is available and ready.")
        print(f"  Device Name : {torch.cuda.get_device_name(device_idx)}")
        print(f"  VRAM        : {memory_gb:.2f} GB")
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  Device Count: {torch.cuda.device_count()}")
        device = torch.device("cuda")
    else:
        print("WARNING: GPU is not available; falling back to CPU.")
        device = torch.device("cpu")

    print("=" * 70 + "\n")
    return device