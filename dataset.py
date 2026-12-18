"""Post-augmentation standardization transforms and lazy HDF5 PyTorch dataset."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PerSampleStandardization:
    """Normalize each window across all channels and timesteps."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean()
        std = x.std()
        return (x - mean) / (std + 1e-8)


class PerSamplePerChannelStandardization:
    """Normalize each EMG channel independently within a window."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return (x - mean) / (std + 1e-8)


def build_standardizer(mode: str):
    """Instantiate the requested post-augmentation standardization transform."""
    normalized = mode.lower()
    if normalized == "per_sample":
        return PerSampleStandardization()
    if normalized in ("per_sample_per_channel", "per_channel_per_sample"):
        return PerSamplePerChannelStandardization()
    raise ValueError(f"Unknown standardization_mode: {mode}")


class HDF5EMGDataset(Dataset):
    """Lazy HDF5 reader applying standardization per window on access."""

    def __init__(
        self,
        hdf5_path: Path,
        transform=None,
        subject_to_idx: dict[int, int] | None = None,
        allow_unseen_subjects: bool = False,
    ) -> None:
        self.hdf5_path = Path(hdf5_path)
        self.transform = transform
        self.subject_to_idx = subject_to_idx
        self.allow_unseen_subjects = allow_unseen_subjects

        with h5py.File(self.hdf5_path, "r") as f:
            self.length = int(f["y"].shape[0])
            self.raw_y = f["y"][:]
            self.raw_subjects = f["subjects"][:]

        if self.subject_to_idx is not None:
            fallback = -1 if self.allow_unseen_subjects else None
            mapped = []
            for s in self.raw_subjects:
                key = int(s)
                if key in self.subject_to_idx:
                    mapped.append(self.subject_to_idx[key])
                elif fallback is not None:
                    mapped.append(fallback)
                else:
                    raise KeyError(f"Unseen subject ID {key} in dataset {self.hdf5_path}")
            self.mapped_subjects = np.asarray(mapped, dtype=np.int64)
        else:
            self.mapped_subjects = self.raw_subjects.astype(np.int64)

        self._h5_file = None
        self._X_ds = None

    def _ensure_open(self) -> None:
        if self._h5_file is None:
            self._h5_file = h5py.File(self.hdf5_path, "r")
            self._X_ds = self._h5_file["X"]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        self._ensure_open()
        raw_window = np.asarray(self._X_ds[idx], dtype=np.float32)
        x = torch.from_numpy(raw_window)

        if self.transform is not None:
            x = self.transform(x)

        y = torch.tensor(int(self.raw_y[idx]), dtype=torch.long)
        subj_mapped = torch.tensor(int(self.mapped_subjects[idx]), dtype=torch.long)
        subj_raw = torch.tensor(int(self.raw_subjects[idx]), dtype=torch.long)
        return x, y, subj_mapped, subj_raw

    def close(self) -> None:
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
            self._X_ds = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass