"""Train-only fivefold EMG signal augmentation and chunked HDF5 writer."""

from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d


class EMGAugmentor:
    """Generate five variants per sample: original, noise, time warp, mag warp, smooth."""

    def __init__(
        self,
        noise_std: float = 0.05,
        time_warp_sigma: float = 0.15,
        mag_warp_sigma: float = 0.15,
        smoothing_window: int = 5,
        seed: int = 42,
    ) -> None:
        self.noise_std = noise_std
        self.time_warp_sigma = time_warp_sigma
        self.mag_warp_sigma = mag_warp_sigma
        self.smoothing_window = smoothing_window
        self.rng = np.random.default_rng(seed)

    def add_gaussian_noise(self, x: np.ndarray) -> np.ndarray:
        scale = float(np.std(x)) + 1e-8
        noise = self.rng.normal(0.0, self.noise_std * scale, size=x.shape)
        return (x + noise).astype(np.float32)

    def time_warp(self, x: np.ndarray) -> np.ndarray:
        n_channels, n_timesteps = x.shape
        num_knots = 4
        knots = np.linspace(0, n_timesteps - 1, num_knots)

        offset_scale = self.time_warp_sigma * (n_timesteps / 10.0)
        offsets = self.rng.normal(0.0, offset_scale, size=num_knots)
        warped_knots = np.clip(knots + offsets, 0, n_timesteps - 1)
        warped_knots = np.maximum.accumulate(warped_knots)

        spline = CubicSpline(knots, warped_knots)
        sample_grid = np.arange(n_timesteps, dtype=np.float64)
        warped_grid = np.clip(spline(sample_grid), 0, n_timesteps - 1)

        out = np.empty_like(x, dtype=np.float32)
        for ch in range(n_channels):
            out[ch] = np.interp(sample_grid, warped_grid, x[ch])
        return out

    def magnitude_warp(self, x: np.ndarray) -> np.ndarray:
        n_channels, n_timesteps = x.shape
        num_knots = 4
        knots = np.linspace(0, n_timesteps - 1, num_knots)
        sample_grid = np.arange(n_timesteps, dtype=np.float64)

        out = np.empty_like(x, dtype=np.float32)
        for ch in range(n_channels):
            mult_knots = 1.0 + self.rng.normal(0.0, self.mag_warp_sigma, size=num_knots)
            curve = CubicSpline(knots, mult_knots)(sample_grid)
            out[ch] = x[ch] * curve
        return out.astype(np.float32)

    def smooth(self, x: np.ndarray) -> np.ndarray:
        win = max(int(self.smoothing_window), 1)
        if win == 1:
            return x.astype(np.float32).copy()
        smoothed = uniform_filter1d(x.astype(np.float32), size=win, axis=-1, mode="nearest")
        return smoothed.astype(np.float32)

    def augment_sample_fivefold(self, x: np.ndarray) -> list[np.ndarray]:
        """Return [original, gaussian_noise, time_warp, magnitude_warp, smooth]."""
        orig = x.astype(np.float32).copy()
        return [
            orig,
            self.add_gaussian_noise(orig),
            self.time_warp(orig),
            self.magnitude_warp(orig),
            self.smooth(orig),
        ]


def write_fold_hdf5_to_drive(
    hdf5_path: Path,
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    augmentor: EMGAugmentor | None = None,
    batch_size: int = 256,
) -> Path:
    """Write arrays to HDF5 in chunks, applying fivefold augmentation only when given."""
    hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples, n_channels, n_timesteps = X.shape
    multiplier = 5 if augmentor is not None else 1
    chunk_rows = min(max(batch_size * multiplier, 64), 1024)

    with h5py.File(hdf5_path, "w") as f:
        ds_X = f.create_dataset(
            "X",
            shape=(0, n_channels, n_timesteps),
            maxshape=(None, n_channels, n_timesteps),
            chunks=(chunk_rows, n_channels, n_timesteps),
            dtype="float32",
        )
        ds_y = f.create_dataset(
            "y",
            shape=(0,),
            maxshape=(None,),
            chunks=(chunk_rows,),
            dtype="int64",
        )
        ds_s = f.create_dataset(
            "subjects",
            shape=(0,),
            maxshape=(None,),
            chunks=(chunk_rows,),
            dtype="int64",
        )

        written = 0
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            Xb = X[start:end]
            yb = y[start:end]
            sb = subjects[start:end]

            if augmentor is None:
                out_X = np.asarray(Xb, dtype=np.float32)
                out_y = np.asarray(yb, dtype=np.int64)
                out_s = np.asarray(sb, dtype=np.int64)
            else:
                buf_X = []
                buf_y = []
                buf_s = []
                for i in range(len(yb)):
                    versions = augmentor.augment_sample_fivefold(Xb[i])
                    buf_X.extend(versions)
                    buf_y.extend([int(yb[i])] * len(versions))
                    buf_s.extend([int(sb[i])] * len(versions))
                out_X = np.asarray(buf_X, dtype=np.float32)
                out_y = np.asarray(buf_y, dtype=np.int64)
                out_s = np.asarray(buf_s, dtype=np.int64)

            new_total = written + len(out_y)
            ds_X.resize(new_total, axis=0)
            ds_y.resize(new_total, axis=0)
            ds_s.resize(new_total, axis=0)

            ds_X[written:new_total] = out_X
            ds_y[written:new_total] = out_y
            ds_s[written:new_total] = out_s
            written = new_total

    return hdf5_path