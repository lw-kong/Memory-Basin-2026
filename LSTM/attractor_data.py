"""Attractor generation/loading utilities (data assumed pre-normalized)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.io import loadmat
from torch.utils.data import Dataset
import torch

from config import DEFAULT_DATA_PATHS, TrainConfig


def _rhs(name: str):
    if name == "lorenz":
        return lambda _t, x: [10.0 * (x[1] - x[0]), x[0] * (28.0 - x[2]) - x[1], x[0] * x[1] - 8.0 * x[2] / 3.0]
    if name == "rossler":
        return lambda _t, x: [-x[1] - x[2], x[0] + 0.2 * x[1], 0.2 + x[2] * (x[0] - 5.7)]
    if name == "thomas":
        b = 0.208186
        return lambda _t, x: [np.sin(x[1]) - b * x[0], np.sin(x[2]) - b * x[1], np.sin(x[0]) - b * x[2]]
    if name == "halvorsen":
        a = 1.4
        return lambda _t, x: [-a * x[0] - 4 * x[1] - 4 * x[2] - x[1] ** 2, -a * x[1] - 4 * x[2] - 4 * x[0] - x[2] ** 2, -a * x[2] - 4 * x[0] - 4 * x[1] - x[0] ** 2]
    if name == "aizawa":
        a, b, c, d, e, f = 0.95, 0.7, 0.6, 3.5, 0.25, 0.1
        return lambda _t, x: [(x[2] - b) * x[0] - d * x[1], d * x[0] + (x[2] - b) * x[1], c + a * x[2] - x[2] ** 3 / 3 - (x[0] ** 2 + x[1] ** 2) * (1 + e * x[2]) + f * x[2] * x[0] ** 3]
    raise ValueError(f"Unknown synthetic attractor: {name}")


def _initial_condition(name: str, rng: np.random.Generator) -> np.ndarray:
    base = {
        "lorenz": np.array([1.0, 1.0, 20.0]),
        "rossler": np.array([0.1, 0.0, 0.0]),
        "thomas": np.array([0.1, 0.0, 0.0]),
        "halvorsen": np.array([1.0, 0.0, 0.0]),
        "aizawa": np.array([0.1, 0.0, 0.0]),
        "limit_cycle": np.array([1.0, 0.0, 0.0]),
    }[name]
    return base + 0.01 * rng.standard_normal(3)


def generate_limit_cycle(n_steps: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n_steps, dtype=np.float64) * dt
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    return np.stack([np.cos(t + phase), np.sin(t + phase), 0.5 * np.cos(2.0 * t + phase)], axis=1)


def generate_synthetic_trajectory(name: str, n_steps: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    if name == "limit_cycle":
        return generate_limit_cycle(n_steps, dt, rng)
    t_eval = np.arange(n_steps, dtype=np.float64) * dt
    sol = solve_ivp(
        _rhs(name),
        (float(t_eval[0]), float(t_eval[-1])),
        _initial_condition(name, rng),
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
        method="DOP853",
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed for {name}: {sol.message}")
    return sol.y.T.astype(np.float64)


def resolve_data_path(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Data file not found: {path}")
    for path in DEFAULT_DATA_PATHS:
        if path.exists():
            return path
    searched = "\n  ".join(str(p) for p in DEFAULT_DATA_PATHS)
    raise FileNotFoundError("Could not find data_all .mat. Searched:\n  " + searched)


def load_mat_trajectories(config: TrainConfig) -> tuple[np.ndarray, list[str]]:
    path = resolve_data_path(config.data_path)
    data_all = np.asarray(loadmat(path)["data_all"], dtype=np.float64)
    config.data_path = str(path.resolve())
    if data_all.ndim != 3 or data_all.shape[1] < config.total_steps or data_all.shape[2] < config.dim:
        raise ValueError(f'data_all shape {data_all.shape} is insufficient for config')
    indices = config.mat_indices or list(range(1, min(6, data_all.shape[0]) + 1))
    if len(set(indices)) != len(indices) or any(i < 1 or i > data_all.shape[0] for i in indices):
        raise ValueError('MAT indices must be unique and within data_all')
    trajectories = [data_all[index - 1, : config.total_steps, : config.dim] for index in indices]
    labels = [f"mat_{index}" for index in indices]
    return np.stack(trajectories, axis=0), labels


class ChunkDataset(Dataset):
    """Pooled short next-step chunks across all attractors."""

    def __init__(self, segments: np.ndarray, bptt_len: int, stride: int) -> None:
        self.segments = segments
        self.bptt_len = int(bptt_len)
        self.index: list[tuple[int, int]] = []
        for attractor_i, segment in enumerate(segments):
            max_start = segment.shape[0] - bptt_len - 1
            for start in range(0, max_start + 1, max(1, stride)):
                self.index.append((attractor_i, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        attractor_i, start = self.index[idx]
        chunk = self.segments[attractor_i, start : start + self.bptt_len + 1]
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


def prepare_training_bundle(config: TrainConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    val_repeats = max(1, int(config.val_repeats))
    if config.data_source == "mat":
        raw, labels = load_mat_trajectories(config)
    else:
        labels = list(config.attractor_ids)
        raw = np.stack(
            [generate_synthetic_trajectory(name, config.total_steps, config.dt, rng) for name in labels],
            axis=0,
        )

    start = config.data_offset
    needed = config.train_steps + config.validation_pool_steps + config.reference_steps + 2
    segments = raw[:, start : start + needed, : config.dim].astype(np.float32)
    if not np.isfinite(segments).all():
        raise ValueError('Input data contain NaN or infinity')
    train_segments = segments[:, : config.train_steps + max(config.rollout_loss_steps, 0) + 1]
    window_steps = config.validation_window_steps
    pool_start = config.train_steps
    pool_stop = config.train_steps + config.validation_pool_steps
    max_start = pool_stop - window_steps
    if max_start < pool_start:
        raise ValueError("Validation pool is shorter than one warm+rollout window")

    validation_segments = []
    validation_metadata = []
    for attractor_i, label in enumerate(labels):
        if val_repeats == 1:
            starts = np.asarray([pool_start], dtype=np.int64)
        elif max_start - pool_start + 1 >= val_repeats:
            starts = np.sort(rng.choice(np.arange(pool_start, max_start + 1), size=val_repeats, replace=False))
        else:
            starts = np.sort(rng.integers(pool_start, max_start + 1, size=val_repeats))
        attractor_windows = []
        attractor_meta = []
        for repeat_i, val_start in enumerate(starts):
            val_start = int(val_start)
            attractor_windows.append(segments[attractor_i, val_start : val_start + window_steps])
            attractor_meta.append(
                {
                    "attractor_id": label,
                    "attractor_i": attractor_i,
                    "repeat_id": repeat_i,
                    "start_index": start + val_start,
                    "relative_start": val_start,
                }
            )
        validation_segments.append(attractor_windows)
        validation_metadata.append(attractor_meta)
    validation_segments = np.asarray(validation_segments, dtype=np.float32)
    reference = segments[:, : config.reference_steps]
    dataset = ChunkDataset(train_segments[:, : config.train_steps + 1], config.bptt_len, config.chunk_stride)

    return {
        "segments": segments,
        "train_segments": train_segments,
        "validation_segments": validation_segments,
        "validation_metadata": validation_metadata,
        "reference_trajectories": reference,
        "dataset": dataset,
        "attractor_labels": labels,
        "normalization": {"mean": np.zeros(config.dim), "std": np.ones(config.dim)},
    }


def denormalize(x, normalization):
    """Compatibility interface: new runs retain the original data coordinates."""
    return np.asarray(x) * np.asarray(normalization['std']) + np.asarray(normalization['mean'])
