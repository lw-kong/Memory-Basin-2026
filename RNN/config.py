"""Configuration for vanilla RNN multi-attractor memory experiments."""

from __future__ import annotations

import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


ATTRACTOR_MENU = ("lorenz", "rossler", "limit_cycle", "thomas", "halvorsen", "aizawa")
SYNTHETIC_PRESETS = {
    "K3": ["lorenz", "rossler", "limit_cycle"],
    "K4": ["lorenz", "rossler", "limit_cycle", "thomas"],
    "K5": ["lorenz", "rossler", "limit_cycle", "thomas", "halvorsen"],
    "K6": ["lorenz", "rossler", "limit_cycle", "thomas", "halvorsen", "aizawa"],
}
MAT_PRESETS = {
    "MAT_P4a": {
        "data_source": "mat",
        "data_path": None,
        "mat_indices": [1, 3, 5, 6],
        "attractor_ids": [],
    },
    "MAT_P6a": {
        "data_source": "mat",
        "data_path": None,
        "mat_indices": [1, 2, 3, 4, 5, 6],
        "attractor_ids": [],
    },
    "MAT_P10a": {
        "data_source": "mat",
        "data_path": None,
        "mat_indices": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "attractor_ids": [],
    },
    "MAT_P15a": {
        "data_source": "mat",
        "data_path": None,
        "mat_indices": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        "attractor_ids": [],
    },
}
PRESETS = {**SYNTHETIC_PRESETS, **MAT_PRESETS}

DEFAULT_DATA_PATHS = [
    Path(r"D:\Research\Reservoir\Basin2026\Tool_data\s0_1000_t2e4_0.mat"),
    Path(r"D:\Research\Reservoir\MultiMemory_InitHideenState\Wave-3-2022.5\Data_more\rand_smooth\s0_1000_t2e4_0.mat"),
]


def resolve_seed(seed: int | None) -> int:
    """Return an explicit seed, or a shuffled seed when omitted."""
    if seed is not None:
        return int(seed)
    return int(secrets.randbits(31) ^ (time.time_ns() & ((1 << 31) - 1)))


@dataclass
class TrainConfig:
    """Self-contained configuration for one training run."""

    dim: int = 3
    attractor_ids: list[str] = field(default_factory=lambda: list(SYNTHETIC_PRESETS["K3"]))
    preset: str = "K3"
    data_source: str = "synthetic"  # "synthetic" or "mat"
    data_path: str | None = None
    mat_indices: list[int] | None = None  # 1-based indices into data_all when data_source="mat"
    dt: float = 0.02

    data_offset: int = 1000
    train_steps: int = 6000
    val_steps: int = 300
    warm_steps: int = 50
    val_repeats: int = 1
    reference_steps: int = 1000

    hidden_size: int = 256
    num_layers: int = 1
    readout_hidden: int | None = None
    leak_rate: float = 1.0  # rho; 1.0 = standard RNN, (0,1) = leaky integration
    # Fraction of recurrent weight_hh entries set to 0 after dense init (0=dense).
    # Does not sparsify weight_ih or readout. Under frozen weight_hh, zeros stay zero.
    rnn_weight_sparsity: float = 0.0
    # If set, rescale each weight_hh to this spectral radius after (optional) sparsify.
    # If None and sparsity>0, restore each layer's pre-sparsity spectral radius.
    recurrent_init_spectral_radius: float | None = None
    recurrent_update_rank: int | None = None  # None=full training, 0=frozen, >0=low-rank update
    recurrent_update_alpha: float | None = None  # defaults to rank when rank > 0
    train_input_weight: bool = True  # train layer-0 input-to-hidden weight_ih
    inter_layer_update_rank: int | None = None  # None=full, 0=frozen, >0=low-rank weight_ih
    inter_layer_update_alpha: float | None = None  # defaults to inter-layer rank
    train_recurrent_bias: bool = True  # train all RNNCell bias_ih and bias_hh parameters
    train_recurrent_bias_scales: bool = False  # one gain per frozen bias_ih/bias_hh
    train_input_weight_scale: bool = False  # exp(log_scale) for frozen layer-0 weight_ih
    train_recurrent_weight_scales: bool = False  # one gain per frozen weight_hh
    train_inter_layer_weight_scales: bool = False  # one gain per frozen stacked weight_ih

    bptt_len: int = 16
    batch_size: int = 64
    chunk_stride: int = 4
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    training_noise: float = 0.0
    rollout_loss_steps: int = 1
    rollout_loss_weight: float = 0.2
    lr_decay: float = 0.97
    patience: int = 12

    divergence_threshold: float = 25.0
    seed: int | None = None
    device: str = "cuda"
    runs_dir: str = str(Path(__file__).resolve().parent / "runs")
    run_name: str | None = None
    code_version: str | None = None

    @property
    def num_attractors(self) -> int:
        return len(self.attractor_ids if self.data_source == "synthetic" else (self.mat_indices or []))

    @property
    def total_steps(self) -> int:
        return self.data_offset + self.train_steps + self.validation_pool_steps + self.reference_steps + 2

    @property
    def validation_window_steps(self) -> int:
        return self.warm_steps + self.val_steps + 1

    @property
    def validation_pool_steps(self) -> int:
        return max(1, self.val_repeats) * self.validation_window_steps


def config_to_dict(config: TrainConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["objective_metric"] = "closed-loop mean per-component NRMSE"
    payload["model_type"] = "vanilla_rnn"
    payload["data_already_normalized"] = True
    return payload


def config_from_dict(payload: dict[str, Any]) -> TrainConfig:
    keys = TrainConfig.__dataclass_fields__.keys()
    return TrainConfig(**{key: payload[key] for key in keys if key in payload})


def preset_defaults(preset: str) -> dict[str, Any]:
    """Return data-related defaults for a named preset."""
    if preset in SYNTHETIC_PRESETS:
        return {
            "data_source": "synthetic",
            "data_path": None,
            "mat_indices": None,
            "attractor_ids": list(SYNTHETIC_PRESETS[preset]),
        }
    if preset in MAT_PRESETS:
        defaults = dict(MAT_PRESETS[preset])
        defaults["mat_indices"] = list(defaults["mat_indices"])
        defaults["attractor_ids"] = list(defaults["attractor_ids"])
        return defaults
    raise KeyError(f"Unknown preset: {preset}")
