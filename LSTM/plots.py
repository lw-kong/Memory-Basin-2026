"""Automatic figures for closed-loop validation runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from attractor_data import denormalize
from config import TrainConfig


def _title(config: TrainConfig) -> str:
    return (
        f"{config.preset} | h={config.hidden_size}, L={config.num_layers}, "
        f"warm={config.warm_steps}, rollout={config.val_steps}, repeats={config.val_repeats}, seed={config.seed}"
    )


def _plotted_repeats(validation: dict, max_repeats: int = 2) -> list[dict]:
    """Return only the first repeats for each attractor to keep figures readable."""
    keep = []
    for item in validation["per_attractor"]:
        if item.get("repeat_id", 0) < max_repeats:
            keep.append(item)
    return keep


def _item_label(item: dict) -> str:
    return f"{item['attractor_id']} r{item.get('repeat_id', 0)} start={item.get('start_index', '')}"


def plot_loss_curves(history: list[dict], out: Path) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(epochs, [row["train_tf_loss"] for row in history], label="train_tf_loss")
    axes[0].plot(epochs, [row["train_rollout_loss"] for row in history], label="train_rollout_loss")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, [row["val_tf_nrmse"] for row in history], label="val_tf_nrmse")
    axes[1].plot(epochs, [row["val_cl_nrmse_mean"] for row in history], label="val_cl_nrmse_mean")
    axes[1].plot(epochs, [row["val_cl_nrmse_max"] for row in history], label="val_cl_nrmse_max")
    axes[1].set_xlabel("epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_validation_timeseries(validation: dict, normalization: dict, config: TrainConfig, out: Path) -> None:
    per = _plotted_repeats(validation)
    fig, axes = plt.subplots(len(per), config.dim, figsize=(4.2 * config.dim, 2.5 * len(per)), squeeze=False)
    for i, item in enumerate(per):
        target = denormalize(item["target"], normalization)
        pred = denormalize(item["predict"], normalization)
        for d in range(config.dim):
            ax = axes[i, d]
            ax.plot(target[:, d], color="black", lw=1.2, label="target")
            ax.plot(pred[:, d], color="tab:red", lw=1.0, ls="--", label="closed loop")
            ax.set_title(f"{_item_label(item)} dim {d + 1} | NRMSE={item['cl_nrmse_raw']:.3g}")
            ax.grid(alpha=0.3)
            if i == 0 and d == 0:
                ax.legend()
    fig.suptitle(_title(config), y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_3d_rollouts(validation: dict, normalization: dict, config: TrainConfig, out: Path) -> None:
    per = _plotted_repeats(validation)
    fig = plt.figure(figsize=(4.5 * len(per), 4.0))
    for i, item in enumerate(per):
        ax = fig.add_subplot(1, len(per), i + 1, projection="3d")
        target = denormalize(item["target"], normalization)
        pred = denormalize(item["predict"], normalization)
        ax.plot(target[:, 0], target[:, 1], target[:, 2], color="black", lw=1.0, label="target")
        ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], color="tab:red", lw=1.0, ls="--", label="closed loop")
        ax.set_title(_item_label(item))
        if i == 0:
            ax.legend()
    fig.suptitle(_title(config), y=0.98)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_phase_error(validation: dict, config: TrainConfig, out: Path) -> None:
    per = _plotted_repeats(validation)
    fig, axes = plt.subplots(len(per), 1, figsize=(7, 2.4 * len(per)), squeeze=False)
    for i, item in enumerate(per):
        ax = axes[i, 0]
        ax.plot(item["error_t"], color="tab:blue")
        if item["diverged"]:
            bad = np.flatnonzero(item["error_t"] > config.divergence_threshold)
            if bad.size:
                ax.axvline(int(bad[0]), color="tab:red", ls="--", label="first divergence")
        ax.set_title(
            f"{_item_label(item)} | final error={item['error_t'][-1]:.3g} | "
            f"diverged={item['diverged']}"
        )
        ax.set_ylabel("NRMSE(t)")
        ax.grid(alpha=0.3)
        if i == len(per) - 1:
            ax.set_xlabel("closed-loop step")
    fig.suptitle(_title(config), y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_all_figures(run_dir: Path, result: dict) -> None:
    fig_dir = run_dir / "figures"
    config = result["config"]
    normalization = result["bundle"]["normalization"]
    validation = result["validation"]
    plot_loss_curves(result["history"], fig_dir / "loss_curves.png")
    plot_validation_timeseries(validation, normalization, config, fig_dir / "validation_dim_timeseries.png")
    plot_3d_rollouts(validation, normalization, config, fig_dir / "validation_3d_rollouts.png")
    plot_phase_error(validation, config, fig_dir / "validation_phase_overlay.png")
