#!/usr/bin/env python3
"""Run closed-loop retrieval from a saved checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from artifacts import load_checkpoint
from inference import closed_loop_run
from train import resolve_device


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop LSTM retrieval")
    parser.add_argument("checkpoint", help="Path to checkpoint_best.pt or checkpoint_last.pt")
    parser.add_argument("--attractor-i", type=int, default=0, help="0-based reference trajectory index for warming")
    parser.add_argument("--warm-len", type=int, default=50)
    parser.add_argument("--start", type=int, default=0, help="0-based start within saved reference trajectory")
    parser.add_argument("--n-steps", type=int, default=300)
    parser.add_argument("--init-noise", type=float, default=0.0, help="Gaussian perturbation of zero initial (h,c)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--output", default=None, help="Optional .npz output path")
    parser.add_argument("--output-dir", default=None, help="Directory for rollout npz and figures")
    parser.add_argument("--all-attractors", action="store_true", help="Run retrieval for every saved reference attractor")
    args = parser.parse_args(argv)
    if args.n_steps < 1 or args.warm_len < 0 or args.start < 0 or args.init_noise < 0:
        parser.error('n-steps must be positive; warm-len/start/init-noise must be nonnegative')
    return args


def plot_dim_timeseries(path: Path, trajectory: np.ndarray, target: np.ndarray | None) -> None:
    dim = trajectory.shape[1]
    fig, axes = plt.subplots(dim, 1, figsize=(8, 2.6 * dim), sharex=True, squeeze=False)
    target_len = 0 if target is None else min(len(target), len(trajectory))
    for d in range(dim):
        ax = axes[d, 0]
        if target_len > 0:
            ax.plot(np.arange(target_len), target[:target_len, d], color="black", lw=1.2, label="target")
            if target_len < len(trajectory):
                ax.axvline(target_len - 1, color="0.5", lw=0.8, ls=":", label="target ends" if d == 0 else None)
        ax.plot(trajectory[:, d], color="tab:red", lw=1.0, ls="--", label="closed loop")
        ax.set_ylabel(f"dim {d + 1}")
        ax.grid(alpha=0.3)
        if d == 0:
            ax.legend()
    axes[-1, 0].set_xlabel("closed-loop step")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_3d_rollout(path: Path, trajectory: np.ndarray, target: np.ndarray | None) -> None:
    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_axes([0.06, 0.12, 0.72, 0.78], projection="3d")
    target_len = 0 if target is None else min(len(target), len(trajectory))
    if target_len > 0:
        ax.plot(target[:target_len, 0], target[:target_len, 1], target[:target_len, 2], color="black", lw=1.0, label="target")
    ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="tab:red", lw=1.0, ls="--", label="closed loop")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.set_zlabel("dim 3")
    ax.legend()
    # Explicit margins keep the projected z label inside the fixed canvas.
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_phase_error(path: Path, trajectory: np.ndarray, target: np.ndarray | None) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 3.0))
    target_len = 0 if target is None else min(len(target), len(trajectory))
    if target_len == 0:
        norm = np.linalg.norm(trajectory - trajectory[0], axis=1)
        ax.plot(norm, color="tab:blue")
        ax.set_ylabel("distance from first point")
    else:
        target_prefix = target[:target_len]
        trajectory_prefix = trajectory[:target_len]
        std = np.maximum(target_prefix.std(axis=0), 1e-12)
        error_t = np.sqrt(np.mean(((trajectory_prefix - target_prefix) / std) ** 2, axis=1))
        ax.plot(np.arange(target_len), error_t, color="tab:blue")
        if target_len < len(trajectory):
            ax.axvline(target_len - 1, color="0.5", lw=0.8, ls=":", label="target ends")
            ax.legend()
        ax.set_ylabel("NRMSE(t)")
    ax.set_xlabel("closed-loop step")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_warming_and_target(
    refs: np.ndarray | None,
    normalization: dict,
    attractor_i: int,
    start: int,
    warm_len: int,
    n_steps: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    warming = None
    target = None
    if warm_len > 0 and refs is not None:
        if not 0 <= attractor_i < len(refs):
            raise ValueError('attractor-i is outside saved reference trajectories')
        if start + warm_len > refs.shape[1]:
            raise ValueError('Requested warming cue exceeds saved reference length')
        raw = refs[attractor_i, start : start + warm_len]
        mean = np.asarray(normalization["mean"])
        std = np.asarray(normalization["std"])
        warming = (raw - mean) / std
        target_start = start + warm_len
        target_stop = min(target_start + n_steps, refs.shape[1])
        if target_stop > target_start:
            target = refs[attractor_i, target_start:target_stop]
    return warming, target


def save_rollout_outputs(
    output_path: Path | None,
    output_dir: Path | None,
    out: dict,
    target: np.ndarray | None,
) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_path or (output_dir / "closed_loop_rollout.npz")
        plot_dim_timeseries(output_dir / "validation_dim_timeseries.png", out["trajectory"], target)
        plot_3d_rollout(output_dir / "validation_3d_rollouts.png", out["trajectory"], target)
        plot_phase_error(output_dir / "validation_phase_overlay.png", out["trajectory"], target)
        print(f"figures saved to {output_dir}")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            trajectory=out["trajectory"],
            trajectory_normalized=out["trajectory_normalized"],
            warming_cue=out["warming_cue"],
            target=np.asarray([]) if target is None else target,
            final_h=out["final_hc"][0].numpy(),
            final_c=out["final_hc"][1].numpy(),
        )
        print(f"saved {output_path}")


def run_one_attractor(
    model,
    refs: np.ndarray | None,
    normalization: dict,
    args: argparse.Namespace,
    device: torch.device,
    attractor_i: int,
    output_dir: Path | None,
    output_path: Path | None = None,
) -> None:
    warming, target = build_warming_and_target(
        refs,
        normalization,
        attractor_i,
        args.start,
        args.warm_len,
        args.n_steps,
    )
    init_hc = None
    if args.init_noise > 0:
        init_hc = model.init_hidden(batch_size=1, device=device)
        init_hc = tuple(state + args.init_noise * torch.randn_like(state) for state in init_hc)

    out = closed_loop_run(
        model=model,
        init_hc=init_hc,
        warming_cue=warming,
        n_steps=args.n_steps,
        normalization=normalization,
        device=device,
    )
    print(f"attractor_i={attractor_i} | trajectory shape={out['trajectory'].shape}")
    print(f"first point={out['trajectory'][0]}")
    print(f"last point={out['trajectory'][-1]}")
    print(f"std per dim={out['trajectory'].std(axis=0)}")
    save_rollout_outputs(output_path, output_dir, out, target)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model = ckpt["model"].to(device)
    normalization = ckpt["normalization"]
    refs = ckpt["reference_trajectories"]

    if args.all_attractors:
        if refs is None:
            raise ValueError("--all-attractors requires reference_trajectories in the checkpoint")
        if args.output is not None:
            raise ValueError("--output is only for single-attractor mode; use --output-dir with --all-attractors")
        base_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).resolve().parent / "closed_loop_all"
        base_dir.mkdir(parents=True, exist_ok=True)
        for attractor_i in range(refs.shape[0]):
            prefix = f"attractor_{attractor_i:02d}"
            run_one_attractor(
                model,
                refs,
                normalization,
                args,
                device,
                attractor_i,
                None,
                base_dir / f"{prefix}_closed_loop_rollout.npz",
            )
            warming, target = build_warming_and_target(
                refs,
                normalization,
                attractor_i,
                args.start,
                args.warm_len,
                args.n_steps,
            )
            with np.load(base_dir / f"{prefix}_closed_loop_rollout.npz") as rollout:
                trajectory = rollout["trajectory"]
            plot_dim_timeseries(base_dir / f"{prefix}_validation_dim_timeseries.png", trajectory, target)
            plot_3d_rollout(base_dir / f"{prefix}_validation_3d_rollouts.png", trajectory, target)
            plot_phase_error(base_dir / f"{prefix}_validation_phase_overlay.png", trajectory, target)
        print(f"all-attractor outputs saved under {base_dir}")
        return

    run_one_attractor(
        model,
        refs,
        normalization,
        args,
        device,
        args.attractor_i,
        Path(args.output_dir) if args.output_dir else None,
        Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
