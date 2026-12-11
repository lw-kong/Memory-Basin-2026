"""Local best/last checkpoint diagnosis; no training and no basin scan.

Uses saved references, writes to a new directory, and preserves all inputs.
Example: python diagnose_pilot.py --runs runs/v0_P1_full_s1201 --output diagnostics/example
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from artifacts import load_checkpoint
from classification import best_periodic_match
from inference import closed_loop_run
from run_closed_loop import build_warming_and_target


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starts", nargs="+", type=int, default=[0, 50, 100])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--warm", type=int, default=50)
    parser.add_argument("--period", type=int, default=200)
    args = parser.parse_args()
    if min(args.steps, args.warm, args.period) < 1 or min(args.starts) < 0:
        parser.error("steps, warm and period must be positive; starts nonnegative")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "rollouts").mkdir()
    source = args.output / "source"
    source.mkdir()
    hashes = {}
    for name in ["diagnose_pilot.py", "artifacts.py", "config.py", "model.py", "inference.py",
                 "classification.py", "run_closed_loop.py", "train.py", "attractor_data.py"]:
        path = Path(__file__).parent / name
        shutil.copy2(path, source / name)
        hashes[name] = digest(path)
    protocol = {"device": "cpu", "dtype": "float32", "cpu_threads": 1,
                "starts": args.starts, "warm_steps": args.warm, "rollout_steps": args.steps,
                "period": args.period, "tail_steps": args.period,
                "checkpoint_kinds": ["best", "last"], "initial_state": "zero h and c",
                "phase_score": "mean per-dimension NRMSE, all integer phase shifts, tail window",
                "note": "Exploratory local diagnostic; saved references are not held-out new data.",
                "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                "script_sha256": hashes, "input_sha256": {}}
    run_summaries, rows, trajectories, histories = [], [], {}, {}
    for run in args.runs:
        cfg = read_json(run / "config.json")
        status = read_json(run / "status.json")
        summary = read_json(run / "summary.json")
        params = read_json(run / "parameters.json")
        provenance = read_json(run / "provenance.json")
        history = list(csv.DictReader((run / "metrics.csv").open(encoding="utf-8")))
        histories[run.name] = history
        chunks = len(cfg["mat_indices"]) * (max(0, cfg["train_steps"] - cfg["bptt_len"]) // cfg["chunk_stride"] + 1)
        batches = math.ceil(chunks / cfg["batch_size"])
        run_summaries.append({"run": run.name, "status": status, "summary": summary,
                              "trainable": params["trainable"], "total_parameters": params["total"],
                              "chunks_per_epoch": chunks, "batches_per_epoch": batches,
                              "optimizer_steps": batches * len(history),
                              "first_train_loss": float(history[0]["train_loss"]),
                              "last_train_loss": float(history[-1]["train_loss"]),
                              "last_val_tf_nrmse": float(history[-1]["val_tf_nrmse"]),
                              "last_val_cl_nrmse": float(history[-1]["val_cl_nrmse_mean"]),
                              "core_source_matches": {n: digest(Path(__file__).parent / n) == h
                                for n, h in provenance["code_sha256"].items()
                                if n in ["model.py", "train.py", "inference.py", "artifacts.py", "attractor_data.py", "classification.py"]}})
        protocol["input_sha256"][run.name] = {name: digest(run / name) for name in [
            "config.json", "summary.json", "status.json", "metrics.csv", "parameters.json",
            "provenance.json", "checkpoint_best.pt", "checkpoint_last.pt", "validation_rollouts.npz"]}
        for kind in ["best", "last"]:
            ckpt = load_checkpoint(run / f"checkpoint_{kind}.pt", "cpu")
            refs, norm, model = ckpt["reference_trajectories"], ckpt["normalization"], ckpt["model"]
            for attr_i, ref in enumerate(refs):
                periodic_error = float(np.max(np.abs(ref[args.period:] - ref[:-args.period])))
                if periodic_error > 1e-5:
                    raise ValueError(f"{run.name}: saved reference is not periodic at {args.period}")
                for start in args.starts:
                    warm, target = build_warming_and_target(refs, norm, attr_i, start, args.warm, args.steps)
                    if target is None or len(target) != args.steps:
                        raise ValueError("Diagnosis requires a full aligned target in the saved reference")
                    out = closed_loop_run(model, warming_cue=warm, n_steps=args.steps,
                                          normalization=norm, device=torch.device("cpu"))
                    pred = out["trajectory"]
                    tail = pred[-args.period:]
                    reference = ref[:args.period]
                    score, shift = best_periodic_match(tail, reference)
                    std = reference.std(axis=0)
                    aligned = float(np.mean(np.sqrt(np.mean(((pred-target)/std)**2, axis=0))))
                    row = {"run": run.name, "checkpoint": kind, "attractor_i": attr_i, "start": start,
                           "aligned_nrmse_600": aligned, "phase_min_tail_nrmse": score,
                           "best_tail_shift": shift, "reference_period_max_error": periodic_error,
                           "tail_std_ratio_mean": float(np.mean(tail.std(axis=0)/std)),
                           "tail_step_rms": float(np.sqrt(np.mean(np.diff(tail, axis=0)**2))),
                           "finite": bool(np.isfinite(pred).all())}
                    rows.append(row)
                    key = (run.name, kind, attr_i, start)
                    trajectories[key] = (pred, target)
                    np.savez_compressed(args.output / "rollouts" / f"{run.name}_{kind}_a{attr_i}_start{start}.npz",
                        trajectory=pred, target=target, warming_cue=out["warming_cue"],
                        final_h=out["final_hc"][0].numpy(), final_c=out["final_hc"][1].numpy())
            print(f"{run.name} {kind} finished", flush=True)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps({"runs": run_summaries, "rollouts": rows}, indent=2), encoding="utf-8")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Plot every tested cue; each row is a run and each column an output dimension.
    for start in args.starts:
        for attr_i in sorted({key[2] for key in trajectories}):
            fig, axes = plt.subplots(len(args.runs), 3, figsize=(13.2, 2.5 * len(args.runs)), squeeze=False,
                                     sharex=True, sharey="col")
            for i, run in enumerate(args.runs):
                best, target = trajectories[(run.name, "best", attr_i, start)]
                last, _ = trajectories[(run.name, "last", attr_i, start)]
                for d, ax in enumerate(axes[i]):
                    ax.plot(target[:, d], color="0.15", lw=1, label="target")
                    ax.plot(best[:, d], color="#C44E52", lw=1, label="best checkpoint")
                    ax.plot(last[:, d], color="#4C72B0", lw=1, ls="--", label="last checkpoint")
                    ax.set_title(f"{run.name.removeprefix('v0_P1_')} | dim {d+1}", fontsize=10)
                    ax.grid(alpha=0.15)
                    if d == 0:
                        ax.set_ylabel("output (data units)")
                    if i == len(args.runs)-1:
                        ax.set_xlabel("autonomous step (zero-based)")
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
            fig.suptitle(f"Downloaded P1 checkpoints | cue start={start}, warm={args.warm}, steps={args.steps}", fontsize=13)
            fig.tight_layout(rect=[0, .045, 1, .965])
            fig.savefig(args.output / f"timeseries_a{attr_i}_start{start}.png", dpi=150)
            plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for run in args.runs:
        history = histories[run.name]
        for ax, key in zip(axes, ["val_cl_nrmse_mean", "val_tf_nrmse"]):
            ax.plot([int(h["epoch"]) for h in history], [float(h[key]) for h in history],
                    label=run.name.removeprefix("v0_P1_"), marker=".")
            ax.set_xlabel("training epoch")
            ax.set_ylabel("NRMSE (dimensionless)")
            ax.grid(alpha=.2)
    axes[0].set_title("Closed-loop validation | 400 steps x 4 cues")
    axes[1].set_title("Teacher-forced validation | recorded metric")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, .1, 1, 1])
    fig.savefig(args.output / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved {len(rows)} rollouts and figures to {args.output}", flush=True)


if __name__ == "__main__":
    main()
