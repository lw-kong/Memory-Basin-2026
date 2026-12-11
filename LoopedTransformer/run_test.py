"""Clean standard/long diagnostics for v7; never reselect checkpoints."""
import argparse
import hashlib
from pathlib import Path
import traceback
import numpy as np
import torch
from model import make_model
from data import P6aData
from protocol import evaluate
from runtime import Progress, environment, resolve_device, setup, snapshot, timestamp, write_csv, write_json


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_checkpoint(checkpoint, directory, *, device, steps=None, phase_count=None, plots=True, progress=None,
                    log_seconds=10, long_diagnostic=False):
    checkpoint, directory = Path(checkpoint).resolve(), Path(directory).resolve()
    payload = load_checkpoint(checkpoint)
    if payload.get("format_version") != 7 or payload.get("dataset") != "P6a" or payload.get("architecture") != "fixed_window_shared_block":
        raise ValueError("A v7 P6a checkpoint is required; other dataset/version checkpoints are not compatible")
    config = dict(payload["config"])
    steps = config["test_steps"] if steps is None else steps
    phase_count = config["test_phases"] if phase_count is None else phase_count
    if min(steps, phase_count) < 1 or phase_count > 100:
        raise ValueError("steps must be positive and phases must be 1..100")
    data = P6aData(payload["data_cycles"], payload["data_source_ids"])
    directory.mkdir(parents=True, exist_ok=False)
    own_progress = progress is None
    progress = progress or Progress(directory, log_seconds)
    try:
        write_json(directory / "environment.json", environment(device))
        write_json(directory / "model_config.json", config)
        write_json(directory / "data_source.json", payload["data_source"])
        if own_progress:
            snapshot(directory)
        model = make_model(config).to(device)
        model.load_state_dict(payload["model_state"])
        summary, rows, arrays = evaluate(model, config, data, split="test", steps=steps, phase_count=phase_count,
                                        device=device, progress=progress, include_tf=not long_diagnostic)
        summary.update(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       checkpoint_step=payload["step"], device=device)
        if long_diagnostic:
            from diagnostics import cycle_diagnostics
            cycle_rows, cycle_summary = cycle_diagnostics(arrays, data, config["short_threshold"], progress)
            write_csv(directory / "per_cycle.csv", cycle_rows)
            summary["long_diagnostic"] = cycle_summary
        progress.phase("saving_test", 1)
        write_json(directory / "summary.json", summary)
        write_csv(directory / "per_memory_phase.csv", rows)
        np.savez_compressed(directory / "rollouts.npz", **arrays)
        progress.advance(1)
        if plots:
            from plot_results import plot_test
            progress.phase("test_plots", len(config["memories"]))
            plot_test(directory, progress=progress)
        if own_progress:
            progress.phase("completed", steps, steps)
            progress.status("completed", stage="test", steps=steps)
        progress.log(f"test saved={directory} score={summary['score_worst_memory_mean_nrmse']}", True)
        return summary
    except BaseException as error:
        if own_progress:
            progress.status("failed", error=repr(error))
            (directory / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        if own_progress:
            progress.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--phases", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--log-seconds", type=float, default=10)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--long-diagnostic", action="store_true")
    a = p.parse_args()
    if a.threads < 1 or not np.isfinite(a.log_seconds) or a.log_seconds <= 0:
        p.error("threads and log-seconds must be positive")
    device = resolve_device(a.device)
    setup(0, device, a.threads)
    directory = a.output_dir or a.checkpoint.resolve().parent / f"retest_{timestamp()}"
    test_checkpoint(a.checkpoint, directory, device=device, steps=a.steps, phase_count=a.phases,
                    plots=not a.no_plots, log_seconds=a.log_seconds, long_diagnostic=a.long_diagnostic)


if __name__ == "__main__":
    main()
