"""Frozen v7 center qualification and the numerical path shared with later grids."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from classification import classify
from model import make_model, shift_append
from runtime import HERE, environment, write_json


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_directions():
    with np.load(HERE / "directions.npz", allow_pickle=False) as a:
        directions = a["directions"].copy()
    if directions.shape != (2, 192) or not np.allclose(directions @ directions.T, np.eye(2), atol=1e-10, rtol=0):
        raise ValueError("Invalid frozen directions")
    return directions


def grid_xy(config):
    axis = np.linspace(-config["basin_span"], config["basin_span"], config["basin_grid"])
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    return np.column_stack((xx.ravel(), yy.ravel()))


def initial_block(center, directions, xy):
    return (center.reshape(1, -1).astype(np.float64) + xy @ directions).reshape(-1, 64, 3).astype(np.float32)


@torch.inference_mode()
def evolve(model, initial, steps, device, progress=None):
    # No extra cue or warmup; y[0] = f(Wc), not the old last input.
    window = torch.as_tensor(initial, dtype=torch.float32, device=device).clone()
    finite = torch.isfinite(window).flatten(1).all(1)
    window[~finite] = 0
    output = torch.empty((len(window), steps, 3), dtype=torch.float32, device=device)
    for step in range(steps):
        prediction = model(window)
        finite &= torch.isfinite(prediction).all(1)
        output[:, step] = prediction
        window = shift_append(window, prediction)
        window[~finite] = 0
        if progress:
            progress.advance(step+1)
    return output.cpu().numpy(), finite.cpu().numpy(), window.cpu().numpy()


def qualify_trace(generation, output, finite, references, target, config):
    period, skip = references.shape[1], config["basin_skip"]
    threshold = config["short_threshold"]
    nearby = classify(generation[None, -period:], references, threshold=threshold)
    main = classify(output[None, skip:], references, finite=[finite], threshold=threshold)
    phase = int(main["phases"][0, target-1])
    scale = references[target-1].std(axis=0)
    # main phase is at output[skip]; extend that exact phase backwards.
    indexes = (phase + np.arange(len(output)) - skip) % period
    reference = references[target-1, indexes]
    errors = np.sqrt(np.mean(((output.astype(float)-reference)/scale).reshape(-1, period, 3)**2, axis=(1,2)))
    independent = classify(output.reshape(-1, period, 3), references, threshold=threshold)
    passed_nearby = int(nearby["labels"][0]) == target
    passed_main = int(main["labels"][0]) == target
    passed_cycles = bool(finite and np.isfinite(errors).all() and (errors < threshold).all())
    reasons = []
    if not passed_nearby: reasons.append("generation_last_period_not_unique_target")
    if not finite: reasons.append("nonfinite")
    if not passed_main: reasons.append("zero_full_or_tail_or_unique_target_failed")
    if not passed_cycles: reasons.append("fixed_phase_cycle_hold_failed")
    return dict(target=target, qualified=bool(passed_nearby and passed_main and passed_cycles), reasons=reasons,
        nearby_label=int(nearby["labels"][0]), nearby_best_memory=int(nearby["best_memory"][0]),
        nearby_scores=nearby["scores"][0].tolist(), nearby_phases=nearby["phases"][0].tolist(),
        zero_label=int(main["labels"][0]), zero_best_memory=int(main["best_memory"][0]),
        zero_reason=int(main["reason"][0]), zero_scores=main["scores"][0].tolist(),
        zero_tail_scores=main["tail_scores"][0].tolist(), zero_phases=main["phases"][0].tolist(),
        fixed_phase_cycle_errors=errors.tolist(), independently_fitted_target_phases=independent["phases"][:,target-1].tolist(),
        independently_fitted_target_scores=independent["scores"][:,target-1].tolist(),
        candidates_below_threshold=(1 + np.flatnonzero((main["scores"][0] < threshold) & (main["tail_scores"][0] < threshold))).tolist())


def qualified_grid_batches(center, directions, config, qualification):
    """The only grid entry in this package; no override for a failed center."""
    if not qualification["qualified"] or qualification["center_sha256"] != array_hash(center):
        raise ValueError("Center is unqualified or has changed; grid blocked")
    xy = grid_xy(config)
    for start in range(0, len(xy), config["basin_batch_size"]):
        stop = min(start + config["basin_batch_size"], len(xy))
        yield np.arange(start, stop), initial_block(center, directions, xy[start:stop])


def check_centers(checkpoint, directory, device, progress, targets=None):
    from run_test import load_checkpoint
    payload = load_checkpoint(checkpoint)
    if payload.get("format_version") != 7:
        raise ValueError("v7 checkpoint required")
    config, refs = payload["config"], np.asarray(payload["data_cycles"], dtype=np.float64)
    model = make_model(config).to(device).eval().requires_grad_(False)
    model.load_state_dict(payload["model_state"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    directions, xy = load_directions(), grid_xy(config)
    zero = int(np.flatnonzero((xy == 0).all(1))[0])
    start = zero // config["basin_batch_size"] * config["basin_batch_size"]
    block_xy = xy[start:start+config["basin_batch_size"]]
    row = zero-start
    cue = refs[:, :64].astype(np.float32)
    progress.phase("center_generation_6_memories", config["center_generate_steps"])
    generated, generation_finite, centers = evolve(model, cue, config["center_generate_steps"], device, progress)
    np.savez_compressed(directory / "generation.npz", cue=cue, output=generated, centers=centers,
                        finite=generation_finite, directions=directions)
    records = []
    for target in targets or range(1,7):
        center = centers[target-1].copy()
        before = array_hash(center)
        initial = initial_block(center, directions, block_xy)
        progress.phase(f"center_M{target}_zero_block", config["basin_steps"])
        output, finite, _ = evolve(model, initial, config["basin_steps"], device, progress)
        assert before == array_hash(center), "Center mutated by qualification"
        record = qualify_trace(generated[target-1], output[row], bool(finite[row] and generation_finite[target-1]), refs, target, config)
        record.update(center_sha256=before, numerical_batch_shape=list(initial.shape), center_row=row,
            block_start=start, grid_zero_index=zero)
        records.append(record)
        np.savez_compressed(directory / f"M{target}.npz", center=center, initial_block=initial,
            zero_output=output[row], zero_finite=finite[row], block_xy=block_xy)
        write_json(directory / f"M{target}.json", record)
        progress.log(f"center M{target} qualified={record['qualified']} reasons={record['reasons']}", True)
    summary = dict(protocol="v7_center_qualification_1", checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        config=config, environment=environment(device), dynamics_dtype="float32", scoring_dtype="float64",
        tf32=False, amp=False, model_mode="eval", generation_batch_shape=list(cue.shape),
        checked=len(records), qualified=sum(r["qualified"] for r in records), records=records,
        interpretation="Finite-time qualification only. Recheck on the actual scanning device/threads/batch; GPU does not certify CPU.")
    write_json(directory / "summary.json", summary)
    return summary


if __name__ == "__main__":
    import argparse
    from runtime import Progress, setup, resolve_device
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.threads < 1: p.error("Positive threads required")
    device = resolve_device(a.device)
    setup(0, device, a.threads)
    # Progress must use an existing directory, while results refuse overwrite.
    a.output_dir.parent.mkdir(parents=True, exist_ok=True)
    log_dir = a.output_dir.with_name(a.output_dir.name + "_logs")
    log_dir.mkdir(exist_ok=False)
    progress = Progress(log_dir, 10.)
    try:
        summary = check_centers(a.checkpoint, a.output_dir, device, progress)
        progress.status("completed", checked=summary["checked"], qualified=summary["qualified"])
    except BaseException as error:
        progress.status("failed", error=repr(error))
        raise
    finally:
        progress.close()
