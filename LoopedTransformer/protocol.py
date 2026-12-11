"""P6a next-sample training and autonomous continuation; all three coordinates."""
import math
import numpy as np
import torch
from model import shift_append


def teacher_forced_predictions(model, x, count):
    length, dimension = model.context_length, model.input_dim
    windows = torch.stack([x[:, i:i + length] for i in range(count)], dim=1)
    return model(windows.reshape(-1, length, dimension)).reshape(x.shape[0], count, dimension)


def autonomous_rollout(model, window, steps, progress=None):
    predictions, norms = [], []
    for step in range(steps):
        prediction = model(window)
        window = shift_append(window, prediction)
        predictions.append(prediction)
        norms.append(window.square().mean(dim=(1, 2)).sqrt())
        if progress:
            progress.advance(step + 1)
    return torch.stack(predictions, 1), torch.stack(norms, 1), window


def noisy_sequence(clean, sigma, rng):
    if sigma == 0:
        return clean.clone()
    noise = rng.normal(0., sigma, size=tuple(clean.shape)).astype(np.float32)
    return clean + torch.as_tensor(noise, dtype=clean.dtype, device=clean.device)


def training_losses(model, clean, config, cl_weight, noise_rng):
    # Draw once before slicing any windows; targets always use clean.
    x = noisy_sequence(clean, config["input_noise"], noise_rng)
    tf_windows, rollout_steps = config["tf_windows"], config["rollout_steps"]
    length = model.context_length
    tf_predictions = teacher_forced_predictions(model, x, tf_windows)
    tf = (tf_predictions - clean[:, length:length + tf_windows]).square().mean()
    cl = tf.new_zeros(())
    if cl_weight > 0:
        prediction, _, _ = autonomous_rollout(model, x[:, :length], rollout_steps)
        cl = (prediction - clean[:, length:length + rollout_steps]).square().mean()
    return tf, cl


def trajectory_metrics(prediction, target, scale, tail_steps):
    prediction, target = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if not np.isfinite(prediction).all():
        return dict(finite=False, nrmse=None, tail_nrmse=None, euclidean_rmse=None,
                    axis_1_nrmse=None, axis_2_nrmse=None, axis_3_nrmse=None, max_abs=None)
    error = prediction - target
    normalized = error / scale
    per_axis = np.sqrt(np.mean(normalized**2, axis=0))
    return dict(finite=True, nrmse=float(np.sqrt(np.mean(normalized**2))),
        tail_nrmse=float(np.sqrt(np.mean(normalized[-tail_steps:]**2))),
        euclidean_rmse=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        **{f"axis_{i+1}_nrmse": float(value) for i, value in enumerate(per_axis)},
        max_abs=float(np.abs(prediction).max()))


@torch.no_grad()
def evaluate(model, config, data, *, split, steps, phase_count, device, progress=None, include_tf=True):
    model.eval()
    length = model.context_length
    x, ids, offsets = data.evaluation_batch(config["memories"], phase_count, length + steps, split, device)
    if progress:
        progress.phase(f"{split}_autonomous", steps)
        progress.log("", force=True)
    prediction, window_rms, final_window = autonomous_rollout(model, x[:, :length], steps, progress)
    prediction, window_rms = prediction.cpu().numpy(), window_rms.cpu().numpy()
    if progress and include_tf:
        progress.phase(f"{split}_teacher_forced", steps)
    tf_chunks = []
    for start in range(0, steps if include_tf else 0, 16):
        count = min(16, steps - start)
        tf_chunks.append(teacher_forced_predictions(model, x[:, start:], count).cpu().numpy())
        if progress:
            progress.advance(start + count)
    tf_prediction = np.concatenate(tf_chunks, axis=1) if include_tf else np.empty((len(ids), 0, 3), dtype=np.float32)
    target = x[:, length:length + steps].cpu().numpy()
    tail_steps = min(data.period, steps)
    rows = []
    if progress:
        progress.phase(f"{split}_scoring", len(ids))
    for i, memory_id in enumerate(ids):
        scale = data.scale[memory_id]
        row = dict(memory=int(memory_id) + 1, source_id=int(data.source_ids[memory_id]),
            period=data.period, phase_index=i % phase_count, cue_start_offset=int(offsets[i]),
            **trajectory_metrics(prediction[i], target[i], scale, tail_steps))
        row.update(tf_nrmse=float(np.sqrt(np.mean(((tf_prediction[i].astype(float)-target[i])/scale)**2))) if include_tf else None,
                   window_rms_max=float(window_rms[i].max()))
        row["below_short_error_threshold"] = bool(row["nrmse"] is not None and row["nrmse"] < config["short_threshold"])
        row["below_tail_error_threshold"] = bool(row["tail_nrmse"] is not None and row["tail_nrmse"] < config["short_threshold"])
        rows.append(row)
        if progress:
            progress.advance(i+1)
    per_memory = []
    for memory_id in config["memories"]:
        selected = [r for r in rows if r["memory"] == memory_id]
        finite = all(r["finite"] and (r["tf_nrmse"] is None or math.isfinite(r["tf_nrmse"])) and math.isfinite(r["window_rms_max"]) for r in selected)
        per_memory.append(dict(memory=memory_id, source_id=int(data.source_ids[memory_id-1]), period=data.period,
            finite=finite, mean_nrmse=float(np.mean([r["nrmse"] for r in selected])) if finite else None,
            worst_nrmse=max(r["nrmse"] for r in selected) if finite else None,
            mean_tail_nrmse=float(np.mean([r["tail_nrmse"] for r in selected])) if finite else None,
            mean_tf_nrmse=float(np.mean([r["tf_nrmse"] for r in selected])) if finite and include_tf else None,
            below_threshold=sum(r["below_short_error_threshold"] for r in selected),
            below_tail_threshold=sum(r["below_tail_error_threshold"] for r in selected), trials=len(selected)))
    finite = all(r["finite"] for r in per_memory)
    summary = dict(dataset="P6a", split=split, context_length=length, cue_steps=length, steps=steps,
        tail_steps=tail_steps, phase_count=phase_count, first_scored_index=length, last_cue_index=length-1,
        finite=finite, score_worst_memory_mean_nrmse=max(r["mean_nrmse"] for r in per_memory) if finite else None,
        per_memory=per_memory, short_error_threshold=config["short_threshold"],
        normalization="sqrt(mean over time and 3 coordinates of (error / full-cycle coordinate std_ddof0)^2)",
        interpretation="Continuation of known original P6a cycles. No proof of attractors, phase generalization, or basin geometry.")
    arrays = dict(prediction=prediction, target=target, tf_prediction=tf_prediction, window_rms=window_rms,
        cue=x[:, :length].cpu().numpy(), final_window=final_window.cpu().numpy(), memory_ids=ids,
        source_ids=data.source_ids[ids], cue_start_offsets=offsets, scale=data.scale[ids],
        period=np.array(data.period), time_index=np.arange(length, length+steps),
        source_target_indices=(offsets[:,None]+length+np.arange(steps)[None,:]) % data.period)
    return summary, rows, arrays
