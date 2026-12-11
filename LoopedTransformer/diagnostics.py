"""Long clean tests: aligned errors, independent phase diagnostics, state recurrence."""
import numpy as np
from classification import classify


def cycle_diagnostics(arrays, data, threshold, progress=None):
    y, target = arrays["prediction"], arrays["target"]
    rows = []
    period = data.period
    if progress:
        progress.phase("long_cycle_scoring", len(y)*(y.shape[1]//period))
    # Smoke runs may be shorter than one cycle; do not claim a cycle test then.
    for i, memory in enumerate(arrays["memory_ids"]):
        memory = int(memory)
        # Output is enough to reconstruct the full 64-point state after step 64.
        length = arrays["cue"].shape[1]
        for begin in range(0, y.shape[1] - period + 1, period):
            end = begin + period
            chunk = y[i:i+1, begin:end]
            classified = classify(chunk, data.cycles, threshold=threshold)
            fixed = float(np.sqrt(np.mean(((chunk[0].astype(float)-target[i, begin:end])/data.scale[memory])**2)))
            recurrence = None
            if end >= period + length:
                recurrence = float(np.linalg.norm(y[i, end-length:end].astype(float) - y[i, end-period-length:end-period]))
            rows.append(dict(memory=memory+1, phase_index=i % (len(y)//6),
                cue_start_offset=int(arrays["cue_start_offsets"][i]), begin=begin+1, end=end,
                aligned_nrmse=fixed, aligned_pass=bool(np.isfinite(fixed) and fixed < threshold),
                independently_aligned_target_nrmse=float(classified["scores"][0, memory]),
                independently_fitted_target_phase=int(classified["phases"][0, memory]),
                best_memory=int(classified["best_memory"][0]), label=int(classified["labels"][0]),
                window_period_return_l2=recurrence))
            if progress:
                progress.advance(len(rows))
    if not rows:
        rows = [dict(memory=0, note="Smoke shorter than one full cycle; no cycle evidence")]
    per_memory = []
    for memory in range(1, 7):
        selected = [r for r in rows if r["memory"] == memory]
        per_memory.append(dict(memory=memory, cycles=len(selected),
            aligned_pass=sum(r["aligned_pass"] for r in selected),
            all_aligned_pass=bool(selected and all(r["aligned_pass"] for r in selected))))
    return rows, dict(per_memory=per_memory, selection_use=False,
        interpretation="Fixed cue-aligned scores are primary; independently fitted phases diagnose drift only. Finite-time evidence.")
