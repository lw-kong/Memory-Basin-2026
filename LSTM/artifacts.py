"""Run directory creation, checkpointing, metrics, and raw rollout artifacts."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from attractor_data import denormalize
from config import TrainConfig, config_to_dict
from model import ZoneoutLSTM, model_kwargs


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_jsonable(val) for val in value]
    return value


def _install_numpy_pickle_compat() -> None:
    """Allow checkpoints pickled with NumPy 2.x to load under NumPy 1.x."""
    try:
        import numpy.core as numpy_core
        import numpy.core.multiarray as numpy_multiarray
        import numpy.core.numeric as numpy_numeric
    except Exception:
        return
    sys.modules.setdefault("numpy._core", numpy_core)
    sys.modules.setdefault("numpy._core.multiarray", numpy_multiarray)
    sys.modules.setdefault("numpy._core.numeric", numpy_numeric)


def make_run_dir(config: TrainConfig) -> Path:
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    name = config.run_name or f"{stamp}_{config.preset}_h{config.hidden_size}_L{config.num_layers}"
    run_dir = Path(config.runs_dir) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "figures").mkdir()
    return run_dir


def checkpoint_payload(
    model: ZoneoutLSTM,
    config: TrainConfig,
    normalization: dict,
    reference_trajectories: np.ndarray,
    history: list[dict],
    extra: dict,
) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "model_type": "lstm_lora_v0",
        "model_kwargs": model_kwargs(config),
        "config": config_to_dict(config),
        "normalization": normalization,
        "reference_trajectories": reference_trajectories,
        "history": history,
        "extra": extra,
    }


def save_history_csv(path: Path, history: list[dict]) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_per_attractor_csv(path: Path, validation: dict) -> None:
    fields = [
        "attractor_id",
        "attractor_i",
        "repeat_id",
        "start_index",
        "relative_start",
        "warm_length",
        "rollout_length",
        "tf_nrmse",
        "cl_nrmse",
        "cl_nrmse_raw",
        "max_absolute_error",
        "diverged",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in validation["per_attractor"]:
            writer.writerow({key: item.get(key, "") for key in fields})


def save_per_attractor_summary_csv(path: Path, validation: dict) -> None:
    fields = [
        "attractor_id",
        "attractor_i",
        "val_repeats",
        "cl_nrmse_mean",
        "cl_nrmse_raw_mean",
        "cl_nrmse_max",
        "max_absolute_error",
        "diverged_count",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in validation.get("per_attractor_summary", []):
            writer.writerow({key: item.get(key, "") for key in fields})


def save_rollouts_npz(path: Path, validation: dict, normalization: dict) -> None:
    target = np.stack([item["target"] for item in validation["per_attractor"]], axis=0)
    predict = np.stack([item["predict"] for item in validation["per_attractor"]], axis=0)
    warming = np.stack([item["warming_cue"] for item in validation["per_attractor"]], axis=0)
    final_h = np.stack([item["final_h"] for item in validation["per_attractor"]], axis=0)
    final_c = np.stack([item["final_c"] for item in validation["per_attractor"]], axis=0)
    attractor_i = np.asarray([item["attractor_i"] for item in validation["per_attractor"]], dtype=np.int64)
    repeat_id = np.asarray([item["repeat_id"] for item in validation["per_attractor"]], dtype=np.int64)
    start_index = np.asarray([item["start_index"] for item in validation["per_attractor"]], dtype=np.int64)
    np.savez_compressed(
        path,
        target_normalized=target,
        predict_normalized=predict,
        warming_cue_normalized=warming,
        target=denormalize(target, normalization),
        predict=denormalize(predict, normalization),
        warming_cue=denormalize(warming, normalization),
        final_h=final_h,
        final_c=final_c,
        attractor_i=attractor_i,
        repeat_id=repeat_id,
        start_index=start_index,
        normalization_mean=np.asarray(normalization["mean"]),
        normalization_std=np.asarray(normalization["std"]),
    )


def save_run_artifacts(run_dir: Path, model: ZoneoutLSTM, result: dict) -> None:
    config: TrainConfig = result["config"]
    bundle = result["bundle"]
    validation = result["validation"]
    normalization = bundle["normalization"]

    config_payload = config_to_dict(config)
    config_payload["normalization"] = normalization
    config_payload["attractor_labels"] = bundle["attractor_labels"]
    resume_from = result.get("resume_from")
    if resume_from:
        resume_path = Path(resume_from)
        config_payload["resume_from_checkpoint"] = str(resume_path)
        config_payload["resume_from_run_dir"] = str(resume_path.parent)
    (run_dir / "config.json").write_text(json.dumps(_jsonable(config_payload), indent=2), encoding="utf-8")

    save_history_csv(run_dir / "metrics.csv", result["history"])
    save_per_attractor_csv(run_dir / "per_attractor_metrics.csv", validation)
    save_per_attractor_summary_csv(run_dir / "per_attractor_summary.csv", validation)
    save_rollouts_npz(run_dir / "validation_rollouts.npz", validation, normalization)

    payload = checkpoint_payload(
        model,
        config,
        normalization,
        bundle["reference_trajectories"],
        result["history"],
        {
            "best_metric": result["best_metric"],
            "best_epoch": result["best_epoch"],
            "resume_from": result.get("resume_from"),
        },
    )
    payload["model_state_dict"] = result["best_state_dict"]
    torch.save(payload, run_dir / "checkpoint_best.pt")
    payload["model_state_dict"] = result["last_state_dict"]
    torch.save(payload, run_dir / "checkpoint_last.pt")

    summary = {
        "best_metric": result["best_metric"],
        "best_epoch": result["best_epoch"],
        "val_cl_nrmse_mean": validation["val_cl_nrmse_mean"],
        "val_cl_nrmse_max": validation["val_cl_nrmse_max"],
        "val_repeats": config.val_repeats,
        "diverged_any": validation["diverged_any"],
        "resume_from": result.get("resume_from"),
        "run_dir": str(run_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    _install_numpy_pickle_compat()
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    model = ZoneoutLSTM(**payload["model_kwargs"])
    if payload.get('model_type') != 'lstm_lora_v0':
        raise ValueError('Expected a checkpoint produced by this LSTM LoRA codebase')
    for name, module in model.named_modules():
        if hasattr(module, 'alpha'):
            saved = payload['model_state_dict'].get(name + '.alpha')
            if saved is None or not torch.equal(saved.cpu(), module.alpha.cpu()):
                raise ValueError('Checkpoint alpha disagrees with model metadata')
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return {
        "model": model,
        "config": payload.get("config", {}),
        "normalization": payload.get("normalization"),
        "reference_trajectories": payload.get("reference_trajectories"),
        "history": payload.get("history", []),
        "raw": payload,
    }
