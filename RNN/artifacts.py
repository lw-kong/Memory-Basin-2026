"""Run directory creation, checkpointing, metrics, and raw rollout artifacts."""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import TrainConfig, config_to_dict
from model import (
    VanillaRNN,
    configure_frozen_bias_scales,
    configure_frozen_weight_scales,
    configure_input_and_inter_layer_updates,
    configure_recurrent_bias_training,
    configure_recurrent_updates,
    inter_layer_update_alpha_from_state_dict,
    inter_layer_update_rank_from_state_dict,
    recurrent_update_alpha_from_state_dict,
    recurrent_update_rank_from_state_dict,
    state_dict_has_input_weight_scale,
    state_dict_has_inter_layer_update,
    state_dict_has_inter_layer_weight_scales,
    state_dict_has_recurrent_bias_scales,
    state_dict_has_recurrent_update,
    state_dict_has_recurrent_weight_scales,
)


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
    model: VanillaRNN,
    config: TrainConfig,
    reference_trajectories: np.ndarray,
    history: list[dict],
    extra: dict,
) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "model_kwargs": {
            "input_dim": config.dim,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "readout_hidden": config.readout_hidden,
            "leak_rate": config.leak_rate,
        },
        "recurrent_update": {
            "rank": config.recurrent_update_rank,
            "alpha": config.recurrent_update_alpha,
        },
        "input_and_inter_layer_update": {
            "train_input_weight": config.train_input_weight,
            "train_recurrent_bias": config.train_recurrent_bias,
            "rank": config.inter_layer_update_rank,
            "alpha": config.inter_layer_update_alpha,
        },
        "frozen_weight_scales": {
            "input": config.train_input_weight_scale,
            "recurrent": config.train_recurrent_weight_scales,
            "inter_layer": config.train_inter_layer_weight_scales,
        },
        "frozen_bias_scales": {
            "recurrent": config.train_recurrent_bias_scales,
        },
        "model_type": "vanilla_rnn",
        "config": config_to_dict(config),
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


def save_rollouts_npz(path: Path, validation: dict) -> None:
    target = np.stack([item["target"] for item in validation["per_attractor"]], axis=0)
    predict = np.stack([item["predict"] for item in validation["per_attractor"]], axis=0)
    warming = np.stack([item["warming_cue"] for item in validation["per_attractor"]], axis=0)
    final_h = np.stack([item["final_h"] for item in validation["per_attractor"]], axis=0)
    attractor_i = np.asarray([item["attractor_i"] for item in validation["per_attractor"]], dtype=np.int64)
    repeat_id = np.asarray([item["repeat_id"] for item in validation["per_attractor"]], dtype=np.int64)
    start_index = np.asarray([item["start_index"] for item in validation["per_attractor"]], dtype=np.int64)
    np.savez_compressed(
        path,
        target=target,
        predict=predict,
        warming_cue=warming,
        final_h=final_h,
        attractor_i=attractor_i,
        repeat_id=repeat_id,
        start_index=start_index,
    )


def save_recurrent_update_diagnostics(
    run_dir: Path,
    diagnostics: list[dict[str, Any]],
    artifact_stem: str = "recurrent_update_diagnostics",
    delta_key: str = "delta_weight_hh",
) -> None:
    """Save best-checkpoint low-rank update matrices and spectral summaries."""
    summary = []
    arrays = {}
    for item in diagnostics:
        layer = int(item["layer"])
        summary.append(
            {
                "layer": layer,
                "rank_limit": int(item["rank_limit"]),
                "alpha": float(item["alpha"]),
                "scaling": float(item["scaling"]),
                "numerical_rank": int(item["numerical_rank"]),
                "stable_rank": float(item["stable_rank"]),
                "participation_ratio_effective_rank": float(
                    item["participation_ratio_effective_rank"]
                ),
                "singular_values": item["singular_values"].numpy().tolist(),
            }
        )
        arrays[f"layer_{layer}_{delta_key}"] = item[delta_key].numpy()
        arrays[f"layer_{layer}_singular_values"] = item["singular_values"].numpy()
    (run_dir / f"{artifact_stem}.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    if arrays:
        np.savez_compressed(run_dir / f"{artifact_stem}.npz", **arrays)


def save_weight_scale_diagnostics(
    run_dir: Path,
    diagnostics: list[dict[str, Any]],
) -> None:
    (run_dir / "weight_scale_diagnostics.json").write_text(
        json.dumps(_jsonable(diagnostics), indent=2),
        encoding="utf-8",
    )


def save_bias_scale_diagnostics(
    run_dir: Path,
    diagnostics: list[dict[str, Any]],
) -> None:
    (run_dir / "bias_scale_diagnostics.json").write_text(
        json.dumps(_jsonable(diagnostics), indent=2),
        encoding="utf-8",
    )


def save_run_artifacts(run_dir: Path, model: VanillaRNN, result: dict) -> None:
    config: TrainConfig = result["config"]
    bundle = result["bundle"]
    validation = result["validation"]

    config_payload = config_to_dict(config)
    config_payload["attractor_labels"] = bundle["attractor_labels"]
    config_payload["data_already_normalized"] = True
    resume_from = result.get("resume_from")
    if resume_from:
        resume_path = Path(resume_from)
        config_payload["resume_from_checkpoint"] = str(resume_path)
        config_payload["resume_from_run_dir"] = str(resume_path.parent)
    (run_dir / "config.json").write_text(json.dumps(_jsonable(config_payload), indent=2), encoding="utf-8")

    save_history_csv(run_dir / "metrics.csv", result["history"])
    save_per_attractor_csv(run_dir / "per_attractor_metrics.csv", validation)
    save_per_attractor_summary_csv(run_dir / "per_attractor_summary.csv", validation)
    save_rollouts_npz(run_dir / "validation_rollouts.npz", validation)
    save_recurrent_update_diagnostics(
        run_dir,
        result.get("recurrent_update_diagnostics", []),
    )
    save_recurrent_update_diagnostics(
        run_dir,
        result.get("inter_layer_update_diagnostics", []),
        artifact_stem="inter_layer_update_diagnostics",
        delta_key="delta_weight_ih",
    )
    save_weight_scale_diagnostics(
        run_dir,
        result.get("weight_scale_diagnostics", []),
    )
    save_bias_scale_diagnostics(
        run_dir,
        result.get("bias_scale_diagnostics", []),
    )

    payload = checkpoint_payload(
        model,
        config,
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
        "model_type": "vanilla_rnn",
        "recurrent_update_rank": config.recurrent_update_rank,
        "recurrent_update_alpha": config.recurrent_update_alpha,
        "train_input_weight": config.train_input_weight,
        "train_recurrent_bias": config.train_recurrent_bias,
        "inter_layer_update_rank": config.inter_layer_update_rank,
        "inter_layer_update_alpha": config.inter_layer_update_alpha,
        "train_input_weight_scale": config.train_input_weight_scale,
        "train_recurrent_weight_scales": config.train_recurrent_weight_scales,
        "train_inter_layer_weight_scales": config.train_inter_layer_weight_scales,
        "train_recurrent_bias_scales": config.train_recurrent_bias_scales,
        "rnn_weight_sparsity": config.rnn_weight_sparsity,
        "recurrent_init_spectral_radius": config.recurrent_init_spectral_radius,
        "data_already_normalized": True,
    }
    (run_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    _install_numpy_pickle_compat()
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    model_kwargs = dict(payload["model_kwargs"])
    model_kwargs.setdefault("leak_rate", 1.0)  # older checkpoints omit this field
    # Older checkpoints omit weight_sparsity; default 0 keeps dense init before load_state_dict.
    model_kwargs.setdefault("weight_sparsity", 0.0)
    model = VanillaRNN(**model_kwargs)
    config = dict(payload.get("config", {}))
    recurrent_metadata = payload.get("recurrent_update", {})
    inter_metadata = payload.get("input_and_inter_layer_update", {})
    scale_metadata = payload.get("frozen_weight_scales", {})
    bias_scale_metadata = payload.get("frozen_bias_scales", {})
    state_dict = payload["model_state_dict"]
    recurrent_rank = config.get("recurrent_update_rank", recurrent_metadata.get("rank"))
    recurrent_alpha = config.get("recurrent_update_alpha", recurrent_metadata.get("alpha"))
    train_input_weight = config.get(
        "train_input_weight",
        inter_metadata.get("train_input_weight", True),
    )
    train_recurrent_bias = config.get(
        "train_recurrent_bias",
        inter_metadata.get("train_recurrent_bias", True),
    )
    inter_rank = config.get("inter_layer_update_rank", inter_metadata.get("rank"))
    inter_alpha = config.get("inter_layer_update_alpha", inter_metadata.get("alpha"))
    has_recurrent_update = state_dict_has_recurrent_update(state_dict)
    has_inter_update = state_dict_has_inter_layer_update(state_dict)
    has_input_scale = state_dict_has_input_weight_scale(state_dict)
    has_recurrent_scales = state_dict_has_recurrent_weight_scales(state_dict)
    has_inter_scales = state_dict_has_inter_layer_weight_scales(state_dict)
    has_bias_scales = state_dict_has_recurrent_bias_scales(state_dict)
    train_input_weight_scale = config.get(
        "train_input_weight_scale",
        scale_metadata.get("input"),
    )
    train_recurrent_weight_scales = config.get(
        "train_recurrent_weight_scales",
        scale_metadata.get("recurrent"),
    )
    train_inter_layer_weight_scales = config.get(
        "train_inter_layer_weight_scales",
        scale_metadata.get("inter_layer"),
    )
    train_recurrent_bias_scales = config.get(
        "train_recurrent_bias_scales",
        bias_scale_metadata.get("recurrent"),
    )
    if train_input_weight_scale is None:
        train_input_weight_scale = has_input_scale
    if train_recurrent_weight_scales is None:
        train_recurrent_weight_scales = has_recurrent_scales
    if train_inter_layer_weight_scales is None:
        train_inter_layer_weight_scales = has_inter_scales
    if train_recurrent_bias_scales is None:
        train_recurrent_bias_scales = has_bias_scales
    # Older single-layer runs could save train_inter_layer_weight_scales=True even
    # though no inter-layer matrix exists / was parametrized.
    num_layers = int(model_kwargs.get("num_layers", 1))
    if (
        bool(train_inter_layer_weight_scales)
        and not has_inter_scales
        and num_layers < 2
    ):
        train_inter_layer_weight_scales = False
    scale_checks = (
        (has_input_scale, bool(train_input_weight_scale), "input weight scale"),
        (
            has_recurrent_scales,
            bool(train_recurrent_weight_scales),
            "recurrent weight scales",
        ),
        (
            has_inter_scales,
            bool(train_inter_layer_weight_scales),
            "inter-layer weight scales",
        ),
        (
            has_bias_scales,
            bool(train_recurrent_bias_scales),
            "recurrent bias scales",
        ),
    )
    for state_has_scale, metadata_enables_scale, label in scale_checks:
        if state_has_scale != metadata_enables_scale:
            raise ValueError(
                f"Checkpoint metadata and state dict disagree about {label}"
            )
    if has_recurrent_update and has_recurrent_scales:
        raise ValueError("Checkpoint cannot contain recurrent LoRA and scales together")
    if has_inter_update and has_inter_scales:
        raise ValueError("Checkpoint cannot contain inter-layer LoRA and scales together")
    if train_input_weight_scale and train_input_weight:
        raise ValueError("Input weight scaling requires train_input_weight=False")
    if train_recurrent_weight_scales and recurrent_rank != 0:
        raise ValueError("Recurrent weight scaling requires recurrent_update_rank=0")
    if train_inter_layer_weight_scales and inter_rank != 0:
        raise ValueError("Inter-layer weight scaling requires inter_layer_update_rank=0")
    if train_recurrent_bias_scales and train_recurrent_bias:
        raise ValueError("Recurrent bias scaling requires train_recurrent_bias=False")

    if has_recurrent_update:
        checkpoint_recurrent_rank = recurrent_update_rank_from_state_dict(state_dict)
        checkpoint_recurrent_alpha = recurrent_update_alpha_from_state_dict(state_dict)
        if recurrent_rank is None:
            recurrent_rank = checkpoint_recurrent_rank
        if recurrent_rank != checkpoint_recurrent_rank:
            raise ValueError(
                "Checkpoint config and recurrent parametrization disagree "
                f"(config rank={recurrent_rank}, state rank={checkpoint_recurrent_rank})"
            )
        if recurrent_alpha is None:
            recurrent_alpha = (
                checkpoint_recurrent_rank
                if checkpoint_recurrent_alpha is None
                else checkpoint_recurrent_alpha
            )
        if checkpoint_recurrent_alpha is not None and not math.isclose(
            float(recurrent_alpha),
            checkpoint_recurrent_alpha,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "Checkpoint metadata and recurrent parametrization disagree "
                f"(config alpha={recurrent_alpha}, state alpha={checkpoint_recurrent_alpha})"
            )
    elif recurrent_rank is not None and recurrent_rank > 0:
        raise ValueError(
            "Checkpoint config requests a low-rank recurrent update, "
            "but its state dict contains no recurrent parametrization"
        )

    if has_inter_update:
        checkpoint_inter_rank = inter_layer_update_rank_from_state_dict(state_dict)
        checkpoint_inter_alpha = inter_layer_update_alpha_from_state_dict(state_dict)
        if inter_rank is None:
            inter_rank = checkpoint_inter_rank
        if inter_rank != checkpoint_inter_rank:
            raise ValueError(
                "Checkpoint config and inter-layer parametrization disagree "
                f"(config rank={inter_rank}, state rank={checkpoint_inter_rank})"
            )
        if inter_alpha is None:
            inter_alpha = (
                checkpoint_inter_rank
                if checkpoint_inter_alpha is None
                else checkpoint_inter_alpha
            )
        if checkpoint_inter_alpha is not None and not math.isclose(
            float(inter_alpha),
            checkpoint_inter_alpha,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "Checkpoint metadata and inter-layer parametrization disagree "
                f"(config alpha={inter_alpha}, state alpha={checkpoint_inter_alpha})"
            )
    elif inter_rank is not None and inter_rank > 0:
        raise ValueError(
            "Checkpoint config requests a low-rank inter-layer update, "
            "but its state dict contains no inter-layer parametrization"
        )

    recurrent_configured_before_load = has_recurrent_update or has_recurrent_scales
    input_inter_configured_before_load = (
        has_inter_update or has_input_scale or has_inter_scales
    )
    if recurrent_configured_before_load:
        configure_recurrent_updates(model, recurrent_rank, recurrent_alpha)
    if input_inter_configured_before_load:
        configure_input_and_inter_layer_updates(
            model,
            train_input_weight,
            inter_rank,
            inter_alpha,
        )
    configure_frozen_weight_scales(
        model,
        train_input_weight_scale=has_input_scale,
        train_recurrent_weight_scales=has_recurrent_scales,
        train_inter_layer_weight_scales=has_inter_scales,
    )
    if has_bias_scales:
        configure_recurrent_bias_training(model, False)
        configure_frozen_bias_scales(model, True)
    model.load_state_dict(state_dict)
    if not recurrent_configured_before_load:
        configure_recurrent_updates(model, recurrent_rank, recurrent_alpha)
    if not input_inter_configured_before_load:
        configure_input_and_inter_layer_updates(
            model,
            train_input_weight,
            inter_rank,
            inter_alpha,
        )
    if has_bias_scales:
        model.train_recurrent_bias = False
        model.train_recurrent_bias_scales = True
        train_recurrent_bias = False
    else:
        configure_recurrent_bias_training(model, train_recurrent_bias)
    config["recurrent_update_rank"] = recurrent_rank
    config["recurrent_update_alpha"] = recurrent_alpha
    config["train_input_weight"] = bool(train_input_weight)
    config["train_recurrent_bias"] = bool(train_recurrent_bias)
    config["inter_layer_update_rank"] = inter_rank
    config["inter_layer_update_alpha"] = inter_alpha
    config["train_input_weight_scale"] = bool(train_input_weight_scale)
    config["train_recurrent_weight_scales"] = bool(train_recurrent_weight_scales)
    config["train_inter_layer_weight_scales"] = bool(
        train_inter_layer_weight_scales
    )
    config["train_recurrent_bias_scales"] = bool(train_recurrent_bias_scales)
    model.eval()
    return {
        "model": model,
        "config": config,
        "reference_trajectories": payload.get("reference_trajectories"),
        "history": payload.get("history", []),
        "raw": payload,
    }
