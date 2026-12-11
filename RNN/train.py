"""Training and closed-loop validation for vanilla RNN multi-attractor memory."""

from __future__ import annotations

import copy
import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader

from attractor_data import prepare_training_bundle
from config import TrainConfig, resolve_seed
from inference import closed_loop_run
from model import (
    VanillaRNN,
    configure_frozen_bias_scales,
    configure_frozen_weight_scales,
    configure_input_and_inter_layer_updates,
    configure_recurrent_bias_training,
    configure_recurrent_updates,
    inter_layer_update_alpha_from_state_dict,
    inter_layer_update_diagnostics,
    inter_layer_update_rank_from_state_dict,
    recurrent_update_alpha_from_state_dict,
    recurrent_update_diagnostics,
    recurrent_update_rank_from_state_dict,
    resolve_recurrent_update_alpha,
    bias_scale_diagnostics,
    state_dict_has_input_weight_scale,
    state_dict_has_inter_layer_update,
    state_dict_has_inter_layer_weight_scales,
    state_dict_has_recurrent_bias_scales,
    state_dict_has_recurrent_update,
    state_dict_has_recurrent_weight_scales,
    weight_scale_diagnostics,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _add_noise(x: torch.Tensor, std: float) -> torch.Tensor:
    return x if std <= 0 else x + std * torch.randn_like(x)


def _rollout_loss(
    model: VanillaRNN,
    start_input: torch.Tensor,
    h: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    preds = []
    u = start_input
    with parametrize.cached():
        for _ in range(targets.size(1)):
            y, h = model.forward_step(u, h)
            preds.append(y)
            u = y
    return criterion(torch.stack(preds, dim=1), targets)


def train_one_epoch(
    model: VanillaRNN,
    loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
    optimizer,
    trainable_parameters: list[torch.nn.Parameter],
) -> dict:
    model.train()
    criterion = nn.MSELoss()
    total = {"train_loss": 0.0, "train_tf_loss": 0.0, "train_rollout_loss": 0.0, "count": 0}
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        noisy_inputs = _add_noise(inputs, config.training_noise)
        preds, h = model(noisy_inputs)
        tf_loss = criterion(preds, targets)
        rollout_loss = inputs.new_zeros(())
        steps = min(config.rollout_loss_steps, inputs.size(1) - 1)
        if steps > 0 and config.rollout_loss_weight > 0:
            prefix_len = inputs.size(1) - steps
            _, warm_h = model(noisy_inputs[:, :prefix_len, :])
            rollout_loss = _rollout_loss(
                model,
                inputs[:, prefix_len, :],
                warm_h,
                targets[:, prefix_len:, :],
                criterion,
            )
        loss = tf_loss + config.rollout_loss_weight * rollout_loss
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(trainable_parameters, config.grad_clip)
        optimizer.step()

        batch_count = int(inputs.size(0))
        total["train_loss"] += float(loss.item()) * batch_count
        total["train_tf_loss"] += float(tf_loss.item()) * batch_count
        total["train_rollout_loss"] += float(rollout_loss.item()) * batch_count
        total["count"] += batch_count
    count = max(total.pop("count"), 1)
    return {key: value / count for key, value in total.items()}


@torch.no_grad()
def validate_teacher_forced(model: VanillaRNN, validation_segments: np.ndarray, device: torch.device) -> list[float]:
    model.eval()
    vals = []
    flat_segments = validation_segments.reshape(-1, *validation_segments.shape[-2:])
    for segment in flat_segments:
        x = torch.from_numpy(segment[:-1]).to(device)
        target = segment[1:]
        pred, _ = model(x.unsqueeze(0))
        pred_np = pred.squeeze(0).cpu().numpy()
        std = np.maximum(target.std(axis=0), 1e-6)
        vals.append(float(np.sqrt(np.mean(((pred_np - target) / std) ** 2))))
    return vals


def _nrmse_components(pred: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    std = np.maximum(target.std(axis=0), 1e-6)
    per_dim = np.sqrt(np.mean(((pred - target) / std) ** 2, axis=0))
    error_t = np.sqrt(np.mean(((pred - target) / std) ** 2, axis=1))
    return float(np.mean(per_dim)), per_dim, error_t


def validate_closed_loop(
    model: VanillaRNN,
    validation_segments: np.ndarray,
    labels: list[str],
    validation_metadata: list[list[dict]],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    per_attr = []
    attractor_scores = []
    repeat_scores = []
    diverged_any = False
    per_attractor_summary = []
    for i, attractor_segments in enumerate(validation_segments):
        scores = []
        raw_scores = []
        max_errors = []
        diverged_count = 0
        for repeat_i, segment in enumerate(attractor_segments):
            meta = validation_metadata[i][repeat_i]
            warm = segment[: config.warm_steps]
            target = segment[config.warm_steps : config.warm_steps + config.val_steps]
            out = closed_loop_run(model, warming_cue=warm, n_steps=config.val_steps, device=device)
            pred = out["trajectory"]
            finite = bool(np.isfinite(pred).all())
            max_abs_error = float(np.nanmax(np.abs(pred - target))) if pred.size else math.inf
            diverged = (not finite) or max_abs_error > config.divergence_threshold
            score, per_dim, error_t = _nrmse_components(pred, target)
            raw_score = score
            if diverged:
                score += 1000.0
            scores.append(score)
            raw_scores.append(raw_score)
            repeat_scores.append(score)
            max_errors.append(max_abs_error)
            diverged_count += int(diverged)
            diverged_any = diverged_any or diverged
            per_attr.append(
                {
                    "attractor_id": labels[i],
                    "attractor_i": i,
                    "repeat_id": repeat_i,
                    "start_index": meta["start_index"],
                    "relative_start": meta["relative_start"],
                    "warm_length": config.warm_steps,
                    "rollout_length": config.val_steps,
                    "target": target,
                    "predict": pred,
                    "warming_cue": warm,
                    "final_h": out["final_h"].numpy(),
                    "cl_nrmse": float(score),
                    "cl_nrmse_raw": float(raw_score),
                    "cl_nrmse_per_dim": per_dim,
                    "error_t": error_t,
                    "max_absolute_error": max_abs_error,
                    "diverged": diverged,
                }
            )
        attractor_score = float(np.mean(scores))
        attractor_scores.append(attractor_score)
        per_attractor_summary.append(
            {
                "attractor_id": labels[i],
                "attractor_i": i,
                "val_repeats": len(scores),
                "cl_nrmse_mean": attractor_score,
                "cl_nrmse_raw_mean": float(np.mean(raw_scores)),
                "cl_nrmse_max": float(np.max(scores)),
                "max_absolute_error": float(np.max(max_errors)),
                "diverged_count": diverged_count,
            }
        )
    return {
        "per_attractor": per_attr,
        "per_attractor_summary": per_attractor_summary,
        "val_cl_nrmse_mean": float(np.mean(attractor_scores)),
        "val_cl_nrmse_max": float(np.max(repeat_scores)),
        "diverged_any": diverged_any,
    }


def train_rnn(
    config: TrainConfig | dict,
    return_result: bool = False,
    initial_state_dict: dict[str, torch.Tensor] | None = None,
    resume_from: str | None = None,
):
    """Train one shared vanilla RNN and return `(model, closed_loop_validation_metric)`."""
    if isinstance(config, dict):
        config = TrainConfig(**config)
    config.seed = resolve_seed(config.seed)
    set_seed(config.seed)
    device = resolve_device(config.device)
    config.recurrent_update_alpha = resolve_recurrent_update_alpha(
        config.recurrent_update_rank,
        config.recurrent_update_alpha,
    )
    config.inter_layer_update_alpha = resolve_recurrent_update_alpha(
        config.inter_layer_update_rank,
        config.inter_layer_update_alpha,
        setting_name="inter_layer_update",
    )
    if config.train_input_weight_scale and config.train_input_weight:
        raise ValueError("train_input_weight_scale requires train_input_weight=False")
    if config.train_recurrent_weight_scales and config.recurrent_update_rank != 0:
        raise ValueError(
            "train_recurrent_weight_scales requires recurrent_update_rank=0"
        )
    if config.train_inter_layer_weight_scales and config.inter_layer_update_rank != 0:
        raise ValueError(
            "train_inter_layer_weight_scales requires inter_layer_update_rank=0"
        )
    if config.train_inter_layer_weight_scales and config.num_layers < 2:
        print(
            "Note: train_inter_layer_weight_scales ignored for num_layers=1 "
            "(no inter-layer weight_ih)."
        )
        config.train_inter_layer_weight_scales = False
    if config.train_recurrent_bias_scales and config.train_recurrent_bias:
        raise ValueError(
            "train_recurrent_bias_scales requires train_recurrent_bias=False"
        )
    if not 0.0 <= float(config.rnn_weight_sparsity) < 1.0:
        raise ValueError(
            f"rnn_weight_sparsity must be in [0, 1), got {config.rnn_weight_sparsity}"
        )
    if (
        config.recurrent_init_spectral_radius is not None
        and float(config.recurrent_init_spectral_radius) <= 0
    ):
        raise ValueError(
            "recurrent_init_spectral_radius must be positive when set, "
            f"got {config.recurrent_init_spectral_radius}"
        )
    bundle = prepare_training_bundle(config)
    loader = DataLoader(bundle["dataset"], batch_size=config.batch_size, shuffle=True, drop_last=True)
    # Sparsity / spectral-radius init only affect fresh runs; resumed weights come from checkpoint.
    if initial_state_dict is not None:
        init_sparsity = 0.0
        init_spectral_radius = None
    else:
        init_sparsity = float(config.rnn_weight_sparsity)
        init_spectral_radius = config.recurrent_init_spectral_radius
    model = VanillaRNN(
        input_dim=config.dim,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        readout_hidden=config.readout_hidden,
        leak_rate=config.leak_rate,
        weight_sparsity=init_sparsity,
        recurrent_init_spectral_radius=init_spectral_radius,
    )
    checkpoint_has_recurrent_update = (
        initial_state_dict is not None and state_dict_has_recurrent_update(initial_state_dict)
    )
    checkpoint_has_inter_layer_update = (
        initial_state_dict is not None and state_dict_has_inter_layer_update(initial_state_dict)
    )
    checkpoint_has_input_scale = (
        initial_state_dict is not None and state_dict_has_input_weight_scale(initial_state_dict)
    )
    checkpoint_has_recurrent_scales = (
        initial_state_dict is not None
        and state_dict_has_recurrent_weight_scales(initial_state_dict)
    )
    checkpoint_has_inter_layer_scales = (
        initial_state_dict is not None
        and state_dict_has_inter_layer_weight_scales(initial_state_dict)
    )
    checkpoint_has_bias_scales = (
        initial_state_dict is not None
        and state_dict_has_recurrent_bias_scales(initial_state_dict)
    )
    if checkpoint_has_recurrent_update and checkpoint_has_recurrent_scales:
        raise ValueError("Checkpoint cannot contain recurrent LoRA and recurrent scales together")
    if checkpoint_has_inter_layer_update and checkpoint_has_inter_layer_scales:
        raise ValueError("Checkpoint cannot contain inter-layer LoRA and scales together")
    scale_state_and_config = (
        (
            checkpoint_has_input_scale,
            config.train_input_weight_scale,
            "input weight scale",
        ),
        (
            checkpoint_has_recurrent_scales,
            config.train_recurrent_weight_scales,
            "recurrent weight scales",
        ),
        (
            checkpoint_has_inter_layer_scales,
            config.train_inter_layer_weight_scales,
            "inter-layer weight scales",
        ),
        (
            checkpoint_has_bias_scales,
            config.train_recurrent_bias_scales,
            "recurrent bias scales",
        ),
    )
    for state_has_scale, config_enables_scale, label in scale_state_and_config:
        if state_has_scale and not config_enables_scale:
            raise ValueError(f"Checkpoint contains {label}, but the config disables it")
    if checkpoint_has_recurrent_update:
        checkpoint_recurrent_rank = recurrent_update_rank_from_state_dict(initial_state_dict)
        checkpoint_recurrent_alpha = recurrent_update_alpha_from_state_dict(initial_state_dict)
        if config.recurrent_update_rank != checkpoint_recurrent_rank:
            raise ValueError(
                "A parametrized checkpoint must be restored with the same recurrent update rank "
                f"(checkpoint={checkpoint_recurrent_rank}, config={config.recurrent_update_rank})"
            )
        if checkpoint_recurrent_alpha is not None and not math.isclose(
            float(config.recurrent_update_alpha),
            checkpoint_recurrent_alpha,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "A parametrized checkpoint must be restored with the same recurrent update alpha "
                f"(checkpoint={checkpoint_recurrent_alpha}, config={config.recurrent_update_alpha})"
            )
    if checkpoint_has_inter_layer_update:
        checkpoint_inter_rank = inter_layer_update_rank_from_state_dict(initial_state_dict)
        checkpoint_inter_alpha = inter_layer_update_alpha_from_state_dict(initial_state_dict)
        if config.inter_layer_update_rank != checkpoint_inter_rank:
            raise ValueError(
                "A parametrized checkpoint must be restored with the same inter-layer update rank "
                f"(checkpoint={checkpoint_inter_rank}, config={config.inter_layer_update_rank})"
            )
        if checkpoint_inter_alpha is not None and not math.isclose(
            float(config.inter_layer_update_alpha),
            checkpoint_inter_alpha,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "A parametrized checkpoint must be restored with the same inter-layer update alpha "
                f"(checkpoint={checkpoint_inter_alpha}, config={config.inter_layer_update_alpha})"
            )

    recurrent_configured_before_load = (
        checkpoint_has_recurrent_update or checkpoint_has_recurrent_scales
    )
    input_inter_configured_before_load = (
        checkpoint_has_inter_layer_update
        or checkpoint_has_input_scale
        or checkpoint_has_inter_layer_scales
    )
    if recurrent_configured_before_load:
        configure_recurrent_updates(
            model,
            config.recurrent_update_rank,
            config.recurrent_update_alpha,
        )
    if input_inter_configured_before_load:
        configure_input_and_inter_layer_updates(
            model,
            config.train_input_weight,
            config.inter_layer_update_rank,
            config.inter_layer_update_alpha,
        )
    configure_frozen_weight_scales(
        model,
        train_input_weight_scale=checkpoint_has_input_scale,
        train_recurrent_weight_scales=checkpoint_has_recurrent_scales,
        train_inter_layer_weight_scales=checkpoint_has_inter_layer_scales,
    )
    if checkpoint_has_bias_scales:
        configure_recurrent_bias_training(model, False)
        configure_frozen_bias_scales(model, True)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)
    if not recurrent_configured_before_load:
        configure_recurrent_updates(
            model,
            config.recurrent_update_rank,
            config.recurrent_update_alpha,
        )
    if not input_inter_configured_before_load:
        configure_input_and_inter_layer_updates(
            model,
            config.train_input_weight,
            config.inter_layer_update_rank,
            config.inter_layer_update_alpha,
        )
    configure_frozen_weight_scales(
        model,
        train_input_weight_scale=(
            config.train_input_weight_scale and not checkpoint_has_input_scale
        ),
        train_recurrent_weight_scales=(
            config.train_recurrent_weight_scales
            and not checkpoint_has_recurrent_scales
        ),
        train_inter_layer_weight_scales=(
            config.train_inter_layer_weight_scales
            and not checkpoint_has_inter_layer_scales
        ),
    )
    if checkpoint_has_bias_scales:
        model.train_recurrent_bias = False
        model.train_recurrent_bias_scales = True
    elif config.train_recurrent_bias_scales:
        configure_recurrent_bias_training(model, False)
        configure_frozen_bias_scales(model, True)
    else:
        configure_recurrent_bias_training(model, config.train_recurrent_bias)
    model = model.to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config.lr_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    best_validation = None

    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            loader,
            config,
            device,
            optimizer,
            trainable_parameters,
        )
        val_cl = validate_closed_loop(
            model,
            bundle["validation_segments"],
            bundle["attractor_labels"],
            bundle["validation_metadata"],
            config,
            device,
        )
        val_tf_values = validate_teacher_forced(model, bundle["validation_segments"], device)
        record = {
            "epoch": epoch,
            **train_metrics,
            "val_tf_nrmse": float(np.mean(val_tf_values)),
            "val_cl_nrmse_mean": val_cl["val_cl_nrmse_mean"],
            "val_cl_nrmse_max": val_cl["val_cl_nrmse_max"],
            "diverged_any": bool(val_cl["diverged_any"]),
            "val_repeats": int(config.val_repeats),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"epoch {epoch:03d} | loss={record['train_loss']:.4e} | "
            f"tf={record['train_tf_loss']:.4e} | rollout={record['train_rollout_loss']:.4e} | "
            f"val_cl_mean={record['val_cl_nrmse_mean']:.4f} | val_cl_max={record['val_cl_nrmse_max']:.4f}"
        )

        metric = val_cl["val_cl_nrmse_mean"]
        if metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            stale_epochs = 0
            best_state = copy.deepcopy(model.state_dict())
            best_validation = val_cl
        else:
            stale_epochs += 1
        scheduler.step()
        if config.patience > 0 and stale_epochs >= config.patience:
            break

    last_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    if best_validation is None:
        best_validation = validate_closed_loop(
            model,
            bundle["validation_segments"],
            bundle["attractor_labels"],
            bundle["validation_metadata"],
            config,
            device,
        )
    update_diagnostics = recurrent_update_diagnostics(model)
    inter_layer_diagnostics = inter_layer_update_diagnostics(model)
    scale_diagnostics = weight_scale_diagnostics(model)
    bias_diagnostics = bias_scale_diagnostics(model)
    result = {
        "config": config,
        "bundle": bundle,
        "history": history,
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "best_state_dict": best_state,
        "last_state_dict": last_state,
        "validation": best_validation,
        "recurrent_update_diagnostics": update_diagnostics,
        "inter_layer_update_diagnostics": inter_layer_diagnostics,
        "weight_scale_diagnostics": scale_diagnostics,
        "bias_scale_diagnostics": bias_diagnostics,
        "resume_from": resume_from,
    }
    model.training_result = result
    if return_result:
        return model, float(best_metric), result
    return model, float(best_metric)
