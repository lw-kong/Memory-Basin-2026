"""Training and closed-loop validation for LSTM multi-attractor memory."""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from attractor_data import prepare_training_bundle
from config import TrainConfig, resolve_seed
from inference import closed_loop_run
from model import ZoneoutLSTM, model_kwargs
from torch.nn.utils import parametrize


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu explicitly')
    return torch.device(name)


def _add_noise(x: torch.Tensor, std: float) -> torch.Tensor:
    return x if std <= 0 else x + std * torch.randn_like(x)


def _rollout_loss(
    model: ZoneoutLSTM,
    start_input: torch.Tensor,
    hc,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    preds = []
    u = start_input
    for _ in range(targets.size(1)):
        y, hc = model.forward_step(u, hc)
        preds.append(y)
        u = y
    return criterion(torch.stack(preds, dim=1), targets)


def train_one_epoch(model: ZoneoutLSTM, loader: DataLoader, config: TrainConfig, device: torch.device, optimizer) -> dict:
    model.train()
    criterion = nn.MSELoss()
    total = {"train_loss": 0.0, "train_tf_loss": 0.0, "train_rollout_loss": 0.0, "count": 0}
    started = last_log = time.monotonic()
    for batch_i, (inputs, targets) in enumerate(loader, 1):
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        noisy_inputs = _add_noise(inputs, config.training_noise)
        with parametrize.cached():
            preds, hc = model(noisy_inputs)
            tf_loss = criterion(preds, targets)
            rollout_loss = inputs.new_zeros(())
            steps = min(config.rollout_loss_steps, inputs.size(1) - 1)
            if steps > 0 and config.rollout_loss_weight > 0:
                prefix_len = inputs.size(1) - steps
                _, warm_hc = model(noisy_inputs[:, :prefix_len, :])
                rollout_loss = _rollout_loss(model, inputs[:, prefix_len, :], warm_hc,
                                             targets[:, prefix_len:, :], criterion)
        loss = tf_loss + config.rollout_loss_weight * rollout_loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        batch_count = int(inputs.size(0))
        total["train_loss"] += float(loss.item()) * batch_count
        total["train_tf_loss"] += float(tf_loss.item()) * batch_count
        total["train_rollout_loss"] += float(rollout_loss.item()) * batch_count
        total["count"] += batch_count
        if time.monotonic() - last_log >= 15:
            print(f'train batches={batch_i}/{len(loader)} elapsed={time.monotonic()-started:.1f}s', flush=True)
            last_log = time.monotonic()
    count = max(total.pop("count"), 1)
    return {key: value / count for key, value in total.items()}


@torch.no_grad()
def validate_teacher_forced(model: ZoneoutLSTM, validation_segments: np.ndarray, device: torch.device) -> list[float]:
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
    model: ZoneoutLSTM,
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
            pred = out["trajectory_normalized"]
            finite = bool(np.isfinite(pred).all())
            max_abs_error = float(np.nanmax(np.abs(pred - target))) if pred.size else math.inf
            diverged = (not finite) or max_abs_error > config.divergence_threshold
            score, per_dim, error_t = _nrmse_components(pred, target)
            raw_score = score
            if diverged:
                score = (score if np.isfinite(score) else 0.0) + 1000.0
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
                    "final_h": out["final_hc"][0].numpy(),
                    "final_c": out["final_hc"][1].numpy(),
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


def train_lstm(
    config: TrainConfig | dict,
    return_result: bool = False,
    initial_state_dict: dict[str, torch.Tensor] | None = None,
    resume_from: str | None = None,
    epoch_callback=None,
):
    """Train one shared LSTM and return `(model, closed_loop_validation_metric)`."""
    if isinstance(config, dict):
        config = TrainConfig(**config)
    config.seed = resolve_seed(config.seed)
    set_seed(config.seed)
    device = resolve_device(config.device)
    bundle = prepare_training_bundle(config)
    if len(bundle['dataset']) == 0:
        raise ValueError('Training data do not contain a complete BPTT chunk')
    sampler_rng = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(bundle["dataset"], batch_size=config.batch_size, shuffle=True,
                        drop_last=False, generator=sampler_rng)
    model = ZoneoutLSTM(**model_kwargs(config)).to(device)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)
    # LoRA consumes extra initialization draws; keep subsequent training noise paired.
    set_seed((config.seed + 1) % (2**32))
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config.lr_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    best_validation = None

    started = time.monotonic()
    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch(model, loader, config, device, optimizer)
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
            f"val_cl_mean={record['val_cl_nrmse_mean']:.4f} | val_cl_max={record['val_cl_nrmse_max']:.4f} | "
            f"elapsed={time.monotonic()-started:.1f}s", flush=True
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
        if epoch_callback is not None:
            epoch_callback(model, config, bundle, history, best_state, best_metric, best_epoch)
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
    result = {
        "config": config,
        "bundle": bundle,
        "history": history,
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "best_state_dict": best_state,
        "last_state_dict": last_state,
        "validation": best_validation,
        "resume_from": resume_from,
    }
    model.training_result = result
    if return_result:
        return model, float(best_metric), result
    return model, float(best_metric)
