#!/usr/bin/env python3
"""Continue training from an existing vanilla RNN checkpoint with new training options."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from artifacts import load_checkpoint, make_run_dir, save_run_artifacts
from config import TrainConfig, config_from_dict, resolve_seed
from model import (
    inter_layer_update_alpha_from_state_dict,
    inter_layer_update_rank_from_state_dict,
    recurrent_update_alpha_from_state_dict,
    recurrent_update_rank_from_state_dict,
    state_dict_has_inter_layer_update,
    state_dict_has_recurrent_update,
)
from plots import save_all_figures
from train import train_rnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume vanilla RNN multi-attractor training from a checkpoint")
    parser.add_argument("checkpoint", help="Path to checkpoint_best.pt or checkpoint_last.pt")
    parser.add_argument("--epochs", type=int, default=None, help="Additional epochs to train")
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-decay", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument(
        "--leak-rate",
        type=float,
        default=None,
        help="Override leaky integration rho (does not change weight shapes)",
    )
    parser.add_argument(
        "--recurrent-update-rank",
        type=int,
        default=None,
        help="For ordinary checkpoints: 0 freezes weight_hh, >0 starts a low-rank update",
    )
    parser.add_argument(
        "--recurrent-update-alpha",
        type=float,
        default=None,
        help="Low-rank update alpha; defaults to rank",
    )
    parser.add_argument(
        "--train-input-weight",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train or freeze the first layer's input-to-hidden weight",
    )
    parser.add_argument(
        "--train-recurrent-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train or freeze all RNNCell bias_ih and bias_hh parameters",
    )
    parser.add_argument(
        "--train-recurrent-bias-scales",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train one positive scalar gain per frozen RNNCell bias vector",
    )
    parser.add_argument(
        "--train-input-weight-scale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train a positive scalar gain on a frozen first-layer input weight",
    )
    parser.add_argument(
        "--train-recurrent-weight-scales",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train one positive scalar gain per frozen recurrent matrix",
    )
    parser.add_argument(
        "--train-inter-layer-weight-scales",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train one positive scalar gain per frozen inter-layer matrix",
    )
    parser.add_argument(
        "--inter-layer-update-rank",
        type=int,
        default=None,
        help="For stacked-layer weight_ih: omitted=full, 0=frozen, >0=low-rank update",
    )
    parser.add_argument(
        "--inter-layer-update-alpha",
        type=float,
        default=None,
        help="Inter-layer low-rank update alpha; defaults to rank",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--bptt-len", type=int, default=None)
    parser.add_argument("--chunk-stride", type=int, default=None)
    parser.add_argument("--training-noise", type=float, default=None)
    parser.add_argument("--rollout-loss-steps", type=int, default=None)
    parser.add_argument("--rollout-loss-weight", type=float, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--warm-steps", type=int, default=None)
    parser.add_argument("--val-steps", type=int, default=None)
    parser.add_argument("--val-repeats", type=int, default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--mat-indices", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None, help="Override checkpoint seed")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def apply_overrides(config: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    if args.runs_dir is None:
        # Do not inherit a checkpoint's runs_dir, which may come from another OS/path.
        config.runs_dir = str(Path(__file__).resolve().parent / "runs")
    overrides = {
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "lr_decay": args.lr_decay,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "leak_rate": args.leak_rate,
        "recurrent_update_rank": args.recurrent_update_rank,
        "recurrent_update_alpha": args.recurrent_update_alpha,
        "train_input_weight": args.train_input_weight,
        "train_recurrent_bias": args.train_recurrent_bias,
        "train_recurrent_bias_scales": args.train_recurrent_bias_scales,
        "train_input_weight_scale": args.train_input_weight_scale,
        "train_recurrent_weight_scales": args.train_recurrent_weight_scales,
        "train_inter_layer_weight_scales": args.train_inter_layer_weight_scales,
        "inter_layer_update_rank": args.inter_layer_update_rank,
        "inter_layer_update_alpha": args.inter_layer_update_alpha,
        "batch_size": args.batch_size,
        "bptt_len": args.bptt_len,
        "chunk_stride": args.chunk_stride,
        "training_noise": args.training_noise,
        "rollout_loss_steps": args.rollout_loss_steps,
        "rollout_loss_weight": args.rollout_loss_weight,
        "train_steps": args.train_steps,
        "warm_steps": args.warm_steps,
        "val_steps": args.val_steps,
        "val_repeats": args.val_repeats,
        "data_path": args.data_path,
        "mat_indices": args.mat_indices,
        "device": args.device,
        "run_name": args.run_name,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)
    if args.seed is not None:
        config.seed = args.seed
    elif config.seed is None:
        config.seed = resolve_seed(None)
    return config


def mark_resume_run_name(config: TrainConfig) -> None:
    suffix = "_resume"
    if config.run_name:
        if not config.run_name.endswith(suffix):
            config.run_name = f"{config.run_name}{suffix}"
        return
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    config.run_name = f"{stamp}_{config.preset}_h{config.hidden_size}_L{config.num_layers}{suffix}"


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, map_location=torch.device("cpu"))
    checkpoint_state = checkpoint["raw"]["model_state_dict"]
    if state_dict_has_recurrent_update(checkpoint_state):
        checkpoint_rank = recurrent_update_rank_from_state_dict(checkpoint_state)
        if args.recurrent_update_rank is not None and args.recurrent_update_rank != checkpoint_rank:
            raise ValueError(
                "Cannot change recurrent update rank when resuming a parametrized checkpoint "
                f"(checkpoint={checkpoint_rank}, requested={args.recurrent_update_rank})"
            )
        checkpoint_alpha = recurrent_update_alpha_from_state_dict(checkpoint_state)
        if checkpoint_alpha is None:
            checkpoint_alpha = checkpoint["config"].get("recurrent_update_alpha")
        checkpoint_alpha = checkpoint_rank if checkpoint_alpha is None else checkpoint_alpha
        if (
            args.recurrent_update_alpha is not None
            and float(args.recurrent_update_alpha) != float(checkpoint_alpha)
        ):
            raise ValueError(
                "Cannot change recurrent update alpha when resuming a parametrized checkpoint "
                f"(checkpoint={checkpoint_alpha}, requested={args.recurrent_update_alpha})"
            )
    if state_dict_has_inter_layer_update(checkpoint_state):
        checkpoint_rank = inter_layer_update_rank_from_state_dict(checkpoint_state)
        if args.inter_layer_update_rank is not None and args.inter_layer_update_rank != checkpoint_rank:
            raise ValueError(
                "Cannot change inter-layer update rank when resuming a parametrized checkpoint "
                f"(checkpoint={checkpoint_rank}, requested={args.inter_layer_update_rank})"
            )
        checkpoint_alpha = inter_layer_update_alpha_from_state_dict(checkpoint_state)
        if checkpoint_alpha is None:
            checkpoint_alpha = checkpoint["config"].get("inter_layer_update_alpha")
        checkpoint_alpha = checkpoint_rank if checkpoint_alpha is None else checkpoint_alpha
        if (
            args.inter_layer_update_alpha is not None
            and float(args.inter_layer_update_alpha) != float(checkpoint_alpha)
        ):
            raise ValueError(
                "Cannot change inter-layer update alpha when resuming a parametrized checkpoint "
                f"(checkpoint={checkpoint_alpha}, requested={args.inter_layer_update_alpha})"
            )
    config = config_from_dict(checkpoint["config"])
    config = apply_overrides(config, args)
    mark_resume_run_name(config)

    run_dir = make_run_dir(config)
    print(f"resume_from={checkpoint_path}")
    print(f"run_dir={run_dir}")
    model, metric, result = train_rnn(
        config,
        return_result=True,
        initial_state_dict=checkpoint["raw"]["model_state_dict"],
        resume_from=str(checkpoint_path),
    )
    save_run_artifacts(run_dir, model, result)
    save_all_figures(run_dir, result)
    print(f"best continued-training metric = {metric:.6f}")
    print(f"artifacts saved to {run_dir}")


if __name__ == "__main__":
    main()
