#!/usr/bin/env python3
"""Train one index-free vanilla RNN multi-attractor memory run."""

from __future__ import annotations

import argparse

from artifacts import make_run_dir, save_run_artifacts
from config import PRESETS, TrainConfig, preset_defaults, resolve_seed
from plots import save_all_figures
from train import train_rnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train closed-loop vanilla RNN multi-attractor memory")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="K3")
    parser.add_argument("--attractors", nargs="+", default=None, help="Synthetic attractor IDs")
    parser.add_argument("--data-source", choices=["synthetic", "mat"], default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--mat-indices", type=int, nargs="+", default=None, help="1-based data_all indices")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument(
        "--leak-rate",
        type=float,
        default=1.0,
        help="Leaky integration rho: h<-(1-rho)*h+rho*tanh(...); 1.0 = standard RNN",
    )
    parser.add_argument(
        "--rnn-weight-sparsity",
        type=float,
        default=0.0,
        help="Fraction of recurrent weight_hh entries set to 0 after init in [0,1); 0=dense",
    )
    parser.add_argument(
        "--recurrent-init-spectral-radius",
        type=float,
        default=None,
        help="Optional target ρ for weight_hh after init/sparsify; default restores pre-sparsity ρ",
    )
    parser.add_argument(
        "--recurrent-update-rank",
        type=int,
        default=None,
        help="Recurrent update mode: omitted=full training, 0=frozen weight_hh, >0=low-rank update",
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
        default=True,
        help="Train or freeze the first layer's input-to-hidden weight",
    )
    parser.add_argument(
        "--train-recurrent-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train or freeze all RNNCell bias_ih and bias_hh parameters",
    )
    parser.add_argument(
        "--train-recurrent-bias-scales",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train one positive scalar gain per frozen RNNCell bias vector",
    )
    parser.add_argument(
        "--train-input-weight-scale",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train a positive scalar gain on a frozen first-layer input weight",
    )
    parser.add_argument(
        "--train-recurrent-weight-scales",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train one positive scalar gain per frozen recurrent matrix",
    )
    parser.add_argument(
        "--train-inter-layer-weight-scales",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train one positive scalar gain per frozen inter-layer matrix",
    )
    parser.add_argument(
        "--inter-layer-update-rank",
        type=int,
        default=None,
        help="Stacked-layer weight_ih mode: omitted=full training, 0=frozen, >0=low-rank update",
    )
    parser.add_argument(
        "--inter-layer-update-alpha",
        type=float,
        default=None,
        help="Inter-layer low-rank update alpha; defaults to rank",
    )
    parser.add_argument("--bptt-len", type=int, default=16)
    parser.add_argument("--rollout-loss-steps", type=int, default=1)
    parser.add_argument("--rollout-loss-weight", type=float, default=0.2)
    parser.add_argument("--training-noise", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm; 0 or negative disables clipping")
    parser.add_argument("--train-steps", type=int, default=6000)
    parser.add_argument("--warm-steps", type=int, default=50)
    parser.add_argument("--val-steps", type=int, default=300)
    parser.add_argument("--val-repeats", type=int, default=1, help="Validation warm+rollout windows per attractor")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed = resolve_seed(args.seed)
    preset = preset_defaults(args.preset)
    attractor_ids = args.attractors or preset["attractor_ids"]
    data_source = args.data_source if args.data_source is not None else preset["data_source"]
    data_path = args.data_path if args.data_path is not None else preset["data_path"]
    mat_indices = args.mat_indices if args.mat_indices is not None else preset["mat_indices"]
    config = TrainConfig(
        preset=args.preset,
        attractor_ids=attractor_ids,
        data_source=data_source,
        data_path=data_path,
        mat_indices=mat_indices,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        leak_rate=args.leak_rate,
        rnn_weight_sparsity=args.rnn_weight_sparsity,
        recurrent_init_spectral_radius=args.recurrent_init_spectral_radius,
        recurrent_update_rank=args.recurrent_update_rank,
        recurrent_update_alpha=args.recurrent_update_alpha,
        train_input_weight=args.train_input_weight,
        train_recurrent_bias=args.train_recurrent_bias,
        train_recurrent_bias_scales=args.train_recurrent_bias_scales,
        train_input_weight_scale=args.train_input_weight_scale,
        train_recurrent_weight_scales=args.train_recurrent_weight_scales,
        train_inter_layer_weight_scales=args.train_inter_layer_weight_scales,
        inter_layer_update_rank=args.inter_layer_update_rank,
        inter_layer_update_alpha=args.inter_layer_update_alpha,
        bptt_len=args.bptt_len,
        rollout_loss_steps=args.rollout_loss_steps,
        rollout_loss_weight=args.rollout_loss_weight,
        training_noise=args.training_noise,
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_stride=args.chunk_stride,
        lr=args.lr,
        grad_clip=args.grad_clip,
        train_steps=args.train_steps,
        warm_steps=args.warm_steps,
        val_steps=args.val_steps,
        val_repeats=args.val_repeats,
        patience=args.patience,
        seed=seed,
        device=args.device,
        run_name=args.run_name,
    )
    if args.runs_dir:
        config.runs_dir = args.runs_dir

    run_dir = make_run_dir(config)
    print(f"run_dir={run_dir}")
    model, metric, result = train_rnn(config, return_result=True)
    save_run_artifacts(run_dir, model, result)
    save_all_figures(run_dir, result)
    print(f"best closed-loop validation metric = {metric:.6f}")
    print(f"artifacts saved to {run_dir}")


if __name__ == "__main__":
    main()
