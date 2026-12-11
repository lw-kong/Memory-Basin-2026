#!/usr/bin/env python3
"""Optuna/TPE hyperparameter search for closed-loop vanilla RNN stability."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from artifacts import make_run_dir, save_run_artifacts
from config import PRESETS, TrainConfig, config_to_dict, config_from_dict, preset_defaults, resolve_seed
from plots import save_all_figures
from train import train_rnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna search for vanilla RNN multi-attractor memory")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="K3")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--trial-epochs", type=int, default=15)
    parser.add_argument("--trial-patience", type=int, default=12, help="Early-stopping patience for each Optuna trial")
    parser.add_argument("--full-epochs", type=int, default=60)
    parser.add_argument("--full-patience", type=int, default=12, help="Early-stopping patience for --retrain-best")
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--val-steps", type=int, default=200)
    parser.add_argument("--warm-steps", type=int, default=40)
    parser.add_argument("--val-repeats", type=int, default=1, help="Validation warm+rollout windows per attractor")
    parser.add_argument("--data-path", default=None, help="Override preset data path for mat presets")
    parser.add_argument("--mat-indices", type=int, nargs="+", default=None, help="Override preset 1-based data_all indices")
    parser.add_argument(
        "--recurrent-update-rank",
        type=int,
        default=None,
        help="Fixed recurrent update mode for all trials: omitted=full, 0=frozen, >0=low-rank",
    )
    parser.add_argument("--recurrent-update-alpha", type=float, default=None, help="Defaults to rank")
    parser.add_argument(
        "--train-input-weight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train or freeze the first layer input weight in all trials",
    )
    parser.add_argument(
        "--train-recurrent-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train or freeze all RNNCell biases in all trials",
    )
    parser.add_argument(
        "--train-recurrent-bias-scales",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train one positive gain per frozen RNNCell bias in all trials",
    )
    parser.add_argument(
        "--train-input-weight-scale",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--train-recurrent-weight-scales",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--train-inter-layer-weight-scales",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--inter-layer-update-rank", type=int, default=None)
    parser.add_argument("--inter-layer-update-alpha", type=float, default=None)
    parser.add_argument(
        "--rnn-weight-sparsity",
        type=float,
        default=0.0,
        help="Fixed recurrent weight_hh sparsity for all trials; 0=dense",
    )
    parser.add_argument(
        "--recurrent-init-spectral-radius",
        type=float,
        default=None,
        help="Fixed target ρ for weight_hh after init/sparsify; default restores pre-sparsity ρ",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--runs-dir", default=str(Path(__file__).resolve().parent / "runs"))
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--retrain-best", action="store_true")
    return parser.parse_args()


def suggest_config(trial, base: TrainConfig) -> TrainConfig:
    hidden_size = trial.suggest_int("hidden_size", 64, 512, log=True)
    num_layers = trial.suggest_int("num_layers", 1, 3)
    lr = trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True)
    bptt_len = trial.suggest_int("bptt_len", 24, 40, log=True)
    rollout_loss_steps = trial.suggest_int("rollout_loss_steps", 1, 10)
    training_noise = trial.suggest_categorical("training_noise", [0.0, 3e-4, 1e-3, 3e-3, 1e-2])
    rollout_loss_weight = trial.suggest_float("rollout_loss_weight", 0.05, 1.0, log=True)
    return config_from_params(
        {
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "learning_rate": lr,
            "bptt_len": bptt_len,
            "rollout_loss_steps": rollout_loss_steps,
            "training_noise": training_noise,
            "rollout_loss_weight": rollout_loss_weight,
        },
        base,
        seed_offset=trial.number,
    )


def config_from_params(params: dict, base: TrainConfig, seed_offset: int = 0) -> TrainConfig:
    payload = config_to_dict(base)
    payload.update(
        {
            "hidden_size": int(params["hidden_size"]),
            "num_layers": int(params["num_layers"]),
            "lr": float(params["learning_rate"]),
            "bptt_len": int(params["bptt_len"]),
            "rollout_loss_steps": int(params["rollout_loss_steps"]),
            "training_noise": float(params["training_noise"]),
            "rollout_loss_weight": float(params["rollout_loss_weight"]),
            "seed": resolve_seed(base.seed) + seed_offset,
            "run_name": None,
        }
    )
    return config_from_dict(payload)


def good_ranges(study, top_fraction: float = 0.2) -> dict:
    complete = [t for t in study.trials if t.value is not None and np.isfinite(t.value)]
    if not complete:
        return {}
    complete.sort(key=lambda t: t.value)
    good = complete[: max(1, int(np.ceil(len(complete) * top_fraction)))]
    params = sorted({key for trial in good for key in trial.params})
    summary = {}
    for key in params:
        vals = [trial.params[key] for trial in good if key in trial.params]
        if vals and all(isinstance(v, (int, float, bool)) for v in vals):
            arr = np.asarray(vals, dtype=float)
            summary[key] = {"min": float(arr.min()), "median": float(np.median(arr)), "max": float(arr.max())}
        else:
            counts = {str(v): vals.count(v) for v in sorted(set(vals), key=str)}
            summary[key] = counts
    return summary


def main() -> None:
    try:
        import optuna
        from optuna.importance import get_param_importances
    except ImportError as exc:
        raise SystemExit("Optuna is required: pip install optuna") from exc

    args = parse_args()
    seed = resolve_seed(args.seed)
    study_name = args.study_name or datetime.now().strftime("rnn_multi_%Y%m%dT%H%M%S")
    search_dir = Path(args.runs_dir) / study_name
    search_dir.mkdir(parents=True, exist_ok=False)
    storage = f"sqlite:///{search_dir / 'study.db'}"
    preset = preset_defaults(args.preset)

    base = TrainConfig(
        preset=args.preset,
        attractor_ids=preset["attractor_ids"],
        data_source=preset["data_source"],
        data_path=args.data_path if args.data_path is not None else preset["data_path"],
        mat_indices=args.mat_indices if args.mat_indices is not None else preset["mat_indices"],
        epochs=args.trial_epochs,
        patience=args.trial_patience,
        train_steps=args.train_steps,
        val_steps=args.val_steps,
        warm_steps=args.warm_steps,
        val_repeats=args.val_repeats,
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
        rnn_weight_sparsity=args.rnn_weight_sparsity,
        recurrent_init_spectral_radius=args.recurrent_init_spectral_radius,
        seed=seed,
        device=args.device,
        runs_dir=args.runs_dir,
    )

    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )

    def objective(trial) -> float:
        config = suggest_config(trial, base)
        _model, metric = train_rnn(config)
        trial.report(metric, step=0)
        return metric

    study.optimize(objective, n_trials=args.n_trials)
    trials_df = study.trials_dataframe()
    trials_df.to_csv(search_dir / "trials.csv", index=False)

    best_config = config_from_params(study.best_params, base, seed_offset=100000)
    best_config.epochs = args.full_epochs
    best_config.patience = args.full_patience
    (search_dir / "best_config.json").write_text(json.dumps(config_to_dict(best_config), indent=2), encoding="utf-8")

    importances = get_param_importances(study) if len(study.trials) > 1 else {}
    ranges = good_ranges(study)
    summary = {
        "study_name": study_name,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "importances": importances,
        "good_ranges_top_20pct": ranges,
        "study_db": str(search_dir / "study.db"),
        "model_type": "vanilla_rnn",
    }
    (search_dir / "param_importances.json").write_text(json.dumps(importances, indent=2), encoding="utf-8")
    (search_dir / "study_summary.md").write_text(
        "# Optuna Study Summary\n\n"
        f"- Best value: `{study.best_value:.6g}`\n"
        f"- Best params: `{json.dumps(study.best_params)}`\n"
        f"- Study DB: `{search_dir / 'study.db'}`\n\n"
        "## Good Ranges Top 20%\n\n"
        f"```json\n{json.dumps(ranges, indent=2)}\n```\n",
        encoding="utf-8",
    )
    (search_dir / "study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if args.retrain_best:
        run_dir = make_run_dir(best_config)
        model, metric, result = train_rnn(best_config, return_result=True)
        save_run_artifacts(run_dir, model, result)
        save_all_figures(run_dir, result)
        print(f"retrained best metric={metric:.6f} | run_dir={run_dir}")


if __name__ == "__main__":
    main()
