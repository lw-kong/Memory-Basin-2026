"""Train from a JSON config with explicit CLI overrides; never overwrite a run."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import traceback
from typing import get_type_hints, get_args

from config import TrainConfig, preset_defaults, resolve_seed


def validate_config(config):
    for name in ('hidden_size', 'num_layers', 'bptt_len', 'batch_size', 'chunk_stride',
                 'epochs', 'train_steps', 'warm_steps', 'val_steps', 'val_repeats',
                 'reference_steps', 'cpu_threads'):
        if getattr(config, name) < 1:
            raise ValueError(f'{name} must be positive')
    if config.data_offset < 0 or config.train_steps < config.bptt_len:
        raise ValueError('Invalid offset or training length')
    if config.reference_steps > config.train_steps:
        raise ValueError('reference_steps must not exceed train_steps')
    if not 0 <= config.rollout_loss_steps < config.bptt_len:
        raise ValueError('rollout_loss_steps must be smaller than bptt_len')
    for key, value in asdict(config).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
    if config.lr <= 0 or config.lr_decay <= 0 or min(config.training_noise, config.weight_decay, config.rollout_loss_weight) < 0:
        raise ValueError('Invalid optimizer/noise/loss parameters')
    if config.data_source not in ('mat', 'synthetic'):
        raise ValueError('data_source must be mat or synthetic')
    if config.data_source == 'mat' and not config.mat_indices:
        raise ValueError('MAT runs require explicit mat_indices')
    if config.data_source == 'synthetic' and not config.attractor_ids:
        raise ValueError('Synthetic runs require attractor_ids')
    if config.data_source == 'synthetic' and config.dim != 3:
        raise ValueError('Synthetic generators support dim=3 only')
    if config.dt <= 0 or config.divergence_threshold <= 0:
        raise ValueError('dt and divergence_threshold must be positive')
    if config.run_name is not None and (Path(config.run_name).name != config.run_name or config.run_name in ('.', '..')):
        raise ValueError('run_name must be one directory name')


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    for key, annotation in get_type_hints(TrainConfig).items():
        value_type = next((t for t in get_args(annotation) if t is not type(None)), annotation)
        opts = {'default': argparse.SUPPRESS}
        if annotation is bool:
            opts['action'] = argparse.BooleanOptionalAction
        elif getattr(annotation, '__origin__', None) is list or getattr(value_type, '__origin__', None) is list:
            opts.update(type=get_args(value_type)[0] if get_args(value_type) else value_type, nargs='+')
        else:
            opts['type'] = value_type
        parser.add_argument('--' + key.replace('_', '-'), **opts)
    args = vars(parser.parse_args(argv))
    path = args.pop('config', None)
    payload = json.loads(path.read_text(encoding='utf-8')) if path else {}
    payload.update(args)
    unknown = set(payload) - set(TrainConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f'Unknown config fields: {sorted(unknown)}')
    merged = preset_defaults(payload.get('preset', 'K3'))
    merged.update(payload)
    config = TrainConfig(**merged)
    config.seed = resolve_seed(config.seed)
    validate_config(config)
    return config


def execute(config):
    import torch
    from artifacts import make_run_dir, save_run_artifacts, checkpoint_payload, save_history_csv
    from attractor_data import resolve_data_path
    from model import ZoneoutLSTM, model_kwargs
    from runtime import write_json, provenance, Heartbeat
    from train import train_lstm, resolve_device
    validate_config(config)
    resolve_device(config.device)
    # Validate model options before creating an output directory; reset RNG in train_lstm.
    ZoneoutLSTM(**model_kwargs(config))
    if config.data_source == 'mat':
        config.data_path = str(resolve_data_path(config.data_path).resolve())
    torch.set_num_threads(config.cpu_threads)
    run_dir = make_run_dir(config)
    started = time.monotonic()
    write_json(run_dir / 'config.json', asdict(config))
    write_json(run_dir / 'status.json', {'state': 'running', 'pid': __import__('os').getpid()})
    print(f'run_dir={run_dir}', flush=True)

    def callback(model, cfg, bundle, history, best_state, best_metric, best_epoch):
        payload = checkpoint_payload(model, cfg, bundle['normalization'], bundle['reference_trajectories'],
                                     history, {'best_metric': best_metric, 'best_epoch': best_epoch})
        for name, state in [('checkpoint_last.pt', model.state_dict()), ('checkpoint_best.pt', best_state)]:
            if name == 'checkpoint_best.pt' and best_epoch != len(history) and (run_dir / name).exists():
                continue
            payload['model_state_dict'] = state
            tmp = run_dir / (name + '.tmp')
            torch.save(payload, tmp)
            tmp.replace(run_dir / name)
        save_history_csv(run_dir / 'metrics.csv', history)
        write_json(run_dir / 'status.json', {'state': 'running', 'epoch': len(history),
                   'total_epochs': cfg.epochs, 'best_metric': best_metric, 'elapsed_s': time.monotonic()-started})

    try:
        with Heartbeat():
            provenance(run_dir, config.data_path if config.data_source == 'mat' else None)
            model, metric, result = train_lstm(config, return_result=True, epoch_callback=callback)
            save_run_artifacts(run_dir, model, result)
            write_json(run_dir / 'parameters.json', {
                'total': sum(p.numel() for p in model.parameters()),
                'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'readout_trainable': sum(p.numel() for p in model.readout.parameters() if p.requires_grad),
                'parameters': [{'name': n, 'shape': list(p.shape), 'trainable': p.requires_grad}
                               for n, p in model.named_parameters()]})
        write_json(run_dir / 'status.json', {'state': 'completed', 'epochs': len(result['history']),
                   'best_metric': metric, 'elapsed_s': time.monotonic()-started})
    except BaseException as exc:
        write_json(run_dir / 'status.json', {'state': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                   'error': repr(exc), 'traceback': traceback.format_exc(), 'elapsed_s': time.monotonic()-started})
        raise
    print(f'completed best_metric={metric:.6f} elapsed={time.monotonic()-started:.1f}s', flush=True)
    return run_dir


if __name__ == '__main__':
    execute(parse_config())
