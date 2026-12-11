"""Periodic-memory validation and finite-resolution basin pilots in (h,c)."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import threading
import time
import numpy as np
import torch
from torch.nn.utils import parametrize

from artifacts import load_checkpoint
from classification import classify_trajectory
from runtime import write_json, json_safe, provenance, sha256, Heartbeat
from train import resolve_device

_CTX = None
_GEOMETRY = None
_STOP_FILE = None


def init_worker(checkpoint, device, precision, period, threshold, steps, skip, geometry=None, stop_file=None):
    global _CTX, _GEOMETRY, _STOP_FILE
    torch.set_num_threads(1)
    loaded = load_checkpoint(checkpoint)
    model = loaded['model'].to(device=resolve_device(device), dtype=getattr(torch, precision)).eval()
    refs = loaded['reference_trajectories']
    if period > len(refs[0]):
        raise ValueError('reference-period exceeds saved reference length')
    if not np.isfinite(refs).all():
        raise ValueError('Saved reference contains nonfinite values')
    _CTX = (model, refs[:, :period], threshold, steps, skip)
    _GEOMETRY = geometry
    _STOP_FILE = Path(stop_file) if stop_file else None


@torch.no_grad()
def autonomous(model, hc, steps):
    """x=(h,c), u=readout(h); F consumes u. Output is readout(h_next)."""
    outputs = []
    with parametrize.cached():
        for step in range(steps):
            if step % 100 == 0 and _STOP_FILE is not None and _STOP_FILE.exists():
                raise InterruptedError('Evaluation STOP file detected')
            u = model.readout(hc[0][-1])
            y, hc = model.forward_step(u, hc)
            outputs.append(y.squeeze(0).cpu().numpy())
    return np.asarray(outputs), hc


@torch.no_grad()
def capture(model, reference, phase, warm, settle):
    param = next(model.parameters())
    cue = reference[(phase + np.arange(warm)) % len(reference)]
    hc = model.init_hidden(device=param.device, dtype=param.dtype)
    with parametrize.cached():
        for u in cue:
            _, hc = model.forward_step(torch.as_tensor(u, device=param.device, dtype=param.dtype), hc)
        if settle:
            _, hc = autonomous(model, hc, settle)
    return hc


def evaluate_task(task):
    model, refs, threshold, steps, skip = _CTX
    param = next(model.parameters())
    if task['kind'] == 'memory':
        hc = capture(model, refs[task['target']], task['phase'], task['warm'], 0)
    else:
        h, c, directions = _GEOMETRY
        state = np.concatenate([h.ravel(), c.ravel()]) + directions @ task['coordinates']
        hc = tuple(torch.as_tensor(x, device=param.device, dtype=param.dtype) for x in
                   (state[:h.size].reshape(h.shape), state[h.size:].reshape(c.shape)))
    initial = tuple(x.detach().cpu().numpy() for x in hc)
    pred, _ = autonomous(model, hc, steps)
    finite = bool(np.isfinite(pred).all())
    tail = pred[skip:]
    halves = np.array_split(tail, 2)
    matches = [classify_trajectory(part, refs, threshold=threshold) for part in (tail, *halves)]
    label = matches[0].attractor_i
    consistent = finite and label >= 0 and all(m.attractor_i == label for m in matches)
    return {'id': task['id'], 'target': task.get('target', -1), 'phase': task.get('phase', -1),
            'label': label if consistent else -1, 'full_tail_label': label,
            'half_labels': [m.attractor_i for m in matches[1:]], 'finite': finite,
            'consistent': consistent, 'best_nrmse': matches[0].best_nrmse,
            'half_nrmse': [m.best_nrmse for m in matches[1:]],
            'all_best_nrmse': matches[0].all_best_nrmse.tolist(),
            'h_norm': float(np.linalg.norm(initial[0])), 'c_norm': float(np.linalg.norm(initial[1])),
            'max_abs_output': float(np.max(np.abs(pred))),
            # One representative trajectory/state per memory (phase 0).
            'trajectory': pred if task['kind'] == 'memory' and task['phase'] == 0 else None,
            'initial': initial if task['kind'] == 'memory' and task['phase'] == 0 else None}


def main(argv=None):
    global _GEOMETRY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--mode', choices=['memory', 'basin'], default='memory')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--precision', choices=['float32', 'float64'], default='float32')
    p.add_argument('--reference-period', type=int, default=200)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--n-steps', type=int, default=2000)
    p.add_argument('--classify-skip', type=int, default=1000)
    p.add_argument('--warm-len', type=int, default=50)
    p.add_argument('--phases', type=int, default=4)
    p.add_argument('--center-attractor', type=int, default=0)
    p.add_argument('--center-phase', type=int, default=0)
    p.add_argument('--settle-steps', type=int, default=400)
    p.add_argument('--direction-space', choices=['h', 'c', 'h+c'], default='h+c')
    p.add_argument('--grid-n', type=int, default=21)
    p.add_argument('--span', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=1201)
    p.add_argument('--log-interval', type=float, default=20.0, help='Progress log interval in seconds (default: 20)')
    p.add_argument('--plot', action='store_true', help='After a basin scan, plot saved labels and NRMSE')
    args = p.parse_args(argv)
    if args.plot and args.mode != 'basin':
        p.error('--plot is supported for --mode basin only')
    if not np.isfinite(args.log_interval) or args.log_interval <= 0:
        p.error('log-interval must be finite and positive')
    if args.workers < 1 or args.warm_len < 1 or args.reference_period < 2 or args.phases < 1:
        p.error('workers/warm/period/phases out of range')
    if args.device == 'cuda' and args.workers != 1:
        p.error('GPU evaluation requires --workers 1')
    if args.classify_skip < 0 or args.n_steps-args.classify_skip < 2*args.reference_period:
        p.error('Each tail half must contain at least one reference period')
    if args.grid_n < 2 or not np.isfinite(args.span) or args.span <= 0 or not np.isfinite(args.threshold) or args.threshold <= 0 or args.settle_steps < 0:
        p.error('Invalid grid/span/threshold/settle steps')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    print(f'{args.mode} phase=loading_checkpoint checkpoint={args.checkpoint}', flush=True)
    init_worker(str(args.checkpoint), args.device, args.precision, args.reference_period,
                args.threshold, args.n_steps, args.classify_skip, stop_file=args.output.resolve() / 'STOP')
    model, refs, *_ = _CTX
    tasks, arrays = [], {}
    center_diagnostic = None
    if args.mode == 'memory':
        phases = np.unique(np.linspace(0, args.reference_period, args.phases, endpoint=False, dtype=int))
        for target in range(len(refs)):
            for phase in phases:
                tasks.append(dict(id=len(tasks), kind='memory', target=target, phase=int(phase), warm=args.warm_len))
    else:
        if not 0 <= args.center_attractor < len(refs):
            p.error('center-attractor outside saved references')
        print(f'basin phase=capture_center attractor={args.center_attractor} cue_phase={args.center_phase} '
              f'warm={args.warm_len} settle={args.settle_steps}', flush=True)
        hc = capture(model, refs[args.center_attractor], args.center_phase, args.warm_len, args.settle_steps)
        h, c = (x.cpu().numpy() for x in hc)
        center = np.concatenate([h.ravel(), c.ravel()])
        mask = np.ones(len(center), dtype=bool)
        if args.direction_space == 'h': mask[h.size:] = False
        if args.direction_space == 'c': mask[:h.size] = False
        if mask.sum() < 2: p.error('Need at least two state coordinates')
        rng = np.random.default_rng(args.seed)
        basis, _ = np.linalg.qr(rng.normal(size=(mask.sum(), 2)))
        directions = np.zeros((len(center), 2))
        directions[mask] = basis
        axis = np.linspace(-args.span, args.span, args.grid_n)
        arrays.update(center_h=h, center_c=c, directions=directions, axis=axis)
        _GEOMETRY = (h, c, directions)
        print(f'basin phase=check_center steps={args.n_steps}', flush=True)
        center_diagnostic = evaluate_task(dict(id=-1, kind='basin', coordinates=[0., 0.]))
        center_diagnostic.pop('trajectory')
        center_diagnostic.pop('initial')
        center_diagnostic['requested_attractor'] = args.center_attractor
        if center_diagnostic['label'] != args.center_attractor:
            print('Center does not sustain the requested memory under this diagnostic; recorded in config.', flush=True)
        for y in axis:
            for x in axis:
                tasks.append(dict(id=len(tasks), kind='basin', coordinates=[float(x), float(y)]))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta = {**vars(args), 'checkpoint_sha256': sha256(args.checkpoint), 'release': 'u=readout(h); update (h,c)',
            'metric': 'raw Euclidean concatenated (h,c)', 'classification': 'full tail and both halves agree',
            'total': len(tasks), 'center_diagnostic': center_diagnostic}
    # Save actual reference identity, not a directory-name inference.
    loaded_cfg = load_checkpoint(args.checkpoint)['config']
    meta['reference_labels'] = loaded_cfg.get('mat_indices') or loaded_cfg.get('attractor_ids')
    write_json(out / 'config.json', meta)
    started = time.monotonic()
    rows, representatives = [], {}
    phase, failed, scan_started = 'preparing', 0, None
    log_lock = threading.Lock()

    def progress_status(state='running'):
        now = time.monotonic()
        completed = len(rows)
        scan_elapsed = now - scan_started if scan_started is not None else 0.0
        rate = completed / scan_elapsed if scan_elapsed > 0 else 0.0
        eta = (len(tasks) - completed) / rate if phase == 'scanning' and rate > 0 else None
        return {'state': state, 'phase': phase, 'completed': completed, 'total': len(tasks),
                'percent': 100.0 * completed / len(tasks), 'failed': failed,
                'elapsed_s': now - started, 'rate_per_s': rate if phase == 'scanning' else None,
                'eta_s': eta}

    def report_progress():
        # Main-thread stage changes and the heartbeat must not interleave log lines.
        with log_lock:
            status = progress_status()
            rate = f"{status['rate_per_s']:.2f}/s" if status['rate_per_s'] is not None else 'n/a'
            eta = f"{status['eta_s']:.1f}s" if status['eta_s'] is not None else 'n/a'
            print(f"{args.mode} phase={status['phase']} completed={status['completed']}/{status['total']} "
                  f"({status['percent']:.1f}%) failed={status['failed']} elapsed={status['elapsed_s']:.1f}s "
                  f"rate={rate} eta={eta}", flush=True)

    def set_phase(value):
        nonlocal phase
        phase = value
        write_json(out / 'status.json', progress_status())
        report_progress()

    try:
        set_phase('preparing')
        with Heartbeat(report=report_progress, interval=args.log_interval):
            provenance(out)
            executor = None
            if args.workers > 1:
                executor = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                    initializer=init_worker, initargs=(str(args.checkpoint.resolve()), args.device, args.precision,
                        args.reference_period, args.threshold, args.n_steps, args.classify_skip, _GEOMETRY, out / 'STOP'))
            try:
                scan_started = time.monotonic()
                set_phase('scanning')
                # Collect completed points immediately, even if an earlier point is slow.
                results = (future.result() for future in as_completed(
                    [executor.submit(evaluate_task, task) for task in tasks])) if executor else map(evaluate_task, tasks)
                with (out / 'results.jsonl').open('w', encoding='utf-8') as stream:
                    import json
                    for row in results:
                        traj, initial = row.pop('trajectory'), row.pop('initial')
                        if traj is not None:
                            representatives[f"trajectory_{row['target']}"] = traj
                            representatives[f"h_{row['target']}"] = initial[0]
                            representatives[f"c_{row['target']}"] = initial[1]
                        rows.append(row)
                        stream.write(json.dumps(json_safe(row), allow_nan=False) + '\n')
                        stream.flush()
                        write_json(out / 'status.json', progress_status())
                        if len(rows) == 1:
                            report_progress()
            except BaseException as exc:
                failed = int(not isinstance(exc, (KeyboardInterrupt, InterruptedError)))
                raise
            finally:
                set_phase('stopping_workers')
                if executor: executor.shutdown(wait=True, cancel_futures=True)
            set_phase('saving')
            # Completion order is arbitrary; preserve the original grid layout in NPZ.
            rows = sorted(rows, key=lambda row: row['id'])
            if args.mode == 'basin':
                arrays['labels'] = np.array([r['label'] for r in rows]).reshape(args.grid_n, args.grid_n)
                arrays['best_nrmse'] = np.array([r['best_nrmse'] for r in rows]).reshape(args.grid_n, args.grid_n)
            arrays.update(representatives)
            np.savez_compressed(out / 'results.npz', **arrays)
        write_json(out / 'summary.json', {'mode': args.mode, 'total': len(rows),
            'unmatched': sum(r['label'] < 0 for r in rows),
            'nonfinite': sum(not r['finite'] for r in rows),
            'correct_memory': sum(r['label'] == r['target'] for r in rows) if args.mode == 'memory' else None,
            'per_memory': {str(i): {'total': sum(r['target']==i for r in rows),
                 'correct': sum(r['target']==i and r['label']==i for r in rows)} for i in range(len(refs))}
                 if args.mode == 'memory' else None,
            'elapsed_s': time.monotonic()-started, 'claim': 'finite-time diagnostic only'})
        if args.plot:
            from plot_basin import plot_basin
            set_phase('plotting')
            write_json(out / 'status.json', progress_status('plotting'))
            with Heartbeat(report=report_progress, interval=args.log_interval):
                plot_basin(out)
        phase = 'completed'
        write_json(out / 'status.json', progress_status('completed'))
        report_progress()
    except BaseException as exc:
        phase = 'interrupted' if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else 'failed'
        failed = int(phase == 'failed')
        write_json(out / 'status.json', {**progress_status(phase), 'error': repr(exc)})
        report_progress()
        raise
    print(f'completed {args.mode} tasks={len(rows)} elapsed={time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
