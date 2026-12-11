"""Run explicit config groups on CPU workers or one process per GPU."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from config import TrainConfig, preset_defaults
from run_train import validate_config
from runtime import write_json


def expand_manifest(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(doc) - {'description', 'base', 'runs'}:
        raise ValueError('Manifest supports description/base/runs only')
    tasks, ids = [], set()
    for entry in doc['runs']:
        entry = dict(entry)
        task_id = entry.pop('id')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', task_id) or task_id in ids:
            raise ValueError(f'Invalid or duplicate task id: {task_id}')
        ids.add(task_id)
        values = {**doc.get('base', {}), **entry}
        cfg = {**preset_defaults(values.get('preset', 'K3')), **values}
        config = TrainConfig(**cfg)
        validate_config(config)
        if config.seed is None:
            raise ValueError('Each batch task must have an explicit seed')
        tasks.append({'id': task_id, 'config': asdict(config), 'state': 'pending'})
    if not tasks:
        raise ValueError('Empty batch')
    return tasks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--workers', type=int, default=1, help='Concurrent CPU training processes')
    p.add_argument('--gpus', default='0', help='CUDA device IDs; one process per listed device')
    p.add_argument('--threads-per-worker', type=int, default=1)
    p.add_argument('--data-path', help='Override MATLAB data path for every task')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    if args.workers < 1 or args.threads_per_worker < 1:
        p.error('workers and threads must be positive')
    gpu_ids = args.gpus.split(',')
    if args.device == 'cuda' and (len(set(gpu_ids)) != len(gpu_ids) or not all(x.isdigit() for x in gpu_ids)):
        p.error('GPU IDs must be unique nonnegative integers')
    slots = gpu_ids if args.device == 'cuda' else list(range(args.workers))
    tasks = expand_manifest(args.manifest)
    out = args.output.resolve()
    for task in tasks:
        task['config'].update(runs_dir=str(out / 'runs'), run_name=task['id'],
                              device=args.device, cpu_threads=args.threads_per_worker)
        if args.data_path:
            task['config']['data_path'] = str(Path(args.data_path).resolve())
    if args.dry_run:
        print(json.dumps({'slots': slots, 'tasks': tasks}, indent=2))
        return
    out.mkdir(parents=True, exist_ok=False)
    (out / 'configs').mkdir()
    (out / 'logs').mkdir()
    (out / 'manifest.json').write_bytes(args.manifest.read_bytes())
    for task in tasks:
        write_json(out / 'configs' / (task['id'] + '.json'), task['config'])
    active = {}
    started = last_log = time.monotonic()
    stopping = False
    def save(state):
        write_json(out / 'tasks.json', tasks)
        write_json(out / 'status.json', {'state': state, 'pid': os.getpid(),
            'completed': sum(t['state'] == 'completed' for t in tasks),
            'failed': sum(t['state'] == 'failed' for t in tasks), 'total': len(tasks),
            'running': len(active), 'elapsed_s': time.monotonic()-started})
    try:
        while active or any(t['state'] == 'pending' for t in tasks):
            if (out / 'STOP').exists():
                stopping = True
                break
            for slot in slots:
                if slot in active:
                    continue
                task = next((t for t in tasks if t['state'] == 'pending'), None)
                if task is None:
                    break
                env = os.environ.copy()
                for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                    env[key] = str(args.threads_per_worker)
                if args.device == 'cuda':
                    env['CUDA_VISIBLE_DEVICES'] = str(slot)
                log = (out / 'logs' / (task['id'] + '.log')).open('w', encoding='utf-8')
                command = [sys.executable, '-u', str(Path(__file__).with_name('run_train.py')),
                           '--config', str(out / 'configs' / (task['id'] + '.json'))]
                try:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                except BaseException:
                    log.close()
                    raise
                task.update(state='running', pid=process.pid, slot=slot, command=command)
                active[slot] = (process, log, task)
                print(f"started {task['id']} pid={process.pid} slot={slot}", flush=True)
            for slot, (process, log, task) in list(active.items()):
                code = process.poll()
                if code is not None:
                    log.close()
                    task.update(state='completed' if code == 0 else 'failed', returncode=code)
                    del active[slot]
                    print(f"{task['id']} {task['state']} elapsed={time.monotonic()-started:.1f}s", flush=True)
            save('running')
            if time.monotonic()-last_log >= 15:
                print(f"completed={sum(t['state']=='completed' for t in tasks)}/{len(tasks)} "
                      f"failed={sum(t['state']=='failed' for t in tasks)} elapsed={time.monotonic()-started:.1f}s", flush=True)
                last_log = time.monotonic()
            time.sleep(0.25)
    except KeyboardInterrupt:
        stopping = True
    except BaseException:
        stopping = True
        raise
    finally:
        for process, log, task in active.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()
            task.update(state='interrupted', returncode=process.returncode)
            run_status = out / 'runs' / task['id'] / 'status.json'
            if run_status.parent.exists():
                write_json(run_status, {'state': 'interrupted', 'reason': 'batch stopped'})
        active.clear()
        if stopping:
            for task in tasks:
                if task['state'] == 'pending':
                    task['state'] = 'not_started'
        state = 'interrupted' if stopping else ('failed' if any(t['state']=='failed' for t in tasks) else 'completed')
        save(state)
    if state != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
