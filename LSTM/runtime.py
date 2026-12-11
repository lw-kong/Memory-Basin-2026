"""Small provenance/status helpers shared by launchers."""
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import sys
import threading
import time


def json_safe(payload):
    if isinstance(payload, dict):
        return {k: json_safe(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [json_safe(v) for v in payload]
    if isinstance(payload, float) and not math.isfinite(payload):
        return None
    return payload


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False, default=str, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def provenance(directory, data_path=None):
    import torch
    import numpy
    import scipy
    root = Path(__file__).resolve().parent
    source = Path(directory) / 'source'
    source.mkdir()
    hashes = {}
    for p in root.glob('*.py'):
        (source / p.name).write_bytes(p.read_bytes())
        hashes[p.name] = sha256(p)
    write_json(Path(directory) / 'provenance.json', {
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'torch': torch.__version__, 'numpy': numpy.__version__, 'scipy': scipy.__version__,
        'argv': sys.argv, 'pid': os.getpid(), 'code_sha256': hashes,
        'data_path': data_path, 'data_sha256': sha256(data_path) if data_path else None,
        'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
    })


class Heartbeat:
    def __init__(self, report=None, interval=20):
        self.report = report
        self.interval = interval

    def __enter__(self):
        self.stop = threading.Event()
        self.start = time.monotonic()
        def beat():
            while not self.stop.wait(self.interval):
                if self.report is None:
                    print(f'running elapsed={time.monotonic()-self.start:.1f}s', flush=True)
                else:
                    self.report()
        self.thread = threading.Thread(target=beat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
