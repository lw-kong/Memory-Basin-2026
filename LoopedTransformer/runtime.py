"""Small, explicit run records; no mutation of previous runs."""
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import threading
import time

HERE = Path(__file__).resolve().parent


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def atomic_replace(source, destination):
    # Windows readers/virus scanners may briefly deny rename over an open file.
    for attempt in range(40):
        try:
            Path(source).replace(destination)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.05)


def write_json(path, value):
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        return obj
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    atomic_replace(temporary, path)


def read_json(path):
    # Windows may transiently refuse a reader while the status file is replaced.
    for attempt in range(40):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (PermissionError, FileNotFoundError):
            if attempt == 39:
                raise
            time.sleep(.05)


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def resolve_device(requested):
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu or a CUDA-enabled PyTorch environment.")
    return requested


def setup(seed, device, threads):
    import random
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def snapshot(directory):
    destination = directory / "source_snapshot"
    destination.mkdir()
    hashes = {}
    for source in sorted(HERE.iterdir()):
        if source.suffix in (".py", ".txt", ".md", ".json", ".sh", ".npz") and source.is_file():
            shutil.copy2(source, destination / source.name)
            hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(directory / "source_sha256.json", hashes)


def environment(device):
    import numpy as np
    import matplotlib
    import torch
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
        numpy=np.__version__, torch=torch.__version__, matplotlib=matplotlib.__version__,
        cuda_runtime=torch.version.cuda, device=device,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        command=sys.argv, pid=os.getpid(), utc=timestamp(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), threads=torch.get_num_threads(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        amp=False, dynamics_dtype="float32", scoring_dtype="float64")


class Progress:
    """Periodic heartbeat also runs while the main thread is in forward/backward."""
    def __init__(self, directory, interval=10):
        self.directory = Path(directory)
        self.start = time.monotonic()
        self.last = 0.0
        self.interval = interval
        self.lock = threading.RLock()
        self.stage, self.done, self.total, self.detail = "initializing", 0, 1, ""
        self.stage_start = self.start
        self.elapsed_offset = 0.
        self.training_start_done = None
        self.training_regimes = {}
        self.training_total = None
        self.training_completed = 0
        self.stage_start_done = 0
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def _heartbeat(self):
        while not self.stopping.wait(self.interval):
            self.log("", force=True)

    def phase(self, stage, total, done=0, detail=""):
        with self.lock:
            if stage != self.stage:
                self.stage_start = self.start if stage == "training" else time.monotonic()
                self.stage_start_done = done
            if stage == "training":
                if self.training_start_done is None:
                    self.training_start_done = done
                self.stage_start_done = self.training_start_done
            self.stage, self.total, self.done, self.detail = stage, total, done, detail

    def advance(self, done, detail=None, force=False):
        with self.lock:
            self.done = done
            if self.stage.startswith("training_"):
                self.training_completed = done
            if detail is not None:
                self.detail = detail
            self.log("", force=force)

    def training_phase(self, step, config, done=None, detail=""):
        """Estimate each curriculum stage separately; include validation overhead."""
        warm = config["tf_only_steps"]
        ramp_end = warm + config["ramp_steps"]
        stage, end = (("training_TF", warm) if step <= warm else
                      ("training_ramp", ramp_end) if step <= ramp_end else
                      ("training_CL", config["steps"]))
        with self.lock:
            if stage not in self.training_regimes:
                self.training_regimes[stage] = (time.monotonic(), step - 1)
            self.stage_start, self.stage_start_done = self.training_regimes[stage]
            self.stage, self.total = stage, min(end, config["steps"])
            self.done, self.detail = step - 1 if done is None else done, detail
            self.training_completed = self.done
            self.training_total = config["steps"]

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)

    @property
    def elapsed(self):
        return time.monotonic() - self.start + self.elapsed_offset

    def log(self, message, force=False):
        with self.lock:
            now = time.monotonic()
            if force or now - self.last >= self.interval:
                measured = self.done - self.stage_start_done
                remaining = (now - self.stage_start) * max(0, self.total - self.done) / measured if measured > 0 else None
                if self.done >= self.total:
                    remaining = 0.
                eta = f"{remaining:.1f}s" if remaining is not None else "estimating"
                line = (f"[{timestamp()}] stage={self.stage} progress={self.done}/{self.total} "
                        f"elapsed={self.elapsed:.1f}s eta_stage~{eta} {self.detail} {message}").rstrip()
                if self.stage.startswith("training_"):
                    train_eta = eta if self.stage == "training_CL" else "estimating_until_full_CL"
                    line += f" eta_training~{train_eta} post_tests_eta=not_yet_measured"
                if self.training_total is not None:
                    line += f" updates={self.training_completed}/{self.training_total}"
                print(line, flush=True)
                with (self.directory / "train.log").open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
                write_json(self.directory / "progress.json", dict(stage=self.stage, done=self.done,
                    total=self.total, elapsed_seconds=self.elapsed, eta_stage_seconds=remaining,
                    updated_utc=timestamp(), detail=self.detail))
                self.last = now

    def status(self, state, **details):
        value = dict(state=state, pid=os.getpid(), elapsed_seconds=self.elapsed,
                     updated_utc=timestamp(), **details)
        try:
            write_json(self.directory / "status.json", value)
        except PermissionError:
            # A monitoring-file sharing conflict must not abort training.
            write_json(self.directory / f"status_fallback_{timestamp()}.json", value)
