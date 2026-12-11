"""Original P6a cycles. Memory id / source id / phase are never network inputs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


class P6aData:
    def __init__(self, cycles, source_ids):
        self.cycles = np.asarray(cycles, dtype=np.float64)
        self.source_ids = np.asarray(source_ids, dtype=np.int64)
        if self.cycles.shape != (6, 200, 3) or not np.array_equal(self.source_ids, [1, 2, 3, 4, 5, 6]):
            raise ValueError("Expected the six original P6a cycles: shape (6,200,3), source ids [1,2,3,4,5,6]")
        if not np.isfinite(self.cycles).all():
            raise ValueError("Nonfinite P6a input")
        self.period = self.cycles.shape[1]
        self.scale = self.cycles.std(axis=1, ddof=0)
        if np.min(self.scale) <= 1e-8:
            raise ValueError("Constant input coordinate")

    @classmethod
    def load(cls):
        path = HERE / "p6a_data.npz"
        source = json.loads((HERE / "p6a_source.json").read_text(encoding="utf-8"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["prepared_sha256"]:
            raise ValueError("P6a data hash differs from p6a_source.json")
        with np.load(path, allow_pickle=False) as arrays:
            return cls(arrays["cycles"], arrays["source_ids"]), source

    def sample(self, ids, offsets, length, device="cpu", dtype=torch.float32):
        ids, offsets = np.asarray(ids, dtype=int), np.asarray(offsets, dtype=int)
        index = (offsets[:, None] + np.arange(length)[None, :]) % self.period
        values = self.cycles[ids[:, None], index]
        return torch.as_tensor(values, dtype=dtype, device=device)

    def train_batch(self, memories, batch_size, length, rng, device):
        ids = np.tile(np.asarray(memories) - 1, batch_size // len(memories))
        rng.shuffle(ids)
        offsets = rng.integers(0, self.period, size=batch_size)
        return self.sample(ids, offsets, length, device)

    def evaluation_batch(self, memories, phase_count, length, split, device):
        # Reserve separate even / odd cue-start offsets for validation / test.
        # Training still samples every offset: this is continuation of known cycles.
        if not 1 <= phase_count <= 100:
            raise ValueError("phase_count must be 1..100 to keep cue offsets distinct")
        base = 2 * np.floor(np.arange(phase_count) * 100 / phase_count).astype(int)
        offsets = base if split == "validation" else (base + 13) % self.period
        ids = np.repeat(np.asarray(memories) - 1, phase_count)
        offsets = np.tile(offsets, len(memories))
        return self.sample(ids, offsets, length, device), ids, offsets
