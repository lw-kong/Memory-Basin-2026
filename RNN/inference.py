"""Closed-loop vanilla RNN retrieval utilities."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.nn.utils import parametrize

from model import VanillaRNN


def _to_tensor(x: np.ndarray | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device=device, dtype=dtype)


@torch.no_grad()
def closed_loop_run(
    model: VanillaRNN,
    init_h: Optional[torch.Tensor] = None,
    warming_cue: Optional[np.ndarray | torch.Tensor] = None,
    n_steps: int = 300,
    initial_input: Optional[np.ndarray | torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """Run open-loop warming followed by autonomous closed-loop generation."""
    model.eval()
    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    h = init_h
    if h is not None:
        h = h.to(device=device, dtype=dtype)

    warm = None
    if warming_cue is not None:
        warm = _to_tensor(warming_cue, device, dtype)
        if warm.dim() == 1:
            warm = warm.unsqueeze(0)
        if warm.size(0) > 1:
            _, h = model(warm[:-1].unsqueeze(0), h)

    if initial_input is not None:
        u = _to_tensor(initial_input, device, dtype)
        if u.dim() == 1:
            u = u.unsqueeze(0)
    elif warm is not None and warm.size(0) > 0:
        u = warm[-1].unsqueeze(0)
    else:
        u = torch.zeros(1, model.input_dim, device=device, dtype=dtype)

    outputs = []
    with parametrize.cached():
        for _ in range(n_steps):
            y, h = model.forward_step(u, h)
            outputs.append(y.squeeze(0))
            u = y
    trajectory = torch.stack(outputs, dim=0).cpu().numpy()
    warm_arr = None if warm is None else warm.cpu().numpy()
    return {
        "trajectory": trajectory,
        "warming_cue": warm_arr,
        "final_h": h.detach().cpu(),
    }


def perturb_hidden_state(h: torch.Tensor, scale: float, rng: np.random.Generator | None = None) -> torch.Tensor:
    """Gaussian perturbation helper for later basin scans."""
    rng = rng or np.random.default_rng()
    noise = torch.from_numpy(rng.normal(0.0, scale, size=tuple(h.shape)).astype(np.float32)).to(h)
    return h + noise
