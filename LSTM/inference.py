"""Closed-loop LSTM retrieval utilities."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.nn.utils import parametrize

from attractor_data import denormalize
from model import HiddenState, ZoneoutLSTM


def _to_tensor(x: np.ndarray | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


@torch.no_grad()
def closed_loop_run(
    model: ZoneoutLSTM,
    init_hc: Optional[HiddenState] = None,
    warming_cue: Optional[np.ndarray | torch.Tensor] = None,
    n_steps: int = 300,
    initial_input: Optional[np.ndarray | torch.Tensor] = None,
    normalization: Optional[dict] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Run open-loop warming followed by autonomous closed-loop generation.

    Inputs are expected in normalized training coordinates. If `normalization`
    is provided, the returned `trajectory` and `warming_cue` are de-normalized.
    """
    model.eval()
    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    hc = init_hc
    if hc is not None:
        hc = (hc[0].to(device=device, dtype=dtype), hc[1].to(device=device, dtype=dtype))

    warm = None
    if warming_cue is not None:
        warm = _to_tensor(warming_cue, device, dtype)
        if warm.dim() == 1:
            warm = warm.unsqueeze(0)
        if warm.size(0) > 1:
            _, hc = model(warm[:-1].unsqueeze(0), hc)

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
            y, hc = model.forward_step(u, hc)
            outputs.append(y.squeeze(0))
            u = y
    pred_norm = torch.stack(outputs, dim=0).cpu().numpy()
    warm_norm = None if warm is None else warm.cpu().numpy()

    pred = denormalize(pred_norm, normalization) if normalization else pred_norm
    warm_denorm = denormalize(warm_norm, normalization) if normalization and warm_norm is not None else warm_norm
    return {
        "trajectory": pred,
        "trajectory_normalized": pred_norm,
        "warming_cue": warm_denorm,
        "warming_cue_normalized": warm_norm,
        "final_hc": (hc[0].detach().cpu(), hc[1].detach().cpu()),
    }


def perturb_hidden_state(hc: HiddenState, scale: float, rng: np.random.Generator | None = None) -> HiddenState:
    """Gaussian perturbation helper for later basin scans."""
    rng = rng or np.random.default_rng()
    h, c = hc
    h_noise = torch.from_numpy(rng.normal(0.0, scale, size=tuple(h.shape)).astype(np.float32)).to(h)
    c_noise = torch.from_numpy(rng.normal(0.0, scale, size=tuple(c.shape)).astype(np.float32)).to(c)
    return h + h_noise, c + c_noise
