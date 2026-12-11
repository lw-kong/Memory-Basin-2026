"""Vanilla stacked RNN next-step model with explicit hidden state."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class AdditiveLowRankUpdate(nn.Module):
    """Add a trainable low-rank update to a frozen base matrix."""

    def __init__(
        self,
        rows: int,
        columns: int,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        if rank > min(rows, columns):
            raise ValueError(f"rank {rank} exceeds matrix dimensions ({rows}, {columns})")
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.rank = int(rank)
        self.register_buffer("alpha", torch.tensor(float(alpha)))
        self.B = nn.Parameter(torch.zeros(rows, self.rank))
        self.A = nn.Parameter(torch.empty(self.rank, columns))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)

    @property
    def scaling(self) -> torch.Tensor:
        return self.alpha / self.rank

    def update(self) -> torch.Tensor:
        return self.scaling * (self.B @ self.A)

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        return base_weight + self.update()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Load older low-rank checkpoints that predate the persistent alpha buffer."""
        alpha_key = prefix + "alpha"
        inserted_alpha = alpha_key not in state_dict
        if inserted_alpha:
            state_dict[alpha_key] = self.alpha.detach().clone()
        try:
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
        finally:
            if inserted_alpha:
                state_dict.pop(alpha_key)


class TrainableWeightScale(nn.Module):
    """Scale a frozen matrix by a trainable positive scalar exp(log_scale)."""

    def __init__(self) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.exp()

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        return self.scale * base_weight


class TrainableBiasScale(TrainableWeightScale):
    """Scale a frozen bias vector by a trainable positive scalar exp(log_scale)."""


def resolve_recurrent_update_alpha(
    rank: int | None,
    alpha: float | None,
    setting_name: str = "recurrent_update",
) -> float | None:
    """Validate recurrent-update settings and resolve the default scaling."""
    if rank is None:
        if alpha is not None:
            raise ValueError(f"{setting_name}_alpha requires {setting_name}_rank > 0")
        return None
    if rank < 0:
        raise ValueError(f"{setting_name}_rank must be None, 0, or positive; got {rank}")
    if rank == 0:
        if alpha is not None:
            raise ValueError(f"{setting_name}_alpha is not used when {setting_name}_rank=0")
        return None
    resolved = float(rank) if alpha is None else float(alpha)
    if resolved <= 0:
        raise ValueError(f"{setting_name}_alpha must be positive, got {resolved}")
    return resolved


def state_dict_has_recurrent_update(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(key.endswith(".parametrizations.weight_hh.0.B") for key in state_dict)


def state_dict_has_inter_layer_update(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(key.endswith(".parametrizations.weight_ih.0.B") for key in state_dict)


def state_dict_has_input_weight_scale(state_dict: dict[str, torch.Tensor]) -> bool:
    return "cells.0.parametrizations.weight_ih.0.log_scale" in state_dict


def state_dict_has_recurrent_weight_scales(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(
        key.endswith(".parametrizations.weight_hh.0.log_scale")
        for key in state_dict
    )


def state_dict_has_inter_layer_weight_scales(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(
        key.endswith(".parametrizations.weight_ih.0.log_scale")
        and not key.startswith("cells.0.")
        for key in state_dict
    )


def state_dict_has_recurrent_bias_scales(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(
        key.endswith(".parametrizations.bias_ih.0.log_scale")
        or key.endswith(".parametrizations.bias_hh.0.log_scale")
        for key in state_dict
    )


def _update_rank_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    parameter_name: str,
) -> int | None:
    suffix = f".parametrizations.{parameter_name}.0.B"
    ranks = {int(value.shape[1]) for key, value in state_dict.items() if key.endswith(suffix)}
    if not ranks:
        return None
    if len(ranks) != 1:
        raise ValueError(
            f"Checkpoint contains inconsistent {parameter_name} update ranks: {sorted(ranks)}"
        )
    return ranks.pop()


def recurrent_update_rank_from_state_dict(state_dict: dict[str, torch.Tensor]) -> int | None:
    return _update_rank_from_state_dict(state_dict, "weight_hh")


def inter_layer_update_rank_from_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> int | None:
    return _update_rank_from_state_dict(state_dict, "weight_ih")


def _update_alpha_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    parameter_name: str,
) -> float | None:
    suffix = f".parametrizations.{parameter_name}.0.alpha"
    values = [
        float(value.detach().cpu().item())
        for key, value in state_dict.items()
        if key.endswith(suffix)
    ]
    if not values:
        return None
    first = values[0]
    if any(not math.isclose(value, first, rel_tol=1e-6, abs_tol=1e-8) for value in values[1:]):
        raise ValueError(
            f"Checkpoint contains inconsistent {parameter_name} update alphas: {values}"
        )
    return first


def recurrent_update_alpha_from_state_dict(state_dict: dict[str, torch.Tensor]) -> float | None:
    """Read and validate recurrent-update alpha saved in the state dict."""
    return _update_alpha_from_state_dict(state_dict, "weight_hh")


def inter_layer_update_alpha_from_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> float | None:
    """Read and validate inter-layer-update alpha saved in the state dict."""
    return _update_alpha_from_state_dict(state_dict, "weight_ih")


def configure_recurrent_updates(
    model: "VanillaRNN",
    rank: int | None,
    alpha: float | None = None,
) -> None:
    """Configure full, frozen, or additive low-rank recurrent training."""
    resolved_alpha = resolve_recurrent_update_alpha(rank, alpha)
    model.recurrent_update_rank = rank
    model.recurrent_update_alpha = resolved_alpha

    for cell in model.cells:
        if parametrize.is_parametrized(cell, "weight_hh"):
            raise RuntimeError("Recurrent weight parametrization is already registered")
        if rank is None:
            cell.weight_hh.requires_grad_(True)
        elif rank == 0:
            cell.weight_hh.requires_grad_(False)
        else:
            rows, columns = cell.weight_hh.shape
            parametrization = AdditiveLowRankUpdate(rows, columns, rank, resolved_alpha).to(
                device=cell.weight_hh.device,
                dtype=cell.weight_hh.dtype,
            )
            parametrize.register_parametrization(cell, "weight_hh", parametrization)
            cell.parametrizations.weight_hh.original.requires_grad_(False)


def configure_input_and_inter_layer_updates(
    model: "VanillaRNN",
    train_input_weight: bool = True,
    rank: int | None = None,
    alpha: float | None = None,
) -> None:
    """Configure layer-0 input training and updates between stacked RNN layers."""
    resolved_alpha = resolve_recurrent_update_alpha(
        rank,
        alpha,
        setting_name="inter_layer_update",
    )
    model.train_input_weight = bool(train_input_weight)
    model.inter_layer_update_rank = rank
    model.inter_layer_update_alpha = resolved_alpha
    model.cells[0].weight_ih.requires_grad_(model.train_input_weight)

    for cell in model.cells[1:]:
        if parametrize.is_parametrized(cell, "weight_ih"):
            raise RuntimeError("Inter-layer weight parametrization is already registered")
        if rank is None:
            cell.weight_ih.requires_grad_(True)
        elif rank == 0:
            cell.weight_ih.requires_grad_(False)
        else:
            rows, columns = cell.weight_ih.shape
            parametrization = AdditiveLowRankUpdate(rows, columns, rank, resolved_alpha).to(
                device=cell.weight_ih.device,
                dtype=cell.weight_ih.dtype,
            )
            parametrize.register_parametrization(cell, "weight_ih", parametrization)
            cell.parametrizations.weight_ih.original.requires_grad_(False)


def configure_recurrent_bias_training(
    model: "VanillaRNN",
    train_recurrent_bias: bool = True,
) -> None:
    """Train or freeze all RNNCell input and recurrent bias vectors."""
    if getattr(model, "train_recurrent_bias_scales", False) and train_recurrent_bias:
        raise ValueError(
            "Cannot enable train_recurrent_bias while recurrent bias scales are active"
        )
    model.train_recurrent_bias = bool(train_recurrent_bias)
    for cell in model.cells:
        for parameter_name in ("bias_ih", "bias_hh"):
            if parametrize.is_parametrized(cell, parameter_name):
                getattr(cell.parametrizations, parameter_name).original.requires_grad_(
                    model.train_recurrent_bias
                )
            else:
                getattr(cell, parameter_name).requires_grad_(model.train_recurrent_bias)


def _register_frozen_weight_scale(
    cell: nn.RNNCell,
    parameter_name: str,
) -> None:
    if parametrize.is_parametrized(cell, parameter_name):
        raise ValueError(
            f"{parameter_name} already has a parametrization; "
            "trainable scaling is only supported for otherwise frozen matrices"
        )
    weight = getattr(cell, parameter_name)
    if weight.requires_grad:
        raise ValueError(
            f"{parameter_name} must be frozen before enabling its trainable scale"
        )
    scaling = TrainableWeightScale().to(device=weight.device, dtype=weight.dtype)
    parametrize.register_parametrization(cell, parameter_name, scaling)
    getattr(cell.parametrizations, parameter_name).original.requires_grad_(False)


def _register_frozen_bias_scale(
    cell: nn.RNNCell,
    parameter_name: str,
) -> None:
    if parametrize.is_parametrized(cell, parameter_name):
        raise ValueError(
            f"{parameter_name} already has a parametrization; "
            "trainable scaling is only supported for otherwise frozen biases"
        )
    bias = getattr(cell, parameter_name)
    if bias.requires_grad:
        raise ValueError(
            f"{parameter_name} must be frozen before enabling its trainable scale"
        )
    scaling = TrainableBiasScale().to(device=bias.device, dtype=bias.dtype)
    parametrize.register_parametrization(cell, parameter_name, scaling)
    getattr(cell.parametrizations, parameter_name).original.requires_grad_(False)


def configure_frozen_weight_scales(
    model: "VanillaRNN",
    train_input_weight_scale: bool = False,
    train_recurrent_weight_scales: bool = False,
    train_inter_layer_weight_scales: bool = False,
) -> None:
    """Attach one positive trainable gain to each selected frozen matrix."""
    if train_input_weight_scale:
        _register_frozen_weight_scale(model.cells[0], "weight_ih")
        model.train_input_weight_scale = True
    if train_recurrent_weight_scales:
        for cell in model.cells:
            _register_frozen_weight_scale(cell, "weight_hh")
        model.train_recurrent_weight_scales = True
    if train_inter_layer_weight_scales:
        inter_cells = list(model.cells[1:])
        if not inter_cells:
            # Single-layer models have no inter-layer weight_ih to scale.
            model.train_inter_layer_weight_scales = False
        else:
            for cell in inter_cells:
                _register_frozen_weight_scale(cell, "weight_ih")
            model.train_inter_layer_weight_scales = True


def configure_frozen_bias_scales(
    model: "VanillaRNN",
    train_recurrent_bias_scales: bool = False,
) -> None:
    """Attach one positive trainable gain to each frozen RNNCell bias vector."""
    if not train_recurrent_bias_scales:
        return
    if model.train_recurrent_bias:
        raise ValueError(
            "train_recurrent_bias_scales requires train_recurrent_bias=False"
        )
    for cell in model.cells:
        _register_frozen_bias_scale(cell, "bias_ih")
        _register_frozen_bias_scale(cell, "bias_hh")
    model.train_recurrent_bias_scales = True


def _scale_diagnostics(
    model: "VanillaRNN",
    candidates: list[tuple[str, int, nn.RNNCell, str]],
    scale_type: type[nn.Module],
    *,
    exact_type: bool = False,
) -> list[dict[str, Any]]:
    diagnostics = []
    for category, layer, cell, parameter_name in candidates:
        if not parametrize.is_parametrized(cell, parameter_name):
            continue
        parametrization = getattr(cell.parametrizations, parameter_name)[0]
        if exact_type:
            if type(parametrization) is not scale_type:
                continue
        elif not isinstance(parametrization, scale_type):
            continue
        original = getattr(cell.parametrizations, parameter_name).original
        effective = getattr(cell, parameter_name)
        original_norm = float(torch.linalg.vector_norm(original).detach().cpu())
        effective_norm = float(torch.linalg.vector_norm(effective).detach().cpu())
        diagnostics.append(
            {
                "category": category,
                "layer": layer,
                "parameter_name": parameter_name,
                "log_scale": float(parametrization.log_scale.detach().cpu()),
                "scale": float(parametrization.scale.detach().cpu()),
                "original_frobenius_norm": original_norm,
                "effective_frobenius_norm": effective_norm,
                "norm_ratio": 0.0 if original_norm == 0.0 else effective_norm / original_norm,
            }
        )
    return diagnostics


@torch.no_grad()
def weight_scale_diagnostics(model: "VanillaRNN") -> list[dict[str, Any]]:
    """Return learned gains and matrix norms for all scaled frozen weights."""
    candidates = [("input", 0, model.cells[0], "weight_ih")]
    candidates.extend(
        ("recurrent", layer, cell, "weight_hh")
        for layer, cell in enumerate(model.cells)
    )
    candidates.extend(
        ("inter_layer", layer, cell, "weight_ih")
        for layer, cell in enumerate(model.cells[1:], start=1)
    )
    return _scale_diagnostics(model, candidates, TrainableWeightScale, exact_type=True)


@torch.no_grad()
def bias_scale_diagnostics(model: "VanillaRNN") -> list[dict[str, Any]]:
    """Return learned gains and norms for all scaled frozen RNN biases."""
    candidates: list[tuple[str, int, nn.RNNCell, str]] = []
    for layer, cell in enumerate(model.cells):
        candidates.append(("bias_ih", layer, cell, "bias_ih"))
        candidates.append(("bias_hh", layer, cell, "bias_hh"))
    return _scale_diagnostics(model, candidates, TrainableBiasScale)


@torch.no_grad()
def _update_diagnostics(
    model: "VanillaRNN",
    parameter_name: str,
    first_layer: int,
    delta_key: str,
) -> list[dict[str, Any]]:
    diagnostics = []
    for layer, cell in enumerate(model.cells[first_layer:], start=first_layer):
        if not parametrize.is_parametrized(cell, parameter_name):
            continue
        update_module = getattr(cell.parametrizations, parameter_name)[0]
        if not isinstance(update_module, AdditiveLowRankUpdate):
            continue
        delta = update_module.update()
        scaled_b = update_module.scaling * update_module.B
        _q_b, r_b = torch.linalg.qr(scaled_b, mode="reduced")
        _q_a, r_a = torch.linalg.qr(update_module.A.transpose(0, 1), mode="reduced")
        singular_values = torch.linalg.svdvals(r_b @ r_a.transpose(0, 1))
        squared = singular_values.square()
        squared_sum = squared.sum()
        largest_squared = squared.max() if squared.numel() else squared_sum
        if float(squared_sum.detach().cpu()) == 0.0:
            stable_rank = 0.0
            participation_ratio = 0.0
        else:
            stable_rank = float((squared_sum / largest_squared).detach().cpu())
            participation_ratio = float(
                (singular_values.sum().square() / squared_sum).detach().cpu()
            )
        if singular_values.numel() == 0 or float(singular_values.max().detach().cpu()) == 0.0:
            numerical_rank = 0
        else:
            tolerance = (
                max(delta.shape)
                * torch.finfo(singular_values.dtype).eps
                * singular_values.max()
            )
            numerical_rank = int((singular_values > tolerance).sum().detach().cpu())
        diagnostics.append(
            {
                "layer": layer,
                "rank_limit": update_module.rank,
                "alpha": float(update_module.alpha.detach().cpu()),
                "scaling": float(update_module.scaling.detach().cpu()),
                "parameter_name": parameter_name,
                delta_key: delta.detach().cpu(),
                "singular_values": singular_values.detach().cpu(),
                "numerical_rank": numerical_rank,
                "stable_rank": stable_rank,
                "participation_ratio_effective_rank": participation_ratio,
            }
        )
    return diagnostics


def recurrent_update_diagnostics(model: "VanillaRNN") -> list[dict[str, Any]]:
    """Return each layer's recurrent weight update diagnostics."""
    return _update_diagnostics(model, "weight_hh", 0, "delta_weight_hh")


def inter_layer_update_diagnostics(model: "VanillaRNN") -> list[dict[str, Any]]:
    """Return each stacked layer-to-layer input weight update diagnostics."""
    return _update_diagnostics(model, "weight_ih", 1, "delta_weight_ih")


def matrix_spectral_radius(matrix: torch.Tensor) -> float:
    """Return ρ = max|λ| for a square real matrix."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"spectral radius requires a square matrix, got {tuple(matrix.shape)}")
    values = torch.linalg.eigvals(matrix)
    return float(values.abs().max().item())


class VanillaRNN(nn.Module):
    """Stacked RNNCell implementation so hidden state can be treated as map state.

    With ``leak_rate=1`` (default) this is a standard stacked tanh RNN. With
    ``0 < leak_rate < 1`` each layer uses leaky integration:

        h <- (1 - rho) * h + rho * tanh(W_ih x + b_ih + W_hh h + b_hh)
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_size: int = 256,
        num_layers: int = 1,
        readout_hidden: int | None = None,
        leak_rate: float = 1.0,
        weight_sparsity: float = 0.0,
        recurrent_init_spectral_radius: float | None = None,
    ) -> None:
        super().__init__()
        if leak_rate <= 0:
            raise ValueError(f"leak_rate must be > 0, got {leak_rate}")
        if not 0.0 <= float(weight_sparsity) < 1.0:
            raise ValueError(
                f"weight_sparsity must be in [0, 1), got {weight_sparsity}"
            )
        if recurrent_init_spectral_radius is not None and float(recurrent_init_spectral_radius) <= 0:
            raise ValueError(
                "recurrent_init_spectral_radius must be positive when set, "
                f"got {recurrent_init_spectral_radius}"
            )
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.leak_rate = float(leak_rate)
        self.weight_sparsity = float(weight_sparsity)
        self.recurrent_init_spectral_radius = (
            None
            if recurrent_init_spectral_radius is None
            else float(recurrent_init_spectral_radius)
        )
        self.recurrent_update_rank: int | None = None
        self.recurrent_update_alpha: float | None = None
        self.train_input_weight = True
        self.inter_layer_update_rank: int | None = None
        self.inter_layer_update_alpha: float | None = None
        self.train_recurrent_bias = True
        self.train_recurrent_bias_scales = False
        self.train_input_weight_scale = False
        self.train_recurrent_weight_scales = False
        self.train_inter_layer_weight_scales = False

        cells = []
        for layer in range(num_layers):
            cells.append(nn.RNNCell(input_dim if layer == 0 else hidden_size, hidden_size))
        self.cells = nn.ModuleList(cells)

        readout_hidden = hidden_size if readout_hidden is None else readout_hidden
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, readout_hidden),
            nn.Tanh(),
            nn.Linear(readout_hidden, input_dim),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Match PyTorch RNNCell bias init: Uniform(-1/sqrt(H), 1/sqrt(H)).
        bias_bound = 1.0 / math.sqrt(self.hidden_size)
        for cell in self.cells:
            for name, param in cell.named_parameters():
                if "weight" in name:
                    nn.init.xavier_uniform_(param)
                elif "bias" in name:
                    nn.init.uniform_(param, -bias_bound, bias_bound)
        for module in self.readout:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        pre_sparsity_radii = [
            matrix_spectral_radius(cell.weight_hh.detach()) for cell in self.cells
        ]
        self.apply_rnn_weight_sparsity()
        self.rescale_recurrent_spectral_radius(pre_sparsity_radii)

    @torch.no_grad()
    def apply_rnn_weight_sparsity(self) -> None:
        """Zero a random fraction of each RNNCell ``weight_hh`` (not weight_ih / readout)."""
        sparsity = float(self.weight_sparsity)
        if sparsity <= 0.0:
            return
        keep_prob = 1.0 - sparsity
        for cell in self.cells:
            keep = torch.rand_like(cell.weight_hh) < keep_prob
            cell.weight_hh.mul_(keep.to(dtype=cell.weight_hh.dtype))

    @torch.no_grad()
    def rescale_recurrent_spectral_radius(
        self,
        pre_sparsity_radii: list[float] | None = None,
    ) -> None:
        """Rescale each ``weight_hh`` to a target spectral radius.

        If ``recurrent_init_spectral_radius`` is set, use that target for every layer.
        Else if sparsity was applied, restore each layer's pre-sparsity radius.
        Else (dense init, no target) leave weights unchanged.
        """
        explicit_target = self.recurrent_init_spectral_radius
        sparsified = float(self.weight_sparsity) > 0.0
        if explicit_target is None and not sparsified:
            return
        if pre_sparsity_radii is None:
            pre_sparsity_radii = [float("nan")] * len(self.cells)
        if len(pre_sparsity_radii) != len(self.cells):
            raise ValueError(
                "pre_sparsity_radii length must match num_layers "
                f"({len(pre_sparsity_radii)} vs {len(self.cells)})"
            )
        eps = 1e-12
        for cell, rho_pre in zip(self.cells, pre_sparsity_radii):
            if explicit_target is not None:
                target = float(explicit_target)
            else:
                target = float(rho_pre)
            if not math.isfinite(target) or target <= 0:
                continue
            rho_now = matrix_spectral_radius(cell.weight_hh)
            if rho_now <= eps:
                raise RuntimeError(
                    "Cannot rescale weight_hh spectral radius: current ρ is "
                    f"{rho_now} (target={target}). Check rnn_weight_sparsity."
                )
            cell.weight_hh.mul_(target / rho_now)

    def init_hidden(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        ref = next(self.parameters())
        device = device or ref.device
        dtype = dtype or ref.dtype
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device, dtype=dtype)

    def forward_step(self, u: torch.Tensor, h: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        if u.dim() == 1:
            u = u.unsqueeze(0)
        if h is None:
            h = self.init_hidden(u.size(0), u.device, u.dtype)

        rho = self.leak_rate
        next_h = []
        x = u
        for layer, cell in enumerate(self.cells):
            h_tilde = cell(x, h[layer])
            if rho == 1.0:
                h_new = h_tilde
            else:
                h_new = (1.0 - rho) * h[layer] + rho * h_tilde
            next_h.append(h_new)
            x = h_new

        h_out = torch.stack(next_h, dim=0)
        y = self.readout(h_out[-1])
        return y, h_out

    def forward(self, inputs: torch.Tensor, h: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(0)
        outputs = []
        with parametrize.cached():
            for t in range(inputs.size(1)):
                y, h = self.forward_step(inputs[:, t, :], h)
                outputs.append(y)
        return torch.stack(outputs, dim=1), h
