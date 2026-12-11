"""Zoneout-capable LSTM next-step model with explicit hidden state."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

HiddenState = Tuple[torch.Tensor, torch.Tensor]


class AdditiveLowRankUpdate(nn.Module):
    """RNN LoRA parameterization generalized to rectangular stacked gates."""
    def __init__(self, rows, columns, rank, alpha):
        super().__init__()
        if not 0 < rank <= min(rows, columns) or not 0 < alpha < float('inf'):
            raise ValueError('Invalid rank or alpha')
        self.rank = rank
        self.register_buffer('alpha', torch.tensor(float(alpha)))
        self.A = nn.Parameter(torch.empty(rank, columns))
        self.B = nn.Parameter(torch.zeros(rows, rank))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)

    def forward(self, weight):
        return weight + (self.alpha / self.rank) * (self.B @ self.A)


class PositiveScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, value):
        return self.log_scale.exp() * value


MODEL_FIELDS = ('hidden_size', 'num_layers', 'zoneout_keep_prob', 'readout_hidden',
                'recurrent_update_rank', 'recurrent_update_alpha', 'train_input_weight',
                'train_recurrent_bias', 'train_input_weight_scale',
                'train_recurrent_weight_scales', 'train_recurrent_bias_scales',
                'recurrent_sparsity', 'recurrent_init_gain', 'forget_bias', 'bias_init')


def model_kwargs(config):
    return dict(input_dim=config.dim, **{key: getattr(config, key) for key in MODEL_FIELDS})


class ZoneoutLSTM(nn.Module):
    """Stacked LSTMCell implementation so `(h, c)` can be treated as map state."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_size: int = 256,
        num_layers: int = 1,
        zoneout_keep_prob: float = 1.0,
        readout_hidden: int | None = None,
        recurrent_update_rank: int | None = None,
        recurrent_update_alpha: float | None = None,
        train_input_weight: bool = True,
        train_recurrent_bias: bool = True,
        train_input_weight_scale: bool = False,
        train_recurrent_weight_scales: bool = False,
        train_recurrent_bias_scales: bool = False,
        recurrent_sparsity: float = 0.0,
        recurrent_init_gain: float = 1.0,
        forget_bias: float = 2.0,
        bias_init: str = 'zeros',
    ) -> None:
        super().__init__()
        if num_layers != 1:
            raise ValueError('v0 supports one layer; inter-layer training is not implemented')
        if hidden_size < 1 or input_dim < 1 or (readout_hidden is not None and readout_hidden < 1):
            raise ValueError('Model dimensions must be positive')
        if recurrent_update_rank is not None and not 0 <= recurrent_update_rank <= hidden_size:
            raise ValueError('rank must be None, 0, or at most hidden_size')
        if recurrent_update_alpha is not None and not recurrent_update_rank:
            raise ValueError('alpha requires positive rank')
        if train_input_weight_scale and train_input_weight:
            raise ValueError('Input scale requires frozen input weight')
        if train_recurrent_weight_scales and recurrent_update_rank != 0:
            raise ValueError('Recurrent scale requires rank=0')
        if train_recurrent_bias_scales and train_recurrent_bias:
            raise ValueError('Bias scales require frozen biases')
        if not 0 <= recurrent_sparsity < 1 or not 0 < recurrent_init_gain < float('inf'):
            raise ValueError('Invalid recurrent sparsity/gain')
        if bias_init not in ('zeros', 'random'):
            raise ValueError('bias_init must be zeros or random')
        self.recurrent_sparsity = recurrent_sparsity
        self.recurrent_init_gain = recurrent_init_gain
        self.forget_bias = forget_bias
        self.bias_init = bias_init
        if not 0.0 < zoneout_keep_prob <= 1.0:
            raise ValueError("zoneout_keep_prob must be in (0, 1]")
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.zoneout_keep_prob = zoneout_keep_prob

        cells = []
        for layer in range(num_layers):
            cells.append(nn.LSTMCell(input_dim if layer == 0 else hidden_size, hidden_size))
        self.cells = nn.ModuleList(cells)

        readout_hidden = hidden_size if readout_hidden is None else readout_hidden
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, readout_hidden),
            nn.Tanh(),
            nn.Linear(readout_hidden, input_dim),
        )
        self.reset_parameters()
        # Create all base/readout weights before consuming any LoRA RNG draws.
        for cell in self.cells:
            cell.weight_ih.requires_grad_(train_input_weight)
            cell.weight_hh.requires_grad_(recurrent_update_rank is None)
            for name in ('bias_ih', 'bias_hh'):
                getattr(cell, name).requires_grad_(train_recurrent_bias)
                if train_recurrent_bias_scales:
                    parametrize.register_parametrization(cell, name, PositiveScale())
            if recurrent_update_rank:
                alpha = recurrent_update_rank if recurrent_update_alpha is None else recurrent_update_alpha
                parametrize.register_parametrization(cell, 'weight_hh',
                    AdditiveLowRankUpdate(4 * hidden_size, hidden_size, recurrent_update_rank, alpha))
            elif train_recurrent_weight_scales:
                parametrize.register_parametrization(cell, 'weight_hh', PositiveScale())
            if train_input_weight_scale:
                parametrize.register_parametrization(cell, 'weight_ih', PositiveScale())

    def reset_parameters(self) -> None:
        for cell in self.cells:
            for name, param in cell.named_parameters():
                if "weight" in name:
                    nn.init.xavier_uniform_(param)
                elif "bias" in name:
                    if self.bias_init == 'random':
                        nn.init.uniform_(param, -self.hidden_size**-0.5, self.hidden_size**-0.5)
                    else:
                        nn.init.zeros_(param)
                    # PyTorch LSTM gate order is input, forget, cell, output.
                    n = param.numel()
                    param.data[n // 4 : n // 2].fill_(self.forget_bias / 2)
            with torch.no_grad():
                if self.recurrent_sparsity:
                    cell.weight_hh.mul_(torch.rand_like(cell.weight_hh) >= self.recurrent_sparsity)
                # Explicit amplitude multiplier; NOT an LSTM spectral radius.
                cell.weight_hh.mul_(self.recurrent_init_gain)
        for module in self.readout:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def init_hidden(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> HiddenState:
        ref = next(self.parameters())
        device = device or ref.device
        dtype = dtype or ref.dtype
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device, dtype=dtype)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device, dtype=dtype)
        return h, c

    def _zoneout(self, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
        if self.zoneout_keep_prob >= 1.0:
            return new
        if self.training:
            mask = torch.empty_like(new).bernoulli_(self.zoneout_keep_prob)
            return mask * new + (1.0 - mask) * old
        return self.zoneout_keep_prob * new + (1.0 - self.zoneout_keep_prob) * old

    def forward_step(self, u: torch.Tensor, hc: Optional[HiddenState] = None) -> tuple[torch.Tensor, HiddenState]:
        if u.dim() == 1:
            u = u.unsqueeze(0)
        if hc is None:
            hc = self.init_hidden(u.size(0), u.device, u.dtype)
        h_prev, c_prev = hc

        next_h = []
        next_c = []
        x = u
        for layer, cell in enumerate(self.cells):
            h_new, c_new = cell(x, (h_prev[layer], c_prev[layer]))
            h_new = self._zoneout(h_new, h_prev[layer])
            c_new = self._zoneout(c_new, c_prev[layer])
            next_h.append(h_new)
            next_c.append(c_new)
            x = h_new

        h = torch.stack(next_h, dim=0)
        c = torch.stack(next_c, dim=0)
        y = self.readout(h[-1])
        return y, (h, c)

    def forward(self, inputs: torch.Tensor, hc: Optional[HiddenState] = None) -> tuple[torch.Tensor, HiddenState]:
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(0)
        outputs = []
        with parametrize.cached():
            for t in range(inputs.size(1)):
                y, hc = self.forward_step(inputs[:, t, :], hc)
                outputs.append(y)
        return torch.stack(outputs, dim=1), hc
