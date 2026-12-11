"""Fixed-window causal transformer with one depth-shared block; no temporal cache."""
import math
import torch
from torch import nn


class CausalAttention(nn.Module):
    """Standard multi-head softmax attention, explicit to avoid version-specific fast paths."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, hidden, mask):
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_width)
        weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        attended = (weights @ value).transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.output(attended)


class SharedBlock(nn.Module):
    def __init__(self, width, heads, ff_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = CausalAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff_width), nn.GELU(), nn.Linear(ff_width, width))

    def forward(self, hidden, mask):
        normalized = self.norm1(hidden)
        attended = self.attention(normalized, mask)
        hidden = hidden + attended
        return hidden + self.ff(self.norm2(hidden))


class LoopedTransformer(nn.Module):
    """Each call re-embeds the entire raw window. Only the window persists in time.

    Inner loops refine L token representations with the SAME block. The oldest
    token is position 0 and the newest is L-1; positions reset on every call.
    """
    def __init__(self, context_length=64, width=24, heads=2, ff_width=48, loops=2, input_dim=3):
        super().__init__()
        if context_length < 2 or width < 2 or heads < 1 or width % heads or ff_width < 1 or loops < 1:
            raise ValueError("Require context_length/width>=2, width divisible by heads, ff_width/loops>=1")
        self.context_length, self.width, self.loops = context_length, width, loops
        self.input_dim = input_dim
        self.input_projection = nn.Linear(input_dim, width)
        self.block = SharedBlock(width, heads, ff_width)
        self.final_norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, input_dim))
        positions = torch.arange(context_length, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
        encoding = torch.zeros(context_length, width)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies[:width // 2])
        self.register_buffer("position_encoding", encoding)
        self.register_buffer("causal_mask", torch.ones(context_length, context_length, dtype=torch.bool).triu(1))

    def encode(self, window):
        if window.ndim != 3 or window.shape[1:] != (self.context_length, self.input_dim):
            raise ValueError(f"Expected (batch, {self.context_length}, {self.input_dim}), got {tuple(window.shape)}")
        hidden = self.input_projection(window) + self.position_encoding
        for _ in range(self.loops):
            hidden = self.block(hidden, self.causal_mask)
        return self.final_norm(hidden)

    def forward(self, window):
        return self.readout(self.encode(window)[:, -1])


def shift_append(window, prediction):
    """New complete temporal state. Keeps gradients through predicted samples."""
    return torch.cat((window[:, 1:], prediction[:, None]), dim=1)


def make_model(config):
    return LoopedTransformer(**{key: config[key] for key in
                               ("context_length", "width", "heads", "ff_width", "loops", "input_dim")})
