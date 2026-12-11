"""Vanilla RNN multi-attractor memory implementation."""

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from config import TrainConfig
from inference import closed_loop_run
from model import (
    AdditiveLowRankUpdate,
    TrainableBiasScale,
    TrainableWeightScale,
    bias_scale_diagnostics,
    configure_frozen_bias_scales,
    configure_frozen_weight_scales,
    configure_input_and_inter_layer_updates,
    configure_recurrent_bias_training,
    configure_recurrent_updates,
    inter_layer_update_diagnostics,
    recurrent_update_diagnostics,
    weight_scale_diagnostics,
)
from train import train_rnn

__all__ = [
    "AdditiveLowRankUpdate",
    "TrainableBiasScale",
    "TrainableWeightScale",
    "TrainConfig",
    "bias_scale_diagnostics",
    "closed_loop_run",
    "configure_frozen_bias_scales",
    "configure_frozen_weight_scales",
    "configure_input_and_inter_layer_updates",
    "configure_recurrent_bias_training",
    "configure_recurrent_updates",
    "inter_layer_update_diagnostics",
    "recurrent_update_diagnostics",
    "train_rnn",
    "weight_scale_diagnostics",
]
