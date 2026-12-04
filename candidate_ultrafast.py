"""Ultra-Fast Pareto Tier (`turboffc_ultrafast`) for eval_harness.py."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from candidate import build_turboffc_inpainter

CANDIDATE_NAME = "turboffc_ultrafast"


def build_inpainter(
    weights_path: Path, device: torch.device
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    return build_turboffc_inpainter(weights_path, device, profile="ultrafast")
