from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from src.modules.conv import Conv2d
    from src.modules.linear import Linear


def _group_l1_ratio(
    exc2exc: Conv2d | Linear, exc2inh: Conv2d | Linear, group_size: int
) -> Tensor:
    r"""Match each excitatory row's weight mass to its inhibitory group's mass."""
    exc_weight = exc2exc.reparam_func(exc2exc.weight)
    inh_weight = exc2inh.reparam_func(exc2inh.weight)
    exc_mass = exc_weight.abs().flatten(1).sum(dim=1)
    inh_mass = inh_weight.abs().flatten(1).sum(dim=1)
    inh_mass = inh_mass.repeat_interleave(group_size)
    # A zero row has no direction. Positive row masses remain unchanged.
    denominator = torch.where(inh_mass > 0, inh_mass, torch.ones_like(inh_mass))
    return exc_mass / denominator
