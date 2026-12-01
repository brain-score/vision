r"""Tensor functions that can be instantiated through Hydra."""

import torch
from torch import Tensor


def abs(x: Tensor) -> Tensor:
    r"""Return the element-wise absolute value of a tensor."""
    return torch.abs(x)
