from collections.abc import Callable
from functools import partial
from math import pi, prod
from typing import Literal
from typing_extensions import override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .functional import _group_l1_ratio


class Conv2d(nn.Conv2d):
    r"""Apply a bias-free 2D convolution with reparameterized weights.

    See :class:`~torch.nn.Conv2d` for the convolution geometry.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int or tuple[int, int]): Height and width of the kernel.
        stride (int or tuple[int, int]): Step between kernel positions.
        padding (int or tuple[int, int]): Padding on both sides of each axis.
        dilation (int or tuple[int, int]): Spacing between kernel elements.
        groups (int): Number of independent channel groups.
        padding_mode (str): Padding mode supported by :class:`~torch.nn.Conv2d`.
        reparam_func (Callable[[Tensor], Tensor]): Transform applied to the raw
            weights before convolution.

    Examples::

        >>> conv = Conv2d(3, 8, 3, 1, 1, 1, 1, "zeros", reparam_func=torch.abs)
        >>> _ = nn.init.ones_(conv.weight)
        >>> conv(torch.ones(1, 3, 8, 8)).shape
        torch.Size([1, 8, 8, 8])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int],
        padding: int | tuple[int, int],
        dilation: int | tuple[int, int],
        groups: int,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"],
        *,
        reparam_func: Callable[[Tensor], Tensor],
    ) -> None:
        # The parent constructor consumes random numbers before circuit initialization.
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
            padding_mode=padding_mode,
        )
        self.weight = nn.Parameter(torch.empty_like(self.weight))
        self.reparam_func = reparam_func

    @override
    def forward(self, input: Tensor) -> Tensor:
        r"""Convolve the input with the transformed weights."""
        weight = self.reparam_func(self.weight)
        return self._conv_forward(input, weight, self.bias)


class DisynapticInhConv2d(nn.Module):
    r"""Apply subtractive and divisive feedforward inhibition.

    Each inhibitory channel projects to a group of excitatory channels.
    The divisive projection applies a fixed scale and a learned gain per group.
    Call :meth:`initialize` before the first forward pass.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of excitatory output channels.
        kernel_size (int): Kernel size of the three input convolutions.
        stride (int): Stride of the input convolutions.
        padding (int): Zero padding of the input convolutions.
        reparam_func (Callable[[Tensor], Tensor]): Synaptic weight transform.
        inh_neuron_ratio (float): Total inhibitory channels per excitatory
            channel, split equally between the two branches.
        exc2inh_grad_scale (float): Gradient multiplier for inhibitory inputs.
        eps (float): Offset added to the divisive drive.

    Shape:
        Input: :math:`(N, C_\mathrm{in}, H_\mathrm{in}, W_\mathrm{in})`.
        Output: :math:`(N, C_\mathrm{out}, H_\mathrm{out}, W_\mathrm{out})`,
          with the shape of the direct excitatory convolution.

    Examples::

        >>> block = DisynapticInhConv2d(
        ...     3, 8, kernel_size=3, stride=1, padding=1,
        ...     reparam_func=torch.abs, inh_neuron_ratio=0.5,
        ...     exc2inh_grad_scale=8**-0.5, eps=1e-6,
        ... )
        >>> block.initialize((8, 8))
        (8, 8)
        >>> block(torch.ones(1, 3, 8, 8)).shape
        torch.Size([1, 8, 8, 8])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        *,
        reparam_func: Callable[[Tensor], Tensor],
        inh_neuron_ratio: float,
        exc2inh_grad_scale: float,
        eps: float,
    ) -> None:
        r"""Build the three input convolutions and two grouped projections."""
        super().__init__()
        inh_channels = int(out_channels * inh_neuron_ratio / 2)
        synapse = partial(
            Conv2d, dilation=1, padding_mode="zeros", reparam_func=reparam_func
        )
        input_conv = partial(
            synapse,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=1,
        )
        projection = partial(
            synapse, inh_channels, out_channels, 1, 1, 0, groups=inh_channels
        )
        # Preserve the construction order used by the reference VGG experiments.
        exc2inh_sub = input_conv(inh_channels)
        inh2exc_sub = projection()
        self.exc2exc = input_conv(out_channels)
        self.exc2inh_sub = exc2inh_sub
        self.exc2inh_div = input_conv(inh_channels)
        self.inh2exc_sub = inh2exc_sub
        self.inh2exc_div = projection()
        self.group_size = out_channels // inh_channels
        self.eps = eps
        # These projections supply the geometry for weights derived in forward.
        self.inh2exc_div.register_parameter("weight", None)
        self.inh2exc_sub.register_parameter("weight", None)
        self.prev_in_features = prod(self.exc2exc.weight.shape[1:])
        self.register_buffer("circuit_initialized", torch.tensor(False))
        self.register_buffer("initial_div_scale", torch.ones(()))
        self.div_group_log_gain = nn.Parameter(torch.zeros(inh_channels))
        self.register_buffer(
            "effective_fanin", torch.tensor(float(self.prev_in_features))
        )
        self.register_load_state_dict_pre_hook(self._restore_fanin_key)
        if exc2inh_grad_scale != 1.0:
            for module in (self.exc2inh_sub, self.exc2inh_div):
                module.weight.register_hook(
                    lambda grad: grad * exc2inh_grad_scale
                )

    @staticmethod
    def _restore_fanin_key(
        _module: nn.Module,
        state_dict: dict[str, Tensor],
        prefix: str,
        *_: object,
    ) -> None:
        r"""Load the effective fan-in stored under its previous buffer name."""
        old_key = prefix + "effective_input_fanin"
        key = prefix + "effective_fanin"
        if old_key in state_dict and key not in state_dict:
            state_dict[key] = state_dict.pop(old_key)

    @property
    def is_initialized(self) -> bool:
        r"""Return whether the circuit weights have been initialized."""
        return bool(self.circuit_initialized)

    @property
    def effective_sub_weight(self) -> Tensor:
        r"""Return the derived weights of the subtractive projection."""
        return _group_l1_ratio(
            self.exc2exc, self.exc2inh_sub, self.group_size
        ).reshape(-1, 1, 1, 1)

    @property
    def effective_div_weight(self) -> Tensor:
        r"""Return the derived weights of the divisive projection with group gains."""
        weight = self.initial_div_scale * _group_l1_ratio(
            self.exc2exc, self.exc2inh_div, self.group_size
        )
        gain = self.div_group_log_gain.exp().repeat_interleave(self.group_size)
        return (weight * gain).reshape(-1, 1, 1, 1)

    def _get_fanin(self, input_hw: tuple[int, int]) -> Tensor:
        r"""Compute the average fan-in over spatial positions."""
        conv = self.exc2exc
        if conv.padding_mode != "zeros":
            return self.effective_fanin.new_tensor(self.prev_in_features)
        device = conv.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            valid_positions = F.conv2d(
                torch.ones((1, 1, *input_hw), device=device),
                torch.ones((1, 1, *conv.kernel_size), device=device),
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
            )
            return valid_positions.mean() * (conv.in_channels / conv.groups)

    def _get_div_scale(self, input_hw: tuple[int, int]) -> Tensor:
        r"""Compute the initial divisive scale from the convolution geometry."""
        n = self.prev_in_features
        conv = self.exc2exc
        if conv.padding_mode != "zeros":
            return self.initial_div_scale.new_tensor(
                2 * (pi - 1) * (n - 1) / (n * (n + 1))
            ).sqrt()
        # Only geometry is used. Input coordinates have a ReLU-Gaussian prior.
        valid = F.unfold(
            torch.ones(
                (1, 1, *input_hw),
                device=conv.weight.device,
                dtype=torch.float64,
            ),
            kernel_size=conv.kernel_size,
            dilation=conv.dilation,
            padding=conv.padding,
            stride=conv.stride,
        ).squeeze(0)
        channels = conv.in_channels // conv.groups
        count = channels * valid.sum(dim=0)
        mean_inverse_count = count.reciprocal().mean()
        mean_mask_square = channels * (valid / count).mean(dim=1).square().sum()
        # The second term accounts for changes in the mean at padded positions.
        variance = (
            2
            / (n + 1)
            * (
                (n - 1) * (pi - 1) * mean_inverse_count
                + n * (mean_inverse_count - mean_mask_square)
            )
        )
        return variance.sqrt()

    @torch.no_grad()
    def _initialize_parameters(self, input_hw: tuple[int, int]) -> None:
        r"""Initialize the incoming weights and share them across distributed ranks."""
        self.effective_fanin.copy_(self._get_fanin(input_hw))
        self.initial_div_scale.copy_(self._get_div_scale(input_hw))
        distributed = (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )
        if not distributed or torch.distributed.get_rank() == 0:
            exp_scale = self.effective_fanin.rsqrt()
            for module in (self.exc2exc, self.exc2inh_sub, self.exc2inh_div):
                module.weight.copy_(
                    torch.empty_like(module.weight).exponential_() * exp_scale
                )
        if distributed:
            for parameter in self.parameters():
                torch.distributed.broadcast(parameter, src=0)
        self.circuit_initialized.fill_(True)

    def initialize(self, input_hw: tuple[int, int]) -> tuple[int, int]:
        r"""Initialize the circuit and compute its output spatial size.

        Args:
            input_hw (tuple[int, int]): Input height and width.

        Returns:
            tuple[int, int]: Output height and width.
        """
        self._initialize_parameters(input_hw)
        conv = self.exc2exc
        output_height, output_width = (
            (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
            for size, padding, dilation, kernel, stride in zip(
                input_hw,
                conv.padding,
                conv.dilation,
                conv.kernel_size,
                conv.stride,
                strict=True,
            )
        )
        return output_height, output_width

    @override
    def forward(self, input: Tensor) -> Tensor:
        r"""Return the signed drive after subtractive and divisive inhibition."""
        exc = self.exc2exc(input)
        sub = self.inh2exc_sub._conv_forward(
            self.exc2inh_sub(input), self.effective_sub_weight, None
        )
        div = self.inh2exc_div._conv_forward(
            self.exc2inh_div(input), self.effective_div_weight, None
        )
        return (exc - sub) / (div + self.eps)
