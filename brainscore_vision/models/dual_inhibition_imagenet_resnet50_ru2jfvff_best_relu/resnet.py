from collections.abc import Callable, Sequence
from functools import partial
from typing import Literal
from typing_extensions import override

from torch import Tensor, nn
from torchvision.models.resnet import BasicBlock, Bottleneck

from .conv import DisynapticInhConv2d


class ResNetFeatures(nn.Module):
    r"""Extract image features with a batch-normalized ResNet.

    The last three stages downsample in their first residual block.

    Args:
        in_channels (int): Number of input image channels.
        feature_config (Sequence[int]): Number of residual blocks in each stage.
        stem (str): ``"cifar"`` preserves resolution with a 3x3 convolution.
            ``"imagenet"`` uses a stride-2 7x7 convolution and max pooling.
        bottleneck (bool): Use bottleneck blocks with fourfold channel expansion.

    Shape:
        Input: :math:`(N, C, H, W)`.
        Output: :math:`(N, F)`, with 512 features for basic blocks or
            2048 for bottleneck blocks.
    """

    def __init__(
        self,
        in_channels: int,
        feature_config: Sequence[int],
        *,
        stem: Literal["cifar", "imagenet"],
        bottleneck: bool,
    ) -> None:
        super().__init__()
        if stem == "imagenet":
            self.conv1 = nn.Conv2d(
                in_channels, 64, 7, stride=2, padding=3, bias=False
            )
            pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_channels, 64, 3, padding=1, bias=False)
            pool = nn.Identity()
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = pool

        block = Bottleneck if bottleneck else BasicBlock
        current_channels = 64
        for index, (channels, depth) in enumerate(
            zip((64, 128, 256, 512), feature_config, strict=True), start=1
        ):
            stride = 1 if index == 1 else 2
            out_channels = channels * block.expansion
            downsample = None
            if stride != 1 or current_channels != out_channels:
                downsample = nn.Sequential(
                    nn.Conv2d(
                        current_channels,
                        out_channels,
                        1,
                        stride=stride,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                )
            blocks = [block(current_channels, channels, stride, downsample)]
            blocks.extend(
                block(out_channels, channels) for _ in range(1, depth)
            )
            setattr(self, f"layer{index}", nn.Sequential(*blocks))
            current_channels = out_channels

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @override
    def forward(self, input: Tensor) -> Tensor:
        r"""Return spatially averaged features for each image."""
        output = self.maxpool(self.relu(self.bn1(self.conv1(input))))
        output = self.layer1(output)
        output = self.layer2(output)
        output = self.layer3(output)
        output = self.layer4(output)
        return self.flatten(self.avgpool(output))


class _DisynapticBasicBlock(nn.Module):
    r"""Apply two 3x3 disynaptic convolutions with a residual shortcut.

    Args:
        in_channels (int): Number of input channels.
        channels (int): Output width of both convolutions.
        stride (int): Stride of the first convolution and the shortcut.
        conv (Callable): Build a convolution with the network's circuit settings.
    """

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int,
        conv: Callable[..., DisynapticInhConv2d],
    ) -> None:
        super().__init__()
        self.conv1 = conv(in_channels, channels, 3, stride=stride, padding=1)
        self.conv2 = conv(channels, channels, 3, stride=1, padding=1)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = conv(
                in_channels, channels, 1, stride=stride, padding=0
            )
        self.relu = nn.ReLU()

    def initialize(self, input_hw: tuple[int, int]) -> tuple[int, int]:
        r"""Initialize both paths and return the output height and width."""
        output_hw = self.conv1.initialize(input_hw)
        output_hw = self.conv2.initialize(output_hw)
        if self.downsample is not None:
            self.downsample.initialize(input_hw)
        return output_hw

    @override
    def forward(self, input: Tensor) -> Tensor:
        r"""Add the main and shortcut paths, then apply ReLU."""
        output = self.relu(self.conv1(input))
        output = self.conv2(output)
        shortcut = input if self.downsample is None else self.downsample(input)
        return self.relu(output + shortcut)


class _DisynapticBottleneck(nn.Module):
    r"""Apply a 1x1, 3x3, 1x1 disynaptic residual bottleneck.

    Args:
        in_channels (int): Number of input channels.
        channels (int): Inner width of the block. The output is four times as wide.
        stride (int): Stride of the middle convolution and the shortcut.
        conv (Callable): Build a convolution with the network's circuit settings.
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int,
        conv: Callable[..., DisynapticInhConv2d],
    ) -> None:
        super().__init__()
        out_channels = channels * self.expansion
        self.conv1 = conv(in_channels, channels, 1, stride=1, padding=0)
        self.conv2 = conv(channels, channels, 3, stride=stride, padding=1)
        self.conv3 = conv(channels, out_channels, 1, stride=1, padding=0)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = conv(
                in_channels, out_channels, 1, stride=stride, padding=0
            )
        self.relu = nn.ReLU()

    def initialize(self, input_hw: tuple[int, int]) -> tuple[int, int]:
        r"""Initialize both paths and return the output height and width."""
        output_hw = self.conv1.initialize(input_hw)
        output_hw = self.conv2.initialize(output_hw)
        output_hw = self.conv3.initialize(output_hw)
        if self.downsample is not None:
            self.downsample.initialize(input_hw)
        return output_hw

    @override
    def forward(self, input: Tensor) -> Tensor:
        r"""Add the main and shortcut paths, then apply ReLU."""
        output = self.relu(self.conv1(input))
        output = self.relu(self.conv2(output))
        output = self.conv3(output)
        shortcut = input if self.downsample is None else self.downsample(input)
        return self.relu(output + shortcut)


class DisynapticResNetFeatures(nn.Module):
    r"""Extract image features with a ResNet and disynaptic inhibition.

    The last convolution in each block and any shortcut projection return
    signed outputs. Their sum passes through ReLU.

    Args:
        in_channels (int): Number of input image channels.
        feature_config (Sequence[int]): Number of residual blocks in each of
          the four stages.
        reparam_func (Callable[[Tensor], Tensor]): Transform applied to the raw
          synaptic weights.
        input_hw (tuple[int, int]): Image height and width used for initialization.
        inh_neuron_ratio (float): Total inhibitory channels across both branches
          relative to the number of excitatory channels in each circuit.
        exc2inh_grad_scale (float): Multiplier for gradients of the input
          convolutions in both inhibitory branches.
        eps (float): Positive offset added to the divisive drive.
        stem (str): ``"cifar"`` preserves resolution with a 3x3 convolution.
            ``"imagenet"`` uses a stride-2 7x7 convolution and max pooling.
        bottleneck (bool): Use bottleneck blocks with fourfold channel expansion.

    Shape:
        Input: :math:`(N, C_\mathrm{in}, H, W)` for a batch of :math:`N` images.
        Output: :math:`(N, F)`, with 512 features for basic blocks or
            2048 for bottleneck blocks.

    Examples::

        >>> import torch
        >>> features = DisynapticResNetFeatures(
        ...     in_channels=3,
        ...     feature_config=(2, 2, 2, 2),
        ...     reparam_func=torch.abs,
        ...     input_hw=(32, 32),
        ...     inh_neuron_ratio=0.25,
        ...     exc2inh_grad_scale=8**-0.5,
        ...     eps=1e-6,
        ...     stem="cifar",
        ...     bottleneck=False,
        ... )
        >>> features(torch.rand(1, 3, 32, 32)).shape
        torch.Size([1, 512])
    """

    def __init__(
        self,
        in_channels: int,
        feature_config: Sequence[int],
        reparam_func: Callable[[Tensor], Tensor],
        input_hw: tuple[int, int],
        inh_neuron_ratio: float,
        exc2inh_grad_scale: float,
        eps: float,
        *,
        stem: Literal["cifar", "imagenet"],
        bottleneck: bool,
    ) -> None:
        super().__init__()
        if stem == "imagenet":
            kernel_size, stride, padding = 7, 2, 3
            pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:
            kernel_size, stride, padding = 3, 1, 1
            pool = nn.Identity()
        conv = partial(
            DisynapticInhConv2d,
            reparam_func=reparam_func,
            inh_neuron_ratio=inh_neuron_ratio,
            exc2inh_grad_scale=exc2inh_grad_scale,
            eps=eps,
        )
        self.conv1 = conv(
            in_channels, 64, kernel_size, stride=stride, padding=padding
        )
        self.relu = nn.ReLU()
        self.maxpool = pool

        block = _DisynapticBottleneck if bottleneck else _DisynapticBasicBlock
        current_channels = 64
        for index, (channels, depth) in enumerate(
            zip((64, 128, 256, 512), feature_config, strict=True), start=1
        ):
            stride = 1 if index == 1 else 2
            blocks = [block(current_channels, channels, stride, conv)]
            current_channels = channels * block.expansion
            blocks.extend(
                block(current_channels, channels, 1, conv)
                for _ in range(1, depth)
            )
            setattr(self, f"layer{index}", nn.Sequential(*blocks))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.initialize(input_hw)

    def initialize(self, input_hw: tuple[int, int]) -> None:
        r"""Initialize the circuits in order from the given image size.

        Args:
            input_hw (tuple[int, int]): Height and width of the input images.
        """
        input_hw = self.conv1.initialize(input_hw)
        if isinstance(self.maxpool, nn.MaxPool2d):
            height, width = input_hw
            input_hw = ((height + 1) // 2, (width + 1) // 2)
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                input_hw = block.initialize(input_hw)

    @override
    def forward(self, input: Tensor) -> Tensor:
        r"""Return spatially averaged features for each image."""
        output = self.maxpool(self.relu(self.conv1(input)))
        output = self.layer1(output)
        output = self.layer2(output)
        output = self.layer3(output)
        output = self.layer4(output)
        return self.flatten(self.avgpool(output))
