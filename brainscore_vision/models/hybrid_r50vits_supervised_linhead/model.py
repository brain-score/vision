"""
Model definition of a supervised hybrid ResNet-50 / ViT-S model for submission to Brain-Score.

The first three stages of a ResNet-50 turn each 224x224 image into a 14x14 grid of tokens, which 8 ViT-S blocks
integrate. Receptive fields keep growing in the blocks: each attention head adds a Gaussian penalty on the distance
between two tokens to its logits, wider from block to block, and the last blocks attend globally.
"""

import functools
import math
from collections import OrderedDict

import timm
import torch
from brainscore_vision.model_helpers.activations.pytorch import (
    PytorchWrapper,
    load_preprocess_images,
)
from brainscore_vision.model_helpers.check_submission import check_models
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from timm.layers import HybridEmbed
from timm.models.vision_transformer import VisionTransformer
from torch import nn

# Please load your pytorch model for usage in CPU. There won't be GPUs available for scoring your model.
# If the model requires a GPU, contact the brain-score team directly.

NUM_LAYERS = 8
NUM_HEADS = 6
NUM_CLASSES = 1000
IMAGE_SIZE = 224
# Median head width of the first and of the last local block, in tokens
RF_SIGMA = (1.5, 8.0)
RF_SPREAD = 2.0  # ratio of the widest to the narrowest head of a block
GLOBAL_BLOCKS = 2
STEM_LAYERS = ("conv1", "layer1", "layer2", "layer3")
REPO_ID = "niels-c/hybrid_r50vits_supervised_linhead"
FILENAME = "hybrid_r50vits_supervised_linhead.safetensors"


def rf_widths() -> torch.Tensor:
    """
    Gaussian widths of the attention heads, geometrically spaced from block to block and from head to head.

    Returns:
        torch.Tensor: Widths of shape (NUM_LAYERS, NUM_HEADS), infinite for the global blocks.
    """

    local = NUM_LAYERS - GLOBAL_BLOCKS
    blocks = RF_SIGMA[0] * (RF_SIGMA[1] / RF_SIGMA[0]) ** torch.linspace(0, 1, local)
    heads = RF_SPREAD ** torch.linspace(-0.5, 0.5, NUM_HEADS)
    widths = torch.full((NUM_LAYERS, NUM_HEADS), math.inf)
    widths[:local] = blocks[:, None] * heads[None]
    return widths


class HybridViT(VisionTransformer):
    """
    ViT-S blocks without class token on the feature map of a ResNet-50 stem, with distance-dependent attention biases
    and a linear head (fc) on the average of the final tokens, returning logits.

    It is the architecture "hybrid_vit" of the training runs.
    """

    def __init__(self):
        stem = timm.create_model("resnet50", features_only=True, out_indices=(3,))
        super().__init__(
            img_size=IMAGE_SIZE,
            patch_size=1,
            embed_layer=functools.partial(HybridEmbed, backbone=stem),
            embed_dim=384,
            depth=NUM_LAYERS,
            num_heads=NUM_HEADS,
            num_classes=0,
            class_token=False,
            global_pool="avg",
            fc_norm=False,
        )
        self.fc = nn.Linear(self.embed_dim, NUM_CLASSES)
        rows, cols = self.patch_embed.grid_size
        positions = torch.cartesian_prod(torch.arange(rows), torch.arange(cols)).float()
        dist2 = torch.cdist(positions, positions).square()
        # Added to the attention logits, of shape (blocks, heads, tokens, tokens); zero for the global blocks
        self.register_buffer(
            "rf_bias",
            -dist2 / (2 * rf_widths()[..., None, None] ** 2),
            persistent=False,
        )

    def forward_features(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        tokens = self.norm_pre(self._pos_embed(self.patch_embed(images)))
        for block, bias in zip(self.blocks, self.rf_bias, strict=True):
            tokens = block(tokens, attn_mask=bias.expand(len(tokens), -1, -1, -1))
        return self.norm(tokens)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fc(super().forward(images))


def load_model() -> nn.Module:
    """
    Load the network from the local checkpoint.

    Returns:
        nn.Module: A Sequential of "backbone", the hybrid whose layer fc is the linear head (logits), in eval mode.
    """

    weights = load_file(hf_hub_download(repo_id=REPO_ID, filename=FILENAME))
    backbone = HybridViT()
    backbone.load_state_dict(weights)
    return nn.Sequential(OrderedDict(backbone=backbone)).eval()


class TokenGrid(nn.Module):
    """
    Arrange patch tokens (batch, tokens, dim) as a channels-first grid (batch, dim, side, side).

    Brain-Score names the coordinates of token activations channel and embedding, whereas the mask regression of
    Cadena2017-mask needs channel, channel_x and channel_y, as for a convolutional feature map. The features themselves
    are unchanged.
    """

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        side = math.isqrt(tokens.shape[1])
        return tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], side, side
        )


def add_token_grids(model: nn.Module) -> None:
    """
    Give every transformer block a "grid" submodule that reproduces its output as a TokenGrid.

    The grid is computed from a forward hook that returns nothing, so the tokens still flow to the next block.

    Args:
        model (nn.Module): The network, with blocks at backbone.blocks.
    """

    def compute_grid(block, _inputs, output):
        block.grid(output)

    for i in range(NUM_LAYERS):
        block = model.get_submodule(f"backbone.blocks.{i}")
        block.add_module("grid", TokenGrid())
        block.register_forward_hook(compute_grid)


def get_model(name):
    assert name == "hybrid_r50vits_supervised_linhead"
    model = load_model()  # head at backbone.fc, logits
    add_token_grids(model)
    # The weights were trained with the ImageNet mean and std, the default of load_preprocess_images.
    preprocessing = functools.partial(load_preprocess_images, image_size=IMAGE_SIZE)
    wrapper = PytorchWrapper(
        identifier="hybrid_r50vits_supervised_linhead",
        model=model,
        preprocessing=preprocessing,
    )
    wrapper.image_size = IMAGE_SIZE
    return wrapper


def get_layers(name):
    assert name == "hybrid_r50vits_supervised_linhead"
    # Feature maps of the stem and outputs of the transformer blocks as grids.
    stem = [f"backbone.patch_embed.backbone.{layer}" for layer in STEM_LAYERS]
    return (
        stem
        + [f"backbone.blocks.{i}.grid" for i in range(NUM_LAYERS)]
        + ["backbone.fc"]
    )


def get_bibtex(model_identifier):
    return """@inproceedings{touvron2021training,
            title={Training data-efficient image transformers \\& distillation through attention},
            author={Touvron, Hugo and Cord, Matthieu and Douze, Matthijs and Massa, Francisco and Sablayrolles, Alexandre and J{\\'e}gou, Herv{\\'e}},
            booktitle={International Conference on Machine Learning},
            pages={10347--10357},
            year={2021},
            organization={PMLR}
            }"""


if __name__ == "__main__":
    check_models.check_base_models(__name__)
