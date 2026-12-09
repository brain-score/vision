import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from PIL import Image
from torchvision.transforms import Resize

from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

PLUGIN_DIR = Path(__file__).resolve().parent
CONFIG = json.loads(
    (PLUGIN_DIR / "inference.json").read_text(encoding="utf-8").replace(
        '"_submission.', f'"{__package__}.'
    )
)


def preprocess_images(image_paths, transform):
    r"""Load stimulus images and apply the saved evaluation transform.

    Args:
        image_paths (Sequence[str]): Paths to the stimulus images.
        transform (Callable): Transform from PIL images to input tensors.

    Returns:
        numpy.ndarray: Preprocessed images in batch, channel, height, width order.
          Grayscale channels are repeated for Brain-Score's microsaccades.
    """
    spatial_shape = (CONFIG["image_size"],) * 2
    resize = Resize(spatial_shape) if CONFIG["resize_input"] else None
    images = []
    for path in image_paths:
        with Image.open(path) as image:
            image = image.convert(CONFIG["image_mode"])
            if resize is not None:
                image = resize(image)
            images.append(transform(image).numpy())
    batch = np.stack(images)
    if CONFIG["image_mode"] == "L":
        batch = np.repeat(batch, 3, axis=1)
    return batch


class ClassifierWrapper(PytorchWrapper):
    r"""Restore grayscale inputs after Brain-Score's stimulus processing."""

    def get_activations(self, images, layer_names):
        r"""Extract the requested layers from a batch of preprocessed stimuli.

        Args:
            images (Sequence[numpy.ndarray]): Images in channel, height, width order.
            layer_names (Sequence[str]): Dotted module names or ``"logits"``.

        Returns:
            dict[str, numpy.ndarray]: Activation arrays indexed by layer name.
        """
        if CONFIG["image_mode"] == "L":
            images = [image[:1] for image in images]
        return super().get_activations(images, layer_names)


def get_model():
    r"""Restore the trained classifier and wrap it for activation extraction."""
    model = instantiate(CONFIG["arch"], _convert_="all")
    identifier = CONFIG["identifier"]
    if CONFIG["weights_url"] is None:
        state = torch.load(
            PLUGIN_DIR / "weights.pth", map_location="cpu", weights_only=True
        )
    else:
        state = torch.hub.load_state_dict_from_url(
            CONFIG["weights_url"],
            map_location="cpu",
            file_name=f"{identifier}.pth",
            weights_only=True,
        )
    model.load_state_dict(state)
    transform = instantiate(CONFIG["transform"], _convert_="all")
    wrapper = ClassifierWrapper(
        identifier=identifier,
        model=model.eval(),
        preprocessing=partial(preprocess_images, transform=transform),
        batch_size=8,
    )
    wrapper.image_size = CONFIG["image_size"]
    return wrapper


def get_layers():
    r"""Return the ordered candidate layers for region and behavior mapping."""
    return CONFIG["layers"]
