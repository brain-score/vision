import numpy as np
from PIL import Image

from brainscore_vision import model_registry

from .model import CONFIG, get_layers


def test_model_activations(tmp_path):
    r"""Check that the registered model extracts activations from an image."""
    identifier = CONFIG["identifier"]
    model = model_registry[identifier]()
    assert model.identifier == identifier

    image_path = tmp_path / "stimulus.png"
    Image.new("RGB", (319, 257), color=(127, 170, 203)).save(image_path)
    wrapper = model.activations_model
    batch = wrapper._extractor.preprocess([str(image_path)])
    assert batch.shape == (1, 3, CONFIG["image_size"], CONFIG["image_size"])
    layers = [*get_layers(), "logits"]
    activations = wrapper.get_activations(batch, layers)
    assert set(activations) == set(layers)
    assert all(np.isfinite(array).all() for array in activations.values())
    assert activations["logits"].shape == (1, CONFIG["num_classes"])
