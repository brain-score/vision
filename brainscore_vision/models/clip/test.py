import functools

import numpy as np
import pytest
import torch
import transformers

from brainscore_core.extraction_cache import fingerprint
from . import model as plugin

NAME = 'model-lecs-v1.0.1'


@pytest.fixture
def tiny_vision_model(monkeypatch):
    """A tiny CLIPVisionModel from a config in place of the checkpoint: no weights are downloaded."""
    config = transformers.CLIPVisionConfig(image_size=8, patch_size=4, hidden_size=8, intermediate_size=16,
                                           num_hidden_layers=9, num_attention_heads=2)
    torch.manual_seed(0)
    monkeypatch.setattr(plugin.CLIPProcessor, 'from_pretrained', staticmethod(lambda _: None))
    monkeypatch.setattr(plugin, 'pin_image_processor', lambda processor, _: processor)
    return transformers.CLIPVisionModel(config).eval()


def load(monkeypatch, network):
    monkeypatch.setattr(plugin.CLIPVisionModel, 'from_pretrained', staticmethod(lambda _: network))
    return plugin.get_model(NAME)


def assert_the_layers_record_the_blocks(wrapper, blocks):
    """Each registered layer ``vision_model.encoder.layers.N`` records the output of block N."""
    pixels = np.random.RandomState(0).rand(2, 3, 8, 8).astype(np.float32)
    layers = plugin.get_layers(NAME)
    activations = wrapper.get_activations(list(pixels), layers)
    device = next(blocks.parameters()).device   # the wrapper places the network
    with torch.no_grad():
        expected = blocks(pixel_values=torch.from_numpy(pixels).to(device), output_hidden_states=True).hidden_states
    for layer in layers:
        np.testing.assert_array_equal(activations[layer], expected[int(layer.rsplit('.', 1)[1]) + 1].cpu().numpy())


def test_a_model_with_the_child_vision_model_is_used_as_loaded(monkeypatch, tiny_vision_model):
    if 'vision_model' not in dict(tiny_vision_model.named_children()):
        pytest.skip('CLIPVisionModel has no child vision_model in this transformers release')
    wrapper = load(monkeypatch, tiny_vision_model)
    assert wrapper._model is tiny_vision_model
    reference = plugin.PytorchWrapperFixed(identifier=NAME, model=tiny_vision_model, preprocessing=functools.partial(
        plugin.load_preprocess_images, processor=None, image_size=224))
    reference.image_size = 224
    assert fingerprint(wrapper._extractor.cache_config()) == fingerprint(reference._extractor.cache_config())
    assert_the_layers_record_the_blocks(wrapper, tiny_vision_model.vision_model)


def test_a_model_without_the_child_vision_model_keeps_the_layer_names(monkeypatch, tiny_vision_model):
    """The stand-in has the blocks but no child vision_model, as CLIPVisionModel on transformers 5."""
    stand_in = getattr(tiny_vision_model, 'vision_model', tiny_vision_model)
    assert 'vision_model' not in dict(stand_in.named_children())
    wrapper = load(monkeypatch, stand_in)
    assert isinstance(wrapper._model, plugin.VisionTower)
    assert_the_layers_record_the_blocks(wrapper, stand_in)
