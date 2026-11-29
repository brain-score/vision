import numpy as np
import pytest
import torch
import transformers

from . import model as plugin


@pytest.fixture
def tiny_clip(monkeypatch):
    """A tiny CLIP from a config in place of the checkpoint: no weights are downloaded."""
    config = transformers.CLIPConfig(
        text_config=dict(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=2, max_position_embeddings=32),
        vision_config=dict(image_size=8, patch_size=4, hidden_size=8, intermediate_size=16,
                           num_hidden_layers=9, num_attention_heads=2),
        projection_dim=4)
    torch.manual_seed(0)
    network = transformers.CLIPModel(config).eval()
    monkeypatch.setattr(plugin.CLIPModel, "from_pretrained", staticmethod(lambda _: network))
    monkeypatch.setattr(plugin.CLIPProcessor, "from_pretrained", staticmethod(lambda _: None))
    monkeypatch.setattr(plugin, "pin_image_processor", lambda processor, _: processor)
    return network


def test_the_registered_layers_record_the_vision_blocks(tiny_clip):
    """The registered layer names reach CLIP vision blocks on every transformers release."""
    wrapper = plugin.get_model("model-lecs-v1.0.1")
    layers = plugin.get_layers("model-lecs-v1.0.1")
    pixels = np.random.RandomState(0).rand(2, 3, 8, 8).astype(np.float32)
    activations = wrapper.get_activations(list(pixels), layers)
    device = next(tiny_clip.vision_model.parameters()).device   # the wrapper places the network
    with torch.no_grad():
        expected = tiny_clip.vision_model(pixel_values=torch.from_numpy(pixels).to(device),
                                          output_hidden_states=True).hidden_states
    for layer in layers:
        block = int(layer.rsplit(".", 1)[1])
        np.testing.assert_array_equal(activations[layer], expected[block + 1].cpu().numpy())
