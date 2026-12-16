import pytest
import torch
import transformers

import brainscore_vision
from brainscore_core.extraction_cache import fingerprint, model_config
from . import model as plugin


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('mobilevit_small')
    assert model.identifier == 'mobilevit_small'


def test_the_model_loads_in_float32(monkeypatch, tmp_path):
    """A float16 checkpoint loads in float32. Where float32 is the default load (transformers 4), the loaded
    model, and with it the cache key, is that of the default load."""
    transformers.MobileViTForImageClassification(transformers.MobileViTConfig(
        hidden_sizes=[8, 8, 8], neck_hidden_sizes=[8, 8, 8, 8, 8, 8, 16], num_attention_heads=2, image_size=32,
        num_labels=3)).half().save_pretrained(tmp_path)
    load = transformers.MobileViTForImageClassification.from_pretrained
    calls = []

    def from_folder(identifier, **kwargs):
        assert identifier == 'apple/mobilevit-small'
        calls.append(kwargs)
        return load(str(tmp_path), **kwargs)

    monkeypatch.setattr(plugin.MobileViTForImageClassification, 'from_pretrained', staticmethod(from_folder))
    wrapper = plugin.get_model('mobilevit_small')
    assert {parameter.dtype for parameter in wrapper._model.parameters()} == {torch.float32}
    default = load(str(tmp_path))
    if next(default.parameters()).dtype == torch.float32:
        assert fingerprint(model_config(load(str(tmp_path), **calls[0]))) == fingerprint(model_config(default))
