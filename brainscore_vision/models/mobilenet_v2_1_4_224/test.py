import pytest
import torch
import transformers

import brainscore_vision
from brainscore_core.extraction_cache import fingerprint, model_config
from . import model as plugin


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('mobilenet_v2_1_4_224')
    assert model.identifier == 'mobilenet_v2_1_4_224'


def test_the_model_loads_in_float32(monkeypatch, tmp_path):
    """A float16 checkpoint loads in float32. Where float32 is the default load (transformers 4), the loaded
    model, and with it the cache key, is that of the default load."""
    transformers.MobileNetV2ForImageClassification(transformers.MobileNetV2Config(
        depth_multiplier=0.35, image_size=32, num_labels=3)).half().save_pretrained(tmp_path)
    load = transformers.MobileNetV2ForImageClassification.from_pretrained
    calls = []

    def from_folder(identifier, **kwargs):
        assert identifier == 'Matthijs/mobilenet_v2_1.4_224'
        calls.append(kwargs)
        return load(str(tmp_path), **kwargs)

    monkeypatch.setattr(plugin.MobileNetV2ForImageClassification, 'from_pretrained', staticmethod(from_folder))
    wrapper = plugin.get_model('mobilenet_v2_1_4_224')
    assert {parameter.dtype for parameter in wrapper._model.parameters()} == {torch.float32}
    default = load(str(tmp_path))
    if next(default.parameters()).dtype == torch.float32:
        assert fingerprint(model_config(load(str(tmp_path), **calls[0]))) == fingerprint(model_config(default))
