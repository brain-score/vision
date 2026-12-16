import importlib

import torch
import transformers

from brainscore_core.extraction_cache import fingerprint, model_config

plugin = importlib.import_module('brainscore_vision.models.convnextv2-tiny.model')   # the folder name is no identifier


def test_the_model_loads_in_float32(monkeypatch, tmp_path):
    """A float16 checkpoint loads in float32. Where float32 is the default load (transformers 4), the loaded
    model, and with it the cache key, is that of the default load."""
    transformers.ConvNextV2ForImageClassification(transformers.ConvNextV2Config(
        hidden_sizes=[8, 8, 8, 8], depths=[1, 1, 1, 1], num_labels=3)).half().save_pretrained(tmp_path)
    load = transformers.ConvNextV2ForImageClassification.from_pretrained
    calls = []

    def from_folder(identifier, **kwargs):
        assert identifier == 'facebook/convnextv2-tiny-22k-224'
        calls.append(kwargs)
        return load(str(tmp_path), **kwargs)

    monkeypatch.setattr(plugin.ConvNextV2ForImageClassification, 'from_pretrained', staticmethod(from_folder))
    monkeypatch.setattr(plugin.AutoImageProcessor, 'from_pretrained', staticmethod(lambda *args, **kwargs: None))
    wrapper = plugin.get_model('convnextv2-tiny')
    assert {parameter.dtype for parameter in wrapper._model.parameters()} == {torch.float32}
    default = load(str(tmp_path))
    if next(default.parameters()).dtype == torch.float32:
        assert fingerprint(model_config(load(str(tmp_path), **calls[0]))) == fingerprint(model_config(default))
