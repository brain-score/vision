import brainscore_vision
import pytest
import torch
import transformers

from brainscore_core.extraction_cache import fingerprint, model_config


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('efficientnet-b7')
    assert model.identifier == 'efficientnet-b7'


@pytest.mark.travis_slow
def test_the_model_loads_in_float32():
    """The module loads the checkpoint when it is imported. Where float32 is the default load (transformers 4),
    the loaded model, and with it the cache key, is that of the default load."""
    from . import model as plugin
    assert {parameter.dtype for parameter in plugin.model.parameters()} == {torch.float32}
    default = transformers.AutoModelForImageClassification.from_pretrained('google/efficientnet-b7')
    if next(default.parameters()).dtype == torch.float32:
        assert fingerprint(model_config(plugin.model)) == fingerprint(model_config(default))
