import types

import pytest
import torch
import transformers

import brainscore_vision
from brainscore_core.extraction_cache import fingerprint, model_config
from . import model as plugin


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('briaai_rmbg_1_4')
    assert model.identifier == 'briaai_rmbg_1_4'


class StandIn(transformers.PreTrainedModel):
    """A tiny stand-in for the remote BriaRMBG: like it, its __init__ does not call post_init."""
    config_class = transformers.PretrainedConfig
    post_init_calls = 0

    def __init__(self, config):
        super().__init__(config)
        self.conv_in = torch.nn.Conv2d(3, 4, 3)

    def post_init(self):
        StandIn.post_init_calls += 1
        super().post_init()

    def forward(self, x):
        return self.conv_in(x)


class StandInWithTiedKeys(StandIn):
    """A stand-in whose instances have all_tied_weights_keys without post_init."""

    def __init__(self, config):
        super().__init__(config)
        self.all_tied_weights_keys = {}


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    """A float16 checkpoint of the stand-in in a folder, in place of the remote code and weights: nothing is downloaded."""
    torch.manual_seed(0)
    StandIn(transformers.PretrainedConfig()).half().save_pretrained(tmp_path)
    load = transformers.PreTrainedModel.from_pretrained.__func__
    calls = []

    def from_folder(cls, identifier, **kwargs):
        assert identifier == 'briaai/rmbg-1.4'
        calls.append(kwargs)
        return load(cls, str(tmp_path), **kwargs)

    def auto_from_pretrained(identifier, trust_remote_code=False, **kwargs):
        assert trust_remote_code is True
        return StandIn.from_pretrained(identifier, **kwargs)

    def remote_class(reference, identifier):
        assert (reference, identifier) == ('briarmbg.BriaRMBG', 'briaai/rmbg-1.4')
        return StandIn

    monkeypatch.setattr(StandIn, 'from_pretrained', classmethod(from_folder))
    monkeypatch.setattr(StandIn, 'post_init_calls', 0)
    monkeypatch.setattr(plugin.AutoModelForImageSegmentation, 'from_pretrained', staticmethod(auto_from_pretrained))
    monkeypatch.setattr(plugin, 'get_class_from_dynamic_module', remote_class)
    return lambda **kwargs: load(StandIn, str(tmp_path), **kwargs), calls


def test_the_model_loads_in_float32(checkpoint):
    """A float16 checkpoint loads in float32. Where float32 is the default load (transformers 4), the loaded
    model, and with it the cache key, is that of the default load."""
    load, calls = checkpoint
    wrapper = plugin.get_model('briaai_rmbg_1_4')
    assert {parameter.dtype for parameter in wrapper._model.parameters()} == {torch.float32}
    default = load()
    if next(default.parameters()).dtype == torch.float32:
        assert fingerprint(model_config(load(**calls[0]))) == fingerprint(model_config(default))


def test_the_remote_class_is_loaded_as_before_where_transformers_does_not_read_the_tied_keys(checkpoint):
    if hasattr(transformers.PreTrainedModel, 'get_expanded_tied_weights_keys'):
        pytest.skip('this transformers release reads all_tied_weights_keys while it loads')
    load, calls = checkpoint
    model = plugin.get_model('briaai_rmbg_1_4')._model
    assert type(model) is StandIn
    assert StandIn.post_init_calls == 0
    assert fingerprint(model_config(model)) == fingerprint(model_config(load(dtype=torch.float32).to(model.device)))


def test_where_transformers_reads_the_tied_keys_a_subclass_runs_post_init(monkeypatch, checkpoint):
    """The stand-in for PreTrainedModel has get_expanded_tied_weights_keys, as transformers 5 has."""
    load, calls = checkpoint
    monkeypatch.setattr(plugin, 'PreTrainedModel', types.SimpleNamespace(get_expanded_tied_weights_keys=None))
    model = plugin.get_model('briaai_rmbg_1_4')._model
    assert type(model) is not StandIn and isinstance(model, StandIn)
    assert StandIn.post_init_calls == 1
    expected = load(dtype=torch.float32).state_dict()
    assert all(torch.equal(tensor.cpu(), expected[key]) for key, tensor in model.state_dict().items())


@pytest.mark.parametrize('model_class, post_init_calls', [(StandIn, 1), (StandInWithTiedKeys, 0)])
def test_the_subclass_runs_post_init_only_where_the_tied_keys_are_absent(monkeypatch, model_class, post_init_calls):
    monkeypatch.setattr(StandIn, 'post_init_calls', 0)
    model = plugin.with_post_init(model_class)(transformers.PretrainedConfig())
    assert isinstance(model, model_class) and type(model).__name__ == model_class.__name__
    assert StandIn.post_init_calls == post_init_calls
