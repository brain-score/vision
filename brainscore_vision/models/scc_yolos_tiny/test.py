import functools
import hashlib
import json
import types

import numpy as np
import pytest
import torch
import transformers
from PIL import Image

import brainscore_vision
from brainscore_core.extraction_cache import fingerprint, model_config
from . import model as plugin

# the pixels of the picture below on transformers 4.57.6
PIXELS_SHA256 = 'dc4344e492698b783c9e264ceb13e9694201408368deb1620c92fe9bca95eabc'


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('yolos_tiny')
    assert model.identifier == 'yolos_tiny'


@pytest.fixture
def local_checkpoint(monkeypatch, tmp_path):
    """The image processor settings in a folder and a tiny YOLOS from a config: nothing is downloaded."""
    folder = tmp_path / 'checkpoint'
    folder.mkdir()
    (folder / 'preprocessor_config.json').write_text(json.dumps({
        'do_normalize': True, 'do_resize': True, 'feature_extractor_type': 'YolosFeatureExtractor',
        'format': 'coco_detection', 'image_mean': [0.485, 0.456, 0.406], 'image_std': [0.229, 0.224, 0.225],
        'max_size': 1333, 'size': 512}))
    for name in ('YolosImageProcessor', 'YolosImageProcessorPil'):
        if hasattr(transformers, name):
            load = getattr(transformers, name).from_pretrained.__func__   # unbound before the patch below
            def from_folder(cls, identifier, load=load, **kwargs):
                assert identifier == 'hustvl/yolos-tiny'
                return load(cls, str(folder), **kwargs)
            monkeypatch.setattr(getattr(transformers, name), 'from_pretrained', classmethod(from_folder))
    network = transformers.YolosForObjectDetection(transformers.YolosConfig(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, image_size=[16, 16],
        patch_size=8, num_detection_tokens=2)).eval()
    monkeypatch.setattr(plugin.YolosForObjectDetection, 'from_pretrained', staticmethod(lambda _, **kwargs: network))
    picture = tmp_path / 'picture.png'
    Image.fromarray(np.random.RandomState(0).randint(0, 255, (300, 260, 3), dtype=np.uint8)).save(picture)
    return network, str(picture)


def pixel_hash(preprocess, picture):
    return hashlib.sha256(np.ascontiguousarray(preprocess([picture])).tobytes()).hexdigest()


def test_the_processor_is_used_as_before_where_transformers_has_no_pil_name(local_checkpoint):
    if hasattr(transformers, 'YolosImageProcessorPil'):
        pytest.skip('this transformers release names a PIL processor YolosImageProcessorPil')
    network, picture = local_checkpoint
    wrapper = plugin.get_model('yolos_tiny')
    assert type(wrapper._extractor.preprocess.keywords['processor']) is transformers.YolosImageProcessor
    reference = plugin.Yolos_Tiny_PytorchWrapper(identifier='yolos_tiny', model=network, preprocessing=functools.partial(
        plugin.load_preprocess_images, processor=transformers.YolosImageProcessor.from_pretrained('hustvl/yolos-tiny'),
        image_size=224))
    reference.image_size = 224
    assert fingerprint(wrapper._extractor.cache_config()) == fingerprint(reference._extractor.cache_config())
    assert pixel_hash(wrapper._extractor.preprocess, picture) == PIXELS_SHA256


def test_the_pil_processor_is_used_where_transformers_names_it(monkeypatch, local_checkpoint):
    network, picture = local_checkpoint
    pil = getattr(transformers, 'YolosImageProcessorPil', None)
    if pil is None:   # the stand-in for transformers names the PIL processor, as transformers 5 does
        pil = type('YolosImageProcessorPil', (transformers.YolosImageProcessor,), {})
        monkeypatch.setattr(plugin, 'transformers', types.SimpleNamespace(YolosImageProcessorPil=pil))
    preprocess = plugin.get_model('yolos_tiny')._extractor.preprocess
    assert type(preprocess.keywords['processor']) is pil
    assert pixel_hash(preprocess, picture) == PIXELS_SHA256


def test_the_model_loads_in_float32(monkeypatch, local_checkpoint, tmp_path):
    """A float16 checkpoint loads in float32. Where float32 is the default load (transformers 4), the loaded
    model, and with it the cache key, is that of the default load."""
    network, picture = local_checkpoint
    network.half().save_pretrained(tmp_path / 'float16')
    # the loader of transformers, as the fixture replaces YolosForObjectDetection.from_pretrained
    load = functools.partial(transformers.PreTrainedModel.from_pretrained.__func__, transformers.YolosForObjectDetection)
    calls = []

    def from_folder(identifier, **kwargs):
        assert identifier == 'hustvl/yolos-tiny'
        calls.append(kwargs)
        return load(str(tmp_path / 'float16'), **kwargs)

    monkeypatch.setattr(plugin.YolosForObjectDetection, 'from_pretrained', staticmethod(from_folder))
    wrapper = plugin.get_model('yolos_tiny')
    assert {parameter.dtype for parameter in wrapper._model.parameters()} == {torch.float32}
    default = load(str(tmp_path / 'float16'))
    if next(default.parameters()).dtype == torch.float32:
        assert fingerprint(model_config(load(str(tmp_path / 'float16'), **calls[0]))) == fingerprint(model_config(default))
