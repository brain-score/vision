import functools
import hashlib
import json
import types

import numpy as np
import pytest
import transformers
from PIL import Image

import brainscore_vision
from brainscore_core.extraction_cache import fingerprint
from . import model as plugin

NAME = 'cvt_cvt-13-384-in22k_finetuned-in1k_4_LucyV4'
CHECKPOINT = 'microsoft/cvt-13-384-22k'
IMAGE_SIZE = 384
PIXELS_SHA256 = '5f3eac41e31d3ad9d550b75c5ba456d526bcf700081d1f8e0c917409d6f58a34'


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('cvt_cvt-13-384-in22k_finetuned-in1k_4_LucyV4')
    assert model.identifier == 'cvt_cvt-13-384-in22k_finetuned-in1k_4_LucyV4'


@pytest.fixture
def local_checkpoint(monkeypatch, tmp_path):
    """The image processor settings in a folder and a tiny CvT from a config: nothing is downloaded."""
    folder = tmp_path / 'checkpoint'
    folder.mkdir()
    (folder / 'preprocessor_config.json').write_text(json.dumps({
        'crop_pct': 0.875, 'do_normalize': True, 'do_resize': True, 'feature_extractor_type': 'ConvNextFeatureExtractor',
        'image_mean': [0.485, 0.456, 0.406], 'image_std': [0.229, 0.224, 0.225], 'resample': 3, 'size': IMAGE_SIZE}))
    network = transformers.CvtForImageClassification(
        transformers.CvtConfig(embed_dim=[8, 8, 8], num_heads=[1, 1, 1], depth=[1, 2, 3])).eval()
    for loader in (transformers.AutoFeatureExtractor, transformers.AutoImageProcessor):
        load = loader.from_pretrained   # bound before the patch below
        def from_folder(identifier, load=load, **kwargs):
            assert identifier == CHECKPOINT
            return load(str(folder), **kwargs)
        monkeypatch.setattr(loader, 'from_pretrained', staticmethod(from_folder))
    monkeypatch.setattr(plugin.CvtForImageClassification, 'from_pretrained', staticmethod(lambda _: network))
    picture = tmp_path / 'picture.png'
    Image.fromarray(np.random.RandomState(0).randint(0, 255, (300, 260, 3), dtype=np.uint8)).save(picture)
    return folder, network, str(picture)


def test_the_feature_extractor_is_used_where_transformers_has_it(local_checkpoint):
    if not hasattr(transformers, 'ConvNextFeatureExtractor'):
        pytest.skip('this transformers release has no ConvNextFeatureExtractor')
    folder, network, picture = local_checkpoint
    wrapper = plugin.get_model(NAME)
    assert type(wrapper._extractor.preprocess.keywords['processor']) is transformers.ConvNextFeatureExtractor
    reference = plugin.PytorchWrapper(identifier=NAME, model=network, preprocessing=functools.partial(
        plugin.load_preprocess_images, processor=transformers.AutoFeatureExtractor.from_pretrained(CHECKPOINT),
        image_size=IMAGE_SIZE))
    reference.image_size = IMAGE_SIZE
    assert fingerprint(wrapper._extractor.cache_config()) == fingerprint(reference._extractor.cache_config())


def test_without_the_feature_extractor_the_pil_image_processor_gives_the_same_pixels(monkeypatch, local_checkpoint):
    """The stand-in for transformers lacks ConvNextFeatureExtractor, as transformers 5 does."""
    folder, network, picture = local_checkpoint
    monkeypatch.setattr(plugin, 'transformers', types.SimpleNamespace())
    preprocess = plugin.get_model(NAME)._extractor.preprocess
    pil_name = 'ConvNextImageProcessorPil' if hasattr(transformers, 'ConvNextImageProcessorPil') else 'ConvNextImageProcessor'
    assert type(preprocess.keywords['processor']).__name__ == pil_name
    pixels = preprocess([picture])
    if hasattr(transformers, 'ConvNextFeatureExtractor'):
        expected = plugin.load_preprocess_images([picture], image_size=IMAGE_SIZE,
                                                 processor=transformers.AutoFeatureExtractor.from_pretrained(CHECKPOINT))
        np.testing.assert_array_equal(pixels, expected)
    else:   # the pixels that the feature extractor gave on transformers 4.57.6
        assert hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest() == PIXELS_SHA256
