import json
import os

import numpy as np
import pytest
from PIL import Image

import brainscore_vision

from .mixture import build_mixture
from .model import LAYERS, REGION_LAYER_MAP, SPEC_DIR, SPECS

IDENTIFIERS = list(SPECS)


@pytest.fixture(scope='module')
def stimuli(tmp_path_factory):
    d = tmp_path_factory.mktemp('hmo_stimuli')
    rng = np.random.RandomState(0)
    paths = []
    for i in range(2):
        p = d / f'noise_{i}.png'
        Image.fromarray((rng.rand(320, 320, 3) * 255).astype('uint8')).save(p)
        paths.append(str(p))
    return paths


@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_commitment(identifier):
    model = brainscore_vision.load_model(identifier)
    assert model.identifier == identifier
    assert model.visual_degrees() == 8
    assert model.activations_model.image_size == 256


@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_region_layer_map_json_matches(identifier):
    path = os.path.join(os.path.dirname(__file__), 'region_layer_map', f'{identifier}.json')
    with open(path) as f:
        assert json.load(f) == REGION_LAYER_MAP


@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_rebuild_is_deterministic(identifier):
    """The network is rebuilt from hyperparameters + seeds: two builds must have identical filters."""
    spec = os.path.join(SPEC_DIR, SPECS[identifier])
    a, b = build_mixture(spec), build_mixture(spec)
    for (name, x), (_, y) in zip(a.named_buffers(), b.named_buffers()):
        assert np.array_equal(x.numpy(), y.numpy()), name


@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_activations(identifier, stimuli):
    with open(os.path.join(SPEC_DIR, SPECS[identifier])) as f:
        spec = json.load(f)
    model = brainscore_vision.load_model(identifier)
    assembly = model.activations_model(stimuli, layers=LAYERS)
    assert assembly.sizes['presentation'] == len(stimuli)
    assert set(assembly['layer'].values) == set(LAYERS)
    assert np.isfinite(assembly.values).all()
    # top layer: 30 components x n_filters x 5 x 5 (top_n_features as recorded by the search)
    assert (assembly['layer'].values == 'layer4').sum() == spec['top_n_features']
    # layer3: level-1 channels x 27 x 27
    level1_channels = sum(c['layers'][-1]['fbcorr']['n_filters'] for c in spec['levels'][0]['components'])
    assert (assembly['layer'].values == 'layer3').sum() == level1_channels * 27 * 27


@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_frozen_zscores_loaded(identifier):
    """Both levels carry frozen per-channel z-score statistics (level 1: input to the top; top: the IT read-out)."""
    net = build_mixture(os.path.join(SPEC_DIR, SPECS[identifier]))
    for level in (net.levels[0], net.levels[-1]):
        assert level.out_norm
        assert level.norm_mean.shape == level.norm_std.shape == (1, level.out_channels, 1, 1)
        assert (level.norm_std > 0).all()
