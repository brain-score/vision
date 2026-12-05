import json
import os

import numpy as np
from PIL import Image

import brainscore_vision

from .model import IDENTIFIER, LAYERS, REGION_LAYER_MAP, load_preprocess_images_gray


def test_preprocessing(tmp_path):
    p = tmp_path / 'img.png'
    Image.new('RGB', (360, 256), (255, 255, 255)).save(p)
    batch = load_preprocess_images_gray([str(p)])
    assert batch.shape == (1, 1, 224, 224)
    assert batch.dtype == np.float32
    np.testing.assert_allclose(batch, 1.0, rtol=1e-6)


def test_region_layer_map_json_matches():
    path = os.path.join(os.path.dirname(__file__), 'region_layer_map', f'{IDENTIFIER}.json')
    with open(path) as f:
        assert json.load(f) == REGION_LAYER_MAP


def test_commitment_and_activations(tmp_path):
    rng = np.random.RandomState(0)
    paths = []
    for i in range(2):
        p = tmp_path / f'noise_{i}.png'
        Image.fromarray((rng.rand(320, 320, 3) * 255).astype('uint8')).save(p)
        paths.append(str(p))
    model = brainscore_vision.load_model(IDENTIFIER)
    assert model.identifier == IDENTIFIER
    assert model.visual_degrees() == 8
    assert model.activations_model.image_size == 224
    assembly = model.activations_model(paths, layers=LAYERS)
    assert assembly.sizes['presentation'] == 2
    assert set(assembly['layer'].values) == set(LAYERS)
    assert np.isfinite(assembly.values).all()
    assert (assembly['layer'].values == 'layer4').sum() % 1250 == 0  # 1,250-channel top layer
