"""HMO (Yamins et al. 2014, PNAS) rebuilt by re-running the paper's optimisation procedure.

The original HMO weights / hyperparameters were never released and are lost. These models are a reproduction:
we re-implemented the Hierarchical Modular Optimization procedure (TPE hyperparameter search over random-filter
L-N-P networks of depth 1-3, AdaBoost selection of 10 components per round, 3 rounds of error-reweighting, a boosted
second level on top), ran it on a re-rendered screening set, and saved the selected networks as a JSON spec
(hyperparameters + RNG seeds of the random filters + frozen per-channel normalisation statistics). Nothing is
trained by gradient descent and there are no weight files: the network is rebuilt deterministically from
``specs/<identifier>.json`` (numpy RandomState per layer). See README.md for the procedure, all guesses and scores.

Layers (named nn.Identity taps on HMOMixture):
  layer1: 1st-layer outputs of all level-1 components, spatially aligned + concatenated      -> V1
  layer2: 2nd-layer outputs of the level-1 components with depth >= 2, aligned + concatenated -> V2
  layer3: level-1 mixture output (30 components, 27 x 27), before the level-1 z-score         -> V4
  layer4: top mixture output (30 single-layer components, 5 x 5), after the top z-score       -> IT
as in the paper (Fig. 2: top layer -> IT, penultimate layer 3 -> V4).
"""
import functools
import os

import numpy as np
import torch
from PIL import Image

from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
from brainscore_vision.model_helpers.check_submission import check_models
from .mixture import build_mixture

BIBTEX = """@article{yamins2014performance,
    title={Performance-optimized hierarchical models predict neural responses in higher visual cortex},
    author={Yamins, Daniel L K and Hong, Ha and Cadieu, Charles F and Solomon, Ethan A and Seibert, Darren and DiCarlo, James J},
    journal={Proceedings of the National Academy of Sciences},
    volume={111}, number={23}, pages={8619--8624}, year={2014},
    doi={10.1073/pnas.1403112111}}"""

# one spec per registered identifier; dropping a model = removing its line here, its registry line in
# __init__.py, specs/<identifier>.json and region_layer_map/<identifier>.json
SPECS = {
    'hmo_yamins2014_v14': 'hmo_yamins2014_v14.json',  # v5's level 1, HvM-selected top
    'hmo_yamins2014_v15': 'hmo_yamins2014_v15.json',  # most faithful level 1 (v7's), HvM-selected top
}
SPEC_DIR = os.path.join(os.path.dirname(__file__), 'specs')

LAYERS = ['layer1', 'layer2', 'layer3', 'layer4']
# Yamins et al. 2014: top layer -> IT, layer 3 -> V4; layers 1 / 2 -> V1 / V2.
REGION_LAYER_MAP = {'V1': 'layer1', 'V2': 'layer2', 'V4': 'layer3', 'IT': 'layer4'}
VISUAL_DEGREES = 8  # HvM images (on which HMO was evaluated) were shown at 8 deg


def load_preprocess_gray(image_filepaths, image_size):
    """Grayscale, resized to image_size x image_size, pixel / 255 (no mean/std normalisation), as during screening."""
    out = []
    for fp in image_filepaths:
        im = Image.open(fp).convert('L')
        if im.size != (image_size, image_size):
            im = im.resize((image_size, image_size), Image.BILINEAR)
        out.append(np.asarray(im, dtype=np.float32)[None] / 255.0)
    return np.stack(out)


def get_model_list():
    return list(SPECS)


def get_model(name):
    assert name in SPECS, f'unknown identifier {name}'
    net = build_mixture(os.path.join(SPEC_DIR, SPECS[name]))
    # PytorchWrapper reads next(model.parameters()) for the device/dtype; the mixture only has (random-filter)
    # buffers, so register an unused, frozen anchor parameter.
    net.register_parameter('_dtype_anchor', torch.nn.Parameter(torch.zeros(1), requires_grad=False))
    preprocessing = functools.partial(load_preprocess_gray, image_size=net.input_size)
    wrapper = PytorchWrapper(identifier=name, model=net, preprocessing=preprocessing)
    wrapper.image_size = net.input_size  # 256
    return wrapper


def get_layers(name):
    assert name in SPECS, f'unknown identifier {name}'
    return LAYERS


def get_bibtex(model_identifier):
    return BIBTEX


if __name__ == '__main__':
    check_models.check_base_models(__name__)
