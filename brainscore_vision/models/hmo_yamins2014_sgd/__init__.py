from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from .model import get_model, get_layers, REGION_LAYER_MAP, VISUAL_DEGREES

# HMO-like L-N-P network with SGD-trained filters: NOT the paper's random-filter search + boosting (see README.md)
model_registry['hmo_yamins2014_sgd'] = lambda: ModelCommitment(
    identifier='hmo_yamins2014_sgd', activations_model=get_model('hmo_yamins2014_sgd'),
    layers=get_layers('hmo_yamins2014_sgd'), region_layer_map=REGION_LAYER_MAP, visual_degrees=VISUAL_DEGREES)
