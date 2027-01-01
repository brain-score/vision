from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from .model import get_model, LAYERS

model_registry['layer_map_test_alexnet'] = lambda: ModelCommitment(
    identifier='layer_map_test_alexnet',
    activations_model=get_model(),
    layers=LAYERS)
