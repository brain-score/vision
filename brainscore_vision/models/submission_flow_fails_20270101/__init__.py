from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from .model import get_model, LAYERS

model_registry['submission_flow_fails_20270101'] = lambda: ModelCommitment(identifier='submission_flow_fails_20270101', activations_model=get_model(), layers=LAYERS)
