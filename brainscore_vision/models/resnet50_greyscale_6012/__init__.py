from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from .model import get_model, get_layers

# NOTE: Brain-Score locates plugins by text-searching for the literal string model_registry['<identifier>'],
# so each model needs its own explicit registration line (no loops).
model_registry['resnet50_greyscale_6012'] = lambda: ModelCommitment(identifier='resnet50_greyscale_6012', activations_model=get_model('resnet50_greyscale_6012'), layers=get_layers('resnet50_greyscale_6012'))
