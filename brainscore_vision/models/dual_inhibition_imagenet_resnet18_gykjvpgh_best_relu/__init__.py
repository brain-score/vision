from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment

from .model import get_model, get_layers

model_registry['dual_inhibition_imagenet_resnet18_gykjvpgh_best_relu'] = lambda: ModelCommitment(
    identifier='dual_inhibition_imagenet_resnet18_gykjvpgh_best_relu',
    activations_model=get_model(),
    layers=get_layers(),
)
