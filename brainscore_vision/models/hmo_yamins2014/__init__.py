from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from .model import get_model, get_layers, REGION_LAYER_MAP, VISUAL_DEGREES

# Reproductions of HMO (Yamins et al. 2014, PNAS) by re-running the paper's optimisation procedure; see README.md.
# Each entry is independent (own spec in specs/, own region_layer_map/*.json): remove a line to drop a model.

# most procedure-faithful reproduction (Pinto et al. 2009 thresholds, depth 1-3, screening set matched to SI Fig. S1B)
model_registry['hmo_yamins2014_v7'] = lambda: ModelCommitment(
    identifier='hmo_yamins2014_v7', activations_model=get_model('hmo_yamins2014_v7'),
    layers=get_layers('hmo_yamins2014_v7'), region_layer_map=REGION_LAYER_MAP, visual_degrees=VISUAL_DEGREES)

# best-scoring reproduction (guessed continuous level-1 thresholds, earlier screening set)
model_registry['hmo_yamins2014_v5'] = lambda: ModelCommitment(
    identifier='hmo_yamins2014_v5', activations_model=get_model('hmo_yamins2014_v5'),
    layers=get_layers('hmo_yamins2014_v5'), region_layer_map=REGION_LAYER_MAP, visual_degrees=VISUAL_DEGREES)
