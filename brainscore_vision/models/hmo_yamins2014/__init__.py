from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from .model import get_model, get_layers, REGION_LAYER_MAP, VISUAL_DEGREES

# Reproductions of HMO (Yamins et al. 2014, PNAS) by re-running the paper's optimisation procedure; see README.md.
# Each entry is independent (own spec in specs/, own region_layer_map/*.json): remove a line to drop a model.

# narrow level 1 (SI filter counts) + top selected on HvM V3 categorization; best categorization (V3 0.824)
model_registry['hmo_yamins2014_v14'] = lambda: ModelCommitment(
    identifier='hmo_yamins2014_v14', activations_model=get_model('hmo_yamins2014_v14'),
    layers=get_layers('hmo_yamins2014_v14'), region_layer_map=REGION_LAYER_MAP, visual_degrees=VISUAL_DEGREES)

# same top recipe on the most procedure-faithful level 1 (Pinto et al. 2009 thresholds, Fig. S1B-matched set)
model_registry['hmo_yamins2014_v15'] = lambda: ModelCommitment(
    identifier='hmo_yamins2014_v15', activations_model=get_model('hmo_yamins2014_v15'),
    layers=get_layers('hmo_yamins2014_v15'), region_layer_map=REGION_LAYER_MAP, visual_degrees=VISUAL_DEGREES)
