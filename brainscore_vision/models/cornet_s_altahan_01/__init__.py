from brainscore_vision import model_registry
from .model import get_model, get_layers, RecurrentCommitment, REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER, VISUAL_DEGREES

model_registry['cornet_s_altahan_01'] = lambda: RecurrentCommitment(
    identifier='cornet_s_altahan_01',
    activations_model=get_model('cornet_s_altahan_01'),
    layers=get_layers('cornet_s_altahan_01'),
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    visual_degrees=VISUAL_DEGREES)
