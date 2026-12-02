import functools

import torch
import torch.nn.functional as F
import torchvision.models

from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
from brainscore_vision.model_helpers.activations.pytorch import load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

# ResNet-50s trained with the ffcv-imagenet pipeline (alienworld project):
#   rn50 config, 88 epochs, BlurPool enabled, DistributedDataParallel (state_dict keys prefixed "module.").
# Identifiers follow the pattern resnet50_<transform>_<seed>.
#
# Weights are downloaded from Brain-Score S3 storage (user_899) when a model is built.
BS_BUCKET = "brainscore-storage"
BS_FOLDER = "brainscore-vision/models/user_899/"

# identifier -> (weights filename on S3, version_id)
MODELS = {
    'resnet50_highpass50_13593': ("highpass50_13593_weights.pt", "dwX1Upu9pczbvMs2BHnCiQDGSL9fqoIl"),
}


def get_weights_path(name):
    from brainscore_core.supported_data_standards.brainio.s3 import load_file
    filename, version_id = MODELS[name]
    file_path = load_file(bucket=BS_BUCKET, folder_name=BS_FOLDER,
                          relative_path=filename, version_id=version_id)
    return file_path


LAYERS = ['conv1', 'layer1', 'layer2', 'layer3', 'layer4', 'avgpool', 'fc']


class BlurPoolConv2d(torch.nn.Module):
    """Identical to BlurPoolConv2d in ffcv-imagenet/train_imagenet.py, so checkpoint keys match."""

    def __init__(self, conv):
        super().__init__()
        default_filter = torch.tensor([[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]]) / 16.0
        filt = default_filter.repeat(conv.in_channels, 1, 1, 1)
        self.conv = conv
        self.register_buffer('blur_filter', filt)

    def forward(self, x):
        blurred = F.conv2d(x, self.blur_filter, stride=1, padding=(1, 1),
                           groups=self.conv.in_channels, bias=None)
        return self.conv.forward(blurred)


def apply_blurpool(mod: torch.nn.Module):
    # same replacement rule as training: strided convs with >= 16 input channels
    for name, child in mod.named_children():
        if isinstance(child, torch.nn.Conv2d) and (max(child.stride) > 1 and child.in_channels >= 16):
            setattr(mod, name, BlurPoolConv2d(child))
        else:
            apply_blurpool(child)


def load_resnet50(checkpoint_path):
    model = torchvision.models.resnet50(weights=None)
    apply_blurpool(model)
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    state_dict = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def get_model(name):
    assert name in MODELS, f"unknown model {name}"
    model = load_resnet50(get_weights_path(name))
    # standard ImageNet preprocessing (resize 224, mean/std normalization) -- matches training normalization
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier=name, model=model, preprocessing=preprocessing)
    wrapper.image_size = 224
    return wrapper


def get_layers(name):
    assert name in MODELS, f"unknown model {name}"
    return LAYERS


def get_bibtex(model_identifier):
    return """"""


if __name__ == '__main__':
    check_models.check_base_models(__name__)
