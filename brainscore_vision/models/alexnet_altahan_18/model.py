"""alexnet_altahan_18: AlexNet fine-tuned on ImageNet with AugMix, random convolutions and random erasing, read out over
6 degrees through a low-passed early pass and multi-layer V4 and IT populations.

torchvision AlexNet (61,100,840 parameters), fine-tuned from the ImageNet-1k weights on ImageNet-1k for 5.12M images.
Optimiser: SGD, lr 1e-3 with a cosine schedule, momentum 0.9, weight decay 5e-4, batch 256. Augmentation: random-resized
crop and horizontal flip; on a random half of the images, AugMix (Hendrycks et al. 2020) without the JSD loss and without
the ImageNet-C-overlapping ops (3 chains of 1-3 ops, severity 3, Dirichlet-mixed, then blended with the image); on every
image, a random-convolution blend (Xu et al. 2021: one random 3-to-3-channel convolution per batch, kernel size 1, 3, 5
or 7, weights ~ N(0, 1/(3k^2)), rescaled to each image's per-channel mean and std and mixed with the image by
alpha ~ U(0, 1)); then random erasing (p 0.5, area 0.02-0.33, aspect 0.3-3.3), each box filled with pure black, pure
white or the mean grey, one of the three drawn per image. The state dict is torchvision's.

Images are presented at 224 px over 6 degrees. V1 and V2 read features.5 (pool2) of a separate pass on a low-passed
copy of the image (bilinear, antialiased resampling to 168 px and back to 224 px). V4 reads 'v4_union', the flattened
conv3 and conv4 ReLU outputs (features.7 and features.9) concatenated; IT reads 'it_concat', the flattened pool5
(features.12), fc6 ReLU (classifier.2) and fc7 ReLU (classifier.5) concatenated. The behavioural readout
'behavior_logits' is the classifier.6 logits of the image with each image's mean logit subtracted, scaled to unit L2
norm. The taps have no parameters, and nothing is fit to data. The logits (forward()'s output, classifier.6) are the
plain AlexNet logits of the unmodified image.
"""
import functools

import torch
import torchvision

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'alexnet_altahan_18'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/alexnet_altahan_18.pt'
WEIGHTS_VERSION_ID = 'U5qvocSsEl6chkTxIIYcPcG9ydXeBnEa'
WEIGHTS_SHA1 = '42f2845124526a3d33fd83f3f2b9f7a966379bab'   # checked after download (load_file does not verify it)

BIBTEX = """@incollection{NIPS2012_4824,
                  title = {ImageNet Classification with Deep Convolutional Neural Networks},
                  author = {Alex Krizhevsky and Sutskever, Ilya and Hinton, Geoffrey E},
                  booktitle = {Advances in Neural Information Processing Systems 25},
                  pages = {1097--1105},
                  year = {2012},
                  publisher = {Curran Associates, Inc.}
                  }"""

IMAGE_SIZE = 224
LAYERS = ['features.2', 'features.5', 'features.7', 'features.9', 'features.12',
          'classifier.2', 'classifier.5', 'behavior_logits', 'v4_union', 'it_concat']
# V1 and V2 on the low-passed pass's pool2; V4 and IT on the multi-layer union taps.
REGION_LAYER_MAP = {'V1': 'features.5', 'V2': 'features.5', 'V4': 'v4_union', 'IT': 'it_concat'}
BEHAVIORAL_READOUT_LAYER = 'behavior_logits'  # classifier.6 logits, centred and L2-normalised per image
VISUAL_DEGREES = 6            # field of view (Brain-Score's default: 8)
LOWRES_SIZE = 168             # V1 and V2 read a pass on the input resampled 224 -> 168 -> 224 px (a low-passed view)


class CenteredL2(torch.nn.Module):
    """Parameter-free tap: subtracts each image's mean logit and scales it to unit L2 norm."""
    def forward(self, x):
        return torch.nn.functional.normalize(x - x.mean(dim=1, keepdim=True), dim=1)


class FlattenConcat(torch.nn.Module):
    """Parameter-free union population: flattens each input per image and concatenates them along units."""
    def forward(self, *xs):
        return torch.cat([torch.flatten(x, 1) for x in xs], dim=1)


class LowRes(torch.nn.Module):
    """Parameter-free: bilinearly downscales the input to LOWRES_SIZE px (antialiased) and upsamples it back."""
    def forward(self, x):
        size = x.shape[-1]
        z = torch.nn.functional.interpolate(x, size=LOWRES_SIZE, mode='bilinear', align_corners=False,
                                            antialias=True)
        return torch.nn.functional.interpolate(z, size=size, mode='bilinear', align_corners=False)


class AlexNetTapped(torch.nn.Module):
    """AlexNet with parameter-free taps: `behavior_logits` (normalised logits), `v4_union` (conv3 ReLU
    features.7 and conv4 ReLU features.9, flattened and concatenated) and `it_concat` (flattened pool5
    features.12, fc6 classifier.2 and fc7 classifier.5, concatenated). The taps are registered first so classifier stays the
    last-registered module, and the base modules keep their names (features.*, classifier.*).

    Two passes. Low-res pass: features.0-5 run through their hooks on the LowRes input (features.2 and
    features.5 = V1 and V2). Native pass: features.0-5 are called via forward(), which skips their hooks (so
    the low-res values stay recorded); features.6-12, the classifier, the taps and the returned logits run
    normally on the unmodified input."""
    def __init__(self, base):
        super().__init__()
        self.behavior_logits = CenteredL2()
        self.v4_union = FlattenConcat()
        self.it_concat = FlattenConcat()
        self.lowres = LowRes()
        self.features, self.avgpool, self.classifier = base.features, base.avgpool, base.classifier

    def forward(self, x):
        self.features[:6](self.lowres(x))       # V1 and V2 taps on the low-res view
        for layer in self.features[:6]:
            x = layer.forward(x)
        conv3 = self.features[6:8](x)
        conv4 = self.features[8:10](conv3)
        self.v4_union(conv3, conv4)   # read by its hook only
        x = torch.flatten(self.avgpool(self.features[10:](conv4)), 1)
        h = self.classifier[:3](x)
        h7 = self.classifier[3:6](h)
        self.it_concat(x, h, h7)      # read by its hook only
        logits = self.classifier[6](h7)
        self.behavior_logits(logits)  # read by Brain-Score's hook; forward still returns the raw logits
        return logits


def get_model_list():
    return [IDENTIFIER]


def get_model(name):
    assert name == IDENTIFIER
    path = load_file(bucket='brainscore-storage', folder_name='brainscore-vision/models',
                     relative_path=WEIGHTS_RELATIVE_PATH, version_id=WEIGHTS_VERSION_ID)
    if sha1_hash(path) != WEIGHTS_SHA1:
        raise ValueError(f'{path} does not match sha1 {WEIGHTS_SHA1}')
    model = torchvision.models.alexnet(weights=None)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model = AlexNetTapped(model).eval()
    preprocessing = functools.partial(load_preprocess_images, image_size=IMAGE_SIZE)
    wrapper = PytorchWrapper(identifier=IDENTIFIER, model=model, preprocessing=preprocessing)
    wrapper.image_size = IMAGE_SIZE
    return wrapper


def get_layers(name):
    assert name == IDENTIFIER
    return LAYERS


def get_bibtex(model_identifier):
    return BIBTEX


if __name__ == '__main__':
    check_models.check_base_models(__name__)
