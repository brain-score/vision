"""alexnet_altahan_19: AlexNet fine-tuned on ImageNet with zoom-out and random-convolution augmentation, read out through
compressed, normalised multi-layer populations.

torchvision AlexNet (61,100,840 parameters), fine-tuned from the ImageNet-1k weights on ImageNet-1k for 5.12M images.
Optimiser: SGD, lr 1e-3 with a cosine schedule, momentum 0.9, weight decay 5e-4, batch 256, cross-entropy.
Augmentation: random-resized crop and horizontal flip; zoom-out on 70% of the images (each downscaled by a factor drawn
from U[0.4, 1], antialiased bilinear, and padded back to 224 px, centred, with the mean grey); then a random-convolution
blend on half of the images (Xu et al. 2021: one random 3-to-3-channel convolution per batch, kernel size 1, 3, 5 or 7,
He-normal weights, mixed with the normalised image as alpha * x + (1 - alpha) * conv(x), alpha ~ U(0, 1) per image).
The state dict is torchvision's.

Images are presented at 224 px over 8 degrees. V1 reads 'v1_sqrt_concat': the elementwise square root of flattened
pool1 (features.2) and of conv2's ReLU (features.4), each L2-normalised per image, concatenated. V2 reads 'v2_root4':
the elementwise fourth root of pool2 (features.5). V4 reads 'v4_concat': conv3's, conv4's and conv5's ReLUs
(features.7, features.9, features.11), each divided at every position by its channel RMS, max-pooled 3x3 with stride 1,
flattened and concatenated. IT reads 'it_concat': a 3x3 stride-1 max pool of pool5 (features.12), fc6's ReLU
(classifier.2) and fc7's ReLU (classifier.5), flattened and concatenated. The behavioural readout 'logits_centred_l2'
is the classifier.6 logits with each image's mean subtracted, scaled to unit L2 norm. The taps have no parameters, and
nothing is fit to data. The logits (forward()'s output, classifier.6) are the plain AlexNet logits of the image.
"""
import functools

import torch
import torchvision
from torch import nn

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'alexnet_altahan_19'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/alexnet_altahan_19.pt'
WEIGHTS_VERSION_ID = 'B6obNoPvVhIUEFNAxqBWedIxbtFiAHmg'
WEIGHTS_SHA1 = '3d1ee0959b7d9e0a681835d43d31b82acb9803cd'   # checked after download (load_file does not verify it)

BIBTEX = """@incollection{NIPS2012_4824,
                  title = {ImageNet Classification with Deep Convolutional Neural Networks},
                  author = {Alex Krizhevsky and Sutskever, Ilya and Hinton, Geoffrey E},
                  booktitle = {Advances in Neural Information Processing Systems 25},
                  pages = {1097--1105},
                  year = {2012},
                  publisher = {Curran Associates, Inc.}
                  }"""

IMAGE_SIZE = 224
LAYERS = ['v1_sqrt_concat', 'v2_root4', 'v4_concat', 'it_pool', 'it_concat', 'features.2', 'features.4', 'features.5',
          'features.7', 'features.9', 'features.11', 'features.12', 'classifier.2', 'classifier.5', 'logits_centred_l2']
# Brain-Score's committed map for its 'alexnet' plugin (region_layer_map/alexnet.json), except
# V1 -> v1_sqrt_concat: elementwise sqrt of flattened pool1 (features.2) and of conv2's ReLU (features.4), each
#   L2-normalised per image, concatenated;
# V2 -> v2_root4: elementwise fourth root (x^0.25) of pool2 (features.5);
# V4 -> v4_concat: conv3's ReLU (features.7), conv4's ReLU (features.9) and conv5's ReLU (features.11), each divided at every location by its channel
#   RMS, max-pooled 3x3 (stride 1, padding 1), flattened and concatenated;
# IT -> it_concat: flattened it_pool (3x3 stride-1 max pool of features.12), raw fc6 ReLU (classifier.2) and raw fc7
#   ReLU (classifier.5), concatenated without normalisation; and the behavioral readout -> logits_centred_l2 (fc8 logits, mean-centred then L2-normalised per image).
# Set to None to let Brain-Score's LayerSelection choose layers on the public dev benchmarks.
REGION_LAYER_MAP = {'V1': 'v1_sqrt_concat', 'V2': 'v2_root4', 'V4': 'v4_concat', 'IT': 'it_concat'}
BEHAVIORAL_READOUT_LAYER = 'logits_centred_l2'
VISUAL_DEGREES = 8            # how large the model's field of view is taken to be (Brain-Score's default)


class SqrtFlatConcat(nn.Module):
    """Parameter-free tap: flattens each (non-negative, post-ReLU) input to (N, -1), takes the elementwise square
    root to compress heavy-tailed units, L2-normalises it per image, and concatenates them along the unit axis."""

    def forward(self, *xs):
        return torch.cat([nn.functional.normalize(x.flatten(1).clamp_min(0).sqrt(), dim=1) for x in xs], dim=1)


class Root4(nn.Module):
    """Parameter-free tap: elementwise fourth root (x^0.25) of a non-negative (post-ReLU) input, compressing
    heavy-tailed units more strongly than a square root."""

    def forward(self, x):
        return x.clamp(min=0).pow(0.25)


class RawFlatConcat(nn.Module):
    """Parameter-free tap: flattens each input to (N, -1) and concatenates them along the unit axis, unscaled."""

    def forward(self, *xs):
        return torch.cat([x.flatten(1) for x in xs], dim=1)


class RMSPoolConcat(nn.Module):
    """Parameter-free tap: divides each input at every spatial position by its channel RMS (+1e-6), max-pools it
    3x3 with stride 1 and padding 1 (spatial size unchanged), flattens it to (N, -1) and concatenates them along
    the unit axis. The division returns a new tensor, so later in-place ReLUs cannot alter the tap."""

    def forward(self, *xs):
        return torch.cat([nn.functional.max_pool2d(x / (x.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6),
                                                   3, stride=1, padding=1).flatten(1) for x in xs], dim=1)


class CentredL2(nn.Module):
    """Parameter-free: subtract each image's mean over units, then scale it to unit L2 norm, so dot
    products between images become correlations."""

    def forward(self, x):
        return nn.functional.normalize(x - x.mean(dim=1, keepdim=True), dim=1)


class TappedAlexNet(nn.Module):
    """AlexNet with six parameter-free side taps: v1_sqrt_concat, the elementwise sqrt of flattened pool1 (features.2)
    and of conv2's ReLU (features.4), each L2-normalised per image, concatenated into one unit population for V1;
    v2_root4, the elementwise fourth root of pool2 (features.5) for V2; v4_concat, conv3's, conv4's and conv5's ReLUs
    (features.7, features.9, features.11), each RMS-normalised over channels per location, 3x3 stride-1 max-pooled and flattened, concatenated
    for V4; it_pool, a 3x3 stride-1 max pool (padding 1) of
    features.12's output, so IT keeps pool5's 256x6x6 layout with a little more position tolerance; it_concat,
    flattened it_pool, raw fc6 ReLU (classifier.2) and raw fc7 ReLU (classifier.5), concatenated without
    normalisation, for IT; and
    logits_centred_l2, the fc8 logits mean-centred and L2-normalised per image, for the behavioral readout.

    The taps are registered first so the classifier stays the last-registered module; it runs on a side
    branch, so the logits and the state-dict keys are exactly those of the wrapped AlexNet."""

    def __init__(self, base):
        super().__init__()
        self.v1_sqrt_concat = SqrtFlatConcat()
        self.v2_root4 = Root4()
        self.v4_concat = RMSPoolConcat()
        self.logits_centred_l2 = CentredL2()
        self.it_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.it_concat = RawFlatConcat()
        self.features, self.avgpool, self.classifier = base.features, base.avgpool, base.classifier

    def forward(self, x):
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 2:
                pool1 = x
            elif i == 4:
                self.v1_sqrt_concat(pool1, x)
            elif i == 5:
                self.v2_root4(x)
            elif i == 7:
                conv3 = x
            elif i == 9:
                conv4 = x
            elif i == 11:
                self.v4_concat(conv3, conv4, x)
            elif i == 12:
                it_pooled = self.it_pool(x)
        x = torch.flatten(self.avgpool(x), 1)
        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if i == 2:
                fc6 = x
            elif i == 5:
                self.it_concat(it_pooled, fc6, x)
        self.logits_centred_l2(x)  # read by Brain-Score's hook; output discarded
        return x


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
    model = TappedAlexNet(model).eval()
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
