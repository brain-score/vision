"""alexnet_altahan_13: AlexNet fine-tuned on ImageNet with colour distortion and random zoom-out, read out through fixed,
parameter-free taps.

torchvision AlexNet (61,100,840 parameters), fine-tuned from the ImageNet-1k weights on ImageNet-1k for 5.12M images
(SGD, lr 1e-3 with a cosine schedule, momentum 0.9, weight decay 5e-4, batch 256, random-resized-crop and horizontal
flip, SimCLR colour distortion: jitter 0.4/0.4/0.4/0.1 with p 0.8 and greyscale with p 0.2, then random zoom-out: with
p 0.5, shrink by a factor uniform in [0.6, 1] and paste at a random position on a mean-colour 224 px canvas). The state
dict is torchvision's. Images are presented at 224 px over 8 degrees. The readouts have no parameters and nothing is
fit to data:
  V1: pool1 (features.2) -> sqrt(clamp(x, 0)) -> 3x3 stride-1 average pool ('pool1_avg3');
  V2: pool2 (features.5) -> sqrt -> per-image L2 normalisation ('pool2_l2');
  V4: conv3, conv4 and conv5 ReLU outputs (features.7, .9, .11), each 3x3 average-pooled, concatenated along channels
      -> sqrt -> per-image L2 ('conv345_l2');
  IT: pool5 (features.12) -> 3x3 average pool -> sqrt -> per-image L2 ('pool5_l2').
The classifier sees the central 7/8 of the image (196 of 224 px) resized back to 224 px. The behavioural readout is
fc6's ReLU output (classifier.2) averaged over that view and a copy of it shifted 4 px right and down ('fc6_shift');
the logits are classifier.6 on the unshifted view, the output of forward().
"""
import functools

import torch
import torchvision

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'alexnet_altahan_13'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/alexnet_altahan_13.pt'
WEIGHTS_VERSION_ID = 'p9HuBPGHJZkMvGHQ2XuBHdnlAZgws9p8'
WEIGHTS_SHA1 = 'c380e9acd54b3d59047e603bef2a62dd68d6f4a8'   # checked after download (load_file does not verify it)

BIBTEX = """@incollection{NIPS2012_4824,
                  title = {ImageNet Classification with Deep Convolutional Neural Networks},
                  author = {Alex Krizhevsky and Sutskever, Ilya and Hinton, Geoffrey E},
                  booktitle = {Advances in Neural Information Processing Systems 25},
                  pages = {1097--1105},
                  year = {2012},
                  publisher = {Curran Associates, Inc.}
                  }"""

IMAGE_SIZE = 224
LAYERS = ['pool1_avg3', 'conv345_avg3', 'features.2', 'features.5', 'features.7', 'features.9', 'features.12',
          'pool5_avg3', 'pool1_sqrt', 'pool2_sqrt', 'conv345_sqrt', 'pool5_sqrt', 'pool2_l2', 'conv345_l2', 'pool5_l2',
          'classifier.2', 'classifier.5', 'fc6_shift']
# V1 reads pool1 (features.2) through a fixed elementwise sqrt(clamp(x, 0)) ('pool1_sqrt') and then a fixed 3x3
# stride-1 average pool ('pool1_avg3'). V4 reads conv3 (features.7), conv4 (features.9) and conv5 (features.11), each
# through the same kind of pool, concatenated along channels ('conv345_avg3'); IT reads pool5 (features.12) through
# that pool too ('pool5_avg3'). V2, V4 and IT then read their tap through a fixed elementwise sqrt(clamp(x, 0))
# ('*_sqrt'; V2's is applied directly to pool2, features.5), and divide each image's tap by its own L2 norm ('*_l2').
REGION_LAYER_MAP = {'V1': 'pool1_avg3', 'V2': 'pool2_l2', 'V4': 'conv345_l2', 'IT': 'pool5_l2'}
# The behavioral readout averages fc6 (ReLU) over the magnified image and a copy of it shifted 4 px right and down
# ('fc6_shift'); the logits come from the unshifted magnified image only.
BEHAVIORAL_READOUT_LAYER = 'fc6_shift'
VISUAL_DEGREES = 8            # field of view (Brain-Score's default)


BEHAVIOR_DEGREES = 7   # the classifier sees the image as if presented at 7 deg instead of VISUAL_DEGREES
SHIFT_PX = 4   # the second behavioral view is the magnified image translated this many px right and down


class CentralZoom(torch.nn.Module):
    """Fixed, parameter-free magnification: keep the central BEHAVIOR_DEGREES / VISUAL_DEGREES of the image
    (196 of 224 px) and resize it back with antialiased bilinear interpolation. Resizing is a per-channel convex
    combination, so it commutes with the normalization and applying it to the normalized input equals zooming
    the raw image."""

    def forward(self, x):
        h, w = x.shape[-2:]
        ch, cw = round(h * BEHAVIOR_DEGREES / VISUAL_DEGREES), round(w * BEHAVIOR_DEGREES / VISUAL_DEGREES)
        top, left = (h - ch) // 2, (w - cw) // 2
        x = x[..., top:top + ch, left:left + cw]
        return torch.nn.functional.interpolate(x, size=(h, w), mode='bilinear', align_corners=False, antialias=True)


def shift(x):
    """Translate the image SHIFT_PX right and down, filling the vacated top rows and left columns by edge replication."""
    h, w = x.shape[-2:]
    return torch.nn.functional.pad(x, (SHIFT_PX, 0, SHIFT_PX, 0), mode='replicate')[..., :h, :w]


class ViewMean(torch.nn.Module):
    """Fixed, parameter-free two-view average: mean of a vector and that of the shifted image."""

    def forward(self, a, b_shifted):
        return (a + b_shifted) / 2


class Sqrt(torch.nn.Module):
    """Fixed, parameter-free response compression: elementwise sqrt(clamp(x, 0))."""

    def forward(self, x):
        return x.clamp(min=0).sqrt()


class L2Norm(torch.nn.Module):
    """Fixed, parameter-free per-image normalization: divide each image's tensor by its own L2 norm over all
    channels and positions. Nothing is fit across stimuli."""

    def forward(self, x):
        return x / x.flatten(1).norm(dim=1).clamp(min=1e-6).view(-1, *([1] * (x.dim() - 1)))


class ConcatAvg3(torch.nn.Module):
    """Fixed, parameter-free readout: 3x3 stride-1 average pool (padding 1) of each input, concatenated along
    channels. For conv3, conv4 and conv5 (all 13x13) this gives 384 + 256 + 256 = 896 channels."""

    def __init__(self):
        super().__init__()
        self.pool = torch.nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, *xs):
        return torch.cat([self.pool(x) for x in xs], dim=1)


class Pool1AvgTapZoomedBehaviorAlexNet(torch.nn.Module):
    """AlexNet that also passes pool1 (features.2), conv3+conv4+conv5 (features.7, .9, .11, concatenated) and pool5
    (features.12) through parameter-free 3x3 stride-1 average pools ('pool1_avg3', 'conv345_avg3', 'pool5_avg3'), and whose classifier (fc6
    tap and logits) sees a centrally magnified copy of the input while the *_avg3 and features.* taps see
    the unmodified image. 'fc6_shift' averages fc6 over the magnified image and a 4 px shifted copy of it.
    Same state-dict keys as torchvision's AlexNet; the taps and zoom are registered first, so classifier.6 (the logits) stays the last-registered module."""
    def __init__(self, base):
        super().__init__()
        self.pool1_avg3 = torch.nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.conv345_avg3 = ConcatAvg3()
        self.pool5_avg3 = torch.nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.pool1_sqrt, self.pool2_sqrt, self.conv345_sqrt, self.pool5_sqrt = Sqrt(), Sqrt(), Sqrt(), Sqrt()
        self.pool2_l2, self.conv345_l2, self.pool5_l2 = L2Norm(), L2Norm(), L2Norm()
        self.zoom = CentralZoom()
        self.fc6_shift = ViewMean()
        self.features, self.avgpool, self.classifier = base.features, base.avgpool, base.classifier

    def forward(self, x):
        z = self.zoom(x)
        # Shifted magnified pass first, so the unshifted magnified pass below overwrites the classifier.* hooks. Clones,
        # because classifier.2 is an in-place ReLU.
        fc6_shifted = self.classifier[:3](torch.flatten(self.avgpool(self.features(shift(z))), 1)).clone()
        fc6 = self.classifier[:3](torch.flatten(self.avgpool(self.features(z)), 1))
        self.fc6_shift(fc6.clone(), fc6_shifted)   # read out by Brain-Score's hook only
        logits = self.classifier[3:](fc6)
        # Unmodified pass last: a forward hook keeps a module's latest output, so the *_avg3 taps and the
        # features.* taps (the neural regions) hold the 8 deg image's activations, and classifier.* hold the
        # magnified one's.
        pool1 = self.features[:3](x)
        self.pool1_avg3(self.pool1_sqrt(pool1))   # read out by Brain-Score's hook only
        pool2 = self.features[3:6](pool1)
        self.pool2_l2(self.pool2_sqrt(pool2))   # read out by Brain-Score's hook only
        conv3 = self.features[6:8](pool2)
        conv4 = self.features[8:10](conv3)
        conv5 = self.features[10:12](conv4)
        self.conv345_l2(self.conv345_sqrt(self.conv345_avg3(conv3, conv4, conv5)))   # read out by Brain-Score's hook only
        self.pool5_l2(self.pool5_sqrt(self.pool5_avg3(self.features[12](conv5))))   # read out by Brain-Score's hook only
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
    model = Pool1AvgTapZoomedBehaviorAlexNet(model).eval()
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
