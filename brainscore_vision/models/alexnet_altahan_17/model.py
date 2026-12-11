"""alexnet_altahan_17: AlexNet fine-tuned on ImageNet with PRIME and random zoom-out onto a random grey canvas, read out
at 256 px over 6 degrees, with flip-averaged logits.

torchvision AlexNet (61,100,840 parameters), fine-tuned from the ImageNet-1k weights on ImageNet-1k for 5.12M images.
Optimiser: SGD, lr 1e-3 with a cosine schedule, momentum 0.9, weight decay 5e-4, batch 256. Augmentation: random-resized
crop and horizontal flip; PRIME (Modas et al. 2022, the reference ImageNet settings: 3 chains of depth 1-3 of random
diffeomorphisms, smooth colour maps and random 3x3 filters, Dirichlet-mixed with the clean image, no JSD loss); then,
with p 0.5, the image shrunk to 40-100% of its side and padded back to 224 px with a uniform grey whose level is drawn
per image from U(0.2, 0.8). The state dict is torchvision's.

Images are presented at 256 px (the network was trained at 224 px) over 6 degrees. Neural layers are Brain-Score's
committed map for AlexNet: V1 features.2 (pool1), V2 and V4 features.7 (conv3), IT features.12 (pool5). The behavioural
readout 'fc7_fc8_l2' concatenates the per-image L2-normalised fc7 (post-ReLU) and fc8 logits of the image (5096-d); it
has no parameters, and nothing is fit to data. The logits (forward()'s output, classifier.6) are the mean of the
classifier's logits on the image and on its horizontal mirror. Every other layer sees the unmodified image only.
"""
import functools

import torch
import torch.nn.functional as F
import torchvision

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'alexnet_altahan_17'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/alexnet_altahan_17.pt'
WEIGHTS_VERSION_ID = 'XYxL0D2.92_5V9TXqiuvr3h6TUUwTzMt'
WEIGHTS_SHA1 = '63d055a194e0162c73116fa5f4a2d327ec7850d2'   # checked after download (load_file does not verify it)

BIBTEX = """@incollection{NIPS2012_4824,
                  title = {ImageNet Classification with Deep Convolutional Neural Networks},
                  author = {Alex Krizhevsky and Sutskever, Ilya and Hinton, Geoffrey E},
                  booktitle = {Advances in Neural Information Processing Systems 25},
                  pages = {1097--1105},
                  year = {2012},
                  publisher = {Curran Associates, Inc.}
                  }"""

IMAGE_SIZE = 256            # test-time 256 px at 6 visual degrees (the weights were trained at 224 px)
LAYERS = ['features.2', 'features.5', 'features.7', 'features.9', 'features.12',
          'classifier.2', 'classifier.5', 'classifier.6', 'fc7_fc8_l2']
# Brain-Score's committed map for AlexNet.
REGION_LAYER_MAP = {'V1': 'features.2', 'V2': 'features.7', 'V4': 'features.7', 'IT': 'features.12'}
BEHAVIORAL_READOUT_LAYER = 'fc7_fc8_l2'   # [L2(fc7 post-ReLU), L2(fc8 logits)], equal weight, 5096-d
VISUAL_DEGREES = 6            # field of view (Brain-Score's default: 8)
# forward() and the classifier.6 layer average the logits over the image and its horizontal flip; fc7_fc8_l2 (both
# halves) and every other layer see the unmodified image only.


class L2Concat(torch.nn.Module):
    """Parameter-free tap: concatenates the per-image L2-normalised inputs (each flattened) along dim 1."""
    def forward(self, *xs):
        return torch.cat([F.normalize(x.flatten(1), p=2, dim=1) for x in xs], dim=1)


def _unhooked(seq, x):
    """Run a Sequential of leaf modules via .forward, so activation hooks on them do not fire."""
    for module in seq:
        x = module.forward(x)
    return x


class AlexNetFc78Readout(torch.nn.Module):
    """AlexNet with an extra tap 'fc7_fc8_l2': [L2-normalised fc7 (post-ReLU), L2-normalised fc8 logits].

    With both halves at unit norm, the cosine between two images' tap vectors is the mean of their fc7 and fc8
    cosines. The tap is registered first so the classifier stays the last-registered module; the base network's
    submodules keep their names, so the state dict is unchanged.

    forward() returns the fc8 logits averaged over the image and its horizontal flip. Both halves of the concat tap
    use the unflipped image only. The flipped view bypasses hooks, so every tap up to classifier.5 sees the original
    image only; the hooked pass runs last. classifier.6 is applied to the mean of the two views' fc7; as it is
    linear, its output equals the mean of their logits.
    """
    def __init__(self, base):
        super().__init__()
        self.fc7_fc8_l2 = L2Concat()
        self.features, self.avgpool, self.classifier = base.features, base.avgpool, base.classifier

    def _fc7_unhooked(self, x):
        return _unhooked(self.classifier[:6], torch.flatten(self.avgpool.forward(_unhooked(self.features, x)), 1))

    def forward(self, x):
        fc7_flipped = self._fc7_unhooked(torch.flip(x, dims=[3]))
        fc7 = self.classifier[:6](torch.flatten(self.avgpool(self.features(x)), 1))  # classifier.5: ReLU after fc7
        self.fc7_fc8_l2(fc7, self.classifier[6].forward(fc7))  # both halves: unflipped image only
        return self.classifier[6]((fc7 + fc7_flipped) / 2)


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
    model = AlexNetFc78Readout(model).eval()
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
