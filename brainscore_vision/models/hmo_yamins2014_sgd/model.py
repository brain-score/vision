"""hmo_yamins2014_sgd: an HMO-like four-layer L-N-P network whose filters were trained by SGD (NOT the paper's method).

Yamins et al. (2014, PNAS) built HMO from random filters selected by hyperparameter search and boosting (see the
hmo_yamins2014 plugin for a reproduction of that procedure). This model is a contrast point: the same four canonical
per-layer operations (filter -> threshold/saturation -> L_p pooling -> local normalisation), four layers, a
1,250-channel top layer and grayscale input, but a fixed hand-chosen architecture whose filters (plus a BatchNorm
after each convolution, needed to make the L-N-P stack trainable) were learned end-to-end by supervised SGD on a
36-way object-recognition task on a re-rendered screening set (ModelNet40 objects of 36 categories that do not
overlap HvM, on BSDS500 backgrounds; 4,500 images). HvM / MajajHong2015 images were not used for training.
See README.md in this directory.

Layers: layer1 -> V1, layer2 -> V2, layer3 -> V4, layer4 -> IT (paper: top -> IT, penultimate -> V4).
Input: grayscale, resize the shorter side to 255 px, centre-crop 224 px, (x / 255 - 0.5) / 0.5.
"""
import functools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'hmo_yamins2014_sgd'

# TODO(before merge): upload weights.pth (plain state_dict, 15,368,021 bytes) through brain-score.org's Large File Upload
#  (Models, vision) or to s3://brainscore-storage/brainscore-vision/models/hmo_yamins2014_sgd/weights.pth, then
#  fill in the S3 version id it returns ('null' for an unversioned `aws s3 cp` upload, as in
#  docs/source/bundled_weights_migration.md; adjust WEIGHTS_RELATIVE_PATH if the Large File Upload assigns
#  another key). Until then get_model() fails with a 404 from S3.
WEIGHTS_FOLDER = 'brainscore-vision/models'
WEIGHTS_RELATIVE_PATH = 'hmo_yamins2014_sgd/weights.pth'
WEIGHTS_VERSION_ID = 'TODO'
WEIGHTS_SHA1 = '73b6d8c0f1bfa8925fc23a0caf1ee5d9340c305a'  # checked after download

BIBTEX = """@article{yamins2014performance,
    title={Performance-optimized hierarchical models predict neural responses in higher visual cortex},
    author={Yamins, Daniel L K and Hong, Ha and Cadieu, Charles F and Solomon, Ethan A and Seibert, Darren and DiCarlo, James J},
    journal={Proceedings of the National Academy of Sciences},
    volume={111}, number={23}, pages={8619--8624}, year={2014},
    doi={10.1073/pnas.1403112111}}"""

IMAGE_SIZE = 224
LAYERS = ['layer1', 'layer2', 'layer3', 'layer4']
REGION_LAYER_MAP = {'V1': 'layer1', 'V2': 'layer2', 'V4': 'layer3', 'IT': 'layer4'}
VISUAL_DEGREES = 8
NUM_CLASSES = 36  # 36 screening objects

# (out_channels, filter_size, stride, norm_size); all layers: BatchNorm, threshold 0, no saturation,
# 3x3 / stride-2 L2 pooling, per-channel local normalisation with threshold 1e-2 and no mean removal
LAYER_CONFIGS = [(96, 7, 2, 5), (192, 5, 1, 5), (256, 3, 1, 3), (1250, 3, 1, 3)]


class ThresholdSaturate(nn.Module):
    """HMO activation: clamp(x, threshold, saturation)."""

    def __init__(self, threshold=0.0, saturation=float('inf')):
        super().__init__()
        self.threshold, self.saturation = threshold, saturation

    def forward(self, x):
        return torch.clamp(x, min=self.threshold, max=self.saturation)


class LocalNormalization(nn.Module):
    """Divisive local normalisation over a size x size window per feature map: x / sqrt(threshold + mean(x^2))."""

    def __init__(self, size, threshold=1e-2):
        super().__init__()
        self.size, self.threshold = size, threshold

    def forward(self, x):
        meansq = F.avg_pool2d(x * x, self.size, stride=1, padding=self.size // 2, count_include_pad=False)
        return x / torch.sqrt(self.threshold + meansq)


class HMOLayer(nn.Sequential):
    """filter -> BatchNorm -> threshold/saturate -> L2 pool -> local normalisation."""

    def __init__(self, in_channels, out_channels, filter_size, stride, norm_size):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=filter_size, stride=stride, padding=filter_size // 2,
                      bias=False),
            nn.BatchNorm2d(out_channels),
            ThresholdSaturate(0.0, float('inf')),
            nn.LPPool2d(norm_type=2.0, kernel_size=3, stride=2),
            LocalNormalization(norm_size, 1e-2),
        )


class HMOSGD(nn.Module):
    def __init__(self):
        super().__init__()
        in_ch = 1
        for i, (out_ch, k, stride, norm) in enumerate(LAYER_CONFIGS, start=1):
            setattr(self, f'layer{i}', HMOLayer(in_ch, out_ch, k, stride, norm))
            in_ch = out_ch
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_ch, NUM_CLASSES)

    def forward(self, x):
        for name in LAYERS:
            x = getattr(self, name)(x)
        return self.classifier(self.global_pool(x).flatten(1))


def load_preprocess_images_gray(image_filepaths, image_size=IMAGE_SIZE):
    """Grayscale; resize the shorter side to round(1.14 * image_size), centre-crop, scale to [-1, 1]."""
    resize = int(round(image_size * 1.14))
    images = []
    for filepath in image_filepaths:
        img = Image.open(filepath).convert('L')
        w, h = img.size
        scale = resize / min(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        w, h = img.size
        left, top = (w - image_size) // 2, (h - image_size) // 2
        img = img.crop((left, top, left + image_size, top + image_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        images.append(((arr - 0.5) / 0.5)[None])
    return np.stack(images).astype(np.float32)


def get_model_list():
    return [IDENTIFIER]


def get_model(name):
    assert name == IDENTIFIER
    path = load_weight_file(bucket='brainscore-storage', folder_name=WEIGHTS_FOLDER,
                            relative_path=WEIGHTS_RELATIVE_PATH, version_id=WEIGHTS_VERSION_ID, sha1=WEIGHTS_SHA1)
    if sha1_hash(path) != WEIGHTS_SHA1:
        raise ValueError(f'{path} does not match sha1 {WEIGHTS_SHA1}')
    model = HMOSGD()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    preprocessing = functools.partial(load_preprocess_images_gray, image_size=IMAGE_SIZE)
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
