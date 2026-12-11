"""alexnet_altahan_16: AlexNet fine-tuned on ImageNet, read out through fixed, parameter-free taps chosen for the neural
benchmarks.

torchvision AlexNet (61,100,840 parameters), fine-tuned from the ImageNet-1k weights on ImageNet-1k for 5.12M images
(SGD, lr 1e-3 with a cosine schedule, momentum 0.9, weight decay 5e-4, batch 256, random-resized crop and horizontal
flip; no other augmentation). The state dict is torchvision's. Images are presented at 224 px over 8 degrees. The
readouts have no parameters and nothing is fit to data:
  V1: conv2 before its ReLU (features.3), split into ON and OFF halves, [relu(x), relu(-x)] (384 x 27 x 27, 'v1_onoff');
  V2: conv2 before its ReLU computed on the central 50% of the image (112 of 224 px) resized back to 224 px, then a
      3x3 stride-2 max pool (192 x 13 x 13), then divided by sqrt(e + E), where e is the channel-mean of x^2 over a 3x3
      neighbourhood and E is the image's mean of e ('v2_zoom');
  V4: conv3's ReLU output (features.7) with the same divisive normalisation, flattened and concatenated with the
      flattened conv5 pool (features.12) ('v4_concat');
  IT: the flattened conv5 pool (features.12) concatenated with fc6 before its ReLU (classifier.1) ('it_concat').
The behavioural readout is fc7 after its ReLU (classifier.5). The logits are classifier.6 on the unmodified image, the
output of forward(); they equal plain AlexNet's.
"""
import functools

import torch
import torch.nn.functional as F
import torchvision

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'alexnet_altahan_16'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/alexnet_altahan_16.pt'
WEIGHTS_VERSION_ID = 'mEQKmTSQw85IOpB9s2ChcxkcA2y2D6rS'
WEIGHTS_SHA1 = 'ea8f48fa5a5617a757218ba64dac239903d1cd3a'   # checked after download (load_file does not verify it)

BIBTEX = """@incollection{NIPS2012_4824,
                  title = {ImageNet Classification with Deep Convolutional Neural Networks},
                  author = {Alex Krizhevsky and Sutskever, Ilya and Hinton, Geoffrey E},
                  booktitle = {Advances in Neural Information Processing Systems 25},
                  pages = {1097--1105},
                  year = {2012},
                  publisher = {Curran Associates, Inc.}
                  }"""

IMAGE_SIZE = 224
LAYERS = ['v1_onoff', 'v2_zoom', 'v4_divnorm', 'v4_concat', 'it_concat', 'features.2', 'features.3', 'features.4', 'features.5',
          'features.7', 'features.9', 'features.12', 'classifier.2', 'classifier.5']
# V1: v1_onoff, [relu(features.3), relu(-features.3)], the ON/OFF split of conv2 before its ReLU (384 channels, 27x27);
# V2: v2_zoom, features.3 (conv2 before its ReLU, signed) on a centre-zoomed input, 3x3 stride-2 max pooled
#     (27x27 -> 13x13), then divisively normalised (DivisiveNorm);
# V4: v4_concat, [flatten(v4_divnorm), flatten(features.12)]: divisively normalised features.7 (conv3 ReLU) plus the
#     conv5 pool;
# IT: it_concat, [flatten(features.12), classifier.1 (fc6 before its ReLU, signed)].
REGION_LAYER_MAP = {'V1': 'v1_onoff', 'V2': 'v2_zoom', 'V4': 'v4_concat', 'IT': 'it_concat'}
BEHAVIORAL_READOUT_LAYER = 'classifier.5'
VISUAL_DEGREES = 8            # field of view (Brain-Score's default)
# V2 only: features.3 (conv2 before its ReLU, signed) read from the central 50% of the input resized back to
# IMAGE_SIZE (a 4-degree field of view); every other region sees the standard 8-degree input.
V2_ZOOM_FRACTION = 0.5
V2_ZOOM_DEPTH = 4             # features[:4] = conv1, relu1, pool1, conv2, ending at features.3 (before its ReLU)
V2_POOL = (3, 2)              # (kernel, stride) max pool on the signed zoomed conv2 output: 27x27 -> 13x13
                              # (followed by DivisiveNorm, applied by the v2_zoom module itself)


class DivisiveNorm(torch.nn.Module):
    """Parameter-free divisive normalisation: y[c,i,j] = x[c,i,j] / sqrt(e[i,j] + E).

    e[i,j] is the channel-mean of x^2 averaged over a 3x3 spatial neighbourhood (borders average only
    valid locations); E is the image's own mean of e over all locations (semi-saturation constant).
    """

    def forward(self, x):
        e = F.avg_pool2d(x.pow(2).mean(dim=1, keepdim=True), 3, stride=1, padding=1, count_include_pad=False)
        big_e = e.mean(dim=(2, 3), keepdim=True)
        return x / torch.sqrt(e + big_e).clamp_min(1e-12)


class TapAlexNet(torch.nn.Module):
    """AlexNet with five parameter-free taps, all off the main path:

    - `v1_onoff` = [relu(features.3), relu(-features.3)] (192 + 192 channels): ON/OFF rectified split of
      conv2 pre-ReLU, so it keeps the sign information while every unit is non-negative;
    - `v2_zoom`: features.3 (conv2, pre-ReLU) computed on a center-zoomed copy of the input, then 3x3
      stride-2 max pooled (no ReLU, so the signed values are kept), then DivisiveNorm. The zoomed
      path calls the shared conv/pool weights functionally, so it fires no hooks on features.* and those
      layers keep their standard-input activations;
    - `v4_divnorm` = DivisiveNorm(features.7);
    - `v4_concat` = [flatten(v4_divnorm), flatten(features.12)] (64896 + 9216);
    - `it_concat` = [flatten(features.12), classifier.1] (9216 + 4096); classifier.1 is fc6 before its
      ReLU (signed), and classifier[2] is made non-inplace so the ReLU does not overwrite it.

    The taps are registered before the base modules so the classifier stays last-registered; module names
    and state-dict keys (features.*, avgpool, classifier.*) match torchvision's AlexNet, and the logits
    are unchanged.
    """

    def __init__(self, base):
        super().__init__()
        self.v1_onoff = torch.nn.Identity()
        self.v2_zoom = DivisiveNorm()
        self.v4_divnorm = DivisiveNorm()
        self.v4_concat = torch.nn.Identity()
        self.it_concat = torch.nn.Identity()
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        self.classifier[2].inplace = False

    def _zoomed_features(self, x):
        size = x.shape[-1]
        crop = round(size * V2_ZOOM_FRACTION)
        top, left = (x.shape[-2] - crop) // 2, (size - crop) // 2
        x = x[..., top:top + crop, left:left + crop]
        x = F.interpolate(x, size=(size, size),
                          mode='bilinear', align_corners=False, antialias=False)
        for m in self.features[:V2_ZOOM_DEPTH]:
            if isinstance(m, torch.nn.Conv2d):
                x = F.conv2d(x, m.weight, m.bias, m.stride, m.padding, m.dilation, m.groups)
            elif isinstance(m, torch.nn.ReLU):
                x = F.relu(x)
            elif isinstance(m, torch.nn.MaxPool2d):
                x = F.max_pool2d(x, m.kernel_size, m.stride, m.padding, m.dilation, ceil_mode=m.ceil_mode)
            else:
                raise TypeError(f'unexpected module in V2 zoom path: {m}')
        return F.max_pool2d(x, *V2_POOL)

    def forward(self, x):
        self.v2_zoom(self._zoomed_features(x))
        conv2_pre = self.features[:4](x)
        self.v1_onoff(torch.cat([F.relu(conv2_pre), F.relu(-conv2_pre)], dim=1))
        conv3 = self.features[4:8](conv2_pre)
        conv3_dn = self.v4_divnorm(conv3)
        conv5 = self.features[8:](conv3)
        self.v4_concat(torch.cat([torch.flatten(conv3_dn, 1), torch.flatten(conv5, 1)], dim=1))
        fc6_pre = self.classifier[:2](torch.flatten(self.avgpool(conv5), 1))
        self.it_concat(torch.cat([torch.flatten(conv5, 1), fc6_pre], dim=1))
        return self.classifier[2:](fc6_pre)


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
    model.features[4].inplace = False   # keep the features.3 activations before the ReLU (signed)
    model = TapAlexNet(model).eval()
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
