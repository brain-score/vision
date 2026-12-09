"""alexnet_altahan_14: AlexNet fine-tuned on ImageNet with a contrastive auxiliary loss, read out from several views.

torchvision AlexNet (61,100,840 parameters), fine-tuned from the ImageNet-1k weights on ImageNet-1k for 5.12M images
(SGD, momentum 0.9, weight decay 5e-4, batch 256, cosine schedule with peak lr 1e-4 for conv1-conv2 and 1e-3 for the
rest; random-resized-crop and horizontal flip). The loss is cross-entropy plus a SimCLR NT-Xent term (weight 1.0,
temperature 0.2) on pre-ReLU fc7 between each image and a second augmented view of it; with probability 0.3 the
cross-entropy image is shrunk by a factor drawn from [0.35, 1] and pasted centred on a grey canvas. The state dict is
torchvision's. Images are presented at 224 px over 8 degrees.

Every readout is parameter-free (nothing is fitted; MagnifiedV2Fc7 below). V1 reads a stride-1 3x3 max pool of the
conv1 ReLU output. V2 reads the square root of a stride-1 3x3 max pool of the conv2 ReLU output, computed on the
central half of the image magnified to 224 px. V4 reads the conv3 and conv4 ReLU outputs, concatenated along channels
and averaged over three rescalings of the image (1, 1.1, 1/1.1). IT reads pool5 averaged over the same rescalings and
their mirror images (each flipped back). Behaviour reads fc7 of the magnified central view. The logits are classifier.6
on the unmodified image, the output of forward().
"""
import functools

import torch
import torch.nn.functional as F
import torchvision

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'alexnet_altahan_14'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/alexnet_altahan_14.pt'
WEIGHTS_VERSION_ID = 'cM0row3XIGY4k2moF2jYFoG6EFaA7g8r'
WEIGHTS_SHA1 = 'e50860e70d3b025ecf1048e7883c8433f7c16f8b'   # checked after download (load_file does not verify it)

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
          'classifier.2', 'classifier.5', 'v2_dense', 'fc7_mag', 'v4_zoom', 'it_zoom_mirror', 'v1_dense_pool1',
          'v2_dense_sqrt']
# Every region reads a parameter-free tap of MagnifiedV2Fc7 (below), not one of AlexNet's own layers.
REGION_LAYER_MAP = {'V1': 'v1_dense_pool1', 'V2': 'v2_dense_sqrt', 'V4': 'v4_zoom', 'IT': 'it_zoom_mirror'}
BEHAVIORAL_READOUT_LAYER = 'fc7_mag'   # fc7 (classifier.5) of the magnified pass, below
VISUAL_DEGREES = 8            # how large the model's field of view is taken to be (Brain-Score's default)


MAGNIFY_FRAC = 1 / 2   # V2 and fc7 see the central 1/2 of the placed 8° stimulus, magnified to IMAGE_SIZE
# V4 (features.7 || features.9) and IT (mirror-averaged pool5) taps average over these zoom factors of the 8° input.
ZOOMS = [1, 1.1, 1 / 1.1]


def zoom(x, z):
    """Parameter-free: zoom in (z > 1, central crop resized up) or out (z < 1, resized down, edge-replicate padded)."""
    if z == 1:
        return x
    h, w = x.shape[-2:]
    if z > 1:
        ch, cw = round(h / z), round(w / z)
        top, left = (h - ch) // 2, (w - cw) // 2
        return F.interpolate(x[..., top:top + ch, left:left + cw], size=(h, w), mode='bilinear', align_corners=False)
    ch, cw = round(h * z), round(w * z)
    top, left = (h - ch) // 2, (w - cw) // 2
    x = F.interpolate(x, size=(ch, cw), mode='bilinear', align_corners=False)
    return F.pad(x, (left, w - cw - left, top, h - ch - top), mode='replicate')


class CenterMagnify(torch.nn.Module):
    """Parameter-free: center-crop to `frac` of the side, resize back to the input size."""
    def __init__(self, frac):
        super().__init__()
        self.frac = frac

    def forward(self, x):
        h, w = x.shape[-2:]
        ch, cw = round(h * self.frac), round(w * self.frac)
        top, left = (h - ch) // 2, (w - cw) // 2
        return F.interpolate(x[..., top:top + ch, left:left + cw], size=(h, w), mode='bilinear', align_corners=False)


class SignedSqrt(torch.nn.Module):
    """Parameter-free power normalisation: sign(x) * sqrt(|x|), element-wise."""
    def forward(self, x):
        return torch.sign(x) * torch.sqrt(torch.abs(x))


class MagnifiedV2Fc7(torch.nn.Module):
    """AlexNet whose V2 (dense pool2) and fc7 taps read a magnified central view; everything else reads the 8° input.

    The 8° pass is the plain network, so the features.* and classifier.* hooks and the returned logits are unchanged.
    The magnified pass calls each layer's forward() directly (no hooks), sending a stride-1 3x3 max-pool of the conv2
    ReLU output (features.4; dense pool2, 192x25x25) to `v2_dense` and fc7 (classifier.5) to `fc7_mag`; it stops at fc7.
    The V2 benchmarks read `v2_dense_sqrt`: `v2_dense` after signed-sqrt power normalisation (sqrt, as it is
    non-negative). Every hooked module fires once per forward.
    V4 reads `v4_zoom`: the channel-wise concatenation of features.7 (conv3 ReLU) and features.9 (conv4 ReLU),
    averaged over the ZOOMS rescalings of the 8° input (640x13x13, unscaled). IT reads `it_zoom_mirror`:
    for each zoom z, the mean of pool5(zoom(x, z)) and pool5(hflip(zoom(x, z))) flipped back along width, averaged
    over ZOOMS (same 9216 features and layout). The zoomed and mirrored passes call forward() directly (no hooks).
    V1 reads `v1_dense_pool1`: the conv1 ReLU (features.1) of the 8° pass, max-pooled 3x3 at stride 1 (64x53x53).
    The taps are registered first, so the classifier stays the last-registered module (the logits).
    """
    def __init__(self, net):
        super().__init__()
        self.magnify = CenterMagnify(MAGNIFY_FRAC)
        self.v2_dense = torch.nn.Identity()
        self.v2_dense_sqrt = SignedSqrt()
        self.fc7_mag = torch.nn.Identity()
        self.v4_zoom = torch.nn.Identity()
        self.it_zoom_mirror = torch.nn.Identity()
        self.v1_dense_pool1 = torch.nn.MaxPool2d(kernel_size=3, stride=1)
        self.features, self.avgpool, self.classifier = net.features, net.avgpool, net.classifier

    def forward(self, x):
        h = self.magnify(x)                    # magnified pass: V2 and the behavioral readout only
        for i, m in enumerate(self.features):
            h = m.forward(h)
            if i == 4:
                self.v2_dense_sqrt(self.v2_dense(F.max_pool2d(h, kernel_size=3, stride=1)))
        h = torch.flatten(self.avgpool.forward(h), 1)
        for m in self.classifier[:6]:
            h = m.forward(h)
        self.fc7_mag(h)
        v4 = it = 0
        for z in ZOOMS:                        # zoomed and mirrored-zoomed passes: V4 and IT only
            h = zoom(x, z)
            m = h.flip(-1)
            for i, layer in enumerate(self.features):
                h, m = layer.forward(h), layer.forward(m)
                if i == 7:
                    c3 = h
                elif i == 9:
                    v4 = v4 + torch.cat([c3, h], 1)   # conv3 ReLU || conv4 ReLU, 384 + 256 channels
            it = it + (h + m.flip(-1)) / 2
        self.v4_zoom(v4 / len(ZOOMS))
        self.it_zoom_mirror(it / len(ZOOMS))
        h = x                                  # 8° pass: V1, pool5, logits
        for i, layer in enumerate(self.features):
            h = layer(h)
            if i == 1:
                self.v1_dense_pool1(h)         # conv1 ReLU, dense (stride-1) pool
        return self.classifier(torch.flatten(self.avgpool(h), 1))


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
    model = MagnifiedV2Fc7(model).eval()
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
