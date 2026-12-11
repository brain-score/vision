"""cornet_s_altahan_01: CORnet-S fine-tuned on ImageNet with colour and framing augmentation, read out through fixed,
parameter-free taps, with IT's recurrent timesteps mapped to time for time-resolved recordings.

Architecture: CORnet-S (Kubilius et al. 2019), written out from dicarlolab/CORnet's cornet_s.py (GPL-3.0) with the same
module names, so the state dict uses the release's keys. Batch norm is frozen at the release's running statistics.

Weights: the release's ImageNet weights (epoch 43) fine-tuned on ImageNet-1k for 5.12M images. Optimiser: SGD, lr 1e-3
with a cosine schedule, momentum 0.9, weight decay 1e-4, batch 256. Augmentation: random-resized crop and horizontal flip;
colour jitter 0.4/0.4/0.4/0.1 with p 0.8, then greyscale with p 0.5; then, with p 0.8, the image shrunk by a factor
uniform in [0.35, 1] and pasted at a random position on a grey canvas whose level is drawn per image from U[0, 1].
Training images are 298 px, and the classifier sees their central 224 px.

Images are presented at 298 px over 8 degrees. forward() runs the network on three views of each image:
  - the whole image area-downsampled to 224 px (the neural view);
  - the same, low-passed first by a fixed Gaussian (sigma 1 px), for V1 only;
  - the native central 224 px (6 degrees) for the classifier.
The readouts have no parameters, and nothing is fit to data:
  V1: V1's output on the low-passed view, divided by the square root of the local channel-mean energy over a 7x7 window
      plus the image's mean energy ('V1_norm');
  V2: V1's output on the neural view, 2x2 average-pooled ('V1_pool');
  V4: the mean of V4's outputs at its four recurrent timesteps ('V4_mean');
  IT: IT's output at its first timestep, average-pooled to a 2x2 grid ('IT_t0_pool2');
  behaviour: decoder.avgpool and the logits on the classifier view, each L2-normalised per image, concatenated
      (1512-d, 'behavior');
  logits: forward()'s output, the 1000-way ImageNet classifier on the classifier view.

Time. A recording with one time bin (every static benchmark) reads REGION_LAYER_MAP. A recording with several time bins
(e.g. Kar2019-ost: 10 ms bins from 70 to 250 ms) reads IT at its recurrent timesteps (TIME_LAYERS), with Brain-Score's
CORnet-S commitment: timestep 0 is 100-200 ms and timestep 1 is 200-300 ms, and each requested bin takes the timestep
whose bin starts nearest. Both timesteps get the same 2x2 pooling. V1, V2 and V4 read their static layers at every bin
(V4's readout is already the mean over its timesteps).
"""
from collections import OrderedDict
import functools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainscore_core.supported_data_standards.brainio.assemblies import walk_coords
from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'cornet_s_altahan_01'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/cornet_s_altahan_01.pt'
WEIGHTS_VERSION_ID = 'iblWMSZ2o2IvR2BIh_0BYWj8B9T4U7jg'
WEIGHTS_SHA1 = '89b65fc7afc68bd88190c64e79a8337152cab1a0'   # checked after download (load_file does not verify it)

BIBTEX = """@inproceedings{KubiliusSchrimpf2019CORnet,
            archivePrefix = {arXiv},
            arxivId = {1909.06161},
            author = {Kubilius, Jonas and Schrimpf, Martin and Hong, Ha and Majaj, Najib J. and Rajalingham, Rishi and Issa, Elias B. and Kar, Kohitij and Bashivan, Pouya and Prescott-Roy, Jonathan and Schmidt, Kailyn and Nayebi, Aran and Bear, Daniel and Yamins, Daniel L. K. and DiCarlo, James J.},
            booktitle = {Neural Information Processing Systems (NeurIPS)},
            pages = {12785--12796},
            publisher = {Curran Associates, Inc.},
            title = {{Brain-Like Object Recognition with High-Performing Shallow Recurrent ANNs}},
            url = {http://papers.nips.cc/paper/9441-brain-like-object-recognition-with-high-performing-shallow-recurrent-anns},
            year = {2019}
            }"""

IMAGE_SIZE = 298    # 8 degrees at 37.25 px/deg; the network itself sees 224 px in every view (see forward())
NET_SIZE = 224
# Brain-Score's CORnet-S layers (V1.output, V2/V4/IT at each timestep, decoder.avgpool) plus the parameter-free readout
# taps: V1_pool (V1.output 2x2-pooled), V4_mean (the mean of V4_t0..V4_t3), IT_t0_pool2 (IT_t0 pooled to 2x2),
# V1_norm (surround-normalised V1.output of the low-passed view) and behavior.
LAYERS = ['V1.output', 'V1_pool', 'V2_t0', 'V2_t1', 'V4_t0', 'V4_t1', 'V4_t2', 'V4_t3', 'V4_mean', 'IT_t0', 'IT_t1',
          'decoder.avgpool', 'behavior', 'IT_t0_pool2', 'V1_norm']
REGION_LAYER_MAP = {'V1': 'V1_norm', 'V2': 'V1_pool', 'V4': 'V4_mean', 'IT': 'IT_t0_pool2'}
BEHAVIORAL_READOUT_LAYER = 'behavior'   # [L2-normed decoder.avgpool, L2-normed logits]
VISUAL_DEGREES = 8            # field of view (Brain-Score's default)
TIMES = {'V2': 2, 'V4': 4, 'IT': 2}   # recurrent timesteps per area


class AreaResize(nn.Module):
    """Parameter-free: downsample the whole image to `size` px by area averaging."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        return F.interpolate(x, size=(self.size, self.size), mode='area')


class CenterCrop(nn.Module):
    """Parameter-free: the central `size` x `size` pixels, at native resolution."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        h, w = x.shape[-2:]
        top, left = (h - self.size) // 2, (w - self.size) // 2
        return x[..., top:top + self.size, left:left + self.size]


class GaussianBlur(nn.Module):
    """Parameter-free: a fixed separable Gaussian low-pass (per channel, replicate padding, kernel radius 3 sigma)."""

    def __init__(self, sigma):
        super().__init__()
        self.sigma = sigma

    def forward(self, x):
        r = math.ceil(3 * self.sigma)
        k = torch.exp(-torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2 / (2 * self.sigma ** 2))
        k = (k / k.sum()).repeat(x.shape[1], 1, 1, 1)
        x = F.pad(x, (r, r, r, r), mode='replicate')
        x = F.conv2d(x, k.view(-1, 1, 1, 2 * r + 1), groups=x.shape[1])
        return F.conv2d(x, k.view(-1, 1, 2 * r + 1, 1), groups=x.shape[1])


class SurroundNorm(nn.Module):
    """Parameter-free divisive normalisation: x / sqrt(c + S), S the channel-mean of x^2 averaged over a
    `size` x `size` stride-1 window (borders averaged over the valid positions only), c the image's mean of x^2."""

    def __init__(self, size=7):
        super().__init__()
        self.size = size

    def forward(self, x):
        e = x * x
        s = F.avg_pool2d(e.mean(1, keepdim=True), self.size, stride=1, padding=self.size // 2, count_include_pad=False)
        c = e.mean(dim=(1, 2, 3), keepdim=True)
        return x / (c + s).clamp_min(1e-12).sqrt()


class CORblock_S(nn.Module):
    """dicarlolab/CORnet's CORblock_S. `taps` (one per timestep) are the model's tap modules, held in a plain list so
    they are registered once, on the model."""
    scale = 4  # scale of the bottleneck convolution channels

    def __init__(self, in_channels, out_channels, times=1, taps=(), mean_tap=None):
        super().__init__()
        self.times = times
        self.taps = list(taps)
        self.mean_tap = [mean_tap] if mean_tap is not None else []  # called once with the mean over timesteps
        self.conv_input = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.skip = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=2, bias=False)
        self.norm_skip = nn.BatchNorm2d(out_channels)
        self.conv1 = nn.Conv2d(out_channels, out_channels * self.scale, kernel_size=1, bias=False)
        self.nonlin1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * self.scale, out_channels * self.scale, kernel_size=3, stride=2, padding=1,
                               bias=False)
        self.nonlin2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_channels * self.scale, out_channels, kernel_size=1, bias=False)
        self.nonlin3 = nn.ReLU(inplace=True)
        self.output = nn.Identity()  # for an easy access to this block's output
        for t in range(self.times):  # one set of batch norms per timestep
            setattr(self, f'norm1_{t}', nn.BatchNorm2d(out_channels * self.scale))
            setattr(self, f'norm2_{t}', nn.BatchNorm2d(out_channels * self.scale))
            setattr(self, f'norm3_{t}', nn.BatchNorm2d(out_channels))

    def forward(self, inp, tap=True):
        x = self.conv_input(inp)
        total = 0
        for t in range(self.times):
            if t == 0:
                skip = self.norm_skip(self.skip(x))
                self.conv2.stride = (2, 2)
            else:
                skip = x
                self.conv2.stride = (1, 1)
            x = self.nonlin1(getattr(self, f'norm1_{t}')(self.conv1(x)))
            x = self.nonlin2(getattr(self, f'norm2_{t}')(self.conv2(x)))
            x = getattr(self, f'norm3_{t}')(self.conv3(x))
            x += skip
            x = self.nonlin3(x)
            output = self.taps[t](self.output(x)) if tap else x
            total = total + output
        if tap:
            for mean_tap in self.mean_tap:
                mean_tap(total / self.times)
        return output


class ConcatNormalized(nn.Module):
    """Parameter-free behavioral tap: the pooled IT features and the logits, each L2-normalised per image, concatenated."""

    def forward(self, pooled, logits):
        return torch.cat([nn.functional.normalize(pooled, dim=1), nn.functional.normalize(logits, dim=1)], dim=1)


class CORnetS(nn.Module):
    """CORnet-S with the release's module names (V1, V2, V4, IT, decoder) and the per-timestep taps registered first."""

    def __init__(self):
        super().__init__()
        self.v1_blur = GaussianBlur(1.0)            # the V1 pass: low-passed before the same area downsample
        self.neural_resize = AreaResize(NET_SIZE)   # the neural pass: whole 8° input at 224 px
        self.behavior_crop = CenterCrop(NET_SIZE)   # the behavioral pass: native central 6°
        self.behavior = ConcatNormalized()
        self.V1_pool = nn.AvgPool2d(2)              # V2's readout: V1.output 2x2 average-pooled (56 -> 28 px)
        self.IT_t0_pool2 = nn.AdaptiveAvgPool2d(2)  # IT's readout: IT_t0 average-pooled to a 2x2 grid (512 x 4)
        self.V1_norm = SurroundNorm(7)  # V1's readout: the low-passed pass's V1.output surround-normalised
        for area, times in TIMES.items():
            for t in range(times):
                setattr(self, f'{area}_t{t}', nn.Identity())
        self.V4_mean = nn.Identity()
        self.V1 = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)),
            ('norm1', nn.BatchNorm2d(64)),
            ('nonlin1', nn.ReLU(inplace=True)),
            ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
            ('conv2', nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)),
            ('norm2', nn.BatchNorm2d(64)),
            ('nonlin2', nn.ReLU(inplace=True)),
            ('output', nn.Identity())]))
        taps = lambda area: [getattr(self, f'{area}_t{t}') for t in range(TIMES[area])]
        self.V2 = CORblock_S(64, 128, times=TIMES['V2'], taps=taps('V2'))
        self.V4 = CORblock_S(128, 256, times=TIMES['V4'], taps=taps('V4'), mean_tap=self.V4_mean)
        self.IT = CORblock_S(256, 512, times=TIMES['IT'], taps=[self._it_t0] + taps('IT')[1:])
        self.decoder = nn.Sequential(OrderedDict([
            ('avgpool', nn.AdaptiveAvgPool2d(1)),
            ('flatten', nn.Flatten()),
            ('linear', nn.Linear(512, 1000)),
            ('output', nn.Identity())]))

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def _it_t0(self, x):
        """IT's t0 tap: IT_t0, then IT_t0_pool2 on its output (recorded only; IT's computation goes on with x)."""
        x = self.IT_t0(x)
        self.IT_t0_pool2(x)
        return x

    def forward(self, x):
        """The V1 taps (V1.output, then V1_norm) fire on the blurred, downsampled whole input; the V2-IT taps on the
        unblurred downsampled whole input; the decoder (behavior, logits) runs on the native central
        crop, with the taps bypassed so each module Brain-Score hooks fires once per image. In training the neural pass
        is skipped: its output is unused (batch norm is frozen, so it changes nothing), and it slows each training
        step."""
        if not self.training:
            self.V1_norm(self.V1(self.neural_resize(self.v1_blur(x))))  # recorded only
            v1 = self.V1[:-1](self.neural_resize(x))  # V1 without its `output` tap
            self.V1_pool(v1)
            self.IT(self.V4(self.V2(v1)))
        x = self.V1[:-1](self.behavior_crop(x))  # V1 without its `output` tap
        x = self.IT(self.V4(self.V2(x, tap=False), tap=False), tap=False)
        x = self.decoder.flatten(self.decoder.avgpool(x))
        logits = self.decoder.output(self.decoder.linear(x))
        self.behavior(x, logits)
        return logits


class TimedCORnetS(CORnetS):
    """CORnetS plus 'IT_t1_pool2': IT's output at its second timestep, pooled like IT_t0_pool2, for time-resolved
    recordings. It is recorded only (nothing downstream reads it) and has no parameters, so every other layer, the
    logits and the state dict are CORnetS's. It is registered first, so decoder.output stays the last-registered
    module (Brain-Score's 'logits')."""

    def __init__(self):
        super().__init__()
        self.IT_t1_pool2 = nn.AdaptiveAvgPool2d(2)
        for name in [n for n in self._modules if n != 'IT_t1_pool2']:   # move IT_t1_pool2 to the front
            self._modules[name] = self._modules.pop(name)
        self.IT.taps[1] = self._it_t1

    def _it_t1(self, x):
        """IT's t1 tap: IT_t1, then IT_t1_pool2 on its output (recorded only; IT's computation goes on with x)."""
        x = self.IT_t1(x)
        self.IT_t1_pool2(x)
        return x


# Recurrent timesteps for recordings with several time bins: region -> {layer: the timestep's time bin in ms}, as in
# Brain-Score's CORnet-S commitment (IT: 100 ms + 100 ms per timestep).
TIME_LAYERS = {'IT': {'IT_t0_pool2': (100, 200), 'IT_t1_pool2': (200, 300)}}
TIME_LAYER_NAME = {'IT': 'IT_pool2'}   # the layer label of a time-resolved recording


class RecurrentCommitment(ModelCommitment):
    """ModelCommitment, except that a recording of a region in TIME_LAYERS with several time bins answers each bin with
    the timestep whose bin starts nearest (Brain-Score's CORnet-S rule). Static recordings and behaviour are
    ModelCommitment's."""

    def start_recording(self, recording_target, time_bins):
        self._recording = recording_target, [tuple(np.asarray(time_bin).tolist()) for time_bin in time_bins]
        return super().start_recording(recording_target, time_bins)

    def look_at(self, stimuli, number_of_trials=1, require_variance=False):
        region, time_bins = getattr(self, '_recording', (None, []))
        if self.do_behavior or len(time_bins) < 2 or region not in TIME_LAYERS:
            return super().look_at(stimuli, number_of_trials=number_of_trials, require_variance=require_variance)
        layers = list(TIME_LAYERS[region])
        starts = np.array([TIME_LAYERS[region][layer][0] for layer in layers])
        nearest = [layers[int(np.abs(starts - start).argmin())] for start, _ in time_bins]
        activations = self.activations_model(stimuli, layers=layers, number_of_trials=number_of_trials)
        per_layer = {layer: activations.isel(neuroid=activations['layer'].values == layer).transpose('presentation', 'neuroid')
                     for layer in layers}
        first = per_layer[layers[0]]
        assert all(np.array_equal(per_layer[layer]['neuroid_num'].values, first['neuroid_num'].values) for layer in layers)
        coords = {coord: (dims, values) for coord, dims, values in walk_coords(first) if coord not in ('layer', 'neuroid_id')}
        name = TIME_LAYER_NAME[region]
        coords['layer'] = 'neuroid', [name] * first.sizes['neuroid']
        coords['region'] = 'neuroid', [region] * first.sizes['neuroid']
        coords['neuroid_id'] = 'neuroid', ['.'.join([f'{model}', name, f'{num}']) for model, num in
                                           zip(first['model'].values, first['neuroid_num'].values)]
        coords['time_bin_start'] = 'time_bin', [start for start, _ in time_bins]
        coords['time_bin_end'] = 'time_bin', [end for _, end in time_bins]
        data = np.stack([per_layer[layer].values for layer in nearest], axis=-1)
        return type(first)(data, coords=coords, dims=['presentation', 'neuroid', 'time_bin'])


def get_model_list():
    return [IDENTIFIER]


def get_model(name):
    assert name == IDENTIFIER
    path = load_file(bucket='brainscore-storage', folder_name='brainscore-vision/models',
                     relative_path=WEIGHTS_RELATIVE_PATH, version_id=WEIGHTS_VERSION_ID)
    if sha1_hash(path) != WEIGHTS_SHA1:
        raise ValueError(f'{path} does not match sha1 {WEIGHTS_SHA1}')
    model = TimedCORnetS()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model = model.eval()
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
