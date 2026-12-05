"""PyTorch ports of the pythor3 / thoreano SLM operations used by HMO.

Each op mirrors the Theano reference in ``thoreano/slm.py`` and
``hyperopt-convnet/hpconvnet/pyll_slm.py`` (which themselves mirror
``pythor3.operation.*.plugins.scipy_naive``):

* ``lnorm``  : divisive normalisation over a k x k window spanning ALL channels,
               'valid' mode, optional mean removal, ``stretch``, and the
               ``threshold`` switch (divisor < threshold -> divisor := 1).
* ``fbcorr`` : 'valid' filterbank *correlation* with random filters.
* ``activ``  : clip(min_out, max_out) with scalar per-layer bounds (PNAS SI
               Fig. S4 "Layer n Min/Max Activation"; either may be None).
* ``lpool``  : 'valid' box-SUM of x**order (not average), then ** (1/order),
               followed by ``rescale`` (subsample with stride 2).

All ops are deterministic functions of (input, hyperparameters, RNG seed).
Random draws use ``numpy.random.RandomState(seed)`` so a component is exactly
reproducible from its JSON spec on any device.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LNORM_EPSILON = 1e-4  # pythor3 lnorm_.EPSILON (as in hpconvnet slm_lnorm)


class InvalidDescription(Exception):
    """Model description yields an empty / negative-size output (hyperopt STATUS_FAIL)."""


def boxsum(x: torch.Tensor, k: int) -> torch.Tensor:
    """'valid' k x k box sum per channel (pythor ``boxconv``)."""
    return F.avg_pool2d(x, k, stride=1) * float(k * k)


# --------------------------------------------------------------------------- #
# random generation from seeds
# --------------------------------------------------------------------------- #
def _gabor_bank(rng, n_filters: int, k: int, in_channels: int, min_wl=2.0, max_wl=20.0):
    """Random Gabor bank (simffa 'random:gabor', min_wl=2, max_wl=20).

    pythor3's gabor generator is not available; per filter we draw orientation
    U(0, pi), wavelength U(min_wl, max_wl), phase U(0, 2 pi), envelope sigma =
    k/4 (guess), identical across input channels.
    """
    r = (k - 1) / 2.0
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    out = np.empty((n_filters, k, k, in_channels), dtype=np.float64)
    sigma = max(k / 4.0, 0.5)
    for i in range(n_filters):
        th, wl, ph = rng.uniform(0, np.pi), rng.uniform(min_wl, max_wl), rng.uniform(0, 2 * np.pi)
        xr = xx * np.cos(th) + yy * np.sin(th)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * xr / wl + ph)
        out[i] = g[:, :, None]
    return out


def generate_layer_randoms(seed: int, n_filters: int, in_channels: int, filter_size: int,
                           f_mean: float, f_norm: float, gabor: bool = False):
    """Filterbank of one layer from RandomState(seed), torch layout (n, C, k, k).

    As pythor3 ``random:uniform`` (normalize=True): U(0,1) draws of shape
    (n, k, k, C), each filter made zero-mean and unit-L2-norm. HMO additionally
    makes the filterbank statistics parameters (PNAS SI Fig. S4: "Filter Mean",
    "Filter Norm"; NIPS: "mean and variance of the filterbank"): each filter is
    then scaled to L2 norm ``f_norm`` and offset by ``f_mean`` per element.
    """
    rng = np.random.RandomState(int(seed))
    shape = (n_filters, filter_size, filter_size, in_channels)
    fb = _gabor_bank(rng, n_filters, filter_size, in_channels) if gabor else rng.uniform(size=shape)
    fb = fb - fb.reshape(n_filters, -1).mean(1)[:, None, None, None]
    nrm = np.sqrt((fb.reshape(n_filters, -1) ** 2).sum(1))[:, None, None, None]
    fb = fb / np.maximum(nrm, 1e-12) * f_norm + f_mean
    return np.ascontiguousarray(fb.astype(np.float32).transpose(0, 3, 1, 2))


# --------------------------------------------------------------------------- #
# modules
# --------------------------------------------------------------------------- #
class LNorm(nn.Module):
    def __init__(self, ker: int, remove_mean: int, stretch: float, threshold: float):
        super().__init__()
        self.ker, self.remove_mean = int(ker), int(remove_mean)
        self.stretch, self.threshold = float(stretch), float(threshold)

    def out_hw(self, h, w):
        return h - self.ker + 1, w - self.ker + 1

    def forward(self, x):
        k = self.ker
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        size = float(C * k * k)
        ssq = boxsum((x * x).sum(1, keepdim=True), k)
        h = k // 2
        xc = x[:, :, h:H - h, h:W - h]
        if self.remove_mean:
            s = boxsum(x.sum(1, keepdim=True), k)
            num = xc - s / size
            div = LNORM_EPSILON + torch.sqrt(torch.clamp(ssq - s * s / size, min=0))
        else:
            num = xc
            div = LNORM_EPSILON + torch.sqrt(ssq)
        if self.stretch != 1:
            num = num * self.stretch
            div = div * self.stretch
        div = torch.where(div < (self.threshold + LNORM_EPSILON), torch.ones_like(div), div)
        return num / div


class FBCorrActiv(nn.Module):
    """fbcorr (valid correlation) followed by activ clip with per-filter bounds."""

    def __init__(self, weight: np.ndarray, min_out: Optional[float], max_out: Optional[float]):
        super().__init__()
        self.register_buffer("weight", torch.from_numpy(weight), persistent=False)
        self.min_out = None if min_out is None else float(min_out)
        self.max_out = None if max_out is None else float(max_out)
        self.ker = weight.shape[-1]

    def out_hw(self, h, w):
        return h - self.ker + 1, w - self.ker + 1

    def forward(self, x):
        x = F.conv2d(x, self.weight)
        if self.min_out is not None or self.max_out is not None:
            x = torch.clamp(x, min=self.min_out, max=self.max_out)
        return x


class LPoolRescale(nn.Module):
    def __init__(self, ker: int, order: float, stride: int = 2):
        super().__init__()
        self.ker, self.order, self.stride = int(ker), float(order), int(stride)

    def out_hw(self, h, w):
        h, w = h - self.ker + 1, w - self.ker + 1
        if h <= 0 or w <= 0:
            return h, w
        return (h + self.stride - 1) // self.stride, (w + self.stride - 1) // self.stride

    def forward(self, x):
        o = self.order
        if o == 1:
            r = boxsum(x, self.ker)
        elif o == int(o):
            r = torch.clamp(boxsum(x ** int(o), self.ker), min=0) ** (1.0 / o)
        else:
            r = torch.clamp(boxsum(x.abs() ** o, self.ker), min=0) ** (1.0 / o)
        if self.stride > 1:
            r = r[:, :, ::self.stride, ::self.stride]
        return r


def build_layer_ops(layer: dict, in_channels: int) -> List[nn.Module]:
    """One HMO/thor layer: fbcorr -> activ -> lpool(+rescale stride 2) -> lnorm."""
    fb = layer["fbcorr"]
    act = layer["activ"]
    w = generate_layer_randoms(fb["seed"], fb["n_filters"], in_channels, fb["filter_size"],
                               fb["mean"], fb["norm"], fb.get("gabor", False))
    lp, ln = layer["lpool"], layer["lnorm"]
    return [FBCorrActiv(w, act.get("min_out"), act.get("max_out")),
            LPoolRescale(lp["ker"], lp["order"], 2),
            LNorm(ln["ker"], ln["remove_mean"], ln["stretch"], ln["threshold"])]


class Component(nn.Module):
    """A single-stack network N(theta_0..theta_d) (optionally with input lnorm).

    ``forward`` returns the final feature map; ``forward_all`` returns the output
    of every stacked layer (used for Brain-Score layer read-outs).
    """

    def __init__(self, spec: dict, in_channels: int):
        super().__init__()
        self.spec = spec
        self.pre = LNorm(**spec["input_lnorm"]) if spec.get("input_lnorm") else nn.Identity()
        layers, c = [], in_channels
        for layer in spec["layers"]:
            layers.append(nn.Sequential(*build_layer_ops(layer, c)))
            c = layer["fbcorr"]["n_filters"]
        self.layers = nn.ModuleList(layers)
        self.out_channels = c

    def out_shape(self, h: int, w: int):
        shapes = []
        mods = [self.pre] if isinstance(self.pre, LNorm) else []
        for m in mods:
            h, w = m.out_hw(h, w)
        if h <= 0 or w <= 0:
            raise InvalidDescription(("input lnorm", h, w))
        for seq in self.layers:
            for m in seq:
                h, w = m.out_hw(h, w)
                if h <= 0 or w <= 0:
                    raise InvalidDescription((type(m).__name__, h, w))
            shapes.append((seq[0].weight.shape[0], h, w))
        return shapes

    def forward(self, x):
        x = self.pre(x)
        for seq in self.layers:
            x = seq(x)
        return x

    def forward_all(self, x) -> List[torch.Tensor]:
        outs = []
        x = self.pre(x)
        for seq in self.layers:
            x = seq(x)
            outs.append(x)
        return outs


def align_concat(maps: Sequence[torch.Tensor], hw=None) -> torch.Tensor:
    """Combination operator (+): align component outputs spatially, concat channels.

    SI: the alignment "is well defined up to a rescaling factor in the spatial
    dimension". We resize to ``align_size`` (default: the smallest output size,
    but at least ALIGN_MIN so a stacked layer still fits; guess): area averaging
    when shrinking, bilinear when enlarging.
    """
    if hw is None:
        if len(maps) == 1:
            return maps[0]
        hw = align_size([(m.shape[2], m.shape[3]) for m in maps])
    hw = tuple(hw)
    out = []
    for m in maps:
        if (m.shape[2], m.shape[3]) != hw:
            if m.shape[2] >= hw[0] and m.shape[3] >= hw[1]:
                m = F.interpolate(m, size=hw, mode="area")
            else:
                m = F.interpolate(m, size=hw, mode="bilinear", align_corners=False)
        out.append(m)
    return torch.cat(out, 1)


ALIGN_MIN = 16


def align_size(hws):
    return (max(min(h for h, _ in hws), ALIGN_MIN), max(min(w for _, w in hws), ALIGN_MIN))
