"""Rebuild the HMO mixture network from a saved spec (params + RNG seeds only).

spec = {
  "input_size": 256,
  "levels": [
     {"components": [component_spec, ...], "align_hw": [h, w]},   # level 1 (from pixels)
     {"components": [component_spec, ...], "align_hw": [h, w]},   # level 2 (on level-1 output)
  ]}

Brain-Score read-outs (named identity modules, so PytorchWrapper hooks work):
  layer1 : level-1 components' 1st-layer outputs, aligned + concatenated
  layer2 : ... 2nd-layer outputs (components with depth >= 2)
  layer3 : level-1 combined output (input to the stacking layer)   -> V4
  layer4 : level-2 combined output (top, last level)               -> IT
"""

from __future__ import annotations

import json
from typing import List

import torch
import torch.nn as nn

from .ops import Component, align_concat, align_size


class Level(nn.Module):
    def __init__(self, comp_specs: List[dict], in_channels: int, align_hw=None):
        super().__init__()
        self.comps = nn.ModuleList([Component(s, in_channels) for s in comp_specs])
        self.align_hw = tuple(align_hw) if align_hw else None
        self.out_channels = sum(c.out_channels for c in self.comps)

    def infer_align_hw(self, h: int, w: int):
        shapes = [c.out_shape(h, w)[-1] for c in self.comps]
        if len(shapes) == 1:  # a single component (e.g. the top layer) is not resampled
            return shapes[0][1], shapes[0][2]
        return align_size([(s[1], s[2]) for s in shapes])

    def forward(self, x):
        return align_concat([c(x) for c in self.comps], self.align_hw)


class HMOMixture(nn.Module):
    def __init__(self, spec: dict):
        super().__init__()
        self.spec = spec
        self.input_size = spec.get("input_size", 256)
        levels, c, hw = [], 1, (self.input_size, self.input_size)
        for lv in spec["levels"]:
            L = Level(lv["components"], c, lv.get("align_hw"))
            if L.align_hw is None:
                L.align_hw = L.infer_align_hw(*hw)
            hw = L.align_hw
            c = L.out_channels
            levels.append(L)
        self.levels = nn.ModuleList(levels)
        self.layer1, self.layer2, self.layer3, self.layer4 = (nn.Identity() for _ in range(4))
        self.out_channels = c

    def forward(self, x):
        """x: [B,1,S,S] grayscale in [0,1]. Returns the flattened top-level features."""
        lv1 = self.levels[0]
        outs = [c.forward_all(x) for c in lv1.comps]
        self.layer1(align_concat([o[0] for o in outs]))
        l2 = [o[1] for o in outs if len(o) >= 2]
        if l2:
            self.layer2(align_concat(l2))
        y = self.layer3(align_concat([o[-1] for o in outs], lv1.align_hw))
        for lv in self.levels[1:]:
            y = lv(y)
        y = self.layer4(y)
        return y.flatten(1)


def load_spec(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_mixture(spec_or_path) -> HMOMixture:
    spec = load_spec(spec_or_path) if isinstance(spec_or_path, str) else spec_or_path
    return HMOMixture(spec).eval()
