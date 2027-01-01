"""Test of the submission path. A small network with random weights; not for use."""
import functools

import torch
from torch import nn

from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

LAYERS = ['relu1', 'relu2', 'pool']


class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=11, stride=4)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=4)
        self.relu2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Linear(32 * 4 * 4, 1000)

    def forward(self, x):
        x = self.relu2(self.conv2(self.relu1(self.conv1(x))))
        return self.fc(torch.flatten(self.pool(x), 1))


def get_model():
    torch.manual_seed(0)
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier='submission_flow_fails_20270101', model=SmallNet(), preprocessing=preprocessing)
    wrapper.image_size = 224
    return wrapper
