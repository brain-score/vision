"""
Test script for the supervised hybrid ResNet-50 / ViT-S model.
"""

import brainscore_vision


def test_has_identifier():
    model = brainscore_vision.load_model("hybrid_r50vits_supervised_linhead")
    assert model.identifier == "hybrid_r50vits_supervised_linhead"
