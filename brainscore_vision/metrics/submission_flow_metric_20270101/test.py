import numpy as np

from brainscore_vision import load_metric


def test_equal_share():
    metric = load_metric('submission_flow_metric_20270101')
    assert metric(np.array([1, 2, 3, 4]), np.array([1, 2, 0, 0])) == 0.5
