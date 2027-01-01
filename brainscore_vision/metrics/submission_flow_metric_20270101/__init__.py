"""Test of the submission path. This metric is not for use."""
from brainscore_core.metrics import Score
from brainscore_vision import metric_registry


def equal_share(assembly1, assembly2):
    return Score(float((assembly1 == assembly2).mean()))


metric_registry['submission_flow_metric_20270101'] = lambda: equal_share
# A person changed this file (test of the submission job).
