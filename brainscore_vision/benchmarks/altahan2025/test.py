import numpy as np
import pytest
from pytest import approx

from brainscore_vision import benchmark_registry, load_benchmark, load_dataset, load_metric, load_model
from brainscore_vision.benchmarks.altahan2025.benchmark import pairwise_error_consistency

EXPERIMENTS = ['rotation_x', 'rotation_y', 'rotation_z', 'background_change']


@pytest.mark.parametrize('experiment', EXPERIMENTS)
def test_benchmark_registry(experiment):
    assert f'AlTahan2025{experiment}-error_consistency' in benchmark_registry


@pytest.mark.private_access
class TestCeiling:
    @pytest.mark.parametrize('experiment, expected_raw_ceiling', [
        ('rotation_x', approx(0.23087, abs=0.0001)),
        ('rotation_y', approx(0.18494, abs=0.0001)),
        ('rotation_z', approx(0.14235, abs=0.0001)),
        ('background_change', approx(0.12314, abs=0.0001)),
    ])
    def test_ceiling(self, experiment, expected_raw_ceiling):
        ceiling = load_benchmark(f'AlTahan2025{experiment}-error_consistency').ceiling
        assert ceiling.raw == expected_raw_ceiling
        assert ceiling == approx(np.sqrt(ceiling.raw.values))

    @pytest.mark.parametrize('experiment', EXPERIMENTS)
    def test_vectorized_matches_metric(self, experiment):
        assembly = load_dataset(f'AlTahan2025.{experiment}')
        subjects = np.unique(assembly['subject'].values)[:4]
        assembly = assembly[{'presentation': np.isin(assembly['subject'].values, subjects)}]
        expected = load_metric('error_consistency').ceiling(assembly)
        actual = pairwise_error_consistency(assembly)
        assert float(actual) == approx(float(expected), abs=1e-8)
        assert float(actual.error) == approx(float(expected.error), abs=1e-8)


@pytest.mark.private_access
@pytest.mark.parametrize('experiment, expected_raw_score, expected_score', [
    ('rotation_x', approx(0.01810, abs=0.001), approx(0.03767, abs=0.002)),
    ('rotation_y', approx(0.02678, abs=0.001), approx(0.06228, abs=0.002)),
    ('rotation_z', approx(0.00685, abs=0.001), approx(0.01815, abs=0.002)),
    ('background_change', approx(0.01289, abs=0.001), approx(0.03672, abs=0.002)),
])
def test_alexnet(experiment, expected_raw_score, expected_score):
    score = load_benchmark(f'AlTahan2025{experiment}-error_consistency')(load_model('alexnet'))
    assert score.raw == expected_raw_score
    assert score == expected_score
