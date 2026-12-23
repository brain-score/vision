import numpy as np
import pytest
from numpy.random import RandomState
from pytest import approx

from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_vision import load_benchmark
from brainscore_vision.benchmark_helpers import PrecomputedFeatures
from brainscore_vision.benchmark_helpers.test_helper import StandardizedTests
from brainscore_vision.benchmarks.igustibagus2024 import domain_transfer_analysis
from brainscore_vision.benchmarks.igustibagus2024.domain_transfer_neural import load_domain_transfer


@pytest.mark.memory_intense
@pytest.mark.private_access
def test_preprocessed_assembly():
    assembly = load_domain_transfer(average_repetitions=True)
    assert assembly.attrs['stimulus_set_identifier'] == 'Igustibagus2024'
    assert len(assembly['presentation']) == 780
    assert set(assembly['object_style'].values) == {'silhouette', 'sketch', 'cartoon', 'original', 'painting',
                                                    'line_drawing', 'outline', 'convex_hull', 'mosaic'}
    assert len(assembly['neuroid']) == 110


@pytest.mark.private_access
def test_self_regression():
    standardized_tests = StandardizedTests()
    standardized_tests.self_regression_test(benchmark='Igustibagus2024-ridge', visual_degrees=8,
                                            expected=approx(1, abs=.005))


@pytest.mark.private_access
def test_engineering():
    benchmark = load_benchmark('Igustibagus2024.IT_readout-accuracy')
    rng = RandomState(0)
    random_features = rng.random(size=(len(benchmark._stimuli), 300))
    features = NeuroidAssembly(random_features, coords={**{
        column: ('presentation', benchmark._stimuli[column]) for column in benchmark._stimuli
    }, **{
        'neuroid_num': ('neuroid', np.arange(random_features.shape[1])),
        'neuroid_id': ('neuroid', np.arange(random_features.shape[1]))
    }}, dims=['presentation', 'neuroid'])
    features = PrecomputedFeatures(features, visual_degrees=8)
    score = benchmark(features)
    assert score.sel(aggregation='center') == approx(0.5, abs=0.02)  # chance
    assert set(score.raw.dims) == {'domain', 'split'}


@pytest.mark.parametrize('dtype', ['U', object])
def test_silhouette_test_images_have_the_backgrounds_of_the_hvm_test_images(monkeypatch, dtype):
    def images(background_ids):
        return NeuroidAssembly(np.arange(len(background_ids) * 2).reshape(-1, 2), coords={
            'background_id': ('presentation', np.array(background_ids, dtype=dtype)),
            'image': ('presentation', np.arange(len(background_ids))),
            'neuroid_id': ('neuroid', ['n1', 'n2']), 'region': ('neuroid', ['IT', 'IT'])},
            dims=['presentation', 'neuroid'])

    monkeypatch.setattr(domain_transfer_analysis, 'reduce_data_num_images',
                        lambda data_complete, number_images: (data_complete[:2], data_complete[2:]))
    silhouette = images(['c', 'b', 'x', 'a', 'b'])
    test_images, training_images = domain_transfer_analysis.split_training_test_images(
        {'hvm': images(['a', 'b', 'c', 'd']), 'silhouette': silhouette})
    assert training_images['background_id'].values.tolist() == ['c', 'd']
    assert test_images['silhouette']['image'].values.tolist() == [1, 3, 4]  # each row, in the order of the data
    np.testing.assert_array_equal(test_images['silhouette'].values, silhouette.values[[1, 3, 4]])
