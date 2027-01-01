import numpy as np
import pytest

from brainscore_vision import load_dataset, load_stimulus_set

NUM_SUBJECTS = {'rotation_x': 39, 'rotation_y': 36, 'rotation_z': 37, 'background_change': 39}
DATASETS = list(NUM_SUBJECTS)
CATEGORIES = {'airplane', 'bear', 'bicycle', 'bird', 'boat', 'bottle', 'car', 'cat', 'chair', 'clock', 'dog',
              'elephant', 'keyboard', 'knife', 'oven', 'truck'}


@pytest.mark.private_access
@pytest.mark.parametrize('dataset', DATASETS)
class TestStimulusSet:
    def test_design(self, dataset):
        stimulus_set = load_stimulus_set(f'AlTahan2025.{dataset}')
        assert len(stimulus_set) == stimulus_set['stimulus_id'].nunique() == 1280
        assert set(stimulus_set['truth']) == CATEGORIES
        if dataset == 'background_change':
            assert set(stimulus_set['background']) == {1, 2, 3, 4, 5, 6, 7, 8}
        else:
            assert set(stimulus_set['angle']) == {0, 45, 90, 135, 180, 225, 270, 315}
        assert (stimulus_set.groupby(['truth', 'condition']).size() == 10).all()

    def test_images_exist(self, dataset):
        stimulus_set = load_stimulus_set(f'AlTahan2025.{dataset}')
        assert all(stimulus_set.get_stimulus(stimulus_id).is_file() for stimulus_id in stimulus_set['stimulus_id'])


@pytest.mark.private_access
@pytest.mark.parametrize('dataset', DATASETS)
class TestAssembly:
    def test_every_subject_saw_every_image_once(self, dataset):
        assembly = load_dataset(f'AlTahan2025.{dataset}')
        assert len(np.unique(assembly['subject'].values)) == NUM_SUBJECTS[dataset]
        assert len(assembly['presentation']) == NUM_SUBJECTS[dataset] * 1280
        trials = set(zip(assembly['subject'].values, assembly['stimulus_id'].values))
        assert len(trials) == len(assembly['presentation'])

    def test_alignment_with_stimulus_set(self, dataset):
        assembly = load_dataset(f'AlTahan2025.{dataset}')
        assert assembly.stimulus_set.identifier == f'AlTahan2025.{dataset}'
        for field in ['stimulus_id', 'truth', 'condition']:
            assert set(assembly.stimulus_set[field]) == set(assembly[field].values)

    def test_responses(self, dataset):
        assembly = load_dataset(f'AlTahan2025.{dataset}')
        assert set(assembly.values) == CATEGORIES | {'no_response'}
        assert ((assembly.values == assembly['truth'].values) == assembly['correct'].values.astype(bool)).all()
