import numpy as np
import pandas as pd
import pytest

from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_vision import load_stimulus_set, load_dataset
from brainscore_vision.data.scialom2024 import force_stimulus_set_column_to_str


@pytest.mark.parametrize('text_dtype_of_pandas_3', [False, True])
@pytest.mark.parametrize('values, expected', [
    ([12, 100], ['12', '100']),
    ([12.0, np.nan], ['12.0', 'nan']),
    (['rgb', np.nan], ['rgb', 'nan']),
])
def test_columns_become_object_text(values, expected, text_dtype_of_pandas_3):
    dtype = object if isinstance(values[0], str) else None  # as core loads the column
    column = pd.Series(values, dtype=dtype)
    stimulus_set = StimulusSet({'percentage_elements': column, 'condition': column, 'other': [1, 2]})
    if int(pd.__version__.split('.')[0]) >= 3:  # always has its text dtype
        converted = force_stimulus_set_column_to_str(stimulus_set)
    else:
        with pd.option_context('future.infer_string', text_dtype_of_pandas_3):
            converted = force_stimulus_set_column_to_str(stimulus_set)
    for name in ['percentage_elements', 'condition']:
        assert converted[name].dtype == object and converted[name].tolist() == expected
    assert converted['other'].tolist() == [1, 2]


@pytest.mark.private_access
@pytest.mark.parametrize('assembly_identifier', [
    'Scialom2024_rgb',
    'Scialom2024_contours',
    'Scialom2024_phosphenes-12',
    'Scialom2024_phosphenes-16',
    'Scialom2024_phosphenes-21',
    'Scialom2024_phosphenes-27',
    'Scialom2024_phosphenes-35',
    'Scialom2024_phosphenes-46',
    'Scialom2024_phosphenes-59',
    'Scialom2024_phosphenes-77',
    'Scialom2024_phosphenes-100',
    'Scialom2024_segments-12',
    'Scialom2024_segments-16',
    'Scialom2024_segments-21',
    'Scialom2024_segments-27',
    'Scialom2024_segments-35',
    'Scialom2024_segments-46',
    'Scialom2024_segments-59',
    'Scialom2024_segments-77',
    'Scialom2024_segments-100',
    'Scialom2024_phosphenes-all',
    'Scialom2024_segments-all'
])
def test_existence(assembly_identifier):
    assert load_dataset(assembly_identifier) is not None


@pytest.mark.private_access
class TestAssemblies:
    @pytest.mark.parametrize('identifier', [
        'Scialom2024_rgb',
        'Scialom2024_contours',
        'Scialom2024_phosphenes-12',
        'Scialom2024_phosphenes-16',
        'Scialom2024_phosphenes-21',
        'Scialom2024_phosphenes-27',
        'Scialom2024_phosphenes-35',
        'Scialom2024_phosphenes-46',
        'Scialom2024_phosphenes-59',
        'Scialom2024_phosphenes-77',
        'Scialom2024_phosphenes-100',
        'Scialom2024_segments-12',
        'Scialom2024_segments-16',
        'Scialom2024_segments-21',
        'Scialom2024_segments-27',
        'Scialom2024_segments-35',
        'Scialom2024_segments-46',
        'Scialom2024_segments-59',
        'Scialom2024_segments-77',
        'Scialom2024_segments-100',
        'Scialom2024_phosphenes-all',
        'Scialom2024_segments-all',
    ])
    @pytest.mark.parametrize('field', [
        'stimulus_id',
        'condition',
        'truth'
    ])
    def test_stimulus_set_assembly_alignment(self, identifier, field):
        assembly = load_dataset(identifier)
        assert assembly.stimulus_set is not None
        assert assembly.stimulus_set.identifier == identifier
        assert set(assembly.stimulus_set[field]) == set(assembly[field].values)

    # test the number of subjects
    @pytest.mark.parametrize('identifier, num_subjects', [
        ('Scialom2024_rgb', 50),
        ('Scialom2024_contours', 50),
        ('Scialom2024_phosphenes-12', 25),
        ('Scialom2024_phosphenes-16', 25),
        ('Scialom2024_phosphenes-21', 25),
        ('Scialom2024_phosphenes-27', 25),
        ('Scialom2024_phosphenes-35', 25),
        ('Scialom2024_phosphenes-46', 25),
        ('Scialom2024_phosphenes-59', 25),
        ('Scialom2024_phosphenes-77', 25),
        ('Scialom2024_phosphenes-100', 25),
        ('Scialom2024_segments-12', 25),
        ('Scialom2024_segments-16', 25),
        ('Scialom2024_segments-21', 25),
        ('Scialom2024_segments-27', 25),
        ('Scialom2024_segments-35', 25),
        ('Scialom2024_segments-46', 25),
        ('Scialom2024_segments-59', 25),
        ('Scialom2024_segments-77', 25),
        ('Scialom2024_segments-100', 25),
        ('Scialom2024_phosphenes-all', 25),
        ('Scialom2024_segments-all', 25),
    ])
    def test_num_subjects(self, identifier, num_subjects):
        assembly = load_dataset(identifier)
        assert len(np.unique(assembly['subject'].values)) == num_subjects

    # test number of unique images
    @pytest.mark.parametrize('identifier, num_unique_images', [
        ('Scialom2024_rgb', 48),
        ('Scialom2024_contours', 48),
        ('Scialom2024_phosphenes-12', 48),
        ('Scialom2024_phosphenes-16', 48),
        ('Scialom2024_phosphenes-21', 48),
        ('Scialom2024_phosphenes-27', 48),
        ('Scialom2024_phosphenes-35', 48),
        ('Scialom2024_phosphenes-46', 48),
        ('Scialom2024_phosphenes-59', 48),
        ('Scialom2024_phosphenes-77', 48),
        ('Scialom2024_phosphenes-100', 48),
        ('Scialom2024_segments-12', 48),
        ('Scialom2024_segments-16', 48),
        ('Scialom2024_segments-21', 48),
        ('Scialom2024_segments-27', 48),
        ('Scialom2024_segments-35', 48),
        ('Scialom2024_segments-46', 48),
        ('Scialom2024_segments-59', 48),
        ('Scialom2024_segments-77', 48),
        ('Scialom2024_segments-100', 48),
        ('Scialom2024_phosphenes-all', 528),
        ('Scialom2024_segments-all', 528),
    ])
    def test_num_unique_images(self, identifier, num_unique_images):
        assembly = load_dataset(identifier)
        assert len(np.unique(assembly['stimulus_id'].values)) == num_unique_images

    # tests assembly dim for ALL datasets
    @pytest.mark.parametrize('identifier, length', [
        ('Scialom2024_rgb', 2400),
        ('Scialom2024_contours', 2400),
        ('Scialom2024_phosphenes-12', 1200),
        ('Scialom2024_phosphenes-16', 1200),
        ('Scialom2024_phosphenes-21', 1200),
        ('Scialom2024_phosphenes-27', 1200),
        ('Scialom2024_phosphenes-35', 1200),
        ('Scialom2024_phosphenes-46', 1200),
        ('Scialom2024_phosphenes-59', 1200),
        ('Scialom2024_phosphenes-77', 1200),
        ('Scialom2024_phosphenes-100', 1200),
        ('Scialom2024_segments-12', 1200),
        ('Scialom2024_segments-16', 1200),
        ('Scialom2024_segments-21', 1200),
        ('Scialom2024_segments-27', 1200),
        ('Scialom2024_segments-35', 1200),
        ('Scialom2024_segments-46', 1200),
        ('Scialom2024_segments-59', 1200),
        ('Scialom2024_segments-77', 1200),
        ('Scialom2024_segments-100', 1200),
        ('Scialom2024_phosphenes-all', 13200),
        ('Scialom2024_segments-all', 13200),
    ])
    def test_length(self, identifier, length):
        assembly = load_dataset(identifier)
        assert len(assembly['presentation']) == length

    # test assembly coords present in ALL 17 sets:
    @pytest.mark.parametrize('identifier', [
        'Scialom2024_rgb',
        'Scialom2024_contours',
        'Scialom2024_phosphenes-12',
        'Scialom2024_phosphenes-16',
        'Scialom2024_phosphenes-21',
        'Scialom2024_phosphenes-27',
        'Scialom2024_phosphenes-35',
        'Scialom2024_phosphenes-46',
        'Scialom2024_phosphenes-59',
        'Scialom2024_phosphenes-77',
        'Scialom2024_phosphenes-100',
        'Scialom2024_segments-12',
        'Scialom2024_segments-16',
        'Scialom2024_segments-21',
        'Scialom2024_segments-27',
        'Scialom2024_segments-35',
        'Scialom2024_segments-46',
        'Scialom2024_segments-59',
        'Scialom2024_segments-77',
        'Scialom2024_segments-100',
        'Scialom2024_phosphenes-all',
        'Scialom2024_segments-all',
    ])
    @pytest.mark.parametrize('field', [
        'subject',
        'subject_group',
        'visual_degrees',
        'image_duration',
        'is_correct',
        'subject_answer',
        'condition',
        'percentage_elements',
        'stimulus_id',
        'truth'
    ])
    def test_fields_present(self, identifier, field):
        assembly = load_dataset(identifier)
        assert hasattr(assembly, field)


@pytest.mark.private_access
@pytest.mark.slow
class TestStimulusSets:
    # test stimulus_set data:
    @pytest.mark.parametrize('identifier', [
        'Scialom2024_rgb',
        'Scialom2024_contours',
        'Scialom2024_phosphenes-12',
        'Scialom2024_phosphenes-16',
        'Scialom2024_phosphenes-21',
        'Scialom2024_phosphenes-27',
        'Scialom2024_phosphenes-35',
        'Scialom2024_phosphenes-46',
        'Scialom2024_phosphenes-59',
        'Scialom2024_phosphenes-77',
        'Scialom2024_phosphenes-100',
        'Scialom2024_segments-12',
        'Scialom2024_segments-16',
        'Scialom2024_segments-21',
        'Scialom2024_segments-27',
        'Scialom2024_segments-35',
        'Scialom2024_segments-46',
        'Scialom2024_segments-59',
        'Scialom2024_segments-77',
        'Scialom2024_segments-100',
        'Scialom2024_phosphenes-all',
        'Scialom2024_segments-all',
    ])
    def test_stimulus_set_exists(self, identifier):
        stimulus_set = load_stimulus_set(identifier)
        assert stimulus_set is not None
        assert stimulus_set.identifier == identifier

    @pytest.mark.parametrize('identifier, num_images', [
        ('Scialom2024_rgb', 48),
        ('Scialom2024_contours', 48),
        ('Scialom2024_phosphenes-12', 48),
        ('Scialom2024_phosphenes-16', 48),
        ('Scialom2024_phosphenes-21', 48),
        ('Scialom2024_phosphenes-27', 48),
        ('Scialom2024_phosphenes-35', 48),
        ('Scialom2024_phosphenes-46', 48),
        ('Scialom2024_phosphenes-59', 48),
        ('Scialom2024_phosphenes-77', 48),
        ('Scialom2024_phosphenes-100', 48),
        ('Scialom2024_segments-12', 48),
        ('Scialom2024_segments-16', 48),
        ('Scialom2024_segments-21', 48),
        ('Scialom2024_segments-27', 48),
        ('Scialom2024_segments-35', 48),
        ('Scialom2024_segments-46', 48),
        ('Scialom2024_segments-59', 48),
        ('Scialom2024_segments-77', 48),
        ('Scialom2024_segments-100', 48),
        ('Scialom2024_phosphenes-all', 528),
        ('Scialom2024_segments-all', 528),
    ])
    def test_number_of_images(self, identifier, num_images):
        stimulus_set = load_stimulus_set(identifier)
        assert len(np.unique(stimulus_set['stimulus_id'].values)) == num_images

    # test assembly coords present in ALL 17 sets:
    @pytest.mark.parametrize('identifier', [
        'Scialom2024_rgb',
        'Scialom2024_contours',
        'Scialom2024_phosphenes-12',
        'Scialom2024_phosphenes-16',
        'Scialom2024_phosphenes-21',
        'Scialom2024_phosphenes-27',
        'Scialom2024_phosphenes-35',
        'Scialom2024_phosphenes-46',
        'Scialom2024_phosphenes-59',
        'Scialom2024_phosphenes-77',
        'Scialom2024_phosphenes-100',
        'Scialom2024_segments-12',
        'Scialom2024_segments-16',
        'Scialom2024_segments-21',
        'Scialom2024_segments-27',
        'Scialom2024_segments-35',
        'Scialom2024_segments-46',
        'Scialom2024_segments-59',
        'Scialom2024_segments-77',
        'Scialom2024_segments-100',
        'Scialom2024_phosphenes-all',
        'Scialom2024_segments-all',
    ])
    @pytest.mark.parametrize('field', [
        'image_height',
        'image_width',
        'num_channels',
        'dataset',
        'object_id',
        'stimulus_id',
        'truth',
        'percentage_elements',
        'condition'
    ])
    def test_fields_present(self, identifier, field):
        stimulus_set = load_stimulus_set(identifier)
        assert hasattr(stimulus_set, field)
