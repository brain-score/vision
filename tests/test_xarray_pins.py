"""Pin tests: the results of the vision operations that depend on the form of xarray, frozen on xarray 2022.3.0.

The expected values are in ``xarray_pins.json`` beside this file. They were made on xarray 2022.3.0 (numpy 1.26,
pandas 2.3) with ``python tests/test_xarray_pins.py --write``. On a later xarray these tests show each place where a
result differs from the frozen one.

Each result is described in one form for each xarray: the class, the dimensions, the index names of each dimension,
the coordinates and levels as ``walk_coords`` gives them (name, dtype, values, attributes), in their order within each
dimension, the data with its dtype, and the attributes; an attribute that is an assembly is described in the same
form. Text values are compared, not their dtype (object on 2022.3.0, unicode later). Floats are stored as hex text,
so that a comparison is bit for bit.
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly, DataAssembly, NeuroidAssembly, walk_coords)

PINS_PATH = Path(__file__).parent / 'xarray_pins.json'


# ---------------------------------------------------------------- description, the same form on each xarray

def _plain(value):
    """A value as JSON text: floats as hex text (bit for bit), text without its dtype."""
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()] if value.ndim else _plain(value.item())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return float(value).hex()
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    return str(value)


def _dtype(values):
    values = np.asarray(values)
    return 'text or object' if values.dtype.kind in 'OUS' else str(values.dtype)


def _attrs(attrs):
    """Attribute values; an assembly in the form of ``describe``, a table as its class name."""
    return {str(key): (describe(value) if isinstance(value, xr.DataArray) else
                       type(value).__name__ if isinstance(value, pd.DataFrame) else _plain(value))
            for key, value in attrs.items()}


def describe(assembly, sort_levels=False):
    """
    The description of an assembly. With ``sort_levels``, the names of each index and the coordinates of each
    dimension are sorted: for a result whose level order comes from a ``set`` of names, which differs between
    processes.
    """
    if not isinstance(assembly, xr.DataArray):
        return {'value': _plain(assembly), 'class': type(assembly).__name__}
    order = sorted if sort_levels else list
    groups = {}
    for name, dims, values in walk_coords(assembly):
        groups.setdefault(','.join(map(str, dims)), []).append(
            [name, _dtype(values), _plain(np.asarray(values)), _plain(dict(assembly.coords[name].attrs))])
    return {
        'class': type(assembly).__name__,
        'dims': list(assembly.dims),
        'index_names': {dim: (order(assembly.indexes[dim].names) if dim in assembly.indexes else None)
                        for dim in assembly.dims},
        'coords': {dims: order(entries) for dims, entries in groups.items()},
        'data': _plain(np.asarray(assembly.values)),
        'data_dtype': str(assembly.dtype),
        'attrs': _attrs(assembly.attrs),
    }


# ---------------------------------------------------------------- inputs

def time_bins_assembly():
    """Three dimensions with a MultiIndex each; a scalar coordinate and an attribute."""
    return NeuroidAssembly(np.arange(24.).reshape(2, 3, 4) / 7, coords={
        'stimulus_id': ('presentation', ['s1', 's2']),
        'object_name': ('presentation', ['car', 'dog']),
        'neuroid_id': ('neuroid', ['n1', 'n2', 'n3']),
        'region': ('neuroid', ['IT', 'IT', 'IT']),
        'time_bin_start': ('time_bin', [0, 10, 20, 30]),
        'time_bin_end': ('time_bin', [10, 20, 30, 40]),
        'animal': 'pin'}, dims=['presentation', 'neuroid', 'time_bin'], attrs={'stimulus_set_identifier': 'pins'})


def presentation_neuroid(seed=0, subjects=('a', 'a', 'b', 'b'), stimuli=('s3', 's1', 's4', 's2', 's5')):
    values = np.random.RandomState(seed).standard_normal((len(stimuli), len(subjects)))
    return NeuroidAssembly(values, coords={
        'stimulus_id': ('presentation', list(stimuli)),
        'image_label': ('presentation', [f'l{index % 2}' for index in range(len(stimuli))]),
        'neuroid_id': ('neuroid', [f'n{index}' for index in range(len(subjects))]),
        'subject': ('neuroid', list(subjects)),
        'region': ('neuroid', ['IT'] * len(subjects))}, dims=['presentation', 'neuroid'])


def repetitions_assembly(repetition='repetition'):
    """Two repetitions of each of three stimuli; an attribute that the averages must keep."""
    values = np.random.RandomState(1).standard_normal((6, 4))
    return NeuroidAssembly(values, coords={
        'stimulus_id': ('presentation', ['a', 'a', 'b', 'b', 'c', 'c']),
        repetition: ('presentation', [0, 1, 0, 1, 0, 1]),
        'repetition_id': ('presentation', [0, 1, 0, 1, 0, 1]),
        'id': ('presentation', [0, 1, 2, 3, 4, 5]),
        'object_name': ('presentation', ['x', 'x', 'y', 'y', 'x', 'x']),
        'neuroid_id': ('neuroid', ['n1', 'n2', 'n3', 'n4']),
        'region': ('neuroid', ['IT', 'IT', 'IT', 'IT'])}, dims=['presentation', 'neuroid'],
        attrs={'stimulus_set_identifier': 'pins', 'stimulus_set': pd.DataFrame({'stimulus_id': ['a', 'b', 'c']})})


def behavior_trials():
    """Trials of a two-alternative task with three objects; each stimulus shows its object four times."""
    objects = ['car', 'dog', 'cat']
    rows = []
    for stimulus in range(6):
        truth = objects[stimulus % 3]
        for trial in range(4):
            distractor = [name for name in objects if name != truth][trial % 2]
            choice = truth if (stimulus + trial) % 3 else distractor
            rows.append((f'im{stimulus}', truth, truth, distractor, choice))
    stimulus_id, truth, sample_obj, dist_obj, choice = map(list, zip(*rows))
    return BehavioralAssembly(choice, coords={
        'stimulus_id': ('presentation', stimulus_id), 'truth': ('presentation', truth),
        'sample_obj': ('presentation', sample_obj), 'dist_obj': ('presentation', dist_obj)},
        dims=['presentation'])


# ---------------------------------------------------------------- cases

def _rebuilds():
    """B1, B5: the sites that build an assembly again from the coordinates of another."""
    from brainscore_vision.benchmark_helpers.neural_common import flatten_timebins_into_neuroids
    from brainscore_vision.metric_helpers.transformations import expand
    from brainscore_vision.model_helpers.brain_transformation.temporal import assembly_time_align
    expand_input = DataAssembly([[1., 2.], [3., 4.]], coords={
        'neuroid_source': ('neuroid_source', ['a', 'b']), 'neuroid_target': ('neuroid_target', ['c', 'd']),
        'region': 'IT'}, dims=['neuroid_source', 'neuroid_target'])
    return {
        'flatten_timebins_into_neuroids': lambda: flatten_timebins_into_neuroids(time_bins_assembly()),
        'assembly_time_align_portion': lambda: assembly_time_align(time_bins_assembly(), [(0, 20), (15, 40)]),
        'assembly_time_align_center': lambda: assembly_time_align(time_bins_assembly(), [(0, 20)], mode='center'),
        'expand': lambda: expand(expand_input, target_dims=['neuroid']),
    }


def _rdms():
    """B1, B8: the RDM of an assembly has the dimensions (presentation, presentation)."""
    from brainscore_vision.metrics.rdm.metric import RDM, RDMMetric, RDMSimilarity
    from brainscore_vision.metrics.rsa_ceiling.ceiling import RSACeiling
    first, second = presentation_neuroid(0), presentation_neuroid(1, stimuli=('s1', 's2', 's3', 's4', 's5'))
    return {
        'rdm': lambda: RDM()(first),
        'rdm_neuroid_first': lambda: RDM()(first.transpose('neuroid', 'presentation')),
        'rdm_similarity': lambda: RDMSimilarity()(RDM()(first), RDM()(second)),
        'rdm_sorted': lambda: RDMSimilarity().multishape_preserved_sort(RDM()(first)),
        'rdm_metric': lambda: RDMMetric()(first, second),
        'rsa_ceiling': lambda: RSACeiling()(presentation_neuroid(2, subjects=('a', 'a', 'b', 'b', 'c', 'c'))),
    }


def _bracci():
    """B3, B6, B8: centering by subject (concat), the RDM ceiling and the mean over voxels (groupby on a level)."""
    from brainscore_vision.benchmarks.bracci2019.benchmark import _Bracci2019RSA
    from brainscore_vision.metrics.rdm.metric import RDMMetric
    benchmark = object.__new__(_Bracci2019RSA)
    benchmark._metric = RDMMetric()
    values = np.random.RandomState(3).standard_normal((4, 6))
    roi = NeuroidAssembly(values, coords={
        'stimulus_id': ('presentation', ['s1', 's2', 's3', 's4']),
        'stimulus_name': ('presentation', ['a', 'b', 'c', 'd']),
        'exemplar_number': ('presentation', [1, 2, 1, 2]),
        'image_label': ('presentation', ['x', 'x', 'y', 'y']),
        'image_group': ('presentation', ['g', 'g', 'h', 'h']),
        'neuroid_id': ('neuroid', [f'n{index}' for index in range(6)]),
        'subject': ('neuroid', ['p', 'p', 'p', 'q', 'q', 'q']),
        'voxels': ('neuroid', [0, 1, 2, 0, 1, 2])}, dims=['presentation', 'neuroid'])
    return {
        'bracci_center_data_by_subject': lambda: benchmark._center_data_by_subject(roi),
        'bracci_human_ceiling': lambda: benchmark._get_human_ceiling(benchmark._center_data_by_subject(roi)),
        'bracci_average_voxels': lambda: benchmark._average_voxels_across_subjects(
            benchmark._center_data_by_subject(roi)),
    }


def _activations():
    """B2, B9: the stimulus set meta on activations, and the stack of the temporal activations."""
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    from brainscore_vision.model_helpers.activations import core
    from brainscore_vision.model_helpers.activations.temporal.core import extractor
    from brainscore_vision.model_helpers.activations.temporal.core.inferencer.base import Inferencer
    stimulus_set = StimulusSet({'stimulus_id': ['i1', 'i2'], 'object_name': ['car', 'dog'],
                                'image_path': ['/data/i1.png', '/data/i2.png']})
    stimulus_set.stimulus_paths = {'i1': '/data/i1.png', 'i2': '/data/i2.png'}
    activations = NeuroidAssembly(np.arange(6.).reshape(2, 3) / 3, coords={
        'stimulus_path': ('presentation', ['/data/i1.png', '/data/i2.png']),
        'microsaccade_shift_x_pixels': ('presentation', [0, 0]),
        'neuroid_num': ('neuroid', [0, 1, 2]), 'layer': ('neuroid', ['l1', 'l1', 'l1'])},
        dims=['presentation', 'neuroid'])
    temporal = NeuroidAssembly(np.arange(6.).reshape(2, 3) / 3, coords={
        'stimulus_path': ('stimulus_path', ['/data/i1.png', '/data/i2.png']),
        'neuroid_id': ('neuroid', ['n1', 'n2', 'n3'])}, dims=['stimulus_path', 'neuroid'])
    channels = NeuroidAssembly(np.arange(12.).reshape(2, 2, 3), coords={
        'stimulus_path': ('stimulus_path', ['p1', 'p2']), 'channel': ('channel', [0, 1]),
        'channel_x': ('channel_x', [0, 1, 2])}, dims=['stimulus_path', 'channel', 'channel_x'])
    return {
        'attach_stimulus_set_meta': lambda: core.attach_stimulus_set_meta(
            activations, stimulus_set, number_of_trials=1),
        'temporal_attach_stimulus_set_meta': lambda: extractor.attach_stimulus_set_meta(temporal, stimulus_set),
        'stack_neuroid': lambda: Inferencer._stack_neuroid(channels, ['channel', 'channel_x']),
    }


# Results whose level order comes from a set of names: compared with sorted names. The Cadena average is also sorted
# by stimulus, since its row order follows the level order.
SORTED_LEVELS = {'attach_stimulus_set_meta', 'cadena_average_repetition'}


def _averages():
    """B3, B7: the averages over repetitions, groupby on a level, and the attributes they keep."""
    from brainscore_vision.benchmark_helpers.neural_common import apply_keep_attrs, average_repetition
    from brainscore_vision.benchmarks.cadena2017.benchmark import AssemblyLoader
    from brainscore_vision.metrics.i1i2.metric import I2n, O2
    from brainscore_vision.metrics.internal_consistency.ceiling import _SplitHalvesConsistency

    class Correlation:
        def __call__(self, first, second):
            return Score(np.corrcoef(first.values.flatten(), second.values.flatten())[0, 1])

    wrapper = _SplitHalvesConsistency.SplitHalfWrapper(
        split_coord='repetition', consistency_metric=Correlation(), correction=lambda score, n: score)
    stimulus_set = pd.DataFrame({'stimulus_id': ['a', 'b', 'c']})
    nan_repetitions = repetitions_assembly(repetition='repetition_id')  # Cadena data names repetitions so
    nan_repetitions.attrs['stimulus_set'] = stimulus_set
    return {
        'average_repetition': lambda: average_repetition(repetitions_assembly()),
        'apply_keep_attrs_mean': lambda: apply_keep_attrs(repetitions_assembly(), lambda a: a.mean('neuroid')),
        'internal_consistency_average_repetitions': lambda: wrapper._average_repetitions(repetitions_assembly()),
        'cadena_average_repetition': lambda: AssemblyLoader().average_repetition(nan_repetitions).sortby('stimulus_id'),
        'o2_ceiling': lambda: O2().ceiling(behavior_trials()),
        'i2n_response_matrix': lambda: I2n().dprimes(
            I2n().build_response_matrix_from_responses(behavior_trials())),
        'o2_dprimes': lambda: O2().dprimes(O2().build_response_matrix_from_responses(behavior_trials())),
    }


def _temporal_models():
    """B1, B6, B9: a model without time bins answered over several time bins, and the time-resolved metrics."""
    from brainscore_vision.metric_helpers.temporal import PerTime, SpanTime
    from brainscore_vision.model_helpers.brain_transformation.temporal import TemporalAligned

    class LayerModel:
        region_layer_map, activations_model, start_task = {}, None, None

        def start_recording(self, target):
            pass

        def look_at(self, stimuli, number_of_trials=1):
            return presentation_neuroid(4)

    def aligned(time_bins):
        model = TemporalAligned(LayerModel())
        model.start_recording('IT', time_bins=time_bins)
        return model.look_at(None)

    def mean_score(assembly):
        return Score(float(assembly.mean()))

    return {
        'temporal_aligned_two_bins': lambda: aligned([(70, 170), (170, 270)]),
        'temporal_aligned_one_bin': lambda: aligned([(70, 170)]),
        'per_time': lambda: PerTime(mean_score)(time_bins_assembly()),
        'span_time': lambda: SpanTime(lambda assembly: assembly)(time_bins_assembly()),
    }


def _helpers():
    """B9: the stack in the metric helpers."""
    from brainscore_vision.metric_helpers.transformations import extract_coord
    from brainscore_vision.metric_helpers.xarray_utils import XarrayRegression

    class Regression:
        def fit(self, source, target):
            pass

        def predict(self, source):
            return np.asarray(source.values)[:, :1] * 2

    def predict_one_neuroid():
        source = presentation_neuroid(5)
        target = source.isel(neuroid=[0])
        # one neuroid coordinate: a MultiIndex of one level, as a stack gives it
        target = NeuroidAssembly(NeuroidAssembly(target.values, coords={
            'stimulus_id': ('presentation', target['stimulus_id'].values),
            'image_label': ('presentation', target['image_label'].values),
            'neuroid_id': ('neuroid_id', ['t1'])}, dims=['presentation', 'neuroid_id']).stack(neuroid=['neuroid_id']))
        regression = XarrayRegression(Regression())
        regression.fit(source, target)
        return regression.predict(source)

    return {
        'xarray_regression_one_neuroid': predict_one_neuroid,
        'extract_coord': lambda: extract_coord(presentation_neuroid(0), 'stimulus_id')[0],
        'extract_coord_unique': lambda: extract_coord(repetitions_assembly(), 'stimulus_id', unique=True)[0],
    }


def _cartesian_product():
    """B4: a selection by a divider coordinate (multisel) and the merge of the divided scores."""
    from brainscore_vision.metric_helpers.transformations import CartesianProduct

    def metric(assembly):
        result = Score([float(assembly.values.sum())], coords={'aggregation': ['center']}, dims=['aggregation'])
        result.attrs[Score.RAW_VALUES_KEY] = Score(assembly.values.sum(axis=0), coords={
            'neuroid_id': ('neuroid', assembly['neuroid_id'].values)}, dims=['neuroid'])
        return result

    assembly = presentation_neuroid(6, subjects=('a', 'a', 'b', 'b'))
    return {
        'cartesian_product_subject': lambda: CartesianProduct(dividers=['subject'])(assembly, apply=metric),
        'cartesian_product_neuroid': lambda: CartesianProduct(dividers=['neuroid_id'])(
            assembly, apply=lambda a: Score([float(a.values.sum())], coords={'aggregation': ['center']},
                                            dims=['aggregation'])),
    }


def _benchmark_loaders():
    """B4, B9: the loaders that select a region by a plain sel and stack the neuroids again."""
    from brainscore_vision.benchmarks.freemanziemba2013.benchmarks import benchmark as freeman
    from brainscore_vision.benchmarks.laion_fmri import benchmark as laion

    def freeman_load(monkeypatch):
        bins = range(50, 200)
        values = np.arange(4 * 4 * len(bins), dtype=float).reshape(4, 4, len(bins)) % 17 / 5
        data = NeuroidAssembly(values, coords={
            'stimulus_id': ('presentation', ['a', 'a', 'b', 'b']),
            'repetition': ('presentation', [0, 1, 0, 1]),
            'texture_type': ('presentation', ['noise', 'noise', 'texture', 'texture']),
            'neuroid_id': ('neuroid', ['n1', 'n2', 'n3', 'n4']),
            'region': ('neuroid', ['V1', 'V1', 'V2', 'V2']),
            'time_bin_start': ('time_bin', list(bins)),
            'time_bin_end': ('time_bin', [t + 1 for t in bins])}, dims=['presentation', 'neuroid', 'time_bin'],
            attrs={'stimulus_set_identifier': 'pins'})
        monkeypatch.setattr(freeman, 'load_dataset', lambda identifier: data)
        return freeman.load_assembly.__wrapped__(average_repetitions=True, region='V1')

    def laion_data():
        values = np.arange(24, dtype=float).reshape(4, 6) / 3
        return NeuroidAssembly(values, coords={
            'stimulus_id': ('presentation', ['s1', 's2', 's3', 's4']),
            'repetition': ('presentation', [0, 0, 0, 0]),
            'neuroid_id': ('neuroid', [f'v{index}' for index in range(6)]),
            'region': ('neuroid', ['V4', 'V4', 'IT', 'IT', 'IT', 'V1']),
            'nc_12rep': ('neuroid', [50., 10., 60., 70., 80., 90.])}, dims=['presentation', 'neuroid'])

    def laion_load(monkeypatch, region):
        monkeypatch.setattr(laion, 'load_dataset', lambda identifier: laion_data())
        monkeypatch.setattr(laion, '_split_mask_for_subject', lambda trials, split, pool: (
            np.array([True, False, True, True]), np.array([False, True, False, False])))
        return laion._load_one_subject('sub-01', region, 'tau', 'train', 'Zerbe2026_fmri', 20., 'nc_12rep')

    return {
        'freeman_load_assembly': freeman_load,
        'laion_region_sel': lambda monkeypatch: laion_load(monkeypatch, 'IT'),
        'laion_region_alias': lambda monkeypatch: laion_load(monkeypatch, 'IT_full'),
    }


CASES = [_rebuilds, _rdms, _bracci, _activations, _averages, _temporal_models, _helpers, _cartesian_product]
MONKEYPATCH_CASES = [_benchmark_loaders]


def _run(operation, monkeypatch=None):
    return operation(monkeypatch) if monkeypatch is not None else operation()


def all_descriptions(monkeypatch_factory):
    """Each case with its description; the cases of ``MONKEYPATCH_CASES`` get a fresh monkeypatch each."""
    descriptions = {}
    for group in CASES:
        for name, operation in group().items():
            descriptions[name] = describe(operation(), sort_levels=name in SORTED_LEVELS)
    for group in MONKEYPATCH_CASES:
        for name, operation in group().items():
            with monkeypatch_factory() as monkeypatch:
                descriptions[name] = describe(operation(monkeypatch))
    return descriptions


# ---------------------------------------------------------------- tests

@pytest.fixture(scope='module')
def pins():
    return json.loads(PINS_PATH.read_text())


def _case_names(groups):
    return sorted(name for group in groups for name in group())


def _reductions_keep_attrs():
    return bool(xr.DataArray([1.], attrs={'pin': 1}).mean().attrs)


# Owner decision 2026-12-20: a reduction outside Score takes the attribute default of the installed xarray. Later
# xarray keeps the attributes after a reduction; these cases may then hold the attributes of their input.
LATER_KEPT_ATTRS = {'internal_consistency_average_repetitions': {'stimulus_set', 'stimulus_set_identifier'}}


def _without_kept_attrs(description, name):
    if name not in LATER_KEPT_ATTRS or not _reductions_keep_attrs():
        return description
    assert set(description['attrs']) <= LATER_KEPT_ATTRS[name]
    return {**description, 'attrs': {}}


# A squeeze of a dimension with a MultiIndex keeps each level as a scalar coordinate on later xarray, beside the scalar
# dimension coordinate with the tuple of the level values that xarray 2022.3.0 gives. No caller depends on their
# absence. On later xarray these cases may hold exactly these extra coordinates, with the values of the tuple.
LATER_EXTRA_SCALARS = {'freeman_load_assembly': ('time_bin', ['time_bin_start', 'time_bin_end']),
                       'temporal_aligned_one_bin': ('time_bin', ['time_bin_start', 'time_bin_end'])}


def _without_extra_scalars(description, name):
    if name not in LATER_EXTRA_SCALARS:
        return description
    dim, levels = LATER_EXTRA_SCALARS[name]
    scalars = {entry[0]: entry for entry in description['coords'].get('', [])}
    if not any(level in scalars for level in levels):
        return description
    assert sorted(level for level in levels if level in scalars) == sorted(levels), f'{name}: {sorted(scalars)}'
    assert [scalars[level][2] for level in levels] == scalars[dim][2], f'{name}: levels differ from {dim}'
    rest = [entry for entry in description['coords'][''] if entry[0] not in levels]
    return {**description, 'coords': {**description['coords'], '': rest}}


# Later xarray gives the text values of a level with a unicode dtype, not object. extract_coord builds its data from
# these values; its caller (Split.build_splits) uses their length and the values themselves, which stay equal.
LATER_TEXT_DATA = {'extract_coord', 'extract_coord_unique'}


def _with_object_text_data(description, name):
    if name not in LATER_TEXT_DATA or not description['data_dtype'].startswith('<U'):
        return description
    assert all(isinstance(value, str) for value in description['data']), f'{name}: data is not text'
    return {**description, 'data_dtype': 'object'}


@pytest.mark.parametrize('name', _case_names(CASES))
def test_operation(pins, name):
    operation = {key: value for group in CASES for key, value in group().items()}[name]
    description = describe(operation(), sort_levels=name in SORTED_LEVELS)
    description = _without_extra_scalars(_without_kept_attrs(description, name), name)
    description = _with_object_text_data(description, name)
    assert description == pins['operations'][name]


@pytest.mark.parametrize('name', _case_names(MONKEYPATCH_CASES))
def test_loader(pins, monkeypatch, name):
    operation = {key: value for group in MONKEYPATCH_CASES for key, value in group().items()}[name]
    assert _without_extra_scalars(describe(operation(monkeypatch)), name) == pins['operations'][name]


def test_text_data_is_checked():
    """The check of the text data accepts a unicode dtype only for text values."""
    pin = {'data': ['a', 'b'], 'data_dtype': 'object'}
    assert _with_object_text_data({**pin, 'data_dtype': '<U1'}, 'extract_coord') == pin
    with pytest.raises(AssertionError):
        _with_object_text_data({'data': ['a', 1], 'data_dtype': '<U1'}, 'extract_coord')
    assert _with_object_text_data({**pin, 'data_dtype': '<U1'}, 'rdm') != pin


def test_extra_scalars_are_checked():
    """The check of the extra scalar coordinates accepts the levels of the tuple only, with its values."""
    pin = {'coords': {'': [['time_bin', 'text or object', [70, 170], '{}']]}}
    later = {'coords': {'': pin['coords'][''] + [['time_bin_start', 'int64', 70, '{}'],
                                                 ['time_bin_end', 'int64', 170, '{}']]}}
    assert _without_extra_scalars(later, 'temporal_aligned_one_bin') == pin
    wrong = {'coords': {'': pin['coords'][''] + [['time_bin_start', 'int64', 71, '{}'],
                                                 ['time_bin_end', 'int64', 170, '{}']]}}
    with pytest.raises(AssertionError):
        _without_extra_scalars(wrong, 'temporal_aligned_one_bin')


def test_no_pin_without_case(pins):
    assert sorted(pins['operations']) == _case_names(CASES + MONKEYPATCH_CASES)


# The modules that take the later form where levels_are_coordinates is true, and the cases that reach them.
LATER_FORM_MODULES = ['brainscore_vision.benchmark_helpers.neural_common', 'brainscore_vision.metrics.rdm.metric',
                      'brainscore_vision.model_helpers.brain_transformation.temporal',
                      'brainscore_vision.metric_helpers.temporal']
LATER_FORM_CASES = ['flatten_timebins_into_neuroids', 'assembly_time_align_portion', 'assembly_time_align_center',
                    'rdm', 'rdm_neuroid_first', 'rdm_similarity', 'rdm_metric', 'rsa_ceiling',
                    'bracci_human_ceiling', 'span_time']


@pytest.mark.parametrize('name', LATER_FORM_CASES)
def test_later_form_gives_the_pins(pins, monkeypatch, name):
    """The later form of each repaired site, run on the installed xarray, gives the frozen result."""
    import importlib
    for module in LATER_FORM_MODULES:
        monkeypatch.setattr(importlib.import_module(module), 'levels_are_coordinates', lambda assembly: True)
    operation = {key: value for group in CASES for key, value in group().items()}[name]
    assert describe(operation()) == pins['operations'][name]


def test_rdm_similarity_calls_an_overridden_sort():
    """On xarray 2022.3.0 the comparison sorts each RDM with `multishape_preserved_sort`, as before: a subclass that
    overrides it changes the result."""
    from brainscore_vision.metrics.rdm.metric import RDM, RDMSimilarity
    from brainscore_vision.utils._xarray_forms import levels_are_coordinates
    rdm = RDM()(presentation_neuroid())
    if levels_are_coordinates(rdm):
        pytest.skip('later xarray compares two RDMs on their plain values')

    class Reversing(RDMSimilarity):
        def multishape_preserved_sort(self, assembly):
            result = super().multishape_preserved_sort(assembly)
            return -result if assembly.attrs.get('reverse') else result

    flagged = rdm.copy()
    flagged.attrs['reverse'] = True
    assert RDMSimilarity()(rdm, flagged) == pytest.approx(1)
    assert Reversing()(rdm, flagged) == -0.9999999999999999


def test_levels_are_coordinates_needs_a_multi_index():
    from brainscore_vision.utils._xarray_forms import levels_are_coordinates
    assert not levels_are_coordinates(DataAssembly([1, 2], coords={'x': [0, 1]}, dims=['x']))


# The arguments that the concat sites of a score path write out: the defaults of xarray 2022.3.0, which later xarray
# changes. On xarray 2022.3.0 they are the defaults of the installed xarray.
CONCAT_ARGUMENTS = {'coords': 'different', 'compat': 'equals', 'join': 'outer'}


@pytest.mark.skipif(xr.__version__ != '2022.3.0', reason='the defaults of xarray 2022.3.0 are pinned')
def test_concat_arguments_are_the_defaults_of_2022_3():
    parameters = inspect.signature(xr.concat).parameters
    assert {name: parameters[name].default for name in CONCAT_ARGUMENTS} == CONCAT_ARGUMENTS


if __name__ == '__main__' and sys.argv[1:] == ['--write']:
    from _pytest.monkeypatch import MonkeyPatch
    frozen = {
        'versions': {'xarray': xr.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
        'operations': all_descriptions(MonkeyPatch.context),
    }
    PINS_PATH.write_text(json.dumps(frozen, indent=1, sort_keys=True) + '\n')
