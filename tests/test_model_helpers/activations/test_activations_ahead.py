"""The picture loop prepares the batches ahead only for a marked preprocessing, and gives the values of the present
loop bit for bit."""
import dataclasses
import functools
import hashlib
import inspect
import itertools
import json
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brainscore_vision.model_helpers.activations import core
from brainscore_vision.model_helpers.activations.core import ActivationsExtractorHelper
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

PICTURES, BATCH = 11, 4     # the last batch is padded


class BatchError(Exception):
    pass


def mark(function):
    function.__brainscore_rowwise__ = function
    return function


@pytest.fixture
def paths(tmp_path):
    draw = np.random.default_rng(0)
    made = []
    for index in range(PICTURES):
        path = tmp_path / f'picture-{index}.png'
        Image.fromarray(draw.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(path)
        made.append(str(path))
    return made


class Preprocessing:
    """Pictures to float32 arrays; keeps the thread of each call."""

    def __init__(self, fail_at=None):
        self.threads, self.fail_at = [], fail_at

    def __call__(self, batch):
        self.threads.append(threading.get_ident())
        if self.fail_at is not None and self.fail_at in batch:
            raise BatchError(f'cannot read {self.fail_at}')
        pictures = [np.asarray(Image.open(path), dtype=np.float32).transpose(2, 0, 1) / 255 for path in batch]
        return np.stack(pictures)

    def function(self, marked):
        def preprocessing(batch):
            return self(batch)
        return mark(preprocessing) if marked else preprocessing

    def off_main_thread(self):
        return sum(thread != threading.main_thread().ident for thread in self.threads)


def load(batch):
    return np.stack([np.asarray(Image.open(path), dtype=np.float32).transpose(2, 0, 1) / 255 for path in batch])


def load_marked(batch):
    return load(batch)


WEIGHTS = np.random.default_rng(1).standard_normal((3 * 8 * 8, 40)).astype(np.float32)


def network(inputs, layers, calls=None):
    if calls is not None:
        calls.append(len(inputs))
    flat = np.asarray(inputs, dtype=np.float32).reshape(len(inputs), -1)
    every = OrderedDict([('features', np.maximum(flat @ WEIGHTS, 0)), ('mean', flat.mean(1, keepdims=True))])
    return OrderedDict((layer, every[layer]) for layer in layers)


def helper(preprocessing, calls=None):
    return ActivationsExtractorHelper(get_activations=functools.partial(network, calls=calls),
                                      preprocessing=preprocessing, batch_size=BATCH)


def run(extractor, paths, require_variance=False):
    return extractor._get_activations_batched(paths, layers=['features', 'mean'], batch_size=BATCH,
                                              require_variance=require_variance)


def assert_same_bits(first, second):
    assert list(first) == list(second)
    for layer in first:
        assert first[layer].dtype == second[layer].dtype and first[layer].shape == second[layer].shape
        assert first[layer].tobytes() == second[layer].tobytes()


def test_the_class_text_is_unchanged():
    frozen = json.loads((Path(__file__).parent / 'class_source_sha256.json').read_text())
    for cls in (ActivationsExtractorHelper, PytorchWrapper):
        assert hashlib.sha256(inspect.getsource(cls).encode()).hexdigest() == frozen[cls.__name__]


def test_marked_and_unmarked_give_equal_bits(paths):
    plain, ahead = Preprocessing(), Preprocessing()
    expected = run(helper(plain.function(marked=False)), paths)
    actual = run(helper(ahead.function(marked=True)), paths)
    assert_same_bits(expected, actual)
    assert plain.off_main_thread() == 0
    # batch 1 in this thread and in a worker, then batches 2 and 3 in workers
    assert len(ahead.threads) == 4 and ahead.off_main_thread() == 3


def test_marked_and_unmarked_give_equal_bits_through_pytorch(paths):
    import torch
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 16), torch.nn.ReLU())
    values = {}
    for marked in (False, True):
        wrapper = PytorchWrapper(model, Preprocessing().function(marked), identifier=False, batch_size=BATCH,
                                 device='cpu')
        values[marked] = wrapper(paths, layers=['1', '2'])
    assert values[False].values.tobytes() == values[True].values.tobytes()
    assert (values[False]['stimulus_path'].values == values[True]['stimulus_path'].values).all()


def test_no_mark_runs_the_present_loop(paths):
    preprocessing = Preprocessing()
    unmarked = preprocessing.function(marked=False)
    assert_same_bits(run(helper(unmarked), paths), core._present_activations_batched(
        helper(unmarked), paths, ['features', 'mean'], BATCH, False))
    assert preprocessing.off_main_thread() == 0


@pytest.mark.parametrize('lose', ['partial', 'wrapper', 'lambda'])
def test_a_lost_mark_runs_the_present_loop(paths, lose):
    preprocessing = Preprocessing()
    marked = preprocessing.function(marked=True)
    lost = {'partial': functools.partial(marked),
            'wrapper': functools.wraps(marked)(lambda batch: marked(batch)),
            'lambda': lambda batch: marked(batch)}[lose]
    assert_same_bits(run(helper(lost), paths), run(helper(Preprocessing().function(marked=False)), paths))
    assert preprocessing.off_main_thread() == 0


def test_a_stop_iteration_of_the_preprocessing_is_a_runtime_error(paths):
    calls = []

    @mark
    def preprocessing(batch):
        raise StopIteration('probe')
    with pytest.raises(RuntimeError, match='StopIteration') as raised:
        run(helper(preprocessing, calls=calls), paths)
    assert isinstance(raised.value.__cause__, StopIteration)
    assert calls == []


def test_a_worker_error_is_raised_at_its_batch_with_its_type(paths):
    calls = []
    preprocessing = Preprocessing(fail_at=paths[9])      # batch 3
    with pytest.raises(BatchError, match='cannot read'):
        run(helper(preprocessing.function(marked=True), calls=calls), paths)
    assert calls == [BATCH, BATCH]          # batches 1 and 2 ran before the error


def test_require_variance_and_trials_run_the_present_loop(paths):
    preprocessing = Preprocessing()
    extractor = helper(preprocessing.function(marked=True))
    extractor.set_visual_degrees(8)
    run(extractor, paths, require_variance=True)
    extractor._microsaccade_helper.number_of_trials = 2
    run(extractor, paths)
    assert preprocessing.threads and preprocessing.off_main_thread() == 0


def test_a_false_mark_raises_and_runs_nothing_more(paths):
    count, threads, calls = itertools.count(1), [], []

    @mark
    def preprocessing(batch):           # hidden state: each call adds its count
        threads.append(threading.get_ident())
        return Preprocessing()(batch) + next(count)
    with pytest.raises(core.RowwiseMarkError, match="preprocessing.*Remove the mark"):
        run(helper(preprocessing, calls=calls), paths)
    assert len(threads) == 2            # the check only
    assert calls == []                  # the network did not run


def test_a_hook_that_calls_its_extractor_again(paths, monkeypatch):
    """The form of the PCA of BLIP-2: the hook fits on its first batch, by a call of the same extractor."""
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    fits = []

    def corpus(num_images):
        fits.append(num_images)
        return paths[:6]
    monkeypatch.setattr(vision_pca, '_get_imagenet_val', corpus)
    values, hooks_on = {}, {}
    # functions without state: the hook hashes the preprocessing at each batch, and a change of state means a new fit
    for marked in (False, True):
        extractor = helper(mark(load_marked) if marked else load)
        layer_pca = vision_pca.LayerPCA(extractor, n_components=3)
        layer_pca.handle = extractor.register_batch_activations_hook(layer_pca)
        values[marked] = run(extractor, paths)
        hooks_on[marked] = any(hook is layer_pca for hook in extractor._batch_activations_hooks.values())
    assert fits == [3, 3]                   # one fit for each extractor
    assert hooks_on == {False: True, True: True}
    assert values[True]['features'].shape == (PICTURES, 3)
    assert_same_bits(values[False], values[True])


def nested_pca(preprocessing, monkeypatch):
    """The case of the review: batch size 2, an identity network of width 5, ``LayerPCA`` with 3 components, outer
    pictures a and b, corpus c, d and e."""
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    monkeypatch.setattr(vision_pca, '_get_imagenet_val', lambda num_images: ['c', 'd', 'e'])
    calls = []

    def identity(inputs, layers):
        calls.append(len(inputs))
        return OrderedDict((layer, np.asarray(inputs, dtype=np.float64)) for layer in layers)
    extractor = ActivationsExtractorHelper(get_activations=identity, preprocessing=preprocessing, batch_size=2)
    layer_pca = vision_pca.LayerPCA(extractor, n_components=3)
    layer_pca.handle = extractor.register_batch_activations_hook(layer_pca)

    def hook_on():
        return any(hook is layer_pca for hook in extractor._batch_activations_hooks.values())
    return extractor, hook_on, calls


def by_row(batch):
    return np.array([[ord(path) * (column + 1) % 7 for column in range(5)] for path in batch], dtype=np.float64)


def test_a_nested_call_after_a_passed_probe_raises_no_mark_error(monkeypatch):
    @mark
    def false_in_a_worker(batch):          # differs only in a worker, on a corpus batch
        on_worker = threading.get_ident() != threading.main_thread().ident
        return np.full((len(batch), 5), 1. if on_worker and batch[0] == 'c' else 0.)
    extractor, hook_on, _ = nested_pca(false_in_a_worker, monkeypatch)
    values = extractor._get_activations_batched(['a', 'b'], layers=['layer'], batch_size=2, require_variance=False)
    assert hook_on()
    assert values['layer'].shape == (2, 3)


def test_a_nested_row_by_row_function_gives_the_values_without_the_mark(monkeypatch):
    values = {}
    for marked in (False, True):
        function = mark(lambda batch: by_row(batch)) if marked else (lambda batch: by_row(batch))
        extractor, hook_on, _ = nested_pca(function, monkeypatch)
        values[marked] = extractor._get_activations_batched(['a', 'b'], layers=['layer'], batch_size=2,
                                                            require_variance=False)
        assert hook_on()
    assert_same_bits(values[False], values[True])


def test_a_direct_false_mark_raises_before_any_network_call(monkeypatch):
    count = itertools.count(1)

    @mark
    def with_state(batch):
        return by_row(batch) + next(count)
    extractor, hook_on, calls = nested_pca(with_state, monkeypatch)
    with pytest.raises(core.RowwiseMarkError):
        extractor._get_activations_batched(['a', 'b'], layers=['layer'], batch_size=2, require_variance=False)
    assert calls == [] and hook_on()


def on_worker():
    return threading.get_ident() != threading.main_thread().ident


def codes(batch):
    return np.array([[float(ord(path))] for path in batch])


def identity_extractor(preprocessing):
    def identity(inputs, layers):
        return OrderedDict((layer, np.asarray(inputs, dtype=np.float64)) for layer in layers)
    return ActivationsExtractorHelper(get_activations=identity, preprocessing=preprocessing, batch_size=2)


def extract(extractor, paths):
    return extractor._get_activations_batched(paths, layers=['layer'], batch_size=2, require_variance=False)


@dataclasses.dataclass(unsafe_hash=True)
class EqualWithOtherShift:
    """Equal and of equal hash for any ``shift``; ``shift`` is added only in a worker."""
    shift: int = dataclasses.field(compare=False)

    def __call__(self, batch):
        return codes(batch) + self.shift * on_worker()


def test_an_equal_but_distinct_callable_is_probed():
    first, second = mark(EqualWithOtherShift(0)), mark(EqualWithOtherShift(1))
    assert first == second and hash(first) == hash(second)
    extract(identity_extractor(first), ['a', 'b'])
    with pytest.raises(core.RowwiseMarkError):
        extract(identity_extractor(second), ['x', 'y'])


@dataclasses.dataclass(unsafe_hash=True)
class WithArray:
    bias: np.ndarray = dataclasses.field(hash=False)

    def __call__(self, batch):
        return codes(batch) + self.bias


def test_the_lookup_calls_no_equality_of_the_callable():
    extract(identity_extractor(mark(WithArray(np.array([[1.], [2.]])))), ['a', 'b'])
    second = WithArray(np.array([[3.], [4.]]))
    expected = extract(identity_extractor(second), ['a', 'b'])
    assert_same_bits(extract(identity_extractor(mark(second)), ['a', 'b']), expected)


@dataclasses.dataclass
class NotHashable:
    """A plain dataclass: not hashable. With ``corpus_shift``, a worker adds it on a batch that starts with c."""
    corpus_shift: float = 0.
    main_calls: int = 0

    def __call__(self, batch):
        if not on_worker():
            self.main_calls += 1
        return codes(batch) + (self.corpus_shift if on_worker() and batch[0] == 'c' else 0.)


def with_self_disabling_hook(extractor):
    """A hook that turns itself off, calls its extractor on c and d one time, and turns itself on again."""
    state = {'nested': None}

    def hook(batch_activations):
        if state['nested'] is None:
            state['handle'].disable()
            state['nested'] = extract(extractor, ['c', 'd'])['layer']
            state['handle'].enable()
        return OrderedDict((layer, values + state['nested'].sum()) for layer, values in batch_activations.items())
    state['handle'] = extractor.register_batch_activations_hook(hook)
    return lambda: any(registered is hook for registered in extractor._batch_activations_hooks.values())


@pytest.mark.parametrize('corpus_shift', [0., 1.])
def test_a_not_hashable_callable_is_not_probed_again_in_a_hook(corpus_shift):
    preprocessing = NotHashable(corpus_shift)
    with pytest.raises(TypeError):
        hash(preprocessing)
    extractor = identity_extractor(mark(preprocessing))
    hook_on = with_self_disabling_hook(extractor)
    values = extract(extractor, ['a', 'b'])
    assert hook_on() and preprocessing.main_calls == 1      # the probe of the outer call only
    if corpus_shift == 0.:
        plain = identity_extractor(NotHashable())
        with_self_disabling_hook(plain)
        assert_same_bits(values, extract(plain, ['a', 'b']))


class Slotted:
    __slots__ = ('__brainscore_rowwise__', 'threads')

    def __call__(self, batch):
        self.threads.append(on_worker())
        return codes(batch)


def test_a_callable_without_weak_reference_takes_the_present_loop():
    preprocessing = Slotted()
    preprocessing.threads = []
    preprocessing.__brainscore_rowwise__ = preprocessing
    paths = ['a', 'b', 'c', 'd', 'e']
    values = extract(identity_extractor(preprocessing), paths)
    assert preprocessing.threads and not any(preprocessing.threads)
    assert_same_bits(values, extract(identity_extractor(codes), paths))
