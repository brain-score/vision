"""The stored benchmark ceiling is keyed on identifier, version and child scope.

These tests run the real on-disk ``@store`` of ``BenchmarkBase._ceiling`` in a
new temporary directory, on synthetic stub benchmarks only.
"""
from collections import Counter

import numpy as np
import pytest
from result_caching import _DiskStorage

from brainscore_core.metrics import Score
from brainscore_vision.benchmarks import BenchmarkBase
from brainscore_vision.benchmark_helpers.multi_subject import (
    KFoldNeuralBenchmark,
    MultiSubjectNeuralBenchmark,
)

IDENTIFIER = "Synthetic.IT-ceiling-cache"


def _ceiling_storage() -> _DiskStorage:
    for cell in BenchmarkBase._ceiling.__closure__:
        if isinstance(cell.cell_contents, _DiskStorage):
            return cell.cell_contents
    raise AssertionError("no disk storage behind BenchmarkBase._ceiling")


@pytest.fixture
def ceiling_cache(tmp_path, monkeypatch):
    """Point the ceiling store at a new directory and make sure it is on."""
    for var in ("RESULTCACHING_DISABLE", "RESULTCACHING_CACHEDONLY", "RESULTCACHING_S3_BUCKET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RESULTCACHING_HOME", str(tmp_path))
    # the storage directory is read once, when the decorator is built
    monkeypatch.setattr(_ceiling_storage(), "_storage_directory", str(tmp_path))
    return tmp_path


class _Stub(BenchmarkBase):
    """A benchmark with a fixed ceiling that counts each ceiling computation."""

    def __init__(self, identifier, value, calls: Counter, key, version=1):
        def ceiling_func():
            calls[key] += 1
            return Score(value)

        super().__init__(identifier=identifier, ceiling_func=ceiling_func, version=version,
                         parent="IT")
        self.region = "IT"
        self.timebins = [(70, 170)]
        self._value = value

    def __call__(self, candidate):
        score = Score(self._value / 2)
        score.attrs["raw"] = Score(self._value / 4)
        return score


def _values(da):
    return [round(float(v), 6) for v in np.asarray(da.values)]


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_version_is_part_of_the_key(ceiling_cache, order):
    ceilings = {1: 0.3, 2: 0.7}
    calls = Counter()
    for version in order:
        bench = _Stub(IDENTIFIER, ceilings[version], calls, key=version, version=version)
        assert float(bench.ceiling) == pytest.approx(ceilings[version])
    for version in order:  # new objects: the stored value, no new computation
        bench = _Stub(IDENTIFIER, ceilings[version], calls, key=version, version=version)
        assert float(bench.ceiling) == pytest.approx(ceilings[version])
    assert calls == Counter({1: 1, 2: 1})


SUBJECT_CEILINGS = {"sub-a": 0.2, "sub-b": 0.5, "sub-c": 0.8}


def _multi_subject(calls, identifier=IDENTIFIER, ceilings=SUBJECT_CEILINGS, key_prefix=()):
    return MultiSubjectNeuralBenchmark(
        identifier=identifier, subjects=list(ceilings),
        per_subject_factory=lambda sub: _Stub(identifier, ceilings[sub], calls,
                                              key=key_prefix + (sub,)),
    )


@pytest.mark.parametrize("wrapper_first", [True, False])
def test_multi_subject_children_and_wrapper_keep_own_ceilings(ceiling_cache, wrapper_first):
    calls = Counter()
    expected = list(SUBJECT_CEILINGS.values())
    bench = _multi_subject(calls)
    if wrapper_first:
        ceiling = bench.ceiling
        call_ceiling = bench(candidate=None).attrs["ceiling"]
    else:
        call_ceiling = bench(candidate=None).attrs["ceiling"]
        ceiling = bench.ceiling
    for result in (ceiling, call_ceiling):
        assert _values(result.attrs["raw_subjects"]) == expected
        assert float(result) == pytest.approx(np.mean(expected))
    # a second wrapper reads the stored values
    again = _multi_subject(calls)
    assert float(again.ceiling) == pytest.approx(np.mean(expected))
    assert _values(again(candidate=None).attrs["ceiling"].attrs["raw_subjects"]) == expected
    assert calls == Counter({(sub,): 1 for sub in SUBJECT_CEILINGS})


FOLD_CEILINGS = [0.25, 0.45, 0.65]


@pytest.mark.parametrize("wrapper_first", [True, False])
def test_kfold_children_and_wrapper_keep_own_ceilings(ceiling_cache, wrapper_first):
    calls = Counter()
    bench = KFoldNeuralBenchmark(
        identifier=IDENTIFIER, n_folds=len(FOLD_CEILINGS),
        fold_factory=lambda k: _Stub(IDENTIFIER, FOLD_CEILINGS[k], calls, key=k),
    )
    if wrapper_first:
        ceiling = bench.ceiling
        call_ceiling = bench(candidate=None).attrs["ceiling"]
    else:
        call_ceiling = bench(candidate=None).attrs["ceiling"]
        ceiling = bench.ceiling
    for result in (ceiling, call_ceiling):
        assert _values(result.attrs["raw_folds"]) == FOLD_CEILINGS
        assert float(result) == pytest.approx(np.mean(FOLD_CEILINGS))
    assert calls == Counter({k: 1 for k in range(len(FOLD_CEILINGS))})


@pytest.mark.parametrize("wrapper_first", [True, False])
def test_nested_folds_of_subjects_keep_own_ceilings(ceiling_cache, wrapper_first):
    """One identifier for the outer wrapper, the fold wrappers and the subjects."""
    calls = Counter()
    per_fold = [
        {sub: round(0.1 * (k + 1) + value / 10, 6) for sub, value in SUBJECT_CEILINGS.items()}
        for k in range(2)
    ]
    bench = KFoldNeuralBenchmark(
        identifier=IDENTIFIER, n_folds=len(per_fold),
        fold_factory=lambda k: _multi_subject(calls, ceilings=per_fold[k], key_prefix=(k,)),
    )
    fold_means = [np.mean(list(ceilings.values())) for ceilings in per_fold]
    if wrapper_first:
        ceiling = bench.ceiling
        call_ceiling = bench(candidate=None).attrs["ceiling"]
    else:
        call_ceiling = bench(candidate=None).attrs["ceiling"]
        ceiling = bench.ceiling
    for result in (ceiling, call_ceiling):
        assert _values(result.attrs["raw_folds"]) == [round(m, 6) for m in fold_means]
        assert float(result) == pytest.approx(np.mean(fold_means))
    assert calls == Counter({(k, sub): 1 for k in range(len(per_fold)) for sub in SUBJECT_CEILINGS})


def test_default_scope_keeps_one_entry_per_identifier_and_version(ceiling_cache):
    calls = Counter()
    first = _Stub(IDENTIFIER, 0.4, calls, key="first")
    second = _Stub(IDENTIFIER, 0.9, calls, key="second")
    assert not getattr(first, "_ceiling_scope", None)
    assert float(first.ceiling) == pytest.approx(0.4)
    assert float(second.ceiling) == pytest.approx(0.4)  # stored value, not recomputed
    assert calls == Counter({"first": 1})


@pytest.mark.parametrize("versions", [("a/b", "a_b"), (1, "1"), (None, "None")])
@pytest.mark.parametrize("reverse", [False, True])
def test_versions_that_print_alike_keep_own_ceilings(ceiling_cache, versions, reverse):
    calls = Counter()
    pairs = list(zip(versions, (0.3, 0.7)))
    if reverse:
        pairs.reverse()
    for key, (version, value) in enumerate(pairs):
        bench = _Stub(IDENTIFIER, value, calls, key=key, version=version)
        assert float(bench.ceiling) == pytest.approx(value)
    assert calls == Counter({0: 1, 1: 1})


def test_long_version_is_stored(ceiling_cache):
    calls = Counter()
    version = "x" * 300
    assert float(_Stub(IDENTIFIER, 0.6, calls, key=0, version=version).ceiling) == pytest.approx(0.6)
    assert float(_Stub(IDENTIFIER, 0.6, calls, key=0, version=version).ceiling) == pytest.approx(0.6)
    assert calls == Counter({0: 1})


@pytest.mark.parametrize("subjects", [("a/b", "a_b"), ("a_b", "a/b")])
def test_subject_ids_that_print_alike_keep_own_ceilings(ceiling_cache, subjects):
    calls = Counter()
    ceilings = dict(zip(subjects, (0.5, 0.9)))
    bench = _multi_subject(calls, ceilings=ceilings)
    ceiling = bench.ceiling
    assert _values(ceiling.attrs["raw_subjects"]) == [0.5, 0.9]
    assert float(ceiling) == pytest.approx(0.7)
    for sub, value in ceilings.items():
        assert float(bench._subject(sub).ceiling) == pytest.approx(value)
    assert calls == Counter({(sub,): 1 for sub in subjects})


def test_scope_parts_with_separator_do_not_collide(ceiling_cache):
    calls = Counter()
    joined = _Stub(IDENTIFIER, 0.3, calls, key="joined")
    joined._ceiling_scope = ("fold=0+subject=a",)
    parts = _Stub(IDENTIFIER, 0.8, calls, key="parts")
    parts._ceiling_scope = ("fold=0", "subject=a")
    assert float(joined.ceiling) == pytest.approx(0.3)
    assert float(parts.ceiling) == pytest.approx(0.8)
