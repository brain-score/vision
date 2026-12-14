# Importing individual benchmarks directly is discouraged.
# Use `brainscore_vision.load_benchmark` instead which provides dependency support.

"""
A :class:`~brainscore.benchmarks.Benchmark` runs an experiment on a :class:`~brainscore.model_interface.BrainModel`
and tests the resulting measurements against primate `data <https://github.com/brain-score/brainio>`_.
This comparison is done by a :class:`~brainscore.metrics.Metric` which outputs a score of how well model and data match.
This score is normalized with data ceilings and the benchmark returns this ceiled score.
"""
import hashlib
from abc import ABC

from result_caching import store

from brainscore_core.metrics import Score
from brainscore_vision.model_interface import BrainModel


class Benchmark(ABC):
    """
    Standard Benchmark interface defining the method interfaces.
    """

    def __call__(self, candidate: BrainModel) -> Score:
        """
        Evaluate a candidate `BrainModel` and return a :class:`~brainscore.metrics.Score` denoting the brain-likeness of
        the model under this benchmark. Typically this involves reproducing the experiment on the model and then
        comparing model measurements (e.g. neural/behavioral) against recordings from biological subjects (e.g.
        primates) using a :class:`~brainscore.metrics.Metric`. The output of this method is a normalized score between 0
        and 1 where 0 means the model does not match the measurements at all and 1 means the model matches the
        measurements at ceiling level (e.g. if the model obtains a score of 0.8 and the data ceiling is also 0.8, the
        score output by this method should be 1).

        :param candidate: a candidate model implementing the `BrainModel` interface. Benchmarks are agnostic of the
                exact implementation and only interact with models through the methods defined in the interface.
        :return: a :class:`~brainscore.metrics.Score` of how brain-like the candidate model is under this benchmark. The
                score is normalized by this benchmark's ceiling such that 1 means the model matches the data to ceiling
                level.
        """
        raise NotImplementedError()

    def preallocate_memory(self, candidate: BrainModel) -> None:
        """
        Optional pre-flight memory check before scoring. Neural benchmarks override
        this to raise :exc:`MemoryError` early if the model is estimated to exceed
        available RAM. Behavioral and engineering benchmarks use this no-op default
        since they do not run activation extraction and rarely require pre-flight
        checks. Note: if a behavioral benchmark does OOM (OS kill, exit 137), the
        gated scoring orchestrator will not detect it as an OOM and will not
        automatically escalate the tier.
        """
        pass

    @property
    def bibtex(self) -> str:
        """
        bibtex string to build the reference.
        Should include an `url` to build a proper link.
        """
        raise NotImplementedError()

    @property
    def identifier(self) -> str:
        """
        Unique identifier for this benchmark.
        Standard format is `<data identifier>-<metric identifier>`, e.g. `Rajalingham2018-i2n`.

        :return: a unique identifier for this benchmark
        """
        raise NotImplementedError()

    @property
    def version(self) -> str:
        """
        Optional, but strongly encouraged.

        :return: a version number that is increased every time the model scores for this benchmark change
                (but not for code changes that do not change scores).
        """
        raise NotImplementedError()

    @property
    def ceiling(self) -> Score:
        """
        The ceiling of this benchmark. Scores need to be normalized by this value.
        Typically this represents the signal in the data and how well we expect the best possible model to score.

        :return: a Score object, denoting the ceiling of this benchmark.
                The Score values itself typically consist of just a scalar between zero and one.
                Many ceilers also include the error estimate and raw values,
                available in `ceiling.attrs['error']` and `ceiling.attrs['raw']` respectively.
        """
        raise NotImplementedError()


def _ceiling_key(identifier, version, scope: tuple) -> str:
    """Fixed-length digest of (identifier, version, scope) for the stored ceiling.

    The store turns each key value into a file name with ``str()`` and replaces
    ``/`` with ``_``, so raw values can collide (``1`` and ``'1'``, ``'a/b'`` and
    ``'a_b'``) or exceed the file name limit. ``repr`` keeps the types apart.
    """
    return hashlib.sha256(repr((identifier, version, scope)).encode()).hexdigest()[:16]


class BenchmarkBase(Benchmark):
    """
    Helper class for implementing standard functions of the `Benchmark` interface.
    """

    def __init__(self, identifier, ceiling_func, version, parent=None, bibtex=None):
        self._identifier = identifier
        self._ceiling_func = ceiling_func
        self._version = version
        self.parent = parent
        self._bibtex = bibtex

    @property
    def bibtex(self):
        return self._bibtex

    @property
    def identifier(self):
        return self._identifier

    @property
    def version(self):
        return self._version

    # Part of the stored ceiling key, next to identifier and version. A wrapper
    # that builds several children with one identifier (subjects, folds) gives
    # each child a distinct scope: a tuple of parts, outermost first. A class
    # attribute, so that a subclass that does not call ``__init__`` in the
    # usual way still has the default.
    _ceiling_scope = ()

    @property
    def ceiling(self):
        return self._ceiling(identifier=self.identifier, key=_ceiling_key(
            self.identifier, self.version, tuple(self._ceiling_scope or ())))

    @store()
    def _ceiling(self, identifier, key):
        return self._ceiling_func()


def ceil_score(score: Score, ceiling: Score) -> Score:
    ceiled_score = score / ceiling
    if 'error' in score.attrs:
        ceiled_score.attrs['error'] = score.attrs['error']
    ceiled_score.attrs[Score.RAW_VALUES_KEY] = score
    ceiled_score.attrs['ceiling'] = ceiling
    return ceiled_score
