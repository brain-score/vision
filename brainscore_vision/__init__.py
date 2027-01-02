import importlib
import logging
import os
from typing import Dict, Any, Union, Callable

from brainscore_core.supported_data_standards.brainio.assemblies import DataAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

from brainscore_core.benchmarks import Benchmark
from brainscore_core.metrics import Metric, Score
from brainscore_core.benchmarks import score_benchmark
from brainscore_core.plugin_management.conda_score import wrap_score
from brainscore_core.plugin_management.import_plugin import import_plugin, ImportPlugin
from brainscore_vision.metrics import Ceiling
from brainscore_vision.model_interface import BrainModel

_logger = logging.getLogger(__name__)

data_registry: Dict[str, Callable[[], Union[DataAssembly, Any]]] = {}
""" Pool of available data """

stimulus_set_registry: Dict[str, Callable[[], StimulusSet]] = {}
""" Pool of available stimulus sets"""

metric_registry: Dict[str, Callable[[], Metric]] = {}
""" Pool of available metrics """

benchmark_registry: Dict[str, Callable[[], Benchmark]] = {}
""" Pool of available benchmarks """

model_registry: Dict[str, Callable[[], BrainModel]] = {}
""" Pool of available models """


def load_dataset(identifier: str) -> Union[DataAssembly, Any]:
    import_plugin('brainscore_vision', 'data', identifier)

    return data_registry[identifier]()


def load_stimulus_set(identifier: str) -> Any:
    # dataset and stimulus_set are kept in the same directory
    import_plugin('brainscore_vision', 'data', identifier, registry_prefix='stimulus_set')

    return stimulus_set_registry[identifier]()


def load_metric(identifier: str, *args, **kwargs) -> Metric:
    import_plugin('brainscore_vision', 'metrics', identifier)

    return metric_registry[identifier](*args, **kwargs)


def load_ceiling(identifier: str, *args, **kwargs) -> Ceiling:
    """
    Convenience method to load ceilings with the correct type -- internally uses :meth:`~brainscore_vision.load_metric`,
    i.e. the ceiling has to be registered as a metric.
    """
    return load_metric(identifier, *args, **kwargs)


def load_benchmark(identifier: str) -> Benchmark:
    import_plugin('brainscore_vision', 'benchmarks', identifier)

    return benchmark_registry[identifier]()


def load_model(identifier: str) -> BrainModel:
    import_plugin('brainscore_vision', 'models', identifier)

    model = model_registry[identifier]()
    activations_model = getattr(model, 'activations_model', model)
    extractor = getattr(activations_model, '_extractor', None)
    if extractor is not None:
        from brainscore_vision.model_helpers.activations.core import ActivationsExtractorHelper

        if isinstance(extractor, ActivationsExtractorHelper):
            # The registry identifies the plugin that supplied this model.
            # Wrapper names are not necessarily unique across plugins.
            extractor._registered_model_identifier = identifier
    return model


def load_model_bibtex(identifier: str) -> Union[str, None]:
    """ The bibtex from the model plugin's `model.get_bibtex`, or None if it has none. """
    try:
        plugin_dir = ImportPlugin('brainscore_vision', 'models', identifier).plugin_dirname
        return importlib.import_module(f'brainscore_vision.models.{plugin_dir}.model').get_bibtex(identifier) or None
    except (AttributeError, ModuleNotFoundError):  # plugin has no model.py or no get_bibtex
        _logger.debug(f'No bibtex for model {identifier}')
        return None
    except Exception:
        _logger.warning(f'Could not load bibtex for model {identifier}', exc_info=True)
        return None


def _run_score(model_identifier: str, benchmark_identifier: str) -> Score:
    """
    Score the model referenced by the `model_identifier` on the benchmark referenced by the `benchmark_identifier`.
    """
    model: BrainModel = load_model(model_identifier)
    benchmark: Benchmark = load_benchmark(benchmark_identifier)
    try:
        score: Score = score_benchmark(benchmark, model)
    except AssertionError as e:
        # Only append the cache-clearing hint when the AssertionError actually
        # looks like a stimulus-path mismatch from a stale activations cache.
        # Other AssertionErrors (e.g. logits-dim mismatch) have nothing to do
        # with caching and the hint misleads users into deleting good data.
        msg = str(e)
        if 'stimulus' in msg.lower() or 'path' in msg.lower():
            cache_dir = os.path.expanduser(
                '~/.result_caching/brainscore_vision.model_helpers.activations.core'
                '.ActivationsExtractorHelper._from_paths_stored'
            )
            raise AssertionError(
                f"{e}\n\n"
                f"If this is a stale activations cache (cached stimulus paths no longer match "
                f"current locations, e.g. temp directory changed between runs), fix with:\n"
                f"  rm {cache_dir}/identifier={model_identifier},stimuli_identifier=*.pkl\n\n"
                f"Or to clear the entire activations cache:\n"
                f"  rm {cache_dir}/*.pkl"
            ) from e
        raise
    score.attrs['model_identifier'] = model_identifier
    score.attrs['benchmark_identifier'] = benchmark_identifier
    try:  # attempt to look up the layer commitment if model uses a standard layer model
        score.attrs['comment'] = f"layers: {model.layer_model.region_layer_map}"
    except Exception:
        pass
    return score


def score(model_identifier: str, benchmark_identifier: str, conda_active: bool = False) -> Score:
    """
    Score the model referenced by the `model_identifier` on the benchmark referenced by the `benchmark_identifier`.
    The model needs to implement the :class:`~brainscore_vision.model_interface.BrainModel` interface
    so that the benchmark can interact with it.
    The benchmark will be looked up from the :data:`~brainscore_vision.benchmarks` and evaluates the model
    (looked up from :data:`~brainscore_vision.models`) on how brain-like it is under that benchmark's
    experimental paradigm, primate measurements, comparison metric, and ceiling.
    This results in a quantitative
    `Score <https://brain-score-core.readthedocs.io/en/latest/modules/metrics.html#brainscore_core.metrics.Score>`_
    ranging from 0 (least brain-like) to 1 (most brain-like under this benchmark).

    :param model_identifier: the identifier for the model
    :param benchmark_identifier: the identifier for the benchmark to test the model against
    :return: a Score of how brain-like the candidate model is under this benchmark. The score is normalized by
        this benchmark's ceiling such that 1 means the model matches the data to ceiling level.
    """
    return wrap_score(__file__,
                      model_identifier=model_identifier, benchmark_identifier=benchmark_identifier,
                      score_function=_run_score, conda_active=conda_active)


# Public re-export so callers can do: from brainscore_vision import preallocate_memory
from brainscore_vision.benchmark_helpers.memory import preallocate_memory  # noqa: E402
