"""Registry-loaded models must not share cached activations by wrapper name."""
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import xarray as xr

import brainscore_vision
from brainscore_vision.model_helpers.activations.core import ActivationsExtractorHelper


def _model(wrapper_identifier):
    extractor = ActivationsExtractorHelper(
        get_activations=None, preprocessing=None, identifier=wrapper_identifier)
    return SimpleNamespace(activations_model=SimpleNamespace(_extractor=extractor))


@pytest.mark.parametrize('order', list(permutations(('model-a', 'model-b'))))
@pytest.mark.parametrize('revisioning', [False, True])
def test_registered_models_use_distinct_cache_entries(
        monkeypatch, resultcaching_home, order, revisioning):
    monkeypatch.setattr(brainscore_vision, 'import_plugin', Mock())
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')
    # Storage is constructed when the method is decorated, before the fixture
    # sets RESULTCACHING_HOME. Redirect the existing decorator as well.
    storage = next(
        cell.cell_contents for cell in ActivationsExtractorHelper._from_paths_stored.__closure__
        if hasattr(cell.cell_contents, 'identifier_ignore'))
    monkeypatch.setattr(storage, '_storage_directory', str(resultcaching_home))
    if revisioning:
        monkeypatch.setenv('BRAINSCORE_CACHE_PLUGIN_REVISION', '1')
        monkeypatch.setenv('BRAINSCORE_MODEL_PLUGIN_SHA', 'a' * 40)
        monkeypatch.setenv('BRAINSCORE_DATA_PLUGIN_SHA', 'b' * 40)
    else:
        monkeypatch.setenv('BRAINSCORE_CACHE_PLUGIN_REVISION', '0')

    values = {'model-a': 1, 'model-b': 2}
    for identifier, value in values.items():
        model = _model('shared-wrapper-name')
        extractor = model.activations_model._extractor
        extractor._from_paths = Mock(return_value=xr.DataArray(
            [value], dims=['neuroid'], coords={'layer': ('neuroid', ['layer'])}))
        monkeypatch.setitem(brainscore_vision.model_registry, identifier, lambda model=model: model)

    for identifier in (*order, *order):
        extractor = brainscore_vision.load_model(identifier).activations_model._extractor
        result = extractor.from_paths(['image.png'], ['layer'], stimuli_identifier='stimuli')
        assert result.item() == values[identifier]
        assert extractor.identifier == 'shared-wrapper-name'
        extractor._from_paths.assert_called_once()


def test_explicitly_disabled_cache_stays_disabled(monkeypatch):
    monkeypatch.setattr(brainscore_vision, 'import_plugin', Mock())
    monkeypatch.setenv('BRAINSCORE_CACHE_PLUGIN_REVISION', '0')
    model = _model(False)
    monkeypatch.setitem(brainscore_vision.model_registry, 'registry-name', lambda: model)
    extractor = brainscore_vision.load_model('registry-name').activations_model._extractor
    extractor._from_paths = Mock(return_value='uncached')
    extractor._from_paths_stored = Mock()
    assert extractor.from_paths(['image.png'], ['layer'], stimuli_identifier='stimuli') == 'uncached'
    extractor._from_paths_stored.assert_not_called()
