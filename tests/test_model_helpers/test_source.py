"""`load_source` gives the module that `imp.load_source` gave, and the plugins that need it use it."""
import pickle
import re
import sys
import warnings
from pathlib import Path

import pytest

import brainscore_vision
from brainscore_vision.model_helpers.utils.source import load_source

NAME = 'source_file_of_a_model'


def _imp_load_source(name, path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        imp = pytest.importorskip('imp', reason='Python 3.12 removed imp')
    return imp.load_source(name, path)


@pytest.fixture(params=[load_source, _imp_load_source], ids=['load_source', 'imp'])
def load(request):
    """The loader and the removed function: each test states the behavior of both."""
    return request.param


@pytest.fixture(autouse=True)
def no_module_left():
    yield
    sys.modules.pop(NAME, None)


def _write(path, text):
    path.write_text(text)
    return path.as_posix()


def test_module_attributes(load, tmp_path):
    path = _write(tmp_path / 'other_name.py', '"""Text."""\nvalue = 3\nseen = __name__, __file__\n')
    module = load(NAME, path)
    assert sys.modules[NAME] is module
    assert module.value == 3 and module.seen == (NAME, path)
    assert (module.__name__, module.__file__, module.__doc__, module.__package__) == (NAME, path, 'Text.', '')
    assert module.__cached__ == module.__spec__.cached and Path(module.__cached__).parent.name == '__pycache__'
    assert (module.__spec__.name, module.__spec__.origin) == (NAME, path)
    assert module.__loader__ is module.__spec__.loader
    assert (module.__loader__.name, module.__loader__.path) == (NAME, path)


def test_second_load_runs_in_the_same_module(load, tmp_path):
    first = load(NAME, _write(tmp_path / 'first.py', '"""First."""\nvalue = 1\nonly_first = 1\n'))
    path = _write(tmp_path / 'second.py', 'value = 2\n')
    second = load(NAME, path)
    assert second is first and sys.modules[NAME] is first
    assert (second.value, second.only_first, second.__doc__) == (2, 1, 'First.')
    assert second.__file__ == second.__spec__.origin == path


def test_pickled_object_finds_its_class(load, tmp_path):
    # the MobileNet weight files are pickled models with classes of the loaded file
    module = load(NAME, _write(tmp_path / 'model.py', 'class Model:\n    pass\n'))
    data = pickle.dumps(module.Model())
    assert type(pickle.loads(data)) is module.Model


def test_first_load_that_fails_leaves_no_module(load, tmp_path):
    with pytest.raises(ZeroDivisionError):
        load(NAME, _write(tmp_path / 'broken.py', 'value = 1\n1 / 0\n'))
    assert NAME not in sys.modules
    with pytest.raises(FileNotFoundError):
        load(NAME, (tmp_path / 'absent.py').as_posix())
    assert NAME not in sys.modules


def test_second_load_that_fails_keeps_the_module(load, tmp_path):
    first = load(NAME, _write(tmp_path / 'first.py', 'value = 1\n'))
    with pytest.raises(ZeroDivisionError):
        load(NAME, _write(tmp_path / 'broken.py', 'value = 2\n1 / 0\n'))
    assert sys.modules[NAME] is first and first.value == 2


def test_no_source_imports_a_removed_module():
    root = Path(brainscore_vision.__file__).parent
    removed = re.compile(r'^\s*(?:import|from)\s+(?:imp|distutils|pkg_resources)\b', re.MULTILINE)
    assert not [str(path) for path in root.rglob('*.py') if removed.search(path.read_text(encoding='utf-8'))]


def test_no_requirements_name_a_removed_module():
    # `imp` was a module of Python, so a package of that name is not what a plugin needs
    root = Path(brainscore_vision.__file__).parent
    removed = re.compile(r'^\s*imp\b', re.MULTILINE)
    files = sorted(root.rglob('requirements*.txt'))
    assert files and not [str(path) for path in files if removed.search(path.read_text(encoding='utf-8'))]
