"""The bounds in `pyproject.toml` accept the present environment and the new one."""
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

PROJECT = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text(encoding='utf-8'))['project']
REQUIREMENTS = {canonicalize_name(requirement.name): requirement
                for requirement in map(Requirement, PROJECT['dependencies'])}


@pytest.mark.parametrize('dependency, accepted, refused', [
    ('numpy', ['1.26.4', '2.5.5'], ['1.25.2', '3.0.0']),
    ('pandas', ['2.3.3', '3.1.2'], ['2.2.3', '4.0.0']),
    ('scikit-learn', ['1.7.2'], ['1.6.1', '1.8.0']),
    ('opencv-python-headless', ['4.11.0.86'], ['5.0.0']),
    ('torch', ['2.6.0', '2.16.0'], ['2.5.1']),
])
def test_bounds(dependency, accepted, refused):
    specifier = REQUIREMENTS[dependency].specifier
    assert [version for version in accepted + refused if specifier.contains(version)] == accepted


def test_python_versions():
    supported = SpecifierSet(PROJECT['requires-python'])
    versions = ['3.10.19', '3.11.15', '3.12.0', '3.13.0', '3.14.11', '3.15.0']
    assert [version for version in versions if supported.contains(version)] == versions[1:5]


@pytest.mark.parametrize('platform, installed', [('linux', True), ('darwin', False)])
def test_video_decoder_is_installed_on_linux_only(platform, installed):
    assert REQUIREMENTS['eva-decord'].marker.evaluate({'sys_platform': platform}) is installed


def test_no_bound_on_importlib_metadata():
    assert 'importlib-metadata' not in REQUIREMENTS
