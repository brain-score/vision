"""The source files of vision compile without a warning, which a later Python can turn into an error."""
import warnings
from pathlib import Path

import brainscore_vision


def test_source_compiles_without_warnings():
    found = []
    for path in sorted(Path(brainscore_vision.__file__).parent.rglob('*.py')):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            compile(path.read_text(encoding='utf-8'), str(path), 'exec')
        found += [f"{path}:{warning.lineno}: {warning.message}" for warning in caught]
    assert not found, '\n'.join(found)
