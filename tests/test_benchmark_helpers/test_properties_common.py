import numpy as np
import pytest

from brainscore_vision.benchmark_helpers.properties_common import calc_bandwidth


@pytest.mark.parametrize('half', ['half', ''.join(['ha', 'lf'])], ids=['literal', 'made at run time'])
def test_half_bandwidth_is_half_of_the_full_bandwidth(half):
    orientation = np.arange(0, 180, 22.5)
    curve = np.exp(-((orientation - 90) / 30) ** 2)
    full = calc_bandwidth(curve, orientation, mode='full')[0]
    assert full > 0
    assert calc_bandwidth(curve, orientation, mode=half)[0] == full / 2
