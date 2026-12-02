import pytest
import brainscore_vision


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('resnet50_highpass150_3821')
    assert model.identifier == 'resnet50_highpass150_3821'
