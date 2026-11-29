import pytest
import brainscore_vision


@pytest.mark.travis_slow
def test_has_identifier():
    model = brainscore_vision.load_model('cvt_cvt-13-384-in22k_finetuned-in1k_4_LucyV4')
    assert model.identifier == 'cvt_cvt-13-384-in22k_finetuned-in1k_4_LucyV4'


def test_the_pixels_are_those_of_the_pil_image_processor(monkeypatch, tmp_path):
    """The preprocessing gives the pixels that AutoFeatureExtractor gave on transformers 4.57.6."""
    import hashlib
    import numpy as np
    from PIL import Image
    from . import model as plugin
    captured = {}

    class StandInExtractor:
        def __init__(self, identifier, model, preprocessing):
            captured['preprocessing'] = preprocessing

    monkeypatch.setattr(plugin.CvtForImageClassification, "from_pretrained", staticmethod(lambda _: None))
    monkeypatch.setattr(plugin, "PytorchWrapper", StandInExtractor)
    plugin.get_model('cvt_cvt-13-384-in22k_finetuned-in1k_4_LucyV4')
    path = tmp_path / "picture.png"
    Image.fromarray(np.random.RandomState(0).randint(0, 255, (300, 260, 3), dtype=np.uint8)).save(path)
    pixels = captured["preprocessing"]([str(path)])
    assert hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()[:16] == "9ef419e463fd87f4"
