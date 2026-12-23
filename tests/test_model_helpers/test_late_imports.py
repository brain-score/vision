"""A package that only one feature needs is imported when the feature is used, and its absence is explained then."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from brainscore_vision.model_helpers.activations import pca
from brainscore_vision.model_helpers.activations.temporal.inputs import Video

HERE = Path(__file__).parent


def test_modules_load_without_h5py_and_decord():
    code = ("import sys; sys.modules.update(h5py=None, decord=None)\n"  # None: each import raises ImportError
            "import brainscore_vision.model_helpers.activations.pca\n"
            "import brainscore_vision.model_helpers.activations.temporal.inputs\n"
            "import brainscore_vision.model_helpers.activations.temporal.model\n")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_pca_without_h5py_names_the_package(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'h5py', None)
    monkeypatch.setenv('MT_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('MT_IMAGENET_PATH', raising=False)
    monkeypatch.setattr(pca.s3, 'download_file', lambda *args: pytest.fail('a download started'))
    with pytest.raises(ImportError, match='package h5py'):
        pca._get_imagenet_val(num_images=2)
    assert not (tmp_path / 'home').exists()


def test_pca_reads_the_images(monkeypatch, tmp_path):
    h5py = pytest.importorskip('h5py')
    images = np.random.RandomState(0).randint(0, 255, size=(60, 4, 4, 3), dtype=np.uint8)
    with h5py.File(tmp_path / 'images.hdf5', 'w') as file:
        file['val/images'] = images
    monkeypatch.setenv('MT_IMAGENET_PATH', str(tmp_path / 'images.hdf5'))
    paths = pca._get_imagenet_val(num_images=2)  # the first image of the first two classes, 50 images each
    assert [Path(path).name for path in paths] == ['0.png', '50.png']
    for path, index in zip(paths, [0, 50]):
        np.testing.assert_array_equal(np.array(pca.Image.open(path)), images[index])


def test_video_without_decord_names_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, 'decord', None)
    video = Video.from_path(str(HERE / 'temporal' / 'dots1.mp4'))
    assert video.duration == pytest.approx(2000, abs=50)  # the properties do not need the package
    with pytest.raises(ImportError, match='package eva-decord'):
        video.to_numpy()


def test_video_from_an_image_does_not_need_decord(monkeypatch):
    monkeypatch.setitem(sys.modules, 'decord', None)
    video = Video.from_img_path(str(HERE / 'activations' / 'rgb.jpg'), 100, 30)
    assert video.to_numpy().shape[0] == 3
