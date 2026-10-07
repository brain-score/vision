import numpy as np
import pytest
from pytest import approx

from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
from brainscore_vision.benchmarks.imagenet_c import Imagenet_C_Noise, Imagenet_C_Blur, \
    Imagenet_C_Weather, Imagenet_C_Digital
from brainscore_vision.model_interface import BrainModel

# downloads all ImageNet C benchmarks (50.3G) and runs with default downsampling by a factor of 10
@pytest.mark.slow
class TestImagenetC:
    def test_groundtruth(self):
        benchmarks = [
            Imagenet_C_Noise(),
            Imagenet_C_Blur(),
            Imagenet_C_Weather(),
            Imagenet_C_Digital(),
        ]

        class Static(BrainModel):
            def start_task(self, task, fitting_stimuli):
                assert task == BrainModel.Task.label
                assert fitting_stimuli == 'imagenet'  # shortcut

            def look_at(self, stimuli, number_of_trials=1):
                labels = -np.ones_like(stimuli['stimulus_id'].values)
                return BehavioralAssembly([labels], coords={
                    **{column: ('presentation', stimuli[column].values) for column in stimuli.columns},
                    **{'choice': ('choice', ['dummy'])}}, dims=['choice', 'presentation'])

        candidate = Static()
        scores = [benchmark(candidate) for benchmark in benchmarks]
        assert all([np.mean(score) == approx(0) for score in scores])

# downloads ImageNet C blur benchmarks (7.1G) and downsamples with a factor of 1000
@pytest.mark.travis_slow
class TestImagenetC_Category:
    def test_groundtruth(self):
        benchmarks = [
            Imagenet_C_Blur(sampling_factor=1000),
        ]

        class Static(BrainModel):
            def start_task(self, task, fitting_stimuli):
                assert task == BrainModel.Task.label
                assert fitting_stimuli == 'imagenet'  # shortcut

            def look_at(self, stimuli, number_of_trials=1):
                labels = -np.ones_like(stimuli['stimulus_id'].values)
                return BehavioralAssembly([labels], coords={
                    **{column: ('presentation', stimuli[column].values) for column in stimuli.columns},
                    **{'choice': ('choice', ['dummy'])}}, dims=['choice', 'presentation'])

        candidate = Static()
        scores = [benchmark(candidate) for benchmark in benchmarks]
        assert all([np.mean(score) == approx(0) for score in scores])


def test_local_stimulus_directory_env(monkeypatch):
    from brainscore_vision.benchmarks.imagenet_c import benchmark
    monkeypatch.delenv(benchmark.STIMULUS_DIRECTORY_ENV, raising=False)
    assert benchmark.local_stimulus_directory() == '/mnt/brainscore-ami/imagenet-c-brainscore-stimuli/'
    monkeypatch.setenv(benchmark.STIMULUS_DIRECTORY_ENV, '/local/imagenet-c/')
    assert benchmark.local_stimulus_directory() == '/local/imagenet-c/'
