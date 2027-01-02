import numpy as np
import pytest

from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
from brainscore_vision.benchmarks.objectnet import Objectnet
from brainscore_vision.model_interface import BrainModel


@pytest.mark.private_access
class TestObjectnet:
    def test_groundtruth(self):
        benchmark = Objectnet()
        source = benchmark._stimulus_set

        class GroundTruth(BrainModel):
            def start_task(self, task, fitting_stimuli):
                assert task == BrainModel.Task.label
                assert fitting_stimuli == 'imagenet'  # shortcut

            def look_at(self, stimuli, number_of_trials=1):
                source_image_ids = source['stimulus_id'].values
                stimuli_image_ids = stimuli['stimulus_id'].values
                sorted_x = source_image_ids[np.argsort(source_image_ids)]
                sorted_index = np.searchsorted(sorted_x, stimuli_image_ids)
                aligned_source = source.loc[sorted_index]
                labels = aligned_source['synset'].to_numpy()
                return BehavioralAssembly([labels], coords={
                    **{column: ('presentation', aligned_source[column].to_numpy()) for column in aligned_source.columns},
                    **{'choice': ('choice', ['dummy'])}}, dims=['choice', 'presentation'])

        candidate = GroundTruth()
        score = benchmark(candidate)
        assert score == pytest.approx(1)
