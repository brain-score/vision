import numpy as np

from brainscore_vision import load_dataset, load_metric
from brainscore_vision.benchmark_helpers import bound_score
from brainscore_vision.benchmark_helpers.screen import place_on_screen
from brainscore_vision.benchmarks import BenchmarkBase
from brainscore_vision.metrics import Score
from brainscore_vision.model_interface import BrainModel
from brainscore_vision.utils import LazyLoad

BIBTEX = """@inproceedings{al-tahan2025robustness,
    title     = {Robustness to 3D Object Transformations in Humans and Image-Based Deep Neural Networks},
    author    = {Haider Al-Tahan and Farzad Shayanfar and Ehsan Tousi and Marieke Mur},
    booktitle = {8th Annual Conference on Cognitive Computational Neuroscience},
    year      = {2025},
    url       = {https://openreview.net/forum?id=C8q5hu7WH7}
}"""

VISUAL_DEGREES = 5  # images and masks were presented at 5 degrees of visual angle


class _AlTahan2025ErrorConsistency(BenchmarkBase):
    """
    Do models misclassify the same images of transformed 3D objects as humans?

    16-way object categorization of rendered objects that are either rotated around a single axis (8 angles) or placed
    on different backgrounds (8 backgrounds), with 160 images each.
    Error consistency is computed for every participant within each angle or background and then averaged, so that a
    model cannot score merely by finding the same angles or backgrounds difficult as humans do.
    """

    def __init__(self, experiment: str):
        self._metric = load_metric('error_consistency')
        self._assembly = LazyLoad(lambda: load_dataset(f'AlTahan2025.{experiment}'))
        self._visual_degrees = VISUAL_DEGREES
        self._number_of_trials = 1
        super(_AlTahan2025ErrorConsistency, self).__init__(
            identifier=f'AlTahan2025{experiment}-error_consistency', version=1,
            ceiling_func=self._compute_ceiling,
            parent='AlTahan2025',
            bibtex=BIBTEX)

    def _compute_ceiling(self) -> Score:
        """
        Square root of the mean error consistency between pairs of participants.

        Participants agree little on individual errors because they make few of them, some of which are lapses.
        The agreement between two participants is attenuated by the noise in both, whereas the agreement between a
        deterministic model and a participant is only attenuated by the noise in the latter. Treating the model as
        noise-free, its score is therefore bounded by the square root of the agreement between participants
        (same reasoning as in Rajalingham2018). Without this correction, some models exceed the ceiling.
        """
        consistency = pairwise_error_consistency(self._assembly)
        ceiling = Score(np.sqrt(consistency.values))
        ceiling.attrs[Score.RAW_VALUES_KEY] = consistency
        return ceiling

    def __call__(self, candidate: BrainModel) -> Score:
        choice_labels = list(sorted(set(self._assembly['truth'].values)))
        candidate.start_task(BrainModel.Task.label, choice_labels)
        stimulus_set = place_on_screen(self._assembly.stimulus_set, target_visual_degrees=candidate.visual_degrees(),
                                       source_visual_degrees=self._visual_degrees)
        labels = candidate.look_at(stimulus_set, number_of_trials=self._number_of_trials)
        raw_score = self._metric(labels, self._assembly)
        ceiling = self.ceiling
        score = raw_score / ceiling
        bound_score(score)
        score.attrs['raw'] = raw_score
        score.attrs['ceiling'] = ceiling
        return score


def pairwise_error_consistency(assembly) -> Score:
    """
    Mean error consistency between all pairs of subjects, computed within each condition.
    Yields the same value as `ErrorConsistency.ceiling`, but vectorized over subjects: with ~700 pairs of subjects
    and 8 conditions, selecting the data of every pair separately takes several minutes.
    Requires every subject to have seen every stimulus exactly once.
    """
    subjects, subject_index = np.unique(assembly['subject'].values, return_inverse=True)
    stimuli, first_occurrence, stimulus_index = np.unique(
        assembly['stimulus_id'].values, return_index=True, return_inverse=True)
    assert len(assembly['presentation']) == len(subjects) * len(stimuli)
    correct = np.full((len(subjects), len(stimuli)), np.nan)
    correct[subject_index, stimulus_index] = assembly.values == assembly['truth'].values
    assert not np.isnan(correct).any()
    stimulus_conditions = assembly['condition'].values[first_occurrence]

    left, right = np.triu_indices(len(subjects), k=1)
    consistencies = []  # condition x subject pair
    for condition in np.unique(stimulus_conditions):
        condition_correct = correct[:, stimulus_conditions == condition]
        accuracy = condition_correct.mean(axis=1)
        observed = (condition_correct @ condition_correct.T + (1 - condition_correct) @ (1 - condition_correct).T
                    ) / condition_correct.shape[1]
        expected = np.outer(accuracy, accuracy) + np.outer(1 - accuracy, 1 - accuracy)
        with np.errstate(invalid='ignore'):  # undefined (nan) if both subjects are perfect; ignored in the mean
            consistencies.append(((observed - expected) / (1 - expected))[left, right])
    consistencies = np.array(consistencies)
    score = Score(np.abs(np.nanmean(np.nanmean(consistencies, axis=0))))
    score.attrs['error'] = np.nanstd(consistencies)
    return score


def AlTahan2025RotationXErrorConsistency():
    return _AlTahan2025ErrorConsistency('rotation_x')


def AlTahan2025RotationYErrorConsistency():
    return _AlTahan2025ErrorConsistency('rotation_y')


def AlTahan2025RotationZErrorConsistency():
    return _AlTahan2025ErrorConsistency('rotation_z')


def AlTahan2025BackgroundChangeErrorConsistency():
    return _AlTahan2025ErrorConsistency('background_change')
