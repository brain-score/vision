import functools
import os

import numpy as np
import pytest
import scipy.optimize
import scipy.special
from pytest import approx

import brainscore_vision
from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly, NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_vision.benchmark_helpers.screen import place_on_screen
from brainscore_vision.model_helpers.activations import PytorchWrapper
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment, ProbabilitiesMapping
from brainscore_vision.model_interface import BrainModel


def pytorch_custom():
    import torch
    from torch import nn
    from brainscore_vision.model_helpers.activations.pytorch import load_preprocess_images

    class MyModel(nn.Module):
        def __init__(self):
            super(MyModel, self).__init__()
            np.random.seed(0)
            torch.random.manual_seed(0)
            self.conv1 = torch.nn.Conv2d(in_channels=3, out_channels=2, kernel_size=3)
            self.relu1 = torch.nn.ReLU()
            linear_input_size = np.power((224 - 3 + 2 * 0) / 1 + 1, 2) * 2
            self.linear = torch.nn.Linear(int(linear_input_size), 1000)
            self.relu2 = torch.nn.ReLU()  # can't get named ReLU output otherwise

        def forward(self, x):
            x = self.conv1(x)
            x = self.relu1(x)
            x = x.view(x.size(0), -1)
            x = self.linear(x)
            x = self.relu2(x)
            return x

    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    return PytorchWrapper(model=MyModel(), preprocessing=preprocessing)


class TestLabelBehavior:
    @pytest.mark.parametrize(['model_ctr'], [(pytorch_custom,)])
    def test_imagenet_creates_synset(self, model_ctr):
        activations_model = model_ctr()
        brain_model = ModelCommitment(identifier=activations_model.identifier, activations_model=activations_model,
                                      layers=None, behavioral_readout_layer='dummy')  # not needed
        stimuli = mock_stimulus_set()
        brain_model.start_task(BrainModel.Task.label, 'imagenet')
        behavior = brain_model.look_at(stimuli)
        assert isinstance(behavior, BehavioralAssembly)
        assert set(behavior['stimulus_id'].values) == {'1', '2'}
        assert len(behavior['synset']) == 2
        assert behavior['synset'].values[0].startswith('n')

    @pytest.mark.parametrize(['model_ctr'], [(pytorch_custom,)])
    def test_choicelabels(self, model_ctr):
        activations_model = model_ctr()
        brain_model = ModelCommitment(identifier=activations_model.identifier, activations_model=activations_model,
                                      layers=['relu1', 'relu2'], behavioral_readout_layer='relu2')
        stimuli = mock_stimulus_set()
        choice_labels = ['dog', 'cat', 'bear', 'bird']
        brain_model.start_task(BrainModel.Task.label, choice_labels)
        behavior = brain_model.look_at(stimuli)
        assert isinstance(behavior, BehavioralAssembly)
        assert set(behavior['stimulus_id'].values) == {'1', '2'}
        assert all(choice in choice_labels for choice in behavior.squeeze().values)
        # these two labels do not necessarily make sense since we're working with a random model
        assert behavior.sel(stimulus_id='1').values.item() == 'bear'
        assert behavior.sel(stimulus_id='2').values.item() == 'bird'


def mock_stimulus_set():
    stimuli = StimulusSet({'stimulus_id': ['1', '2'], 'filename': ['rgb1', 'rgb2']})
    stimuli.stimulus_paths = {'1': os.path.join(os.path.dirname(__file__), 'rgb1.jpg'),
                              '2': os.path.join(os.path.dirname(__file__), 'rgb2.jpg')}
    stimuli.identifier = 'TestLabelBehavior.rgb_1_2'
    return stimuli

def mock_triplet():
    stimuli = StimulusSet({'stimulus_id': ['1', '2', '3'], 'filename': ['rgb1', 'rgb2', 'rgb3']})
    stimuli.stimulus_paths = {'1': os.path.join(os.path.dirname(__file__), 'rgb1.jpg'),
                              '2': os.path.join(os.path.dirname(__file__), 'rgb2.jpg'),
                              '3': os.path.join(os.path.dirname(__file__), 'rgb3.jpg')}
    stimuli.identifier = 'TestLabelBehavior.rgb_1_2_3'
    return stimuli


class TestLogitsBehavior:
    """
    legacy support for LogitsBehavior; still used in old candidate_models submissions
    https://github.com/brain-score/candidate_models/blob/fa965c452bd17c6bfcca5b991fdbb55fd5db618f/candidate_models/model_commitments/cornets.py#L13
    """

    def test_import(self):
        # noinspection PyUnresolvedReferences
        from brainscore_vision.model_helpers.brain_transformation.behavior import LogitsBehavior

    def test_imagenet(self):
        from brainscore_vision.model_helpers.brain_transformation.behavior import LogitsBehavior

        activations_model = pytorch_custom()
        logits_behavior = LogitsBehavior(
            identifier='pytorch-custom', activations_model=activations_model)

        stimuli = mock_stimulus_set()
        logits_behavior.start_task(BrainModel.Task.label, 'imagenet')
        behavior = logits_behavior.look_at(stimuli)
        assert isinstance(behavior, BehavioralAssembly)
        assert set(behavior['stimulus_id'].values) == {'1', '2'}
        assert len(behavior['synset']) == 2
        assert behavior['synset'].values[0].startswith('n')


class TestProbabilitiesMapping:
    def test_creates_probabilities(self):
        activations_model = pytorch_custom()
        brain_model = ModelCommitment(identifier=activations_model.identifier, activations_model=activations_model,
                                      layers=None, behavioral_readout_layer='relu2')
        fitting_stimuli = StimulusSet({'stimulus_id': ['rgb1', 'rgb2'], 'image_label': ['label1', 'label2']})
        fitting_stimuli.stimulus_paths = {'rgb1': os.path.join(os.path.dirname(__file__), 'rgb1.jpg'),
                                          'rgb2': os.path.join(os.path.dirname(__file__), 'rgb2.jpg')}
        fitting_stimuli.identifier = 'test_probabilities_mapping.creates_probabilities'
        fitting_stimuli = place_on_screen(fitting_stimuli, target_visual_degrees=brain_model.visual_degrees(),
                                          source_visual_degrees=8)
        brain_model.start_task(BrainModel.Task.probabilities, fitting_stimuli)
        probabilities = brain_model.look_at(fitting_stimuli)
        np.testing.assert_array_equal(probabilities.dims, ['presentation', 'choice'])
        np.testing.assert_array_equal(probabilities.shape, [2, 2])
        np.testing.assert_array_almost_equal(probabilities.sel(stimulus_id='rgb1', choice='label1').values,
                                             probabilities.sel(stimulus_id='rgb2', choice='label2').values)
        assert probabilities.sel(stimulus_id='rgb1', choice='label1') + \
               probabilities.sel(stimulus_id='rgb1', choice='label2') == approx(1)

    def test_classifier_is_multinomial(self):
        """
        The readout is an L2-regularized softmax classifier for any number of classes, including two. Compare against
        directly minimizing that objective, so that the test does not depend on the scikit-learn version.
        Re-using the classifier makes sure that no settings carry over from one fit to the next.
        """
        classifier_c = 1e-3
        classifier = ProbabilitiesMapping.ProbabilitiesClassifier(classifier_c=classifier_c)
        for num_classes in [2, 3, 2]:
            features, labels = self._mock_features(num_classes=num_classes)
            probabilities = classifier.fit(features, labels).predict_proba(features)
            expected = self._softmax_regression(features.values, labels.values, classifier_c=classifier_c)
            np.testing.assert_array_equal(probabilities['choice'].values, np.unique(labels.values))
            np.testing.assert_allclose(probabilities.values, expected, atol=1e-3)

    def _mock_features(self, num_classes, num_stimuli=120, num_neuroids=30):
        random_state = np.random.RandomState(0)
        class_indices = np.minimum(np.arange(num_stimuli) % (num_classes + 1), num_classes - 1)  # unbalanced classes
        class_means = random_state.normal(size=(num_classes, num_neuroids))
        features = class_means[class_indices] + random_state.normal(size=(num_stimuli, num_neuroids))
        features = NeuroidAssembly(features, coords={
            'stimulus_id': ('presentation', np.arange(num_stimuli)),
            'image_label': ('presentation', [f'label{index}' for index in class_indices]),
            'neuroid_id': ('neuroid', np.arange(num_neuroids)),
            'layer': ('neuroid', ['layer'] * num_neuroids)}, dims=['presentation', 'neuroid'])
        return features, features['image_label']

    def _softmax_regression(self, X, labels, classifier_c):
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        targets = (labels[:, np.newaxis] == np.unique(labels)[np.newaxis, :]).astype(float)
        weights_shape = (X.shape[1] + 1, targets.shape[1])  # last row is the (unregularized) intercept
        X = np.concatenate([X, np.ones((len(X), 1))], axis=1)

        def loss_and_gradient(weights):
            weights = weights.reshape(weights_shape)
            penalized = weights.copy()
            penalized[-1] = 0
            log_probabilities = scipy.special.log_softmax(X @ weights, axis=1)
            loss = -classifier_c * (targets * log_probabilities).sum() + .5 * (penalized ** 2).sum()
            gradient = classifier_c * X.T @ (np.exp(log_probabilities) - targets) + penalized
            return loss, gradient.ravel()

        result = scipy.optimize.minimize(loss_and_gradient, np.zeros(weights_shape).ravel(), jac=True,
                                         method='L-BFGS-B', options=dict(ftol=1e-15, gtol=1e-10, maxiter=10000))
        return scipy.special.softmax(X @ result.x.reshape(weights_shape), axis=1)


class TestOddOneOut:
    def test_import(self):
        from brainscore_vision.model_helpers.brain_transformation.behavior import OddOneOut

    def test_dot(self):
        from brainscore_vision.model_helpers.brain_transformation.behavior import OddOneOut
    
        # Set up the task
        activations_model = pytorch_custom()
        brain_model = OddOneOut(identifier='pytorch-custom',
                                activations_model=activations_model,
                                layer=["relu2"])

        # Test similarity measure functionality
        assert brain_model.similarity_measure == 'dot'

        # Test the task and output
        stimuli = mock_triplet()
        brain_model.start_task(BrainModel.Task.odd_one_out)
        choice = brain_model.look_at(stimuli)
        assert isinstance(choice, BehavioralAssembly)
        assert len(choice.values) == 1

    def test_cosine(self):
        from brainscore_vision.model_helpers.brain_transformation.behavior import OddOneOut

        # Set up the task
        activations_model = pytorch_custom()
        brain_model = OddOneOut(identifier='pytorch-custom',
                                activations_model=activations_model,
                                layer=["relu2"])
        
        # Test similarity measure functionality
        brain_model.set_similarity_measure('cosine') 
        assert brain_model.similarity_measure == 'cosine'
        
        # Test the task and output
        stimuli = mock_triplet()
        brain_model.start_task(BrainModel.Task.odd_one_out)
        choice = brain_model.look_at(stimuli)
        assert isinstance(choice, BehavioralAssembly)
        assert len(choice.values) == 1
        
