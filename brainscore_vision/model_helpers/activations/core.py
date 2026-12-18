import copy
import os
import cv2
import tempfile
from typing import Dict, Tuple, List, Union

import functools
import logging
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from multiprocessing.pool import ThreadPool

import numpy as np
from tqdm.auto import tqdm

from brainscore_core.assembly_builder import (
    concat_neuroid_assemblies,
    make_assembly,
    make_layer_neuroid_coords,
)
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly, walk_coords
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_vision.model_helpers.activations._ahead import Ahead, _without_stop
from brainscore_vision.model_helpers.utils import fullname
from brainscore_core.extraction_cache import (
    store_xarray, extraction_fingerprint, implementation_config, file_inputs,
)


class Defaults:
    batch_size = 64


class ActivationsExtractorHelper:
    def __init__(self, get_activations, preprocessing, identifier=False,
                 batch_size=Defaults.batch_size, backbone_id=None,
                 channel=None):
        """
        :param identifier: an activations identifier for the stored results file. False to disable saving.
        :param backbone_id: optional cache-key override. When two models share the same
            underlying backbone weights (e.g., a CLIP ViT-B/32 and a Qwen-VL ViT
            derived from the same checkpoint) set the same ``backbone_id`` so
            ``@store_xarray`` reuses cached activations. Defaults to ``identifier``
            for backwards compatibility.
        :param channel: optional input channel for shared-backbone caches. Leave
            unset for the legacy single-channel key; set it only when two channel
            wrappers share a ``backbone_id`` and must not reuse each other's
            activations.
        """
        self._logger = logging.getLogger(fullname(self))

        self._batch_size = batch_size
        self.identifier = identifier
        # Cache key: prefer explicit backbone_id, fall back to identifier.
        # Keeping these as separate attrs lets user-facing identifier remain
        # stable while two registrations share a cache entry.
        self._backbone_id = backbone_id or identifier
        self._cache_channel = channel
        self.get_activations = get_activations
        self.preprocess = preprocessing or (lambda x: x)
        self._stimulus_set_hooks = {}
        self._batch_activations_hooks = {}
        self._microsaccade_helper = MicrosaccadeHelper()

    @property
    def backbone_id(self):
        return self._backbone_id

    @backbone_id.setter
    def backbone_id(self, value):
        self._backbone_id = value

    @property
    def channel(self):
        return self._cache_channel

    @channel.setter
    def channel(self, value):
        self._cache_channel = value

    def cache_config(self, exclude_hooks=()):
        owner = getattr(self.get_activations, '__self__', None)
        provider = owner.cache_config() if hasattr(owner, 'cache_config') else self.get_activations
        return {
            'implementation': implementation_config(type(self)),
            'batch_size': self._batch_size,
            'provider': provider,
            'preprocessing': self.preprocess,
            'batch_hooks': [hook for hook in self._batch_activations_hooks.values()
                            if all(hook is not excluded for excluded in exclude_hooks)],
            'stimulus_hooks': list(self._stimulus_set_hooks.values()),
            'microsaccades': {
                key: getattr(self._microsaccade_helper, key) for key in
                ('number_of_trials', 'visual_degrees', 'microsaccade_extent_degrees')
            },
        }

    def __call__(self, stimuli, layers, stimuli_identifier=None, number_of_trials: int = 1,
                 require_variance: bool = False, channel=None):
        """
        :param stimuli_identifier: a stimuli identifier for the stored results file. False to disable saving.
        :param number_of_trials: An integer that determines how many repetitions of the same model performs.
        :param require_variance: A bool that asks models to output different responses to the same stimuli (i.e.,
            allows stochastic responses to identical stimuli, even in otherwise deterministic base models). 
            We here implement this using microsaccades. For more, see ...
        :param channel: optional one-call cache-key channel override for
            shared-backbone, multi-channel wrappers.

        """
        if require_variance:
            self._microsaccade_helper.number_of_trials = number_of_trials  # for use with microsaccades
        if (self._microsaccade_helper.visual_degrees is None) and require_variance:
            self._logger.debug("When using microsaccades for model commitments other than ModelCommitment, you should "
                               "set self.activations_model.set_visual_degrees(visual_degrees). Not doing so risks "
                               "breaking microsaccades.")
        if isinstance(stimuli, StimulusSet):
            function_call = functools.partial(self.from_stimulus_set, stimulus_set=stimuli)
        else:
            function_call = functools.partial(self.from_paths, stimuli_paths=stimuli)
        return function_call(
            layers=layers,
            stimuli_identifier=stimuli_identifier,
            require_variance=require_variance,
            channel=channel)

    def from_stimulus_set(self, stimulus_set, layers, stimuli_identifier=None,
                          require_variance: bool = False, channel=None):
        """
        :param stimuli_identifier: a stimuli identifier for the stored results file.
            False to disable saving. None to use `stimulus_set.identifier`
        """
        if stimuli_identifier is None and hasattr(stimulus_set, 'identifier'):
            stimuli_identifier = stimulus_set.identifier
        for hook in self._stimulus_set_hooks.copy().values():  # copy to avoid stale handles
            stimulus_set = hook(stimulus_set)
        stimuli_paths = stimulus_paths_of(stimulus_set)
        activations = self.from_paths(stimuli_paths=stimuli_paths, layers=layers, stimuli_identifier=stimuli_identifier,
                                      require_variance=require_variance, channel=channel)
        activations = attach_stimulus_set_meta(activations,
                                               stimulus_set,
                                               number_of_trials=self._microsaccade_helper.number_of_trials,
                                               require_variance=require_variance)
        return activations

    def from_paths(self, stimuli_paths, layers, stimuli_identifier=None,
                   require_variance=None, channel=None):
        if layers is None:
            layers = ['logits']
        signature = (extraction_fingerprint({'configuration': self.cache_config(),
                     'inputs': file_inputs(self._reduce_paths(stimuli_paths) if not require_variance else stimuli_paths)},
                     cache_identifier=f'{fullname(self)}._from_paths_stored/identifier={self._backbone_id or self.identifier}')
                     if self.identifier and stimuli_identifier else None)
        if self.identifier and stimuli_identifier and signature is not None:
            # Cache-key is backbone_id (set explicitly or defaulted to identifier).
            cache_channel = self._cache_channel if channel is None else channel
            stored_kwargs = dict(
                identifier=self._backbone_id or self.identifier,
                stimuli_identifier=stimuli_identifier,
                require_variance=require_variance,
                extraction_fingerprint=signature,
            )
            if cache_channel is None:
                fnc = functools.partial(self._from_paths_stored, **stored_kwargs)
            else:
                fnc = functools.partial(
                    self._from_paths_stored_by_channel,
                    channel=cache_channel,
                    **stored_kwargs,
                )
        else:
            self._logger.debug(f"self.identifier `{self.identifier}` or stimuli_identifier {stimuli_identifier} "
                               f"are not set, will not store")
            fnc = self._from_paths
        if require_variance:
            activations = fnc(layers=layers, stimuli_paths=stimuli_paths, require_variance=require_variance)
        else:
            # When we are not asked for varying responses but receive `stimuli_paths` duplicates (e.g. multiple trials),
            # we first reduce them to only the paths that need to be run individually, compute activations for those,
            # and then expand the activations to all paths again. This is done here, before storing, so that we only
            # store the reduced activations.
            reduced_paths = self._reduce_paths(stimuli_paths)
            activations = fnc(layers=layers, stimuli_paths=reduced_paths, require_variance=require_variance)
            
            # only expand paths if necessary
            if (len(reduced_paths) != len(stimuli_paths)): 
                self._logger.debug("Expanding stimulus paths")
                activations = self._expand_paths(activations, original_paths=stimuli_paths)
        return activations

    @store_xarray(identifier_ignore=['stimuli_paths', 'layers'], combine_fields={'layers': 'layer'})
    def _from_paths_stored(self, identifier, layers, stimuli_identifier,
                           stimuli_paths, extraction_fingerprint,
                           number_of_trials: int = 1, require_variance: bool = False):
        return self._from_paths(layers=layers, stimuli_paths=stimuli_paths, require_variance=require_variance)

    @store_xarray(identifier_ignore=['stimuli_paths', 'layers'], combine_fields={'layers': 'layer'})
    def _from_paths_stored_by_channel(self, identifier, channel, layers, stimuli_identifier,
                                      stimuli_paths, extraction_fingerprint, number_of_trials: int = 1,
                                      require_variance: bool = False):
        return self._from_paths(layers=layers, stimuli_paths=stimuli_paths, require_variance=require_variance)

    def _from_paths(self, layers, stimuli_paths, require_variance: bool = False):
        if len(layers) == 0:
            raise ValueError("No layers passed to retrieve activations from")
        self._logger.info('Running stimuli')
        layer_activations = self._get_activations_batched(stimuli_paths, layers=layers, batch_size=self._batch_size,
                                                          require_variance=require_variance)
        self._logger.info('Packaging into assembly')
        return self._package(layer_activations=layer_activations, stimuli_paths=stimuli_paths, require_variance=require_variance)

    def _reduce_paths(self, stimuli_paths):
        # remove duplicate path entries, preserving order
        return list(dict.fromkeys(stimuli_paths))

    def _expand_paths(self, activations, original_paths):
        activations_paths = activations['stimulus_path'].values
        argsort_indices = np.argsort(activations_paths)
        sorted_x = activations_paths[argsort_indices]
        sorted_index = np.searchsorted(sorted_x, original_paths)
        index = [argsort_indices[i] for i in sorted_index]
        return activations[{'presentation': index}]

    def register_batch_activations_hook(self, hook):
        r"""
        The hook will be called every time a batch of activations is retrieved.
        The hook should have the following signature::

            hook(batch_activations) -> batch_activations

        The hook should return new batch_activations which will be used in place of the previous ones.
        """

        handle = HookHandle(self._batch_activations_hooks)
        self._batch_activations_hooks[handle.id] = hook
        return handle

    def register_stimulus_set_hook(self, hook):
        r"""
        The hook will be called every time before a stimulus set is processed.
        The hook should have the following signature::

            hook(stimulus_set) -> stimulus_set

        The hook should return a new stimulus_set which will be used in place of the previous one.
        """

        handle = HookHandle(self._stimulus_set_hooks)
        self._stimulus_set_hooks[handle.id] = hook
        return handle

    def _get_activations_batched(self, paths, layers, batch_size: int, require_variance: bool):
        
        # Preallocate arrays to collect activations efficiently
        # each layer is allocated on the first batch, when we know its feature dimension
        layer_activations = None
        total_presentations = len(paths) * self._microsaccade_helper.number_of_trials
        
        for batch_start in tqdm(range(0, len(paths), batch_size), unit_scale=batch_size, desc="activations"):
            batch_end = min(batch_start + batch_size, len(paths))
            batch_inputs = paths[batch_start:batch_end]

            batch_activations = OrderedDict()
            # compute activations on the entire batch one microsaccade shift at a time.
            for shift_number in range(self._microsaccade_helper.number_of_trials):
                activations = self._get_batch_activations(inputs=batch_inputs,
                                                          layer_names=layers,
                                                          batch_size=batch_size,
                                                          require_variance=require_variance,
                                                          trial_number=shift_number)

                for layer_name, layer_output in activations.items():
                    batch_activations.setdefault(layer_name, []).append(layer_output)

            # concatenate all microsaccade shifts in this batch (for example, if the model microsaccaded 15 times,
            #  the 15 microsaccaded layer_outputs are concatenated to the batch here.
            for layer_name, layer_outputs in batch_activations.items():
                batch_activations[layer_name] = np.concatenate(layer_outputs)

            for hook in self._batch_activations_hooks.copy().values():
                batch_activations = hook(batch_activations)

            if layer_activations is None:
                layer_activations = OrderedDict()
                for layer_name, layer_output in batch_activations.items():
                    final_shape = (total_presentations,) + layer_output.shape[1:]
                    layer_activations[layer_name] = np.empty(final_shape, dtype=layer_output.dtype)

            # Write batch results directly into preallocated arrays avoiding concatenation
            batch_presentations = batch_activations[layers[0]].shape[0]
            presentation_start = batch_start * self._microsaccade_helper.number_of_trials
            presentation_end = presentation_start + batch_presentations
            
            for layer_name, layer_output in batch_activations.items():
                layer_activations[layer_name][presentation_start:presentation_end] = layer_output

        self._logger.debug("All batches written to preallocated arrays")
        return layer_activations

    def _get_batch_activations(self, inputs, layer_names, batch_size: int, require_variance: bool = False,
                               trial_number: int = 1):
        inputs, num_padding = self._pad(inputs, batch_size)
        preprocessed_inputs = self.preprocess(inputs)
        preprocessed_inputs = self._microsaccade_helper.translate_images(images=preprocessed_inputs,
                                                                         image_paths=inputs,
                                                                         trial_number=trial_number,
                                                                         require_variance=require_variance)
        activations = self.get_activations(preprocessed_inputs, layer_names)
        assert isinstance(activations, OrderedDict)
        activations = self._unpad(activations, num_padding)
        if require_variance:
            self._microsaccade_helper.remove_temporary_files(preprocessed_inputs)
        return activations

    def set_visual_degrees(self, visual_degrees: float):
        """
        A method used by ModelCommitments to give the ActivationsExtractorHelper.MicrosaccadeHelper their visual
        degrees for performing microsaccades.
        """
        self._microsaccade_helper.visual_degrees = visual_degrees


    def _pad(self, batch_images, batch_size):
        num_images = len(batch_images)
        if num_images % batch_size == 0:
            return batch_images, 0
        num_padding = batch_size - (num_images % batch_size)
        padding = np.repeat(batch_images[-1:], repeats=num_padding, axis=0)
        return np.concatenate((batch_images, padding)), num_padding

    def _unpad(self, layer_activations, num_padding):
        return change_dict(layer_activations, lambda values: values[:-num_padding or None])

    def _package(self, layer_activations, stimuli_paths, require_variance: bool):
        shapes = [a.shape for a in layer_activations.values()]
        self._logger.debug(f"Activations shapes: {shapes}")
        self._logger.debug("Packaging individual layers")
        layer_assemblies = [self._package_layer(single_layer_activations,
                                                layer=layer,
                                                stimuli_paths=stimuli_paths,
                                                require_variance=require_variance) for
                            layer, single_layer_activations in tqdm(layer_activations.items(), desc='layer packaging')]
        # merge manually instead of using merge_data_arrays since `xarray.merge` is very slow with these large arrays
        # complication: (non)neuroid_coords are taken from the structure of layer_assemblies[0] i.e. the 1st assembly;
        # using these names/keys for all assemblies results in KeyError if the first layer contains flatten_coord_names
        # (see _package_layer) not present in later layers, e.g. first layer = conv, later layer = transformer layer
        if len(layer_assemblies) == 1:
            self._logger.debug("Skipping layer concatenation since only one layer was extracted")
            return layer_assemblies[0]

        self._logger.debug(f"Merging {len(layer_assemblies)} layer assemblies")
        return concat_neuroid_assemblies(
            layer_assemblies,
            strategy='manual',
            validate_non_neuroid=True,
        )

    def _package_layer(self, layer_activations: np.ndarray, layer: str, stimuli_paths: List[str], require_variance: bool = False):
        # activation shape is larger if variance in responses is required from the model by a factor of number_of_trials
        if require_variance:
            runs_per_image = self._microsaccade_helper.number_of_trials
        else:
            runs_per_image = 1
        assert layer_activations.shape[0] == len(stimuli_paths) * runs_per_image
        stimuli_paths = np.repeat(stimuli_paths, runs_per_image)
        activations, flatten_indices = flatten(layer_activations, return_index=True)  # collapse for single neuroid dim
        flatten_coord_names = None
        if flatten_indices.shape[1] == 1:  # fully connected, e.g. classifier
            # see comment in _package for an explanation why we cannot simply have 'channel' for the FC layer
            flatten_coord_names = ['channel', 'channel_x', 'channel_y']
        elif flatten_indices.shape[1] == 2:  # Transformer, e.g. ViT
            flatten_coord_names = ['channel', 'embedding']
        elif flatten_indices.shape[1] == 3:  # 2DConv, e.g. resnet
            flatten_coord_names = ['channel', 'channel_x', 'channel_y']
        elif flatten_indices.shape[1] == 4:  # temporal sliding window, e.g. omnivron
            flatten_coord_names = ['channel_temporal', 'channel_x', 'channel_y', 'channel']
        else:
            # we still package the activations, but are unable to provide channel information
            self._logger.debug(f"Unknown layer activations shape {layer_activations.shape}, not inferring channels")

        # build assembly
        coords = {'stimulus_path': ('presentation', stimuli_paths),
                  **self._microsaccade_helper.build_microsaccade_coords(stimuli_paths),
                  **make_layer_neuroid_coords(
                      self.identifier, layer, activations.shape[1],
                      include=('neuroid_num', 'model', 'layer')),
                  }

        if flatten_coord_names:
            flatten_coords = {flatten_coord_names[i]: [sample_index[i] if i < flatten_indices.shape[1] else np.nan
                                                       for sample_index in flatten_indices]
                              for i in range(len(flatten_coord_names))}
            coords = {**coords, **{coord: ('neuroid', values) for coord, values in flatten_coords.items()}}

        neuroid_id = [".".join([f"{value}" for value in values]) for values in zip(*[
            coords[coord][1] for coord in ['model', 'layer', 'neuroid_num']])]
        coords['neuroid_id'] = ('neuroid', neuroid_id)

        layer_assembly = make_assembly(
            activations, coords=coords, dims=['presentation', 'neuroid'])
        return layer_assembly

    def insert_attrs(self, wrapper):
        wrapper.from_stimulus_set = self.from_stimulus_set
        wrapper.from_paths = self.from_paths
        wrapper.register_batch_activations_hook = self.register_batch_activations_hook
        wrapper.register_stimulus_set_hook = self.register_stimulus_set_hook


class MicrosaccadeHelper:
    """
    A class that allows ActivationsExtractorHelper to implement microsaccades.

    Human microsaccade amplitude varies by who you ask, an estimate might be <0.1 deg = 360 arcsec = 6arcmin.
    Our motivation to make use of such microsaccades is to obtain multiple different neural activities to the
    same input stimulus from non-stochastic models. This enables models to engage on e.g. psychophysical
    functions which often require variance for the same stimulus. In the current implementation,
    if `require_variance=True`, the model microsaccades in the preprocessed input space in sub-pixel increments,
    the extent and position of which are determined by `self._visual_degrees`, and
    `self.microsaccade_extent_degrees`.

    More information:
    --> Rolfs 2009 "Microsaccades: Small steps on a long way" Vision Research, Volume 49, Issue 20, 15
    October 2009, Pages 2415-2441.
    --> Haddad & Steinmann 1973 "The smallest voluntary saccade: Implications for fixation" Vision
    Research Volume 13, Issue 6, June 1973, Pages 1075-1086, IN5-IN6.
    Implemented by Ben Lonnqvist and Johannes Mehrer.
    """
    def __init__(self):
        self._logger = logging.getLogger(fullname(self))
        self.number_of_trials = 1  # for use with microsaccades.
        self.microsaccade_extent_degrees = 0.05  # how many degrees models microsaccade by default

        # a dict that contains two dicts, one for representing microsaccades in pixels, and one in degrees.
        #  Each dict inside contain image paths and their respective microsaccades. For example
        #  {'pixels': {'abc.jpg': [(0, 0), (1.5, 2)]}, 'degrees': {'abc.jpg': [(0., 0.), (0.0075, 0.001)]}}
        self.microsaccades = {'pixels': {}, 'degrees': {}}
        # Model visual degrees. Used for computing microsaccades in the space of degrees rather than pixels
        self.visual_degrees = None

    def translate_images(self, images: List[Union[str, np.ndarray]], image_paths: List[str], trial_number: int,
                         require_variance: bool) -> List[str]:
        """
        Translate images according to selected microsaccades, if microsaccades are required.

        :param images: A list of arrays.
        :param image_paths: A list of image paths. Both `image_paths` and `images` are needed since while both tf and
                             non-tf models preprocess images before this point, non-tf models' preprocessed images
                             are fixed as arrays when fed into here. As such, simply returning `image_paths` for
                             non-tf models would require double-loading of the images, which does not seem like a
                             good idea.
        """
        output_images = []
        for index, image_path in enumerate(image_paths):
            # When microsaccades are not used, skip computing them and return the base images.
            #  This iteration could be entirely skipped, but recording microsaccades for all images regardless
            #  of whether variance is required or not is convenient for adding an extra presentation dimension
            #  in the layer assembly later to keep track of as much metadata as possible, to avoid layer assembly
            #  collapse, or to avoid otherwise extraneous mock dims.
            #  The method could further be streamlined by calling `self.get_image_with_shape()` and
            #  `self.select_microsaccade` for all images regardless of require_variance, but it seems like a bad
            #  idea to introduce cv2 image loading for all models and images, regardless of whether they are actually
            #  microsaccading.
            if not require_variance:
                self.microsaccades['pixels'][image_path] = [(0., 0.)]
                self.microsaccades['degrees'][image_path] = [(0., 0.)]
                output_images.append(images[index])
            else:
                # translate images according to microsaccades if we are using microsaccades
                image, image_shape, image_is_channels_first = self.get_image_with_shape(images[index])
                microsaccade_location_pixels = self.select_microsaccade(image_path=image_path,
                                                                        trial_number=trial_number,
                                                                        image_shape=image_shape)
                return_string = True if isinstance(images[index], str) else False
                output_images.append(self.translate_image(image=image,
                                                          microsaccade_location=microsaccade_location_pixels,
                                                          image_shape=image_shape,
                                                          return_string=return_string,
                                                          image_is_channels_first=image_is_channels_first))
        return self.reshape_microsaccaded_images(output_images)

    def translate_image(self, image: str, microsaccade_location: Tuple[float, float], image_shape: Tuple[int, int],
                        return_string: bool, image_is_channels_first: bool) -> str:
        """Translates and saves a temporary image to temporary_fp."""
        translated_image = self.translate(image=image, shift=microsaccade_location, image_shape=image_shape,
                                          image_is_channels_first=image_is_channels_first)
        if not return_string:  # if the model accepts ndarrays after preprocessing, return one
            return translated_image
        else:  # if the model accepts strings after preprocessing, write temp file
            temp_file_descriptor, temporary_fp = tempfile.mkstemp(suffix=".png")
            os.close(temp_file_descriptor)
            if not cv2.imwrite(temporary_fp, translated_image):
                raise Exception(f"cv2.imwrite failed: {temporary_fp}")
        return temporary_fp

    def select_microsaccade(self, image_path: str, trial_number: int, image_shape: Tuple[int, int]
                            ) -> Tuple[float, float]:
        """
        A function for generating a microsaccade location. The function returns a tuple of pixel shifts expanding from
        the center of the image.

        Microsaccade locations are placed within a circle, evenly distributed across the entire area in a spiral,
        from the center to the circumference. We keep track of microsaccades both on a pixel and visual angle basis,
        but only pixel values are returned. This is because shifting the image using cv2 requires pixel representation.
        """
        # if we did not already compute `self.microsaccades`, we build them first.
        if image_path not in self.microsaccades.keys():
            self.build_microsaccades(image_path=image_path, image_shape=image_shape)
        return self.microsaccades['pixels'][image_path][trial_number]

    def build_microsaccades(self, image_path: str, image_shape: Tuple[int, int]):
        if image_shape[0] != image_shape[1]:
            self._logger.debug('Input image is not a square. Image dimension 0 is used to calculate the '
                               'extent of microsaccades.')

        assert self.visual_degrees is not None, (
            'self._visual_degrees is not set by the ModelCommitment, but microsaccades '
            'are in use. Set activations_model visual degrees in your commitment after defining '
            'your activations_model. For example, self.activations_model.set_visual_degrees'
            '(visual_degrees). For detailed information, see '
            ':meth:`~brainscore_vision.model_helpers.activations.ActivationsExtractorHelper.'
            '__call__`,')
        # compute the maximum radius of microsaccade extent in pixel space
        radius_ratio = self.microsaccade_extent_degrees / self.visual_degrees
        max_radius = radius_ratio * image_shape[0]  # maximum radius in pixels, set in self.microsaccade_extent_degrees

        selected_microsaccades = {'pixels': [], 'degrees': []}
        # microsaccades are placed in a spiral at sub-pixel increments
        a = max_radius / np.sqrt(self.number_of_trials)  # spiral coefficient to space microsaccades evenly
        for i in range(self.number_of_trials):
            r = np.sqrt(i / self.number_of_trials) * max_radius  # compute radial distance for the i-th point
            theta = a * np.sqrt(i) * 2 * np.pi / max_radius  # compute angle for the i-th point

            # convert polar coordinates to Cartesian, centered on the image
            x = r * np.cos(theta)
            y = r * np.sin(theta)

            pixels_per_degree = self.calculate_pixels_per_degree_in_image(image_shape[0])
            selected_microsaccades['pixels'].append((x, y))
            selected_microsaccades['degrees'].append(self.convert_pixels_to_degrees((x, y), pixels_per_degree))

        # to keep consistent with number_of_trials, we count trial_number from 1 instead of from 0
        self.microsaccades['pixels'][image_path] = selected_microsaccades['pixels']
        self.microsaccades['degrees'][image_path] = selected_microsaccades['degrees']

    def unpack_microsaccade_coords(self, stimuli_paths: np.ndarray, pixels_or_degrees: str, dim: int):
        """Unpacks microsaccades from stimuli_paths into a single list to conform with coord requirements."""
        assert pixels_or_degrees == 'pixels' or pixels_or_degrees == 'degrees'
        unpacked_microsaccades = []
        for stimulus_path in stimuli_paths:
            for microsaccade in self.microsaccades[pixels_or_degrees][stimulus_path]:
                unpacked_microsaccades.append(microsaccade[dim])
        return unpacked_microsaccades

    def calculate_pixels_per_degree_in_image(self, image_width_pixels: int) -> float:
        """Calculates the pixels per degree in the image, assuming the calculation based on image width."""
        pixels_per_degree = image_width_pixels / self.visual_degrees
        return pixels_per_degree

    def build_microsaccade_coords(self, stimuli_paths: np.array) -> Dict:
        return {
            'microsaccade_shift_x_pixels': ('presentation', self.unpack_microsaccade_coords(
                np.unique(stimuli_paths),
                pixels_or_degrees='pixels',
                dim=0)),
            'microsaccade_shift_y_pixels': ('presentation', self.unpack_microsaccade_coords(
                np.unique(stimuli_paths),
                pixels_or_degrees='pixels',
                dim=1)),
            'microsaccade_shift_x_degrees': ('presentation', self.unpack_microsaccade_coords(
                np.unique(stimuli_paths),
                pixels_or_degrees='degrees',
                dim=0)),
            'microsaccade_shift_y_degrees': ('presentation', self.unpack_microsaccade_coords(
                np.unique(stimuli_paths),
                pixels_or_degrees='degrees',
                dim=1))
        }

    @staticmethod
    def convert_pixels_to_degrees(pixel_coords: Tuple[float, float], pixels_per_degree: float) -> Tuple[float, float]:
        degrees_x = pixel_coords[0] / pixels_per_degree
        degrees_y = pixel_coords[1] / pixels_per_degree
        return degrees_x, degrees_y

    @staticmethod
    def remove_temporary_files(temporary_file_paths: List[str]) -> None:
        """
        This function is used to manually remove all temporary file paths. We do this instead of using implicit
        python garbage collection to 1) ensure that tensorflow models have access to temporary files when needed;
        2) to make the point at which temporary files are removed explicit.
        """
        for temporary_file_path in temporary_file_paths:
            if isinstance(temporary_file_path, str):  # do not try to remove loaded images
                try:
                    os.remove(temporary_file_path)
                except FileNotFoundError:
                    pass

    @staticmethod
    def translate(image: np.array, shift: Tuple[float, float], image_shape: Tuple[int, int],
                  image_is_channels_first: bool) -> np.array:
        rows, cols = image_shape
        # translation matrix
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])

        if image_is_channels_first:
            image = np.transpose(image, (1, 2, 0))  # cv2 expects channels last
        # Apply translation, filling new line(s) with line(s) closest to it(them).
        translated_image = cv2.warpAffine(image, M, (cols, rows), flags=cv2.INTER_LINEAR,  # for sub-pixel shifts
                                          borderMode=cv2.BORDER_REPLICATE)
        if image_is_channels_first:
            translated_image = np.transpose(translated_image, (2, 0, 1))  # convert the image back to channels-first
        return translated_image

    @staticmethod
    def get_image_with_shape(image: np.ndarray) -> Tuple[np.array, Tuple[int, int], bool]:
        _, rows, cols, = image.shape  # pytorch uses channels, height, width
        image_is_channels_first = True
        return image, (rows, cols), image_is_channels_first

    @staticmethod
    def reshape_microsaccaded_images(images: List) -> Union[List[str], np.ndarray]:
        if any(isinstance(image, str) for image in images):
            return images
        return np.stack(images, axis=0)


def change_dict(d, change_function, keep_name=False, multithread=False):
    if not multithread:
        map_fnc = map
    else:
        pool = ThreadPool()
        map_fnc = pool.map

    def apply_change(layer_values):
        layer, values = layer_values
        values = change_function(values) if not keep_name else change_function(layer, values)
        return layer, values

    results = map_fnc(apply_change, d.items())
    results = OrderedDict(results)
    if multithread:
        pool.close()
    return results


def lstrip_local(path):
    parts = path.split(os.sep)
    try:
        start_index = parts.index('.brainio')
    except ValueError:  # not in list -- perhaps custom directory
        return path
    path = os.sep.join(parts[start_index:])
    return path


def stimulus_paths_of(stimulus_set):
    """One image path per row: from ``stimulus_paths`` (packaged sets) or, for a
    set built from a table, from its ``image_path`` column."""
    if getattr(stimulus_set, 'stimulus_paths', None) is not None:
        return [str(stimulus_set.get_stimulus(stimulus_id)) for stimulus_id in stimulus_set['stimulus_id']]
    if 'image_path' in stimulus_set.columns:
        return [str(path) for path in stimulus_set['image_path']]
    raise ValueError(f"This stimulus set names no image files. Add an 'image_path' column "
                     f"with one file path per row (columns present: {list(stimulus_set.columns)}).")


def attach_stimulus_set_meta(assembly, stimulus_set, number_of_trials: int, require_variance: bool = False):
    stimulus_paths = stimulus_paths_of(stimulus_set)
    stimulus_paths = [lstrip_local(path) for path in stimulus_paths]
    assembly_paths = [lstrip_local(path) for path in assembly['stimulus_path'].values]

    # when microsaccades are used, we repeat stimulus_paths number_of_trials times to correctly populate the dim
    if require_variance:
        replication_factor = number_of_trials
    else:
        replication_factor = 1
    repeated_stimulus_paths = np.repeat(stimulus_paths, replication_factor)
    assert (np.array(assembly_paths) == np.array(repeated_stimulus_paths)).all()
    repeated_stimulus_ids = np.repeat(stimulus_set['stimulus_id'].values, replication_factor)

    assembly = assembly.reset_index('presentation')
    assembly['stimulus_path'] = ('presentation', repeated_stimulus_ids)
    assembly = assembly.rename({'stimulus_path': 'stimulus_id'})

    all_columns = []
    for column in stimulus_set.columns:
        repeated_values = np.repeat(stimulus_set[column].values, replication_factor)
        assembly = assembly.assign_coords({column: ('presentation', repeated_values)})  # assign multiple coords at once
        all_columns.append(column)

    presentation_coords = all_columns + [coord for coord, dims, values in walk_coords(assembly['presentation'])]
    assembly = assembly.set_index(presentation=list(set(presentation_coords)))  # assign MultiIndex
    return assembly


class HookHandle:
    next_id = 0

    def __init__(self, hook_dict):
        self.hook_dict = hook_dict
        self.id = HookHandle.next_id
        HookHandle.next_id += 1
        self._saved_hook = None

    def remove(self):
        hook = self.hook_dict[self.id]
        del self.hook_dict[self.id]
        return hook

    def disable(self):
        self._saved_hook = self.remove()

    def enable(self):
        self.hook_dict[self.id] = self._saved_hook
        self._saved_hook = None


def flatten(layer_output, return_index=False):
    flattened = layer_output.reshape(layer_output.shape[0], -1)
    if not return_index:
        return flattened

    def cartesian_product_broadcasted(*arrays):
        """
        http://stackoverflow.com/a/11146645/190597
        """
        broadcastable = np.ix_(*arrays)
        broadcasted = np.broadcast_arrays(*broadcastable)
        dtype = np.result_type(*arrays)
        rows, cols = functools.reduce(np.multiply, broadcasted[0].shape), len(broadcasted)
        out = np.empty(rows * cols, dtype=dtype)
        start, end = 0, rows
        for a in broadcasted:
            out[start:end] = a.reshape(-1)
            start, end = end, end + rows
        return out.reshape(cols, rows).T

    index = cartesian_product_broadcasted(*[np.arange(s, dtype='int') for s in layer_output.shape[1:]])
    return flattened, index


# The loop of the pictures is assigned after the class body: the store key of an extraction hashes the source text of the
# class (``implementation_config`` of core), and this loop gives the values of the present loop, so the keys stay.
_present_activations_batched = ActivationsExtractorHelper._get_activations_batched


class RowwiseMarkError(ValueError):
    """A preprocessing carries the rowwise mark, but two calls on the same batch give different values."""


# The marked callables whose first-batch probe passed, by identity as the mark: the key is ``id``, and an entry counts
# only when its live value is the same object. So no ``__eq__`` or ``__hash__`` of a callable is called, and an object
# that takes the ``id`` of a collected one is not taken for it.
_PROBED = weakref.WeakValueDictionary()


def _probed(function) -> bool:
    return _PROBED.get(id(function)) is function


def _remember_probe(function):
    _PROBED[id(function)] = function


def _weakly_referable(function) -> bool:
    try:
        weakref.ref(function)
    except TypeError:
        return False
    return True


def _rowwise(function) -> bool:
    """True when ``function`` carries the mark of a function without hidden state: its attribute
    ``__brainscore_rowwise__`` is the function itself. A partial, a wrapper or an override of a marked function has no
    mark."""
    return getattr(function, '__brainscore_rowwise__', None) is function


def _same_bits(first, second) -> bool:
    """True when two prepared batches are equal bit for bit: arrays, tensors and strings, and lists, tuples and
    mappings of them. A form that numpy cannot read counts as not equal."""
    if type(first) is not type(second):
        return False
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(map(_same_bits, first, second))
    if isinstance(first, Mapping):
        return first.keys() == second.keys() and all(_same_bits(first[key], second[key]) for key in first)
    try:
        first, second = np.asarray(first), np.asarray(second)
    except Exception:
        return False
    if first.dtype != second.dtype or first.shape != second.shape or first.dtype.hasobject:
        return False
    return first.tobytes() == second.tobytes()


def _get_activations_batched(self, paths, layers, batch_size: int, require_variance: bool):
    """The present loop, with the preprocessing of the batches made in worker threads ahead of the network when the
    preprocessing carries the mark. With ``require_variance``, more than one trial, no mark, or a marked callable that
    cannot have a weak reference (its probe could not be kept), the present loop runs.
    At the first use of a marked function, its first batch is prepared in this thread and in a worker: when the two
    differ, the mark is false, and ``RowwiseMarkError`` is raised before the network runs. No fallback runs: the two
    calls can have changed the state of the function, so a fallback could give other values than the function without
    the mark. The check is a probe of the first batch of the first use, not a proof that the function has no state.
    A function whose probe passed (kept by identity) is not probed again, so a call of the same extractor from a batch
    hook (the corpus pass of ``LayerPCA``, which turns its hook off for the time of that call) raises no error that the
    present loop would not raise. No attribute of the extractor changes, so a batch hook that reads the extractor or calls it again
    sees the extractor as it is."""
    prepare = self.preprocess
    batches = [paths[start:start + batch_size] for start in range(0, len(paths), batch_size)]
    if (require_variance or self._microsaccade_helper.number_of_trials != 1 or not batches
            or not _rowwise(prepare) or not _weakly_referable(prepare)):
        return _present_activations_batched(self, paths, layers, batch_size, require_variance)

    def padded(batch):
        return prepare(self._pad(batch, batch_size)[0])

    probe = not _probed(prepare)
    if probe:
        with Ahead(padded, batches[:1], workers=1) as check:
            first = _without_stop(padded, batches[0])
            if not _same_bits(first, check.next()):
                raise RowwiseMarkError(
                    f"The preprocessing {getattr(prepare, '__qualname__', prepare)!r} carries the rowwise mark, but two "
                    f"calls on the first batch gave different values, so it has hidden state. Remove the mark from it.")
        _remember_probe(prepare)
    layer_activations = None
    with Ahead(padded, batches[1:] if probe else batches) as ready:
        for index, batch_inputs in enumerate(tqdm(batches, unit_scale=batch_size, desc="activations")):
            preprocessed_inputs = first if probe and index == 0 else ready.next()
            first = None
            inputs, num_padding = self._pad(batch_inputs, batch_size)
            preprocessed_inputs = self._microsaccade_helper.translate_images(
                images=preprocessed_inputs, image_paths=inputs, trial_number=0, require_variance=False)
            activations = self.get_activations(preprocessed_inputs, layers)
            assert isinstance(activations, OrderedDict)
            activations = self._unpad(activations, num_padding)
            batch_activations = OrderedDict(
                (layer_name, np.concatenate([layer_output])) for layer_name, layer_output in activations.items())
            for hook in self._batch_activations_hooks.copy().values():
                batch_activations = hook(batch_activations)
            if layer_activations is None:
                layer_activations = OrderedDict(
                    (layer_name, np.empty((len(paths),) + layer_output.shape[1:], dtype=layer_output.dtype))
                    for layer_name, layer_output in batch_activations.items())
            presentation_start = index * batch_size
            presentation_end = presentation_start + batch_activations[layers[0]].shape[0]
            for layer_name, layer_output in batch_activations.items():
                layer_activations[layer_name][presentation_start:presentation_end] = layer_output
    self._logger.debug("All batches written to preallocated arrays")
    return layer_activations


ActivationsExtractorHelper._get_activations_batched = _get_activations_batched
