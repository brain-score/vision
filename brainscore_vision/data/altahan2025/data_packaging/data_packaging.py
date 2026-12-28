"""
Packages the rotation experiments of Al-Tahan et al. (CCN 2025) for Brain-Score.

Source: https://github.com/haideraltahan/ORBIT

- 16-way forced choice object categorization (same 16 categories as Geirhos et al. 2021)
- 160 rendered 3D objects (10 per category), each shown at 8 angles around one axis = 1280 images per axis
- every participant saw all 1280 images of a single axis exactly once
- trials without a response within the 1.5 s response window are stored as `NO_RESPONSE` and count as incorrect

Usage: python data_packaging.py <path to ORBIT> <output directory> [axis ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
from brainscore_core.supported_data_standards.brainio.packaging import package_data_assembly_locally, \
    package_stimulus_set_locally
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

AXES = ['x', 'y', 'z']
NUM_SUBJECTS = {'x': 39, 'y': 36, 'z': 37}
NUM_IMAGES = 1280
NO_RESPONSE = 'no_response'
BACKGROUND = (128, 128, 128)  # the images' own background; the experiment was run on a grey screen


def load_trials(orbit: Path, axis: str) -> pd.DataFrame:
    trials = pd.read_feather(orbit / 'outputs' / 'model_performances' / 'participants.f')
    trials = trials[trials['augmentation'] == f'hval/object_rotation_{axis}'].copy()
    trials['object_id'] = trials['model_name3d']
    trials['truth'] = trials['object_id'].str.rsplit('_', n=1).str[0]
    trials['angle'] = trials[f'objRot{axis.upper()}'].astype(int)
    trials['stimulus_id'] = f'rotation_{axis}_' + trials['object_id'] + '_' + trials['angle'].map('{:03d}'.format)
    trials['choice'] = trials['predictions'].replace('', NO_RESPONSE)
    assert ((trials['choice'] == trials['truth']) == trials['correctness'].astype(bool)).all()
    assert trials['participantID'].str.fullmatch(r'sub-\d{3}').all(), "participant IDs must be anonymized"
    return trials


def collect_stimuli(orbit: Path, axis: str, trials: pd.DataFrame, image_directory: Path) -> StimulusSet:
    image_directory.mkdir(parents=True, exist_ok=True)
    columns = ['stimulus_id', 'truth', 'object_id', 'angle', 'image_name']
    stimuli = trials[columns].drop_duplicates().sort_values('stimulus_id').reset_index(drop=True)
    stimulus_paths = {}
    for stimulus in stimuli.itertuples():
        source = orbit / 'data' / 'tdw' / 'hval' / f'object_rotation_{axis}' / stimulus.truth / stimulus.object_id
        # the rendering log has to agree with the angle stored with the human responses
        log = pd.read_csv(source / 'result.csv').set_index('id')
        assert log.loc[int(stimulus.image_name), f'objRot{axis.upper()}'] == stimulus.angle
        # some renders have semi-transparent pixels: flatten them so that models see what participants saw
        image = Image.open(source / f'{stimulus.image_name}.png').convert('RGBA')
        flat = Image.new('RGBA', image.size, BACKGROUND + (255,))
        flat.alpha_composite(image)
        target = image_directory / f'{stimulus.stimulus_id}.png'
        flat.convert('RGB').save(target)
        stimulus_paths[stimulus.stimulus_id] = str(target)
    stimuli['condition'] = stimuli['angle'].map('rot{:03d}'.format)  # string, stays a string when read from csv
    stimuli['rotation_axis'] = axis
    stimuli = StimulusSet(stimuli.drop(columns='image_name'))
    stimuli.stimulus_paths = stimulus_paths
    stimuli.name = f'AlTahan2025.rotation_{axis}'
    assert len(stimuli) == stimuli['stimulus_id'].nunique() == NUM_IMAGES
    assert stimuli['truth'].nunique() == 16 and (stimuli.groupby(['truth', 'condition']).size() == 10).all()
    return stimuli


def collect_assembly(axis: str, trials: pd.DataFrame) -> BehavioralAssembly:
    trials = trials.sort_values(['participantID', 'trial_idx'])
    # truth and condition are stimulus-specific and merged in from the stimulus set when loading
    assembly = BehavioralAssembly(
        trials['choice'].values.astype(str),
        coords={
            'stimulus_id': ('presentation', trials['stimulus_id'].values.astype(str)),
            'subject': ('presentation', trials['participantID'].values.astype(str)),
            'trial': ('presentation', trials['trial_idx'].values.astype(int)),
            'block': ('presentation', trials['block_idx'].values.astype(int)),
            'response_time': ('presentation', trials['reaction_time'].values.astype(float)),
            'correct': ('presentation', trials['correctness'].values.astype(int)),
        },
        dims=['presentation'])
    assembly.name = f'AlTahan2025.rotation_{axis}'
    assert len(np.unique(assembly['subject'])) == NUM_SUBJECTS[axis]
    assert len(assembly) == NUM_SUBJECTS[axis] * NUM_IMAGES
    return assembly


def main(orbit, output, *axes):
    orbit, output = Path(orbit), Path(output)
    for axis in axes or AXES:
        trials = load_trials(orbit, axis)
        stimuli = collect_stimuli(orbit, axis, trials, output / 'images' / f'rotation_{axis}')
        assembly = collect_assembly(axis, trials)
        info = {'stimulus_set': package_stimulus_set_locally(stimuli, stimuli.name, downloads_path=output),
                'assembly': package_data_assembly_locally(assembly, assembly.name, stimuli.name,
                                                          assembly_class_name='BehavioralAssembly',
                                                          downloads_path=output)}
        (output / f'package_info_rotation_{axis}.json').write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
