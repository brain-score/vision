"""
Packages the rotation and background experiments of Al-Tahan et al. (CCN 2025) for Brain-Score.

Source: https://github.com/haideraltahan/ORBIT

- 16-way forced choice object categorization, with the categories of 16-class-ImageNet (Geirhos et al. 2018)
- 160 rendered 3D objects (10 per category), each shown at 8 levels of one transformation = 1280 images per experiment:
    - rotation_x, rotation_y, rotation_z: 8 angles around one axis
    - background_change: 8 backgrounds. Background 1 is plain gray. The others are colored noise and scenes, some of
      which are typical for the category; which scene a number refers to differs between categories, and the noise is
      background 2 for all categories except oven, where it is background 8.
- every participant took part in a single experiment and saw all of its 1280 images exactly once
- trials without a response within the 1.5 s response window are stored as `NO_RESPONSE` and count as incorrect

Usage: python data_packaging.py <path to ORBIT> <output directory> [experiment ...]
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

NUM_SUBJECTS = {'rotation_x': 39, 'rotation_y': 36, 'rotation_z': 37, 'background_change': 39}
NUM_IMAGES = 1280
NO_RESPONSE = 'no_response'
BACKGROUND = (128, 128, 128)  # the images' own background; the experiment was run on a grey screen


def describe(experiment: str) -> dict:
    """ Names used in ORBIT: directory of the images, column with the level, and our name and format for the level """
    if experiment == 'background_change':
        return dict(directory='background_change', column='bkgImageInstance', level='background',
                    id_format='{:d}', condition_format='bkg{:d}')
    axis = experiment[len('rotation_'):]
    return dict(directory=f'object_rotation_{axis}', column=f'objRot{axis.upper()}', level='angle',
                id_format='{:03d}', condition_format='rot{:03d}')


def load_trials(orbit: Path, experiment: str) -> pd.DataFrame:
    names = describe(experiment)
    trials = pd.read_feather(orbit / 'outputs' / 'model_performances' / 'participants.f')
    trials = trials[trials['augmentation'] == f"hval/{names['directory']}"].copy()
    trials['object_id'] = trials['model_name3d']
    trials['truth'] = trials['object_id'].str.rsplit('_', n=1).str[0]
    trials[names['level']] = trials[names['column']].astype(int)
    trials['stimulus_id'] = f'{experiment}_' + trials['object_id'] + '_' + \
                            trials[names['level']].map(names['id_format'].format)
    trials['choice'] = trials['predictions'].replace('', NO_RESPONSE)
    assert ((trials['choice'] == trials['truth']) == trials['correctness'].astype(bool)).all()
    assert trials['participantID'].str.fullmatch(r'sub-\d{3}').all(), "participant IDs must be anonymized"
    return trials


def collect_stimuli(orbit: Path, experiment: str, trials: pd.DataFrame, image_directory: Path) -> StimulusSet:
    names = describe(experiment)
    image_directory.mkdir(parents=True, exist_ok=True)
    columns = ['stimulus_id', 'truth', 'object_id', names['level'], 'image_name']
    stimuli = trials[columns].drop_duplicates().sort_values('stimulus_id').reset_index(drop=True)
    stimulus_paths = {}
    for stimulus in stimuli.itertuples():
        source = orbit / 'data' / 'tdw' / 'hval' / names['directory'] / stimulus.truth / stimulus.object_id
        # the rendering log has to agree with the level stored with the human responses
        log = pd.read_csv(source / 'result.csv').set_index('id')
        assert log.loc[int(stimulus.image_name), names['column']] == getattr(stimulus, names['level'])
        # some renders have semi-transparent pixels: flatten them so that models see what participants saw
        image = Image.open(source / f'{stimulus.image_name}.png').convert('RGBA')
        flat = Image.new('RGBA', image.size, BACKGROUND + (255,))
        flat.alpha_composite(image)
        target = image_directory / f'{stimulus.stimulus_id}.png'
        flat.convert('RGB').save(target)
        stimulus_paths[stimulus.stimulus_id] = str(target)
    # string, stays a string when read from csv
    stimuli['condition'] = stimuli[names['level']].map(names['condition_format'].format)
    if experiment.startswith('rotation_'):
        stimuli['rotation_axis'] = experiment[len('rotation_'):]
    stimuli = StimulusSet(stimuli.drop(columns='image_name'))
    stimuli.stimulus_paths = stimulus_paths
    stimuli.name = f'AlTahan2025.{experiment}'
    assert len(stimuli) == stimuli['stimulus_id'].nunique() == NUM_IMAGES
    assert stimuli['truth'].nunique() == 16 and (stimuli.groupby(['truth', 'condition']).size() == 10).all()
    return stimuli


def collect_assembly(experiment: str, trials: pd.DataFrame) -> BehavioralAssembly:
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
    assembly.name = f'AlTahan2025.{experiment}'
    assert len(np.unique(assembly['subject'])) == NUM_SUBJECTS[experiment]
    assert len(assembly) == NUM_SUBJECTS[experiment] * NUM_IMAGES
    return assembly


def main(orbit, output, *experiments):
    orbit, output = Path(orbit), Path(output)
    for experiment in experiments or NUM_SUBJECTS:
        trials = load_trials(orbit, experiment)
        stimuli = collect_stimuli(orbit, experiment, trials, output / 'images' / experiment)
        assembly = collect_assembly(experiment, trials)
        info = {'stimulus_set': package_stimulus_set_locally(stimuli, stimuli.name, downloads_path=output),
                'assembly': package_data_assembly_locally(assembly, assembly.name, stimuli.name,
                                                          assembly_class_name='BehavioralAssembly',
                                                          downloads_path=output)}
        (output / f'package_info_{experiment}.json').write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
