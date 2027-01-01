from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
from brainscore_core.supported_data_standards.brainio.s3 import load_assembly_from_s3, load_stimulus_set_from_s3
from brainscore_vision import data_registry, load_stimulus_set, stimulus_set_registry

BIBTEX = """@inproceedings{al-tahan2025robustness,
    title     = {Robustness to 3D Object Transformations in Humans and Image-Based Deep Neural Networks},
    author    = {Haider Al-Tahan and Farzad Shayanfar and Ehsan Tousi and Marieke Mur},
    booktitle = {8th Annual Conference on Cognitive Computational Neuroscience},
    year      = {2025},
    url       = {https://openreview.net/forum?id=C8q5hu7WH7}
}"""

BUCKET = 'brainscore-storage/brainscore-vision/data/user_873'

# rotation around the x axis
stimulus_set_registry['AlTahan2025.rotation_x'] = lambda: load_stimulus_set_from_s3(
    identifier='AlTahan2025.rotation_x',
    bucket=BUCKET,
    csv_sha1='22664dba6c3563d68a9f7d2884aae790c3da4338',
    zip_sha1='a4c71f25a4395988dfd1a533abc3e12472f9767a',
    csv_version_id='bI9CF.x468QiwFJzPRfXi5mQ9uMXkpWt',
    zip_version_id='WdYqaJEP_xNqjZXKcv5RW_V6MKQ6_kg8')

data_registry['AlTahan2025.rotation_x'] = lambda: load_assembly_from_s3(
    identifier='AlTahan2025.rotation_x',
    version_id='wBOMkqSZ3IDYsf7h8uk0e0bqlqji2i9u',
    sha1='38155e5fc63d114cf994c24e0ed18d25f47aab06',
    bucket=BUCKET,
    cls=BehavioralAssembly,
    stimulus_set_loader=lambda: load_stimulus_set('AlTahan2025.rotation_x'))

# rotation around the y axis
stimulus_set_registry['AlTahan2025.rotation_y'] = lambda: load_stimulus_set_from_s3(
    identifier='AlTahan2025.rotation_y',
    bucket=BUCKET,
    csv_sha1='cb4c800b097e0e88338acd4c2dab53f8c01e3fda',
    zip_sha1='847ad0817f5a9a857a1f0e84fbf69db7817d0c79',
    csv_version_id='EbZbMmtPB4nd4MaJIRXBCI2MknBlLNzJ',
    zip_version_id='JvuchFlez3Kb9NXjrpKNBC01wFMsIufv')

data_registry['AlTahan2025.rotation_y'] = lambda: load_assembly_from_s3(
    identifier='AlTahan2025.rotation_y',
    version_id='86soUA4UpFGf9ZXz_38TnYgrsV8Oqe9e',
    sha1='33276ba42378e2085ad2d975eb0a7f7d29b073db',
    bucket=BUCKET,
    cls=BehavioralAssembly,
    stimulus_set_loader=lambda: load_stimulus_set('AlTahan2025.rotation_y'))

# rotation around the z axis
stimulus_set_registry['AlTahan2025.rotation_z'] = lambda: load_stimulus_set_from_s3(
    identifier='AlTahan2025.rotation_z',
    bucket=BUCKET,
    csv_sha1='8e9b07b9a548d66475ea6a6a4c997e30bd310206',
    zip_sha1='f0cbc76082ff60bec458396496a627db2ea4f594',
    csv_version_id='YHXh.Bzpib6m0k9T1LLkIWlCEZUuOhb5',
    zip_version_id='spVG.YRp1ED.syYJDAGwksCMAXtOXooN')

data_registry['AlTahan2025.rotation_z'] = lambda: load_assembly_from_s3(
    identifier='AlTahan2025.rotation_z',
    version_id='s7QAcm.iX.B7Hgp47lh2l7jELwqHLDZF',
    sha1='903b76c5d6fce8461fc7319561364fb0d3dbaf3b',
    bucket=BUCKET,
    cls=BehavioralAssembly,
    stimulus_set_loader=lambda: load_stimulus_set('AlTahan2025.rotation_z'))

# change of background
stimulus_set_registry['AlTahan2025.background_change'] = lambda: load_stimulus_set_from_s3(
    identifier='AlTahan2025.background_change',
    bucket=BUCKET,
    csv_sha1='73c9e763cc80d5ddc39ad73f682cb6104fa987d3',
    zip_sha1='551fd23cfd6f329bb79309da3e66c5cd2b1a6342',
    csv_version_id='HFucBV1cerBIT9hQTypvz33QmmLZi.1z',
    zip_version_id='wBG0RBnYY5.QZdquYYnAc9f4JE967Jb5')

data_registry['AlTahan2025.background_change'] = lambda: load_assembly_from_s3(
    identifier='AlTahan2025.background_change',
    version_id='Lynb6Pnjibu8Yjxu7q_YnQfj58dB.rms',
    sha1='097ddb2079a097ea5861caf0205b14d53dfd3661',
    bucket=BUCKET,
    cls=BehavioralAssembly,
    stimulus_set_loader=lambda: load_stimulus_set('AlTahan2025.background_change'))
