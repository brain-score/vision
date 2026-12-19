"""LAION-fMRI Brain-Score benchmark.

Wraps the LAION-fMRI 7T volumetric dataset (Zerbe et al., VSS 2026) using the
bundled re:vision train/test splits (`tau`, `ood`, `cluster_k5_*`, plus per-OOD-category
sub-variants) on the Allen2022-style **shared pool** (1,492 stimuli seen by every
subject). Mirrors `Hebart2023_fmri` and `Allen2022_fmri` in benchmark structure.

Data design: ONE assembly per subject is registered in the data registry (e.g.
`Zerbe2026_fmri_full_sub-01`); the benchmark loader iterates subjects, applies split +
region + NC filters per subject, then concatenates the small filtered slices on the
presentation dim only. Avoids materializing a 5+ GB NaN-padded cross-subject matrix
in RAM (which OOMed during development).

For cluster CV the `KFoldNeuralBenchmark` wrapper runs each of the 5 cluster folds as a
child `TrainTestNeuralBenchmark` and aggregates with mean + per-fold detail in attrs.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

from brainscore_vision import load_dataset, load_metric, load_stimulus_set
from brainscore_vision.benchmark_helpers.multi_subject import (
    WRAPPER_N_BOOTSTRAP,
    KFoldNeuralBenchmark,
    MultiSubjectNeuralBenchmark,
    _release,
    block_diagonal_concat,
)
from brainscore_vision.benchmark_helpers.neural_common import (
    RSABenchmark,
    TrainTestNeuralBenchmark,
    average_repetition,
    filter_reliable_neuroids,
)
from brainscore_vision.benchmarks import BenchmarkBase
from brainscore_vision.metric_helpers.bootstrap_error import (
    attach_error,
    declare_no_error,
)
from brainscore_vision.utils import LazyLoad

# 21 log-spaced alphas covering 1e-10 to 1e10. Wider range than the brain-score
# default ALPHA_LIST so RidgeCV catches extreme regularization needs for very
# wide-feature models without disrupting other benchmarks' alpha conventions.
LAION_ALPHA_LIST = [10.0**i for i in range(-10, 11)]


# brainscore_core.submission.database.parse_bib accepts a single BibTeX entry.
# Prince et al. 2022 (GLMsingle) preprocessing citation is kept in METHODS.md.
BIBTEX = """@inproceedings{zerbe_laion-fmri_2026,
    title = {{LAION}-{fMRI}: A densely sampled 7T-fMRI dataset providing broad coverage of natural image diversity},
    author = {Zerbe, Josefine and Roth, Johannes and Mell, Maggie Mae and Herholz, Peer and Knapen, Tomas and Hebart, Martin N.},
    year = {2026},
    booktitle = {Vision Sciences Society Annual Meeting},
}"""

# Stimuli rendered 1000x1000 px on a BenQ-mirrored PROpixx projection at ~165 cm viewing distance
# -> 9.2 x 9.2 degrees of visual angle (LAION-fMRI experimental design docs).
VISUAL_DEGREES = 9.2

# Voxels with nc_12rep below this value are dropped before scoring.
# 30% retains majority of voxels per region for sub-01 (validated 2026-05-18).
NOISE_CEILING_THRESHOLD = 0.3 * 100

# Pool used by laion_fmri.splits when computing train/test masks.
# "all-subjects" pool: concatenate per-subject pools. Each subject's split set is the
# union of their per-subject pool plus the shared pool, so we mask against `sub-XX`
# for that subject's trials.
REGIONS = ("V1", "V2", "V3", "V4", "IT", "IT_full")
# `IT_full` runtime alias = `V4 ∪ IT` — approximates raw `laion-ventral` (the dataset
# authors' broader ventral mask) since 97.8% of hV4 voxels live inside laion-ventral.
# Our default `IT` uses `laion-ventral \ retinotopic` (matches NSD/Algonauts
# streams_ventral convention). Per the LAION-fMRI manual, "mutual exclusivity within
# set, overlap permitted across sets" — both definitions are valid; we expose both.
_RUNTIME_REGION_ALIAS = {
    "IT_full": ("V4", "IT"),
}
# When a benchmark's `region` doesn't appear in a model's region_layer_map, we
# substitute this canonical name for the model-side lookup. The benchmark identifier
# still carries the original (e.g. `IT_full`), but `candidate.start_recording(...)` uses
# the canonical region so existing model layer-maps keep working.
_MODEL_REGION_CANONICAL = {
    "IT_full": "IT",
}

OOD_TYPES = (
    "shape",
    "relations",
    "unusual",
    "cropped",
    "selfmade",
    "gaudy",
    "illusion-classic",
    "gabor",
    "illusion-natural",
)

SIMPLE_SPLITS = ("tau", "ood") + tuple(f"ood_{t}" for t in OOD_TYPES)
KFOLD_SPLITS = ("cluster_k5",)
ALL_SPLITS = SIMPLE_SPLITS + KFOLD_SPLITS

# Subjects included in the cross-subject shared-pool benchmark. Mirrors the
# `SUBJECTS` tuple in `data/laion_fmri/__init__.py` — keep in sync.
DEFAULT_SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")


def _peak_aggregation_for_pool(dataset_prefix: str, subjects) -> float:
    """Per-subject memory aggregation factor for the multi-subject wrappers.

    Persubject pool: each subject has disjoint stimuli → activation caches do
    not hit across subjects → peak ≈ N × per-subject peak. METHODS.md reports
    ~4× empirically; ``len(subjects)`` is a conservative upper bound.
    Shared pool: stimuli are common → caches hit → peak ≈ one subject.
    """
    return float(len(subjects)) if "persubject" in dataset_prefix else 1.0


# ──────────────────────────────────────────────────────────────────────────
# Assembly loader (per-subject load + concat-on-presentation)
# ──────────────────────────────────────────────────────────────────────────


def _resolve_split(split: str) -> tuple[str, tuple[str, ...] | None]:
    """Map a benchmark-side split name to (canonical_split, ood_types_filter).

    Examples:
      tau                  -> ("tau", None)
      ood                  -> ("ood", None)
      ood_shape            -> ("ood", ("shape",))
      cluster_k5_0         -> ("cluster_k5_0", None)
    """
    if split.startswith("ood_") and split != "ood":
        return "ood", (split[len("ood_") :],)
    return split, None


def _split_mask_for_subject(
    trials: pd.DataFrame, split: str, pool: str = "shared"
) -> tuple[np.ndarray, np.ndarray]:
    """Compute train/test masks for one subject's trials using the named re:vision pool.

    `pool="shared"` uses the cross-subject 1,492-image pool (Allen2022-style).
    `pool="sub-XX"` uses that subject's full 5,833-image pool (1,121 shared + 4,712 unique).
    """
    from laion_fmri.splits import get_split_masks

    canonical_split, ood_filter = _resolve_split(split)
    kw = {"ood_types": list(ood_filter)} if ood_filter is not None else {}
    return get_split_masks(trials, canonical_split, pool=pool, **kw)


# _block_diagonal_concat, KFoldNeuralBenchmark, and MultiSubjectNeuralBenchmark
# were extracted to brainscore_vision.benchmark_helpers.multi_subject so other
# block-diagonal multi-subject benchmarks can reuse them. See that module for
# the LAION-fMRI-specific coord defaults this benchmark relies on.


def _load_one_subject(
    sub_id: str,
    region: str,
    split: str,
    side: str,
    dataset_prefix: str,
    noise_ceiling_threshold: float,
    noise_ceiling_coord: str,
) -> xr.DataArray:
    """Load one subject's shared-pool slice, filtered down to (region, split, side).

    Heavy data stays subject-local: load -> filter neuroids by NC -> select region ->
    apply split mask -> return small slice. Peak per-subject memory ~150 MB.
    """
    full = load_dataset(f"{dataset_prefix}_full_{sub_id}")
    full = filter_reliable_neuroids(full, noise_ceiling_threshold, noise_ceiling_coord)
    # Resolve runtime aliases (e.g. IT_full = V4 ∪ IT) into a union of stored regions.
    if region in _RUNTIME_REGION_ALIAS:
        keep_regions = _RUNTIME_REGION_ALIAS[region]
        mask = np.isin(full["region"].values, keep_regions)
        full = full.isel(neuroid=np.flatnonzero(mask))
    else:
        full = full.sel(region=region)
    full.load()
    # `sel(region=...)` collapses the `region` level out of the neuroid MultiIndex,
    # and `isel(neuroid=...)` keeps it with mixed values. To re-stamp `region` as a
    # uniform per-neuroid coord pointing at the *requested* benchmark region, we must
    # first drop the old `region` level from the MultiIndex (if present) before
    # assign_coords. Otherwise xarray refuses ("cannot drop or update coordinate that
    # would corrupt the index").
    if "region" in (
        full.indexes.get("neuroid").names if "neuroid" in full.indexes else ()
    ):
        # Reset the index, drop region, rebuild without it
        kept_levels = [lv for lv in full.indexes["neuroid"].names if lv != "region"]
        full = full.reset_index("neuroid").drop_vars("region", errors="ignore")
        if kept_levels:
            full = full.set_index(neuroid=kept_levels)
    elif "region" in full.coords:
        full = full.drop_vars("region")
    full = full.assign_coords(
        region=("neuroid", np.full(full.sizes["neuroid"], region, dtype=object))
    )
    if "time_bin" in full.dims:
        full = full.isel(time_bin=0)

    trials = pd.DataFrame(
        {
            "label": full["stimulus_id"].values,
            "repetition": full["repetition"].values
            if "repetition" in full.coords
            else 0,
        }
    )
    # Pool depends on dataset_prefix:
    #   "Zerbe2026_fmri"           → "shared" pool (1,492 stimuli)
    #   "Zerbe2026_fmri_persubject" → that subject's pool (5,833 stimuli)
    pool = sub_id if "persubject" in dataset_prefix else "shared"
    train_mask, test_mask = _split_mask_for_subject(trials, split, pool=pool)
    mask = train_mask if side == "train" else test_mask
    if not mask.any():
        raise ValueError(
            f"Empty {side} slice for {sub_id}, region={region}, split={split}, pool={pool}."
        )
    return full.isel(presentation=np.flatnonzero(mask))


def load_assembly(
    region: str,
    split: str,
    side: str,
    average_repetitions: bool,
    dataset_prefix: str = "Zerbe2026_fmri",
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
):
    """Load one slice (train or test) of the cross-subject shared-pool assembly.

    Loads each subject's per-subject .nc, applies region + split + NC filters in-place,
    then concatenates the small filtered slices on the presentation dim. Because each
    subject's neuroids are independent (different physical voxels), the concat uses an
    outer join on neuroid -> the resulting matrix is NaN off the per-subject block
    diagonal. `TrainTestNeuralBenchmark(alpha_coord='subject')` slices both dims by
    subject_id before fitting, recovering dense per-subject matrices.
    """
    per_subject_slices: list[xr.DataArray] = []
    for sub_id in subjects:
        sliced = _load_one_subject(
            sub_id=sub_id,
            region=region,
            split=split,
            side=side,
            dataset_prefix=dataset_prefix,
            noise_ceiling_threshold=noise_ceiling_threshold,
            noise_ceiling_coord=noise_ceiling_coord,
        )
        per_subject_slices.append(sliced)

    # Manual block-diagonal concat:
    #   xr.concat with `join='outer'` on the neuroid dim broadcasts our 1D `region`
    #   coord to 2D because the MultiIndex tuples differ across subjects. Stitch the
    #   combined matrix by hand instead — placing each subject's data on its own
    #   neuroid block and leaving off-diagonal positions as NaN.
    combined = block_diagonal_concat(per_subject_slices)

    # Brain-Score's TrainTestNeuralBenchmark requires a `time_bin` dim with start/end
    # coords; fMRI has a single timepoint so add a singleton.
    combined = combined.expand_dims(time_bin=1).assign_coords(
        time_bin_start=("time_bin", [0]),
        time_bin_end=("time_bin", [0]),
        neuroid_id=("neuroid", np.arange(combined.sizes["neuroid"], dtype=np.int64)),
    )
    # Make `assembly['time_bin'].values` return (start, end) tuples so the model's
    # temporal look_at can unpack them. Allen2022 / Hebart2023 do the same.
    combined = combined.set_index(time_bin=["time_bin_start", "time_bin_end"])
    # Drop the time_bin dim (single timepoint for fMRI) while keeping the coord
    # so timebins_from_assembly still returns [(0, 0)] and ridge gets a 2D matrix.
    combined = combined.isel(time_bin=0)

    # Attach the stimulus set, sliced to just the stimuli present on this side.
    full_stim = load_stimulus_set(f"{dataset_prefix}_stim_full")
    side_image_ids = set(combined["stimulus_id"].values.tolist())
    stim = StimulusSet(
        full_stim[full_stim["stimulus_id"].isin(side_image_ids)].reset_index(drop=True)
    )
    # Persubject pool has subject-specific stim; tag identifier to avoid cache collisions. Shared pool keeps a flat key so the 5 child benchmarks hit one cached activation set.
    if "persubject" in dataset_prefix:
        try:
            subs_in_assembly = sorted(set(combined["subject_id_pres"].values.tolist()))
        except (KeyError, AttributeError):
            subs_in_assembly = []
        sub_tag = "+".join(subs_in_assembly) if subs_in_assembly else "all"
        stim.identifier = f"{dataset_prefix}_stim_full--{split}-{side}-{sub_tag}"
    else:
        stim.identifier = f"{dataset_prefix}_stim_full--{split}-{side}"
    stim.stimulus_paths = {
        sid: full_stim.stimulus_paths[sid]
        for sid in stim["stimulus_id"]
        if sid in full_stim.stimulus_paths
    }
    combined.attrs["stimulus_set"] = stim
    combined.attrs["stimulus_set_identifier"] = stim.identifier

    if average_repetitions:
        combined = average_repetition(combined)
    return combined


# ──────────────────────────────────────────────────────────────────────────
# Single-split factory (tau, ood, ood_<type>, cluster_k5_<k>)
# ──────────────────────────────────────────────────────────────────────────


def _ncsnr_ceiling(assembly, nc_coord: str = "nc_12rep"):
    """Use the dataset's published ncsnr-based noise ceiling as the benchmark ceiling.

    LAION-fMRI ships per-voxel NC maps computed from the noise-ceiling-SNR (ncsnr)
    statistic over repeated-stimulus variance. The % R² value is a reliability, the
    scale that ``explained_variance`` divides r² by, so it is only rescaled to 0-1 and
    exposed as a Brain-Score Score, with per-neuroid raw values preserved so
    `TrainTestNeuralBenchmark(alpha_coord='subject')` can slice per subject.

    This sidesteps the cross-subject NaN-padding incompatibility with
    `internal_consistency`'s split-half Pearson approach, and uses the
    publication-grade ceiling estimator the LAION-fMRI authors themselves provide.
    """
    nc_pct = assembly[nc_coord].values.astype(np.float32)  # 0-100 (%R²)
    reliability = np.clip(nc_pct, 0, 100) / 100.0

    raw = xr.DataArray(
        reliability,
        dims=("neuroid",),
        coords={
            "neuroid_id": ("neuroid", assembly["neuroid_id"].values),
            "subject": ("neuroid", assembly["subject_id"].values),
            "region": ("neuroid", assembly["region"].values),
        },
    )
    aggregate = float(np.nanmedian(reliability))
    score = Score(aggregate)
    score.attrs["raw"] = raw
    score.attrs["nc_coord"] = nc_coord
    return score


def _LAIONfMRI(
    region: str,
    split: str,
    similarity_metric,
    identifier_metric_suffix: str,
    dataset_prefix: str = "Zerbe2026_fmri",
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    alpha_coord: str | None = None,
    per_voxel_ceilings: bool = False,
    visual_degrees: float = VISUAL_DEGREES,
    ceiler=None,
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
):
    if ceiler is None:
        ceiler = load_metric("internal_consistency")
    number_of_trials = 1

    # Train: average reps per stimulus so each row matches one model-activation row.
    # LAION-fMRI shared images have 4-12 reps each; without averaging the ridge fit
    # gets duplicate rows per stim and Brain-Score's row-aligned X/y matching fails.
    train_assembly = LazyLoad(
        lambda region=region, split=split, dp=dataset_prefix, subs=subjects, nct=noise_ceiling_threshold, ncc=noise_ceiling_coord: (
            load_assembly(
                region,
                split,
                side="train",
                average_repetitions=True,
                dataset_prefix=dp,
                subjects=subs,
                noise_ceiling_threshold=nct,
                noise_ceiling_coord=ncc,
            )
        )
    )
    test_assembly = LazyLoad(
        lambda region=region, split=split, dp=dataset_prefix, subs=subjects, nct=noise_ceiling_threshold, ncc=noise_ceiling_coord: (
            load_assembly(
                region,
                split,
                side="test",
                average_repetitions=True,
                dataset_prefix=dp,
                subjects=subs,
                noise_ceiling_threshold=nct,
                noise_ceiling_coord=ncc,
            )
        )
    )
    test_assembly_repetition = LazyLoad(
        lambda region=region, split=split, dp=dataset_prefix, subs=subjects, nct=noise_ceiling_threshold, ncc=noise_ceiling_coord: (
            load_assembly(
                region,
                split,
                side="test",
                average_repetitions=False,
                dataset_prefix=dp,
                subjects=subs,
                noise_ceiling_threshold=nct,
                noise_ceiling_coord=ncc,
            )
        )
    )

    bench = TrainTestNeuralBenchmark(
        identifier=f"{dataset_prefix}.{region}-{split}-{identifier_metric_suffix}",
        version=2,
        ceiling_func=lambda: _ncsnr_ceiling(
            test_assembly_repetition, nc_coord=noise_ceiling_coord
        ),
        train_assembly=train_assembly,
        test_assembly=test_assembly,
        similarity_metric=similarity_metric,
        alpha_coord=alpha_coord,
        per_voxel_ceilings=per_voxel_ceilings,
        visual_degrees=visual_degrees,
        number_of_trials=number_of_trials,
        parent=region,
        bibtex=BIBTEX,
    )
    # Substitute the model-side region name if this benchmark uses a non-canonical
    # region (e.g. IT_full -> IT). The benchmark's own identifier and the assembly's
    # `region` coord stay as-is; only `candidate.start_recording(region)` sees the
    # canonical name. This avoids per-model region_layer_map edits.
    if region in _MODEL_REGION_CANONICAL:
        bench.region = _MODEL_REGION_CANONICAL[region]
    return bench


def LAIONfMRI(
    region: str,
    split: str,
    metric_type: str = "ridgecv",
    dataset_prefix: str = "Zerbe2026_fmri",
    alphas: Sequence[float] = LAION_ALPHA_LIST,
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
):
    """Construct a LAION-fMRI single-split benchmark (tau / ood / ood_<type>).

    For one subject: returns a plain `TrainTestNeuralBenchmark` on a dense slice.
    For multiple subjects: wraps one child benchmark per subject in a
    `MultiSubjectNeuralBenchmark` aggregator — each child runs on dense
    single-subject data, scores are averaged across subjects with per-subject
    detail preserved in `score.attrs`.

    The per-subject design (vs Allen2022's cross-subject dense rows) preserves
    LAION-fMRI's per-subject unique-image breadth and avoids the block-diagonal
    NaN-padding that breaks Brain-Score's `alpha_coord` machinery.

    :param noise_ceiling_threshold: voxels with ``nc_12rep`` below this fraction
        of explainable variance are filtered out before scoring. Default 0.30.
    :param noise_ceiling_coord: which published noise-ceiling estimate to filter
        by. Defaults to ``nc_12rep`` (12-repetition estimate, highest SNR).
    """
    if split not in SIMPLE_SPLITS:
        raise ValueError(
            f"split={split!r} is not a single-split variant. "
            f"Use LAIONfMRIClusterCV for cluster_k5. Available: {SIMPLE_SPLITS}"
        )
    similarity_metric = load_metric(f"dual_{metric_type}_split", alphas=alphas)
    if len(subjects) == 1:
        bench = _LAIONfMRI(
            region=region,
            split=split,
            similarity_metric=similarity_metric,
            identifier_metric_suffix=metric_type,
            dataset_prefix=dataset_prefix,
            subjects=subjects,
            alpha_coord=None,
            per_voxel_ceilings=False,
            noise_ceiling_threshold=noise_ceiling_threshold,
            noise_ceiling_coord=noise_ceiling_coord,
        )
        return _SingleSubjectErrorShim(bench)

    def _build_subject(sub_id):
        return _LAIONfMRI(
            region=region,
            split=split,
            similarity_metric=similarity_metric,
            identifier_metric_suffix=metric_type,
            dataset_prefix=dataset_prefix,
            subjects=(sub_id,),
            alpha_coord=None,
            per_voxel_ceilings=False,
            noise_ceiling_threshold=noise_ceiling_threshold,
            noise_ceiling_coord=noise_ceiling_coord,
        )

    identifier = f"{dataset_prefix}.{region}-{split}-{metric_type}"
    return MultiSubjectNeuralBenchmark(
        identifier=identifier,
        subjects=subjects,
        per_subject_factory=_build_subject,
        peak_aggregation=_peak_aggregation_for_pool(dataset_prefix, subjects),
    )


# KFoldNeuralBenchmark and MultiSubjectNeuralBenchmark were extracted to
# brainscore_vision.benchmark_helpers.multi_subject.


class _SingleSubjectErrorShim:
    _REASON = "single-subject TrainTest; regression metric exposes no per-stimulus axis"

    def __init__(self, child):
        self._child = child

    def __getattr__(self, name):
        return getattr(self._child, name)

    def __call__(self, candidate) -> Score:
        return declare_no_error(self._child(candidate), reason=self._REASON)


def LAIONfMRIClusterCV(
    region: str,
    metric_type: str = "ridgecv",
    dataset_prefix: str = "Zerbe2026_fmri",
    alphas: Sequence[float] = LAION_ALPHA_LIST,
    n_folds: int = 5,
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
) -> KFoldNeuralBenchmark:
    """5-fold CLIP-cluster cross-validated benchmark.

    Each fold uses the `cluster_k5_<k>` split family from the LAION-fMRI re:vision
    initiative. For multi-subject runs, each fold is itself a `MultiSubjectNeuralBenchmark`
    (per-subject scoring inside each fold, then mean across folds at the outer level).
    Single-subject runs use a plain `TrainTestNeuralBenchmark` per fold.
    Per-fold scores live in ``score.attrs["raw_folds"]`` after evaluation.

    :param noise_ceiling_threshold: voxels with ``nc_12rep`` below this fraction
        of explainable variance are filtered out before scoring. Default 0.30.
    :param noise_ceiling_coord: which published noise-ceiling estimate to filter
        by. Defaults to ``nc_12rep`` (12-repetition estimate, highest SNR).
    """
    similarity_metric = load_metric(f"dual_{metric_type}_split", alphas=alphas)

    def _make_fold(k: int):
        if len(subjects) == 1:
            return _LAIONfMRI(
                region=region,
                split=f"cluster_k5_{k}",
                similarity_metric=similarity_metric,
                identifier_metric_suffix=metric_type,
                dataset_prefix=dataset_prefix,
                subjects=subjects,
                alpha_coord=None,
                per_voxel_ceilings=False,
                noise_ceiling_threshold=noise_ceiling_threshold,
                noise_ceiling_coord=noise_ceiling_coord,
            )

        def _build_subject(sub_id, _k=k):
            return _LAIONfMRI(
                region=region,
                split=f"cluster_k5_{_k}",
                similarity_metric=similarity_metric,
                identifier_metric_suffix=metric_type,
                dataset_prefix=dataset_prefix,
                subjects=(sub_id,),
                alpha_coord=None,
                per_voxel_ceilings=False,
                noise_ceiling_threshold=noise_ceiling_threshold,
                noise_ceiling_coord=noise_ceiling_coord,
            )

        return MultiSubjectNeuralBenchmark(
            identifier=f"{dataset_prefix}.{region}-cluster_k5_{k}-{metric_type}",
            subjects=subjects,
            per_subject_factory=_build_subject,
            peak_aggregation=_peak_aggregation_for_pool(dataset_prefix, subjects),
        )

    identifier = f"{dataset_prefix}.{region}-cluster_k{n_folds}-{metric_type}"
    return KFoldNeuralBenchmark(
        identifier=identifier, n_folds=n_folds, fold_factory=_make_fold
    )


# ──────────────────────────────────────────────────────────────────────────
# RSA (representational similarity analysis) benchmark family
# ──────────────────────────────────────────────────────────────────────────


def load_full_assembly_one_subject(
    sub_id: str,
    region: str,
    dataset_prefix: str = "Zerbe2026_fmri",
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
) -> xr.DataArray:
    """Load tau train + tau test for one subject as a single dense assembly.

    RSA needs the full per-subject stimulus pool with no train/test partition.
    We piggy-back on the existing per-side loader, then concatenate the two
    sides on the presentation dim. The result is a dense (n_pres, n_voxels)
    matrix — block-diagonal NaN padding never enters because there's only
    one subject here.

    The model RDM will be computed on this assembly's stimulus_set; the neural
    RDM on the betas. Stim_set carries a subject-tagged identifier so the
    model's activations cache stays correctly namespaced per subject.
    """
    train = load_assembly(
        region=region,
        split="tau",
        side="train",
        average_repetitions=True,
        dataset_prefix=dataset_prefix,
        subjects=(sub_id,),
        noise_ceiling_threshold=noise_ceiling_threshold,
        noise_ceiling_coord=noise_ceiling_coord,
    )
    test = load_assembly(
        region=region,
        split="tau",
        side="test",
        average_repetitions=True,
        dataset_prefix=dataset_prefix,
        subjects=(sub_id,),
        noise_ceiling_threshold=noise_ceiling_threshold,
        noise_ceiling_coord=noise_ceiling_coord,
    )

    combined = xr.concat([train, test], dim="presentation")

    # Build the stim_set covering both train + test stim. We can't `xr.concat`
    # stimulus_set DataFrames so combine via pandas.
    train_stim = train.attrs["stimulus_set"]
    test_stim = test.attrs["stimulus_set"]
    merged = (
        pd.concat([train_stim, test_stim], ignore_index=True)
        .drop_duplicates(subset="stimulus_id")
        .reset_index(drop=True)
    )
    stim = StimulusSet(merged)
    # `<registered set>--<marker>`: the marker keeps this distinct from the
    # split-specific sets in the cache key, while `{dataset_prefix}_stim_full`
    # stays resolvable so the key can carry a data-plugin revision. A bare
    # synthesised name resolves to nothing, and caching is refused for anything
    # unrevisioned -- which silently disabled the cache for every rdm/cka
    # variant in run 99.
    stim.identifier = f"{dataset_prefix}_stim_full--rdm-{sub_id}"
    stim.stimulus_paths = {
        **train_stim.stimulus_paths,
        **test_stim.stimulus_paths,
    }
    combined.attrs["stimulus_set"] = stim
    combined.attrs["stimulus_set_identifier"] = stim.identifier

    # RSABenchmark expects the neuroid dim to carry a `subject` coord. Add it
    # as a MultiIndex *level* on the neuroid dim (not a regular coord) — that's
    # the convention Allen2022/Hebart2023 follow, and it sidesteps the
    # brainscore_vision RDM-metric coord-handling bug entirely (MultiIndex
    # levels are invisible to `assembly.coords.items()` so the metric's filter
    # doesn't need to know about them). Also future-proofs against the stricter
    # index-alignment behavior introduced in xarray 2025+.
    n_neur = combined.sizes["neuroid"]
    if "neuroid" in combined.indexes:
        existing_levels = list(combined.indexes["neuroid"].names)
        combined = combined.reset_index("neuroid")
    else:
        existing_levels = []
    combined = combined.assign_coords(
        subject=("neuroid", np.full(n_neur, sub_id, dtype=object))
    )
    levels = [lv for lv in existing_levels if lv != "neuroid"] + ["subject"]
    combined = combined.set_index(neuroid=levels)
    return combined


def _ncsnr_rsa_ceiler(assembly) -> Score:
    """Per-subject ncsnr-based RDM-reliability ceiling.

    Mean across the subject's neuroids of `sqrt(nc_12rep/100)` (ncsnr in
    correlation space). A loose proxy for the upper bound on how well a model
    RDM can correlate with this subject's neural RDM, derived from the
    dataset's published per-voxel reliability rather than computed via Nili's
    cross-subject method (which requires the same stimulus set across subjects
    and is provided separately via brainscore_vision's `rsa_ceiling` metric).
    """
    nc_pct = assembly["nc_12rep"].values.astype(np.float32)
    nc_r = np.sqrt(np.clip(nc_pct, 0, 100) / 100.0)
    ceiling = Score(float(np.nanmean(nc_r)))
    ceiling.attrs["ncsnr_voxel_count"] = int(np.isfinite(nc_r).sum())
    return ceiling


def _neutral_ceiler(assembly) -> Score:
    """Ceiling of 1.0, so a child's ceiled score equals its raw score.

    CKA is ceiled at the wrapper level against an inter-subject estimate that
    needs more than one subject, so the per-subject children must not apply a
    ceiling of their own. See :class:`_MultiSubjectCKABenchmark`.
    """
    return Score(1.0)


def _intersubject_cka_ceiling(
    subject_ids, load_subject, unbiased: bool = True
) -> Score:
    """Pairwise inter-subject CKA: the empirical upper bound under *this* metric.

    Nili's RSA ceiling compares each subject's RDM against the **mean RDM** across
    subjects. That has no CKA analogue: CKA compares representations, and
    representations cannot be averaged across subjects because their voxels have
    no correspondence. The direct analogue is therefore pairwise --
    ``mean_{i<j} CKA(subject_i, subject_j)``.

    Holds at most **two** assemblies at once, matching the one-at-a-time discipline
    :class:`_MultiSubjectRSABenchmark` uses for scoring.

    :param load_subject: ``sub_id -> assembly``. Injected so this is testable
        without the DUA-gated data.
    :returns: scalar Score = pairwise mean. ``attrs['error']`` is the SEM over
        pairs -- set explicitly because ``brainscore_core``'s recorder writes
        ``BenchmarkInstance.ceiling_error`` from it, only on version creation, so
        a missing error is a permanent NULL.
    """
    metric = load_metric("cka" if unbiased else "cka_biased")
    ids = list(subject_ids)
    pair_values, pair_labels = [], []
    for outer in range(len(ids)):
        a = load_subject(ids[outer])
        for inner in range(outer + 1, len(ids)):
            b = load_subject(ids[inner])
            pair_values.append(float(metric(a, b)))
            pair_labels.append(f"{ids[outer]}|{ids[inner]}")
            del b
            gc.collect()
        del a
        gc.collect()

    if not pair_values:
        raise ValueError("inter-subject CKA ceiling needs at least two subjects")
    pairs = np.asarray(pair_values, dtype=np.float64)
    ceiling = Score(float(pairs.mean()))
    # 'error' is REQUIRED by the DB recorder; everything below it is extra
    # metadata the recorder ignores, kept so a future re-normalisation can pick a
    # different estimate from the stored score object without re-scoring.
    ceiling.attrs["error"] = (
        float(pairs.std(ddof=1) / np.sqrt(pairs.size)) if pairs.size > 1 else 0.0
    )
    ceiling.attrs["ceiling_method"] = "pairwise_intersubject_cka"
    ceiling.attrs["ceiling_pairs"] = xr.DataArray(
        pairs,
        dims=("pair",),
        coords={"pair": pair_labels},
    )
    # Per-subject leave-one-out: mean CKA of each subject against every other.
    # NOT a Nili-style lower bound -- Nili's downward bias comes from averaging
    # N-1 RDMs, which pairwise CKA never does. Stored for reference only.
    loo = np.array(
        [
            np.mean([v for lbl, v in zip(pair_labels, pairs) if sid in lbl.split("|")])
            for sid in ids
        ],
        dtype=np.float64,
    )
    ceiling.attrs["ceiling_variants"] = {
        "pairwise_intersubject_cka": float(pairs.mean()),
        "loo_per_subject_mean": float(loo.mean()),
        # split_half_within_subject: deferred -- needs the unaveraged repetition
        # assembly, not the averaged scoring assembly.
        "split_half_within_subject": None,
    }
    ceiling.attrs["ceiling_loo_per_subject"] = xr.DataArray(
        loo,
        dims=("subject",),
        coords={"subject": ids},
    )
    return ceiling


class _MultiSubjectRSABenchmark(BenchmarkBase):
    """Run a per-subject :class:`RSABenchmark`, aggregate ceiled scores across subjects.

    Mirrors :class:`MultiSubjectNeuralBenchmark`'s aggregation contract but for
    RSA. Each child :class:`RSABenchmark` receives a dense single-subject
    assembly where ``subject`` is a neuroid MultiIndex level — so the upstream
    RDM metric sees a clean coords iterator and no workaround is needed.

    Subclasses :class:`BenchmarkBase` so the standard benchmark contract
    (identifier/version/parent/bibtex) is satisfied for the DB recorder.
    """

    def __init__(
        self,
        identifier: str,
        subjects: Sequence[str],
        per_subject_factory: Callable[[str], RSABenchmark],
        region: str,
        bibtex: str = BIBTEX,
        peak_aggregation: float = 1.0,
        parent: str | None = None,
    ):
        if not subjects:
            raise ValueError("_MultiSubjectRSABenchmark requires at least one subject.")
        self._subjects = list(subjects)
        self._factory = per_subject_factory
        # RSA shared-pool: stimuli are common across subjects → caches hit →
        # peak ≈ one child. Override if a future RSA variant has disjoint per-subject caches.
        self._peak_aggregation = float(peak_aggregation)
        sample = self._factory(self._subjects[0])
        self.timebins = getattr(sample, "timebins", [(0, 0)])
        version = getattr(sample, "version", 1)
        _release(sample)
        del sample
        gc.collect()

        super().__init__(
            identifier=identifier,
            ceiling_func=lambda: self._compute_ceiling(),
            version=version,
            parent=parent or region,
            bibtex=bibtex,
        )
        self.region = _MODEL_REGION_CANONICAL.get(region, region)

    def preallocate_memory(self, candidate, raise_if_oom: bool = True):
        from brainscore_vision.benchmark_helpers.multi_subject import (
            _scaled_preallocate_memory,
        )

        return _scaled_preallocate_memory(
            wrapper=self,
            candidate=candidate,
            child_factory=lambda: self._factory(self._subjects[0]),
            raise_if_oom=raise_if_oom,
        )

    def _compute_ceiling(self) -> Score:
        values = np.empty(len(self._subjects), dtype=np.float64)
        for i, sub_id in enumerate(self._subjects):
            child = self._factory(sub_id)
            values[i] = float(child.ceiling.values)
            _release(child)
            del child
            gc.collect()
        score = Score(values.mean())
        score.attrs["raw_subjects"] = xr.DataArray(
            values,
            dims=("subject",),
            coords={"subject": self._subjects},
        )
        score.attrs["sem"] = (
            float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
        )
        # the recorder reads attrs['error'], not 'sem'; absent means a NULL column
        score.attrs["error"] = score.attrs["sem"]
        return score

    def __call__(self, candidate) -> Score:
        from brainscore_vision.benchmark_helpers.multi_subject import _child_raw_scalar

        per_subject_scores = []
        ceil_values = np.empty(len(self._subjects), dtype=np.float64)
        raw_values = np.empty(len(self._subjects), dtype=np.float64)
        for i, sub_id in enumerate(self._subjects):
            child = self._factory(sub_id)
            child_score = child(candidate)
            per_subject_scores.append(child_score)
            ceil_values[i] = float(child.ceiling.values)
            raw_values[i] = _child_raw_scalar(child_score)
            _release(child)
            del child
            gc.collect()
        values = np.array([float(s.values) for s in per_subject_scores])
        score = Score(values.mean())
        raw_subjects = xr.DataArray(
            values,
            dims=("subject",),
            coords={"subject": self._subjects},
            name=f"{self.identifier}_per_subject",
        )
        # Pre-set 'raw' as a scalar so attach_error won't overwrite it with the
        # disaggregated array; brainscore_core's DB recorder requires scalar.
        score.attrs["raw"] = Score(float(np.nanmean(raw_values)))
        score.attrs["raw_subjects"] = raw_subjects
        score.attrs["sem_subjects"] = (
            float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
        )
        ceiling = Score(ceil_values.mean())
        ceiling.attrs["raw_subjects"] = xr.DataArray(
            ceil_values,
            dims=("subject",),
            coords={"subject": self._subjects},
        )
        ceiling.attrs["sem"] = (
            float(ceil_values.std(ddof=1) / np.sqrt(len(ceil_values)))
            if len(ceil_values) > 1
            else 0.0
        )
        # the recorder reads attrs['error'], not 'sem'; absent means a NULL column
        ceiling.attrs["error"] = ceiling.attrs["sem"]
        score.attrs["ceiling"] = ceiling
        for sub_id, s in zip(self._subjects, per_subject_scores):
            score.attrs[sub_id] = s
        if len(values) > 1:
            score = attach_error(
                score,
                raw_subjects,
                over=["subject"],
                n_bootstrap=WRAPPER_N_BOOTSTRAP,
            )
        else:
            score = declare_no_error(
                score,
                reason="single-subject RSA wrapper; nothing to resample at this layer",
            )
        return score


class _MultiSubjectCKABenchmark(_MultiSubjectRSABenchmark):
    """RSA wrapper, re-ceiled against inter-subject CKA.

    The children score with :func:`_neutral_ceiler`, so the aggregate returned by
    the parent is on the **raw** scale. This class then divides by the pairwise
    inter-subject ceiling, which requires more than one subject and therefore
    cannot live in a per-subject child.

    DB contract preserved exactly (``brainscore_core.submission.database``):

    - ``attrs['raw']`` -- scalar, unchanged from the parent  -> ``score_raw``
    - ``attrs['ceiling']`` -- scalar, ``.item()``-able       -> ``BenchmarkInstance.ceiling``
    - ``ceiling.attrs['error']`` -- float                    -> ``ceiling_error``
    - ``attrs['error']`` -- rescaled by 1/ceiling            -> ``Score.error``
    - ``comment`` -- never written here (CharField max 1000; the variant metadata
      would overflow it and fail the write, not truncate)

    Everything else the recorder ignores and carries along in the stored object.
    """

    def _load_subject_assembly(self, sub_id):
        child = self._factory(sub_id)
        assembly = child._assembly  # LazyLoad materialises here
        _release(child)
        return assembly

    def _compute_ceiling(self) -> Score:
        return _intersubject_cka_ceiling(
            self._subjects,
            self._load_subject_assembly,
            unbiased=self._unbiased,
        )

    def __call__(self, candidate) -> Score:
        raw_scale = super().__call__(candidate)  # children are neutrally ceiled
        ceiling = self._compute_ceiling()
        ceiling_value = float(ceiling.values)
        if not np.isfinite(ceiling_value) or ceiling_value <= 0:
            raise ValueError(
                f"inter-subject CKA ceiling is not usable: {ceiling_value}"
            )

        score = Score(float(raw_scale.values) / ceiling_value)
        for key, value in raw_scale.attrs.items():
            score.attrs[key] = value
        # 'raw' stays the unceiled aggregate the parent computed.
        score.attrs["ceiling"] = ceiling
        # First-order propagation: dividing by a constant scales the error.
        if raw_scale.attrs.get("error") is not None:
            score.attrs["error"] = float(raw_scale.attrs["error"]) / ceiling_value
        return score


def _passthrough(assembly):
    """Identity, so RSABenchmark's two-stage pipeline applies a *direct* metric.

    RSABenchmark computes ``similarity(rdm(model), rdm(neural))``. CKA compares
    representation matrices directly and never forms an RDM, so the transform
    stage is skipped rather than replaced. Nothing else about the benchmark
    changes -- same assembly, same per-subject loop, same ceiling.
    """
    return assembly


def LAIONfMRICKA(
    region: str,
    dataset_prefix: str = "Zerbe2026_fmri",
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
    unbiased: bool = True,
) -> _MultiSubjectRSABenchmark:
    """Linear-CKA benchmark for one region across all subjects.

    Requested by Yamins (SAB 2026-07-29): does linear CKA predict behavioural
    metrics better than ridge? Zerbe already carries ridge and RSA variants on
    the same stimuli, so CKA makes the comparison within-dataset.

    Shares everything with :func:`LAIONfMRIRSA` except the comparison: same
    assemblies, same shared-pool restriction, same ncsnr ceiling.

    Says nothing about caching, deliberately. Activation reuse is handled entirely
    upstream by ``@store_xarray`` on ``ActivationsExtractorHelper._from_paths_stored``
    and is invisible here; this benchmark produces identical scores with the cache
    on or off (verified at fp32). Any benchmark that had to know about the cache
    would be a design error.

    ``unbiased=True`` uses the Song et al. estimator. The biased estimator is
    inflated by high feature dimensionality (0.16 vs -0.005 on independent data
    at 10k features), which matters here because model layers are far wider than
    the voxel count.
    """
    if "persubject" in dataset_prefix:
        raise ValueError(
            "LAIONfMRICKA is only defined for the shared pool, matching "
            "LAIONfMRIRSA: persubject stimuli differ across subjects."
        )

    model_region = _MODEL_REGION_CANONICAL.get(region, region)
    similarity_metric = load_metric("cka" if unbiased else "cka_biased")

    def _build_subject(sub_id):
        assembly = LazyLoad(
            lambda sid=sub_id, r=region, dp=dataset_prefix, nct=noise_ceiling_threshold, ncc=noise_ceiling_coord: (
                load_full_assembly_one_subject(
                    sub_id=sid,
                    region=r,
                    dataset_prefix=dp,
                    noise_ceiling_threshold=nct,
                    noise_ceiling_coord=ncc,
                )
            )
        )
        return RSABenchmark(
            identifier=f"{dataset_prefix}.{region}-cka-{sub_id}",
            version=1,
            assembly=assembly,
            region=model_region,
            visual_degrees=VISUAL_DEGREES,
            number_of_trials=1,
            bibtex=BIBTEX,
            ceiler=_neutral_ceiler,
            parent=region,
            rdm=_passthrough,
            similarity=similarity_metric,
        )

    benchmark = _MultiSubjectCKABenchmark(
        identifier=f"{dataset_prefix}.{region}-cka",
        subjects=subjects,
        per_subject_factory=_build_subject,
        region=region,
        # The ceiling holds two assemblies at once (pairwise), against one for
        # scoring -- so the peak is above the shared-pool default of 1.0.
        peak_aggregation=2.0,
        # sibling of the other Zerbe variants, not of the whole Zerbe node
        parent=f"{dataset_prefix}.{region}",
    )
    benchmark._unbiased = unbiased
    return benchmark


def LAIONfMRIRSA(
    region: str,
    dataset_prefix: str = "Zerbe2026_fmri",
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    noise_ceiling_threshold: float = NOISE_CEILING_THRESHOLD,
    noise_ceiling_coord: str = "nc_12rep",
) -> _MultiSubjectRSABenchmark:
    """Construct an RSA benchmark for one region across all subjects.

    RSA is only registered for the shared pool (``Zerbe2026_fmri``). The persubject
    pool has subject-specific stimuli, which breaks cross-subject RDM
    comparison.

    Returns a thin :class:`_MultiSubjectRSABenchmark` wrapping one
    :class:`brainscore_vision.benchmark_helpers.neural_common.RSABenchmark`
    per subject. Each child operates on a dense single-subject assembly with
    ``subject`` carried as a neuroid MultiIndex level so brainscore_vision's
    RDM metric handles coord iteration cleanly out of the box.
    """
    if "persubject" in dataset_prefix:
        raise ValueError(
            "LAIONfMRIRSA is only defined for the shared pool. Persubject "
            "stimuli differ across subjects → no Nili ceiling."
        )

    model_region = _MODEL_REGION_CANONICAL.get(region, region)

    def _build_subject(sub_id):
        assembly = LazyLoad(
            lambda sid=sub_id, r=region, dp=dataset_prefix, nct=noise_ceiling_threshold, ncc=noise_ceiling_coord: (
                load_full_assembly_one_subject(
                    sub_id=sid,
                    region=r,
                    dataset_prefix=dp,
                    noise_ceiling_threshold=nct,
                    noise_ceiling_coord=ncc,
                )
            )
        )
        return RSABenchmark(
            identifier=f"{dataset_prefix}.{region}-rdm-pearson-{sub_id}",
            version=1,
            assembly=assembly,
            region=model_region,
            visual_degrees=VISUAL_DEGREES,
            number_of_trials=1,
            bibtex=BIBTEX,
            ceiler=_ncsnr_rsa_ceiler,
            parent=region,
        )

    return _MultiSubjectRSABenchmark(
        identifier=f"{dataset_prefix}.{region}-rdm-pearson",
        subjects=subjects,
        per_subject_factory=_build_subject,
        region=region,
    )
