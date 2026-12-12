# HMO (Yamins et al. 2014): reproduction of the optimisation procedure

Identifiers: `hmo_yamins2014_v14`, `hmo_yamins2014_v15`.

Yamins DLK, Hong H, Cadieu CF, Solomon EA, Seibert D, DiCarlo JJ (2014). Performance-optimized hierarchical
models predict neural responses in higher visual cortex. *PNAS* 111(23):8619-8624.
doi:[10.1073/pnas.1403112111](https://doi.org/10.1073/pnas.1403112111). The procedure is also described in
Yamins, Hong, Cadieu & DiCarlo (2013), *Hierarchical Modular Optimization of Convolutional Networks Achieves
Representations Similar to Macaque IT and Human Ventral Stream*, NIPS 26.

## What these models are

The original HMO network's hyperparameters, filters and screening set were never released and are lost. These
models are **reproductions**: we re-implemented the Hierarchical Modular Optimization (HMO) procedure from the
PNAS SI and the NIPS 2013 paper, re-ran it on a re-rendered screening set, and saved the selected networks. The
networks use **random filters** (as in the paper). Nothing is trained by gradient descent, and the plugin has
**no weight files**: each model is rebuilt deterministically from `specs/<identifier>.json`. The spec holds the
hyperparameters of every selected component, the seed of every random filterbank (numpy `RandomState`), and the
frozen per-channel mean / std of the two z-scores described below (480 + 6,720 channels for v14, 484 + 4,912 for
v15).

Architecture (`ops.py`, `mixture.py`). PyTorch ports of the pythor3 / thoreano SLM ops. Each layer is
filterbank correlation, then a threshold / saturation clip, then L_p pooling (box sum of x^p, then ^(1/p),
stride 2), then divisive local normalisation over all channels (SI eq. S1). Level 1 is a mixture of 30
single-stack components of depth 1-3, each with an optional input normalisation, spatially aligned to 27 x 27
and concatenated. Its output is z-scored per channel (frozen statistics; **guess**, see below) and fed to level 2.
Level 2 (the top) is a mixture of 30 single-layer components, each starting with a local input normalisation and
producing a 5 x 5 output; their concatenation is z-scored per channel (frozen statistics; **guess**). Input:
grayscale, 256 x 256, pixel / 255.

Layer commitment (explicit; the paper's mapping, no layer search):

| region | layer | content |
|---|---|---|
| V1 | `layer1` | 1st-layer outputs of all level-1 components (aligned, concatenated) |
| V2 | `layer2` | 2nd-layer outputs of level-1 components with depth >= 2 |
| V4 | `layer3` | level-1 mixture output ("layer 3" in PNAS Fig. 2), before the level-1 z-score |
| IT | `layer4` | top-level mixture output, after the top z-score |

`visual_degrees` = 8. `layer3` is read out before the level-1 z-score, the same read-out point that all our V4
numbers were computed at. (The z-score only feeds the top; v14's / v15's level 1 is identical, component for
component, to that of our earlier v5 / v7 runs, whose layer3 has no z-score.)

## Reproduction procedure

This follows SI "HMO" and the NIPS 2013 paper.

- **Level 1**, K = 3 rounds. Each round:
  1. Run TPE hyperparameter search (1,200 completed trials per round) over single-stack networks of depth
     1-3 ("networks of depth k = 3 or less"). Each candidate is scored by a Maximum Correlation Classifier
     with 3 x 50/50 class-stratified splits on 36-way object recognition on the screening set.
  2. AdaBoost (SAMME) selects l = 10 components.
  3. Combine all components so far (spatial alignment + channel concatenation) and refit the classifier.
  4. Reweight the images for the next round: weight 1 where the combination is wrong, 0 where it is right.
- **Level 2** (M = 2, d2 = 1): the same boosted procedure (3 rounds x 10 single-layer components, 1,200 TPE
  trials per round) on the fixed 30-component level-1 output. The 30 selected components form the top layer.
  For v14 / v15 the top's selection objective is HvM V3 8-way categorization (see the guesses).

Confirmed by the paper / SI: the op order filter -> threshold/saturation -> pool -> normalise; depth 1-3
components; random filters; the Layer-1 Gabor option; MCC with 3-fold 50/50 splits; TPE; AdaBoost; K = 3,
l = 10, M = 2, d1 = 3, d2 = 1; 0/1 error reweighting; alignment "up to a rescaling factor"; 36-way screening;
256 x 256 images; Pinto et al. 2009 activation thresholds (v15's level 1 and both tops).

### Versions

| | `hmo_yamins2014_v14` | `hmo_yamins2014_v15` |
|---|---|---|
| level 1 | our "v5" run: 480 channels (24 x depth 1, 4 x depth 2, 2 x depth 3), guessed continuous thresholds, earlier screening set | our "v7" run, the most procedure-faithful: 484 channels (21 x depth 1, 3 x depth 2, 6 x depth 3), Pinto et al. 2009 thresholds, screening set matched to SI Fig. S1B |
| level-1 screening accuracy | 0.394 | 0.485 |
| top | 30 components, 168,000 features (n_filters 16: 2, 32: 1, 128: 2, 256: 25) | 30 components, 122,800 features (16: 1, 32: 1, 64: 8, 128: 6, 256: 14) |
| top objective (HvM V3, CV / held-out) | 0.902 / 0.906 | 0.884 / 0.894 |
| z-score statistics (both levels) | level 1's screening set (36 objects, 4,500 images) | level 1's screening set (Fig. S1B-matched, 4,500 images) |

v14 and v15 tie for the best Brain-Score IT of all our runs (0.376). v14 has the best categorization; v15 uses the
most faithful level 1 and has the best IT fit under the paper's metric with X scaled (see Scores). A second seed
of v15 (not included) gives the same scaled IT fit within 0.4 points.

### Guesses and deviations (details the paper does not publish)

Each item below is our choice, not something the paper or SI states.

- **Per-channel z-scores (guess; in neither the SI nor the lab's code).** Both the level-1 output (before it enters
  the top) and the top output (the IT read-out) are z-scored per channel, with mean / std frozen once over the
  level 1's own screening images (all images x positions, labels unused, std floored at 1e-8). The lab code
  z-scores features only before a linear classifier and before concatenating models. Motivation: level-1 channel
  RMS can span over 1,000x, and without the top z-score a few loud top components dominate unscaled PLS, which made
  Brain-Score IT vary by up to 0.1 between search seeds. With it, two seeds agree to ~0.005. No neural data were
  used for either z-score.
- **Top selected on HvM V3 categorization (guess about the paper's hand-tuning).** The paper's Fig. 1B places HMO
  at ~0.98 on the high-variation categorization task, above its screening-only search; we read this as the
  "hand-tuning" the paper mentions, and select the top level with TPE + boosting on HvM V3 8-way categorization
  (linear SVM, one-vs-all, category-balanced balanced accuracy, 3 x 75/25 splits) over a 1,920-image pool of HvM
  V3 images (a fixed 25% of every object x variation is held out). **No neural data were used.** Note that the
  pool images, with their category labels, are a subset of the MajajHong2015 benchmark stimuli; the screening
  set and level 1 never saw HvM.
- **Top filter counts:** the lab code's range (16-256 filters per top component; the SI only says level-1 filter
  counts were "kept very small (<=24)").
- **Top input normalisation:** every top component starts with a local normalisation of its input, as in every
  model description in the lab's code. The SI does not say.
- **Top filters:** zero-mean, unit-norm uniform random filters as the lab's generator (sthor `random:uniform`,
  `normalize=True`). Level 1 keeps the filter mean / norm as searched parameters (SI Fig. S4 lists "Filter Mean"
  and "Filter Norm"), with our ranges U(-0.2, 0.2) and logU(0.1, 10).
- **Top width:** 122,800-168,000 features, against the paper's 1,250. A 1,250-d top cannot be reached with 30
  boosted components, and our 1,250-d single-component tops fit IT much worse (scaled PM IT 18.5%).
- **Hyperparameter value ranges.** Level-1 n_filters in {4, ..., 24}, from "kept very small (<=24)". Other
  categorical ranges are taken from the thor / eccv12 code that preceded HMO.
- **Activation thresholds.** v15's level 1 and both tops: the Pinto et al. 2009 / thor values the SI cites,
  min_out in {None, 0}, max_out in {1, None}. v14's level 1: continuous min_out {None, U(-1, 1)} and max_out
  {U(0, 2), None}, our guess.
- **Search implementation.** Optuna's TPESampler, with a constant liar for parallel workers, replaces
  hyperopt 0.0.x TPE with MongoTrials. Invalid architectures (empty output) are not counted towards the 1,200
  trials; at most 5x that many are evaluated.
- **AdaBoost.** Multiclass AdaBoost is SAMME. The initial weights are the round's reweighting mask, with no
  repeats. Selection uses per-split test predictions (eccv12 `test_mask=True`).
- **Alignment.** Component outputs are resized to a common size: area averaging when shrinking, bilinear when
  enlarging. Level 1 uses 27 x 27; every top component is constrained to a 5 x 5 output.
- **Gabor generator.** pythor's generator is not available, so we draw a random orientation, wavelength
  U(2, 20) and phase, with envelope sigma = kernel / 4.
- **Inputs and features.** Input is grayscale 256 x 256, pixel / 255, with no augmentation. Non-finite
  features are zeroed before the classifiers.
- **Screening set.** The original screening set (SI Fig. S1B) is not public. It is replaced by our own
  renders: 36 textured Objaverse objects in the 9 Fig. S1B categories x 4 (bodies, buildings, flowers, guns,
  instruments, jewelry, shoes, tools, trees), on hand-filtered BSDS500 backgrounds. Each object has 125 images
  (25 / 50 / 50 at HvM-style variation levels V0 / V3 / V6), giving 4,500 images for a 36-way object task.
  - **v15** (v7's level 1) uses a set matched quantitatively to the 9 example tiles of SI Fig. S1B: object size
    0.75 of the frame at scale 1, mean luminance ~130 / std ~41 grey levels, the 50 least-textured backgrounds.
  - **v14** (v5's level 1) uses the earlier set: objects at 40% of the frame and washed-out backgrounds.
  - None of these objects is in an HvM category.

## Scores

We measured these scores ourselves, with the commitment above.

- **BS:** Brain-Score `MajajHong2015public.{IT,V4}-pls`.
- **PM:** the paper's metric: PLS-25, 10 x 50/50 splits, r^2 normalised by split-half reliability, median over
  sites, as % of explainable variance, on the public HvM data (V0 and V3; the paper also had V6). "joint" fits PLS
  on the features as they are; "scaled" z-scores X and Y on each train split first (sklearn's default). Which of
  the two the paper used is not stated; a diagnostic of ours suggests scaled.
- **cat:** HvM 8-way categorization, linear SVM on the top layer, variation levels V0 / V3.

| model | BS IT | BS V4 | PM IT top (joint / scaled) | PM V4 layer3 (joint / scaled) | cat V0 / V3 |
|---|---|---|---|---|---|
| `hmo_yamins2014_v14` | 0.376 | 0.388 | 36.6% / 36.2% | 37.1% / 33.8% | 0.985 / 0.824 |
| `hmo_yamins2014_v15` | 0.376 | 0.360 | 36.2% / 37.1% | 35.0% / 36.6% | 0.991 / 0.804 |
| `hmo_yamins2014_sgd` (separate plugin, not the paper's method) | 0.226 | 0.325 | 20.4% / - | 29.6% / - | 0.777 / 0.412 |
| HMO, Yamins et al. 2014 (original) | | | 48.5% | 51.7% | 0.911 / 0.849 |

The top z-score is a per-channel affine map, so it does not change the scaled PM or categorization numbers.

**Numerics.** The rebuild is deterministic for a given device: on the same device the plugin's activations are
bitwise identical to those of our reproduction code, which computed all the scores above (on A100 GPUs). The
networks are, however, numerically sensitive: the level-1 z-score divides by channel stds below 1e-3, and
the local normalisation switches its divisor at a threshold, so float rounding differences between CPU and GPU
grow through the network. On 20 HvM images, CPU and GPU `layer4` activations differ by a median of 0.011 (v14) /
0.0001 (v15) in z-scored units (99.9th percentile 0.38 / 0.05); per-image correlation between the two is
>= 0.9966. Scores computed on CPU may therefore differ slightly from the table.

### Remaining differences to the published HMO

- **The screening set is lost.** Ours is re-rendered from public 3D models; the original renders, objects and
  backgrounds are unknown.
- **The neural data differ.** We score on the public MajajHong2015 data (V0 and V3 images); the paper's numbers
  include the unreleased V6 images.
- **Scaling before PLS is unknown.** Our IT fit is ~36-37% either way, against the paper's 48.5%.
- **The z-scores are a guess** (above). Without them, the same tops give BS IT 0.339 (v14) / 0.326 (v15).
- **Top width:** ~120-170k features vs the paper's 1,250.

IT is still ~12 points below the paper, V4 ~15 points below. Across our runs the IT fit levelled off at ~37%
(scaled) regardless of level 1 or selection objective.
