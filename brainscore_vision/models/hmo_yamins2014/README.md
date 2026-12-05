# HMO (Yamins et al. 2014): reproduction of the optimisation procedure

Identifiers: `hmo_yamins2014_v7`, `hmo_yamins2014_v5`.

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
hyperparameters of every selected component and the seed of every random filterbank (numpy `RandomState`).

Architecture (`ops.py`, `mixture.py`). PyTorch ports of the pythor3 / thoreano SLM ops. Each layer is
filterbank correlation, then a threshold / saturation clip, then L_p pooling (box sum of x^p, then ^(1/p),
stride 2), then divisive local normalisation over all channels (SI eq. S1). Level 1 is a mixture of 30
single-stack components of depth 1-3, each with an optional input normalisation, spatially aligned to 27 x 27
and concatenated. Level 2 (the top) is a mixture of 30 single-layer components stacked on the level-1 output,
each with a 5 x 5 output, concatenated. Input: grayscale, 256 x 256, pixel / 255.

Layer commitment (explicit; the paper's mapping, no layer search):

| region | layer | content |
|---|---|---|
| V1 | `layer1` | 1st-layer outputs of all level-1 components (aligned, concatenated) |
| V2 | `layer2` | 2nd-layer outputs of level-1 components with depth >= 2 |
| V4 | `layer3` | level-1 mixture output (input to the top layer; "layer 3" in PNAS Fig. 2) |
| IT | `layer4` | top-level mixture output |

`visual_degrees` = 8.

## Reproduction procedure

This follows SI "HMO" and the NIPS 2013 paper.

- **Level 1**, K = 3 rounds. Each round:
  1. Run TPE hyperparameter search (1,200 completed trials per round) over single-stack networks of depth
     1-3 ("networks of depth k = 3 or less"). Each candidate is scored by a Maximum Correlation Classifier
     with 3 x 50/50 class-stratified splits on 36-way object recognition on the screening set.
  2. AdaBoost (SAMME) selects l = 10 components.
  3. Combine all components so far (spatial alignment + channel concatenation) and refit the MCC.
  4. Reweight the images for the next round: weight 1 where the combination is wrong, 0 where it is right.
- **Level 2** (M = 2, d2 = 1): the same boosted procedure, run on the 30-component level-1 output with single
  layers. It uses 3 rounds x 10 components; the 30 selected components form the top layer.

Confirmed by the paper / SI: the op order filter -> threshold/saturation -> pool -> normalise; depth 1-3
components; random filters with mean and norm as parameters; the Layer-1 Gabor option; MCC with 3-fold 50/50
splits; TPE; AdaBoost; K = 3, l = 10, M = 2, d1 = 3, d2 = 1; 0/1 error reweighting; alignment "up to a
rescaling factor"; 36-way screening; 256 x 256 images.

### Guesses and deviations (details the paper does not publish)

- **Hyperparameter value ranges.** Filter mean U(-0.2, 0.2) and filter norm logU(0.1, 10). n_filters is in
  {4, ..., 24}, from "kept very small (<=24)". Other categorical ranges are taken from the thor / eccv12 code
  that preceded HMO.
- **Activation thresholds.**
  - v7: the Pinto et al. 2009 / thor values, which the SI cites for these parameters: min_out in {None, 0},
    max_out in {1, None}.
  - v5: continuous min_out {None, U(-1, 1)} and max_out {U(0, 2), None}. This is our guess. It favours depth-1
    components (v5's level 1: 24 x depth 1, 4 x depth 2, 2 x depth 3).
- **Search implementation.** Optuna's TPESampler, with a constant liar for parallel workers, replaces
  hyperopt 0.0.x TPE with MongoTrials. Invalid architectures (empty output) are not counted towards the 1,200
  trials; at most 5x that many are evaluated.
- **AdaBoost.** Multiclass AdaBoost is SAMME. The initial weights are the round's reweighting mask, with no
  repeats. Selection uses per-split test predictions (eccv12 `test_mask=True`).
- **Alignment.** Component outputs are resized to a common size: area averaging when shrinking, bilinear when
  enlarging. Level 1 uses 27 x 27.
- **Top-layer shape.** Each level-2 component is one layer whose kernel sizes are constrained to a 5 x 5
  output, with n_filters in {4, ..., 24}. The top then has 25 x sum(n_filters) features: 14,300 (v5) and
  16,800 (v7). The paper reports 1,250, but 1,250 cannot be reached with 30 top components of >= 4 filters.
  We keep the procedure rather than the number.
- **Gabor generator.** pythor's generator is not available, so we draw a random orientation, wavelength
  U(2, 20) and phase, with envelope sigma = kernel / 4.
- **Inputs and features.** Input is grayscale 256 x 256, pixel / 255, with no augmentation. Non-finite
  features are zeroed before the MCC.
- **Screening set.** The original screening set (SI Fig. S1B) is not public. It is replaced by our own
  renders: 36 textured Objaverse objects in the 9 Fig. S1B categories x 4 (bodies, buildings, flowers, guns,
  instruments, jewelry, shoes, tools, trees), on hand-filtered BSDS500 backgrounds. Each object has 125 images
  (25 / 50 / 50 at HvM-style variation levels V0 / V3 / V6), giving 4,500 images for a 36-way object task.
  - **v7** uses a set we matched quantitatively to the 9 example tiles of SI Fig. S1B:
    - object size: longest image axis = 0.75 of the frame at scale 1, centred on the silhouette;
    - luminance / contrast: mean ~130, std ~41 grey levels;
    - background texture: the 50 least-textured backgrounds.
  - **v5** uses the earlier set: objects at 40% of the frame (the HvM convention) and washed-out backgrounds.
  - None of these objects is in an HvM category. HvM (the MajajHong2015 stimuli) was never used for the
    search, the selection or anything else, so stimulus overlap with the benchmarks is not a concern.

### Versions

- **`hmo_yamins2014_v7`** is the most procedure-faithful run:
  - Pinto et al. 2009 thresholds, depth in {1, 2, 3};
  - level 1 searched from scratch on the set matched to Fig. S1B;
  - literal boosted level 2 (3 x 10).
  - Selected level-1 components: 21 x depth 1, 3 x depth 2, 6 x depth 3. Screening accuracy 0.513.
- **`hmo_yamins2014_v5`** is our best-scoring run: level 1 from the earlier search (guessed continuous
  thresholds, earlier screening set) plus the literal boosted level 2. Screening accuracy 0.461.

## Scores

We measured these scores ourselves. BS = Brain-Score `MajajHong2015public.{IT,V4}-pls` with the commitment
above. PM = the paper's metric: % explained explainable variance, PLS-25 regression on HvM. The paper's PM
numbers are for the original HMO.

| model | BS IT | BS V4 | PM IT (top) | PM V4 (layer3) |
|---|---|---|---|---|
| `hmo_yamins2014_v7` | 0.220 | 0.360 | 20.8% | 35.0% |
| `hmo_yamins2014_v5` | 0.272 | 0.388 | 25.0% | 37.1% |
| `hmo_yamins2014_sgd` (separate plugin, not the paper's method) | 0.226 | 0.325 | | |
| HMO, Yamins et al. 2014 (original) | | | 48.5% | 51.7% |

Both reproductions fall well short of the published HMO. We attribute the gap mainly to the lost screening set
and the unpublished hyperparameter ranges, not to the procedure, but this is not established.
