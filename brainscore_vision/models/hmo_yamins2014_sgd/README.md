# hmo_yamins2014_sgd: HMO-like network with SGD-trained filters (NOT the paper's method)

Reference: Yamins DLK, Hong H, Cadieu CF, Solomon EA, Seibert D, DiCarlo JJ (2014). Performance-optimized
hierarchical models predict neural responses in higher visual cortex. *PNAS* 111(23):8619-8624.
doi:[10.1073/pnas.1403112111](https://doi.org/10.1073/pnas.1403112111).

The original HMO weights are lost. The paper built HMO from **random filters**, which it selected by
hyperparameter search and boosting. The reproduction of that procedure is in the `hmo_yamins2014` plugin
(`hmo_yamins2014_v14`, `hmo_yamins2014_v15`). This model is a contrast point, and is **not** a reproduction
of the paper's method:

- **Same per-layer operations as HMO, in order:** convolution, then threshold/saturation (clamp at 0, no
  ceiling), then 3 x 3 / stride-2 L2 pooling, then divisive local normalisation (per channel, 5 x 5 or 3 x 3
  window).
- **Fixed, hand-chosen architecture.** No search. Four layers of 96 / 192 / 256 / 1,250 channels, with filter
  sizes 7 / 5 / 3 / 3 and stride 2 on the first layer.
- **Grayscale input:** 224 px centre crop, scaled to [-1, 1].
- **BatchNorm** after every convolution. Without it, the pure L-N-P stack is very hard to train end-to-end.
- **Training.** Filters were trained end-to-end by supervised SGD (checkpoint from epoch 75) on 36-way object recognition. The
  data is a re-rendered screening set of 4,500 images: one ModelNet40 mesh from each of 36 categories, excluding
  the HvM-overlapping airplane / car / chair / table, rendered on BSDS500 backgrounds with pose / scale /
  translation / lighting variation. Validation accuracy was 13.0% (chance 2.8%). HvM (MajajHong2015 stimuli) was
  not used for training.

Layer commitment (explicit, per the paper's mapping): `layer1` -> V1, `layer2` -> V2, `layer3` -> V4,
`layer4` (top) -> IT. 8 visual degrees.

Measured: Brain-Score MajajHong2015public IT-pls 0.226, V4-pls 0.325. For comparison, `hmo_yamins2014_v14` gets
0.376 / 0.388 and `hmo_yamins2014_v15` 0.376 / 0.360.

Weights: `weights.pth`, a plain `state_dict` of 15,368,021 bytes with sha1
`73b6d8c0f1bfa8925fc23a0caf1ee5d9340c305a`. It is loaded with `load_weight_file` from
`brainscore-storage/brainscore-vision/models/hmo_yamins2014_sgd/weights.pth`. **TODO before merge:** upload the
file and set `WEIGHTS_VERSION_ID` in `model.py`.
