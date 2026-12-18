"""vit_base_patch16_clip_altahan_03: ViT-B/16 CLIP fine-tuned further on ImageNet-1k, read out with the original model's commitment.

timm `vit_base_patch16_clip_224.openai_ft_in12k_in1k` (the CLIP ViT-B/16 image tower, fine-tuned by timm on
ImageNet-12k then ImageNet-1k) (timm's architecture unchanged), fine-tuned further on ImageNet-1k: AdamW, lr 1e-5 with cosine decay,
weight decay 0.05, batch 256, 2.56M images, random-resized-crop and horizontal-flip views, cross-entropy.
The patch embedding, position embedding, CLS token and blocks 0-9 stayed frozen; only blocks 10 and 11, the final norm
and the classifier head were trained.

Readouts, all parameter-free; the region and behaviour layers are the original model's (timm's ViT-B/16 CLIP plugin
commitment, with IT read from a pooled tap):
  V1, V2, V4  blocks.2's attention output (197 tokens x 768), flattened to 151,296-d in the order Brain-Score itself
              flattens a token map (`blocks2_attn_flat`), so every scored layer is (images, features). Layers of
              different rank get different neuroid coordinates in Brain-Score, and its activation cache cannot merge a
              layer into one of another rank cached for the same images.
  IT          blocks.6.norm2's patch grid average-pooled to 4x4 plus the CLS token (`it_pool`, 17 x 768 = 13,056-d)
  behaviour   fc_norm, the 768-d pre-logits
  logits      head, forward()'s 1000-d output (the readout modules are registered before the network's own, so
              Brain-Score's default `logits` layer is head)
Preprocessing is timm's eval transform for this model (resize the short side to 235 with bicubic interpolation,
centre-crop 224, CLIP normalisation), not Brain-Score's default.
"""
import numpy as np
import timm
import torch

from brainscore_core.supported_data_standards.brainio.s3 import load_file, sha1_hash
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
from brainscore_vision.model_helpers.check_submission import check_models

IDENTIFIER = 'vit_base_patch16_clip_altahan_03'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/vit_base_patch16_clip_altahan_03.pt'
WEIGHTS_VERSION_ID = 'JVRUuo8N4jxKn9aSPBq9vnh_M8jgyC.B'
WEIGHTS_SHA1 = '8656e86a73eccd471b374aab2403371ed7f09bd9'   # checked after download (load_file does not verify it)

BIBTEX = """@inproceedings{radford2021learning,
                  title = {Learning Transferable Visual Models From Natural Language Supervision},
                  author = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
                  booktitle = {Proceedings of the 38th International Conference on Machine Learning},
                  pages = {8748--8763},
                  year = {2021},
                  publisher = {PMLR}
                  }"""

TIMM_NAME = 'vit_base_patch16_clip_224.openai_ft_in12k_in1k'
IMAGE_SIZE = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)      # CLIP's normalisation (timm data config), not ImageNet's
STD = (0.26862954, 0.26130258, 0.27577711)
REGION_LAYER_MAP = {'V1': 'blocks2_attn_flat', 'V2': 'blocks2_attn_flat', 'V4': 'blocks2_attn_flat', 'IT': 'it_pool'}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'
LAYERS = ['blocks2_attn_flat', 'it_pool', 'fc_norm']
VISUAL_DEGREES = 8            # how large the model's field of view is taken to be (Brain-Score's default)


class GridPool(torch.nn.Module):
    """The patch grid of a (B, 1 + g*g, dim) block output average-pooled to 4x4, plus the CLS token:
    (16 + 1) x 768 = 13,056-d readout instead of 151k. No parameters."""
    def __init__(self, cls_scale=1.0):
        super().__init__()
        self.cls_scale = cls_scale    # a fixed constant, not a parameter or buffer

    def forward(self, x):
        cls, patches = x[:, :1] * self.cls_scale, x[:, 1:]
        b, n, d = patches.shape
        g = int(n ** 0.5)
        pooled = torch.nn.functional.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(b, d, g, g), 4)
        return torch.cat([cls, pooled.flatten(2).transpose(1, 2)], dim=1).flatten(1)


class ViTTaps(torch.nn.Module):
    """The timm ViT plus two parameter-free taps fed by forward hooks: `blocks2_attn_flat` (blocks.2.attn's output,
    flattened) and `it_pool` (blocks.6.norm2's). The taps are registered first, so `head` stays the last-registered
    module; the base's modules and parameters are re-registered under their own names, so state-dict keys match the
    weights file and `.to(device)` moves everything."""

    def __init__(self, base):
        super().__init__()
        self.blocks2_attn_flat = torch.nn.Flatten(1)
        self.it_pool = GridPool()
        for name, p in base.named_parameters(recurse=False):   # cls_token, pos_embed
            setattr(self, name, p)
        for name, child in base.named_children():
            setattr(self, name, child)
        self.__dict__['_base'] = base                          # not a submodule: no duplicate parameters
        self.blocks[2].attn.register_forward_hook(self._v_tap)
        self.blocks[6].norm2.register_forward_hook(self._it_tap)

    def _v_tap(self, module, inputs, output):
        self.blocks2_attn_flat(output)   # runs the tap for its own hook; returns None so the output is unchanged

    def _it_tap(self, module, inputs, output):
        self.it_pool(output)

    def forward(self, x):
        return self._base.forward_head(self._base.forward_features(x))


_TRANSFORM = []


def preprocess(image_filepaths):
    """timm's eval transform for this model, built the way the leaderboard plugin builds it
    (resolve_model_data_config + create_transform: resize the short side to 235 = 224 / 0.95 with bicubic
    interpolation, centre-crop 224, CLIP normalisation). Returns a (N, 3, 224, 224) float32 array."""
    import timm
    from PIL import Image
    if not _TRANSFORM:   # the architecture alone carries the pretrained data config; no weights are loaded
        cfg = timm.data.resolve_model_data_config(timm.create_model(TIMM_NAME, pretrained=False))
        _TRANSFORM.append(timm.data.create_transform(**cfg, is_training=False))
    return np.stack([_TRANSFORM[0](Image.open(p).convert('RGB')).numpy() for p in image_filepaths])


def get_model_list():
    return [IDENTIFIER]


def get_model(name):
    assert name == IDENTIFIER
    path = load_file(bucket='brainscore-storage', folder_name='brainscore-vision/models',
                     relative_path=WEIGHTS_RELATIVE_PATH, version_id=WEIGHTS_VERSION_ID)
    if sha1_hash(path) != WEIGHTS_SHA1:
        raise ValueError(f'{path} does not match sha1 {WEIGHTS_SHA1}')
    # The architecture only (no download): the fine-tuned weights come from the file above.
    model = timm.create_model(TIMM_NAME, pretrained=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model = ViTTaps(model).eval()
    # timm's eval transform (preprocess above), not Brain-Score's default resize + ImageNet normalisation
    wrapper = PytorchWrapper(identifier=IDENTIFIER, model=model, preprocessing=preprocess)
    wrapper.image_size = IMAGE_SIZE
    return wrapper


def get_layers(name):
    assert name == IDENTIFIER
    return LAYERS


def get_bibtex(model_identifier):
    return BIBTEX


if __name__ == '__main__':
    check_models.check_base_models(__name__)
