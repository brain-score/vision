"""vit_base_patch16_clip_altahan_02: ViT-B/16 CLIP with Convpass adapters, fine-tuned further on ImageNet-1k, read out with the original model's commitment.

timm `vit_base_patch16_clip_224.openai_ft_in12k_in1k` (the CLIP ViT-B/16 image tower, fine-tuned by timm on
ImageNet-12k then ImageNet-1k) with Convpass adapters on blocks 6, 7 and 8 (their parameters are in the weights file as `blocks.<i>.convpass.*`), fine-tuned further on ImageNet-1k: AdamW, lr 1e-5 with cosine decay,
weight decay 0.05, batch 256, 2.56M images, random-resized-crop and horizontal-flip views, cross-entropy.
The backbone stayed frozen at those weights; only Convpass adapters added in parallel to the MLPs of blocks 6, 7 and 8 were trained (lr 1e-3; each adapter is a 768->64 linear, a depthwise 3x3
convolution over the 14x14 patch grid, GELU, a 64->768 linear and a learned output scale initialised to 0), together with the
classifier head (lr 1e-5).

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

IDENTIFIER = 'vit_base_patch16_clip_altahan_02'
# The weights file, uploaded through brain-score.org's Large File Upload (Models, vision). Fill in the two values
# from the URL it returns: .../brainscore-vision/models/<WEIGHTS_RELATIVE_PATH>?versionId=<WEIGHTS_VERSION_ID>
WEIGHTS_RELATIVE_PATH = 'user_873/vit_base_patch16_clip_altahan_02.pt'
WEIGHTS_VERSION_ID = 'gZ5Ow_BCc5DU9f3erYolqaHylyh1jkiM'
WEIGHTS_SHA1 = '8dfc08d23b643325add3b6f9406c879274c70c72'   # checked after download (load_file does not verify it)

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

CONVPASS_BLOCKS = (6, 7, 8)
CONVPASS_DIM = 64


class Convpass(torch.nn.Module):
    """Linear 768->64, depthwise 3x3 conv over the 14x14 patch grid (the CLS token passes through unchanged), GELU,
    linear 64->768, times a learned scalar `scale` initialised to 0, so the adapted block is exactly the root's at
    step 0."""
    def __init__(self, dim=768, hidden=CONVPASS_DIM):
        super().__init__()
        self.down = torch.nn.Linear(dim, hidden)
        self.conv = torch.nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = torch.nn.GELU()
        self.up = torch.nn.Linear(hidden, dim)
        self.scale = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x):
        h = self.down(x)
        cls, patches = h[:, :1], h[:, 1:]
        b, n, c = patches.shape
        g = int(n ** 0.5)
        patches = self.conv(patches.transpose(1, 2).reshape(b, c, g, g)).flatten(2).transpose(1, 2)
        return self.scale * self.up(self.act(torch.cat([cls, patches], dim=1)))


def add_convpass(model):
    """Attach a Convpass as `blocks.<i>.convpass` and add its output to `blocks.<i>.mlp`'s via a forward hook, so
    timm's own parameter names (and the root's state-dict keys) are unchanged."""
    for i in CONVPASS_BLOCKS:
        block = model.blocks[i]
        block.convpass = Convpass(model.embed_dim)
        block.mlp.register_forward_hook(lambda m, inputs, output, a=block.convpass: output + a(inputs[0]))
    return model



class GridPool(torch.nn.Module):
    """The patch grid of a (B, 1 + g*g, dim) block output average-pooled to 4x4, plus the CLS token:
    (16 + 1) x 768 = 13,056-d readout instead of 151k. No parameters."""
    def forward(self, x):
        cls, patches = x[:, :1], x[:, 1:]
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
    model = add_convpass(timm.create_model(TIMM_NAME, pretrained=False))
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
