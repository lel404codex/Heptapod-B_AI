"""Shared vision-encoder config for the Phase-4 lexicon experiments.

The original CLIP ViT-B/32 @ 224 has 32-px patches and the word glyph marks
(~4-9 px at 224) were sub-patch: word probe F1 0.17 (chance). Following
GLYPH_LEXICON_RESEARCH.md the encoder is now a 16-px-patch model at 384 px:

    google/siglip-base-patch16-384  -> 24x24 = 576 patch tokens,
    768-d pooled image embedding (attention-pooling head "head").
"""
import torch
from torch import nn

MODEL_NAME = "google/siglip-base-patch16-384"
IMAGE_SIZE = 384
EMBED_DIM = 768


def load_processor():
    from transformers import SiglipProcessor
    return SiglipProcessor.from_pretrained(MODEL_NAME)


def build_model(unfreeze_blocks=0, head_out=25):
    """SiglipVisionModel + fresh Linear(768, head_out).

    With `unfreeze_blocks > 0` the last k encoder layers (plus final layernorm
    and attention-pooling head) are trainable; everything else stays frozen.
    """
    from transformers import SiglipVisionModel
    model = SiglipVisionModel.from_pretrained(MODEL_NAME, use_safetensors=True)
    for p in model.parameters():
        p.requires_grad = False
    layers = model.vision_model.encoder.layers
    k = max(0, min(int(unfreeze_blocks), len(layers)))
    for layer in layers[len(layers) - k:]:
        for p in layer.parameters():
            p.requires_grad = True
    for name in ("post_layernorm", "head"):
        sub = getattr(model.vision_model, name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = True
    head = nn.Linear(EMBED_DIM, head_out)
    return model, head


def image_features(model, pixel_values):
    """Pooled image embeddings (B, EMBED_DIM)."""
    return model(pixel_values=pixel_values).pooler_output
