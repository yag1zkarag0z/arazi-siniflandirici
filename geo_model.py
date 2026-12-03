from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "artifacts" / "land_cover_unet.pt"
REPORT = ROOT / "artifacts" / "land_cover_report.json"
UNKNOWN = 255
CLASSES = (
    ("tree", "Ağaç örtüsü", "#286446", (10,)),
    ("low_veg", "Çalı ve ot", "#94a950", (20, 30)),
    ("crop", "Tarım alanı", "#edbd60", (40,)),
    ("built", "Yapılaşmış alan", "#cf6957", (50,)),
    ("bare", "Çıplak zemin", "#9a755b", (60,)),
    ("water", "Su", "#479bbf", (80,)),
)


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class CoverUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(4, 16)
        self.second = block(16, 32)
        self.bottleneck = block(32, 64)
        self.up_second = block(64 + 32, 32)
        self.up_first = block(32 + 16, 16)
        self.output = nn.Conv2d(16, len(CLASSES), 1)

    def forward(self, pixels):
        first = self.first(pixels)
        second = self.second(F.max_pool2d(first, 2))
        bottom = self.bottleneck(F.max_pool2d(second, 2))
        expanded = F.interpolate(bottom, size=second.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.up_second(torch.cat((expanded, second), dim=1))
        expanded = F.interpolate(decoded, size=first.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.up_first(torch.cat((expanded, first), dim=1)))


def prepare(pixels):
    return np.clip(pixels / 0.6, 0, 1)


def encode_reference(reference, valid):
    labels = np.full(reference.shape, UNKNOWN, dtype=np.uint8)
    for index, (_, _, _, codes) in enumerate(CLASSES):
        labels[valid & np.isin(reference, codes)] = index
    return labels


@lru_cache(maxsize=1)
def load_cover():
    model = CoverUNet()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_cover(scene):
    scores = load_cover()(torch.from_numpy(prepare(scene.bands))[None])
    labels = scores.argmax(dim=1)[0].numpy().astype(np.uint8)
    labels[~scene.valid] = UNKNOWN
    return labels
