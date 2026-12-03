from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

KLASOR = Path(__file__).resolve().parent
MODEL_YOLU = KLASOR / "artifacts" / "eurosat_cnn.pt"
BOYUT = 64
SINIFLAR = {
    "AnnualCrop": "Yıllık ekin",
    "Forest": "Orman",
    "HerbaceousVegetation": "Otsu bitki örtüsü",
    "Highway": "Otoyol",
    "Industrial": "Sanayi alanı",
    "Pasture": "Mera",
    "PermanentCrop": "Çok yıllık ekin",
    "Residential": "Yerleşim",
    "River": "Nehir",
    "SeaLake": "Deniz / göl",
}


class AraziCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.ozellikler = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.siniflandirici = nn.Sequential(nn.Flatten(), nn.Dropout(0.15), nn.Linear(512, len(SINIFLAR)))

    def embedding(self, images: torch.Tensor) -> torch.Tensor:
        return self.ozellikler(images).flatten(1)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        return self.siniflandirici(features)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classify(self.embedding(images))


def conv(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(conv(channels, channels), nn.ReLU(), conv(channels, channels))

    def forward(self, image):
        return torch.relu(image + self.layers(image))


class EuroSATResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(3, 24, stride=2), nn.ReLU(), ResidualBlock(24),
            conv(24, 48, stride=2), nn.ReLU(), ResidualBlock(48),
            conv(48, 96, stride=2), nn.ReLU(), ResidualBlock(96),
            conv(96, 128, stride=2), nn.ReLU(), ResidualBlock(128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.15), nn.Linear(128, len(SINIFLAR)))

    def embedding(self, images):
        return self.pool(self.features(images)).flatten(1)

    def classify(self, features):
        return self.classifier(features)

    def forward(self, images):
        return self.classify(self.embedding(images))


MODELLER = {"cnn": AraziCNN, "residual": EuroSATResidual}


class UploadModel(nn.Module):
    def __init__(self, model, domain=None):
        super().__init__()
        self.model = model
        self.register_buffer("domain_weight", torch.tensor([domain["weight"]], dtype=torch.float32) if domain else None)
        self.register_buffer("domain_bias", torch.tensor([domain["bias"]], dtype=torch.float32) if domain else None)

    def forward(self, images):
        features = self.model.embedding(images)
        logits = self.model.classify(features)
        if self.domain_weight is None:
            return logits
        return logits, nn.functional.linear(features, self.domain_weight, self.domain_bias)


def olcekle(girdiler: torch.Tensor) -> torch.Tensor:
    return girdiler.float() / 127.5 - 1


def goruntuyu_hazirla(goruntu: Image.Image) -> torch.Tensor:
    rgb = ImageOps.exif_transpose(goruntu).convert("RGB")
    kesit = ImageOps.fit(rgb, (BOYUT, BOYUT), method=Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(kesit)).permute(2, 0, 1)


def modeli_yukle(yol=MODEL_YOLU):
    paket = torch.load(yol, map_location="cpu", weights_only=True)
    model = MODELLER[paket.get("architecture", "cnn")]()
    model.load_state_dict(paket["weights"])
    model.eval()
    return model, paket["report"], paket["samples"]


@torch.inference_mode()
def tahmin_et(model: nn.Module, goruntu: torch.Tensor, sicaklik: float = 1.0) -> list[tuple[str, float]]:
    return sinif_skorlari(model(olcekle(goruntu).unsqueeze(0)), sicaklik)


def sinif_skorlari(logits: torch.Tensor, sicaklik: float) -> list[tuple[str, float]]:
    skorlar = (logits / sicaklik).softmax(dim=1)[0]
    degerler, indeksler = skorlar.topk(3)
    siniflar = list(SINIFLAR)
    return [(siniflar[i], skor) for i, skor in zip(indeksler.tolist(), degerler.tolist())]
