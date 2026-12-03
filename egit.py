import argparse
import os
from itertools import combinations
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import BOYUT, KLASOR, MODEL_YOLU, MODELLER, SINIFLAR, olcekle

TOHUM = 42
VERI = KLASOR / "data"
SINIF_INDEKSLERI = {ad: i for i, ad in enumerate(SINIFLAR)}


def bolumleri_oku(arsiv: ZipFile):
    dosyalar = {}
    for yol in arsiv.namelist():
        dosya = PurePosixPath(yol)
        if dosya.suffix.lower() == ".jpg" and dosya.parent.name in SINIFLAR:
            if dosya.stem in dosyalar:
                raise ValueError(f"Duplicate image in archive: {dosya.stem}")
            dosyalar[dosya.stem] = yol

    parcalar = {}
    for bolum in ("train", "val", "test"):
        liste = (VERI / f"eurosat-spatial-{bolum}.txt").read_text(encoding="utf-8")
        parcalar[bolum] = [PurePosixPath(satir.strip()).stem for satir in liste.splitlines() if satir.strip()]
        if len(set(parcalar[bolum])) != len(parcalar[bolum]):
            raise ValueError(f"Duplicate image in split: {bolum}")
    gruplar = [set(parca) for parca in parcalar.values()]
    if set(dosyalar) != set.union(*gruplar) or any(a & b for a, b in combinations(gruplar, 2)):
        raise ValueError("Spatial split lists must cover the RGB archive exactly without overlapping.")
    return dosyalar, parcalar


def veriyi_yukle(arsiv: ZipFile, dosyalar: dict[str, str], adlar: list[str]) -> TensorDataset:
    pikseller = np.empty((len(adlar), 3, BOYUT, BOYUT), dtype=np.uint8)
    etiketler = np.empty(len(adlar), dtype=np.int64)
    for i, ad in enumerate(adlar):
        yol = dosyalar[ad]
        with arsiv.open(yol) as dosya, Image.open(dosya) as resim:
            pikseller[i] = np.asarray(resim.convert("RGB")).transpose(2, 0, 1)
        etiketler[i] = SINIF_INDEKSLERI[PurePosixPath(yol).parent.name]
    return TensorDataset(torch.from_numpy(pikseller), torch.from_numpy(etiketler))


def cesitlendir(resimler):
    batch = len(resimler)
    cihaz = resimler.device
    konum = torch.randint(0, 7, (2,)).tolist()
    y, x = konum
    resimler = nn.functional.interpolate(
        resimler[:, :, y:y + 58, x:x + 58], (BOYUT, BOYUT), mode="bilinear", align_corners=False,
    ) if torch.rand(()) < 0.5 else resimler
    kontrast = torch.empty(batch, 1, 1, 1, device=cihaz).uniform_(0.75, 1.25)
    parlaklik = torch.empty(batch, 1, 1, 1, device=cihaz).uniform_(-0.15, 0.15)
    renk = torch.empty(batch, 3, 1, 1, device=cihaz).uniform_(-0.08, 0.08)
    resimler = (resimler * kontrast + parlaklik + renk).clamp(-1, 1)
    return resimler.rot90(int(torch.randint(4, ())), (-2, -1))


def bir_tur_egit(model, yukleyici, optimizer, kayip_fonksiyonu, cihaz, augment):
    model.train()
    toplam_kayip = 0.0
    for resimler, etiketler in yukleyici:
        resimler = olcekle(resimler.to(cihaz))
        if torch.rand(()) < 0.5:
            resimler = resimler.flip((-1,))
        if torch.rand(()) < 0.5:
            resimler = resimler.flip((-2,))
        if augment:
            resimler = cesitlendir(resimler)
        resimler = resimler.contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        cikti = model(resimler)
        kayip = kayip_fonksiyonu(cikti, etiketler.to(cihaz))
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item() * len(etiketler)
    return toplam_kayip / len(yukleyici.dataset)


@torch.inference_mode()
def degerlendir(model, yukleyici, kayip_fonksiyonu, cihaz):
    model.eval()
    toplam_kayip = 0.0
    skorlar, etiketler = [], []
    for resimler, gercek in yukleyici:
        girdiler = olcekle(resimler.to(cihaz)).contiguous(memory_format=torch.channels_last)
        cikti = model(girdiler)
        toplam_kayip += kayip_fonksiyonu(cikti, gercek.to(cihaz)).item() * len(gercek)
        skorlar.append(cikti.softmax(dim=1).cpu())
        etiketler.append(gercek)
    olasiliklar = torch.cat(skorlar).numpy()
    gercekler = torch.cat(etiketler).numpy()
    tahminler = olasiliklar.argmax(axis=1)
    return {
        "loss": toplam_kayip / len(gercekler),
        "accuracy": float(accuracy_score(gercekler, tahminler)),
        "macro_f1": float(f1_score(gercekler, tahminler, average="macro")),
    }, gercekler, tahminler, olasiliklar.max(axis=1)


def ornekleri_sec(veri, adlar, gercek, tahmin, skor):
    dogru_i = [int(np.flatnonzero((gercek == i) & (tahmin == i))[0])
               for i in range(len(SINIFLAR)) if ((gercek == i) & (tahmin == i)).any()]
    yanlis_i = np.flatnonzero(gercek != tahmin)
    yanlis_i = yanlis_i[np.argsort(-skor[yanlis_i])][:6].tolist()
    return [
        {"tile": adlar[i], "label": int(gercek[i]), "prediction": int(tahmin[i]), "image": veri.tensors[0][i].clone()}
        for i in dogru_i + yanlis_i
    ]


def egit(arsiv_yolu: Path, tur_sayisi: int, mimari: str, cikis_yolu: Path, is_parcacigi: int):
    torch.manual_seed(TOHUM)
    torch.set_num_threads(min(is_parcacigi, os.cpu_count() or 1))
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {cihaz}", flush=True)
    with ZipFile(arsiv_yolu) as arsiv:
        dosyalar, bolumler = bolumleri_oku(arsiv)
        egitim = veriyi_yukle(arsiv, dosyalar, bolumler["train"])
        dogrulama = veriyi_yukle(arsiv, dosyalar, bolumler["val"])
        print({ad: len(satirlar) for ad, satirlar in bolumler.items()}, flush=True)
        egitim_yukleyici = DataLoader(egitim, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(TOHUM))
        dogrulama_yukleyici = DataLoader(dogrulama, batch_size=256)
        model = MODELLER[mimari]().to(cihaz, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tur_sayisi)
        kayip_fonksiyonu = nn.CrossEntropyLoss()
        gecmis = []
        en_iyi_skor = -1.0
        for tur in range(1, tur_sayisi + 1):
            egitim_kaybi = bir_tur_egit(
                model, egitim_yukleyici, optimizer, kayip_fonksiyonu, cihaz, mimari == "residual",
            )
            sonuc, *_ = degerlendir(model, dogrulama_yukleyici, kayip_fonksiyonu, cihaz)
            zamanlayici.step()
            gecmis.append({"epoch": tur, "train_loss": egitim_kaybi, "val_loss": sonuc["loss"], "val_macro_f1": sonuc["macro_f1"]})
            print(f"Epoch {tur:02d}/{tur_sayisi} | train loss {egitim_kaybi:.3f} | val macro F1 {sonuc['macro_f1']:.3f}", flush=True)
            if sonuc["macro_f1"] > en_iyi_skor:
                en_iyi_skor = sonuc["macro_f1"]
                en_iyi_tur = tur
                en_iyi_agirliklar = {ad: agirlik.detach().cpu().clone() for ad, agirlik in model.state_dict().items()}

        model.load_state_dict(en_iyi_agirliklar)
        test = veriyi_yukle(arsiv, dosyalar, bolumler["test"])
        sonuc, gercek, tahmin, skor = degerlendir(model, DataLoader(test, batch_size=256), kayip_fonksiyonu, cihaz)
        cogunluk = int(torch.bincount(egitim.tensors[1]).argmax())
        sonuc["majority_accuracy"] = float((gercek == cogunluk).mean())
        sonuc["confusion_matrix"] = confusion_matrix(gercek, tahmin, labels=list(range(len(SINIFLAR)))).tolist()
        rapor = {"split_sizes": {ad: len(satirlar) for ad, satirlar in bolumler.items()}, "best_epoch": en_iyi_tur,
                 "history": gecmis, "test": sonuc}
        ornekler = ornekleri_sec(test, bolumler["test"], gercek, tahmin, skor)

    cikis_yolu.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cikis_yolu.parent, suffix=".tmp", delete=False) as dosya:
        gecici_yol = dosya.name
    try:
        torch.save({"architecture": mimari, "weights": en_iyi_agirliklar, "report": rapor, "samples": ornekler}, gecici_yol)
        os.replace(gecici_yol, cikis_yolu)
    finally:
        Path(gecici_yol).unlink(missing_ok=True)
    print(f"Test accuracy {sonuc['accuracy']:.4f} | macro F1 {sonuc['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CNN using the spatial EuroSAT benchmark splits.")
    parser.add_argument("archive", type=Path, help="Path to EuroSAT_RGB.zip or EuroSAT.zip")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--architecture", choices=MODELLER, default="residual")
    parser.add_argument("--output", type=Path, default=MODEL_YOLU)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("--epochs and --threads must be at least 1")
    egit(args.archive, args.epochs, args.architecture, args.output, args.threads)
