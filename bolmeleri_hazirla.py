import argparse
from pathlib import Path, PurePosixPath

import pandas as pd


def bolmeleri_yaz(kaynak: Path) -> None:
    koordinatlar = pd.read_csv(kaynak, usecols=["image_path", "longitude"])
    koordinatlar["goruntu"] = koordinatlar["image_path"].map(lambda yol: PurePosixPath(yol).stem)
    if koordinatlar["longitude"].isna().any() or koordinatlar["goruntu"].duplicated().any():
        raise ValueError("Each image must have a single longitude.")

    batidan, ortadan = koordinatlar["longitude"].quantile([0.6, 0.8])
    bolmeler = pd.cut(koordinatlar["longitude"], [-180, batidan, ortadan, 180], labels=["train", "val", "test"])
    hedef = Path(__file__).resolve().parent / "data"
    hedef.mkdir(exist_ok=True)
    for ad in ("train", "val", "test"):
        goruntuler = sorted(koordinatlar.loc[bolmeler == ad, "goruntu"])
        (hedef / f"eurosat-spatial-{ad}.txt").write_text("\n".join(goruntuler) + "\n", encoding="utf-8")
        print(f"{ad}: {len(goruntuler)} images")
    print(f"Longitude cutoffs: {batidan:.6f}, {ortadan:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a west-to-east split from the EuroSAT coordinate index.")
    parser.add_argument("metadata", type=Path)
    bolmeleri_yaz(parser.parse_args().metadata)
