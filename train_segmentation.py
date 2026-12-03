"""Collect 2021 public imagery and fit the land-cover model on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from geo_data import Grid, center_bbox, load_scene, worldcover
from geo_model import CHECKPOINT, CLASSES, REPORT, UNKNOWN, CoverUNet, encode_reference, prepare

AREAS = {
    "train": [
        ("Bordeaux", -0.51, 44.89), ("Langon", -0.24, 44.55),
        ("Arcachon", -1.14, 44.65), ("Fontainebleau", 2.64, 48.46),
        ("Valencia", -0.35, 39.36), ("Zaragoza", -0.90, 41.64),
        ("Tabernas", -2.41, 37.04), ("Cap de Creus", 3.29, 42.32),
        ("Hamburg", 9.96, 53.54), ("Spreewald", 14.04, 51.87),
        ("Potsdam", 13.09, 52.43), ("Saxon Switzerland", 14.10, 50.92),
        ("Gdansk", 18.68, 54.39), ("Poznan", 16.99, 52.39),
        ("Poznan farmland", 17.22, 52.45), ("Mazury", 21.66, 53.81),
        ("Thessaloniki", 22.89, 40.65), ("Axios delta", 22.71, 40.53),
        ("Larissa", 22.49, 39.60), ("Hymettus", 23.83, 37.95),
    ],
    "validation": [
        ("Venice", 12.29, 45.46), ("Pavia", 9.18, 45.17),
        ("Brno", 16.66, 49.17), ("Carso", 13.76, 45.72),
    ],
    "test": [
        ("Izmir", 27.15, 38.44), ("Manavgat", 31.42, 36.86),
        ("Ankara", 32.76, 39.89), ("Samsun", 36.32, 41.29),
        ("Mogan Lake", 32.80, 39.74), ("Aladaglar", 35.13, 37.83),
    ],
}
CACHE = Path(__file__).resolve().parent / "data" / "geo-cache"
TARGET = date(2021, 7, 16)


def sample(split, area):
    name, lon, lat = area
    path = CACHE / f"v1_{split}_{name}.npz"
    if not path.exists():
        bbox = center_bbox(lon, lat, 1920)
        grid = Grid.from_bbox(bbox)
        scene = load_scene(bbox, TARGET, 24)
        labels = encode_reference(worldcover(grid), scene.valid)
        np.savez_compressed(path, pixels=scene.bands, labels=labels, scene=scene.identifier, acquired=scene.acquired)
    with np.load(path) as data:
        labels = data["labels"]
        metadata = {"region": name, "lon": lon, "lat": lat, "scene": data["scene"].item(),
                    "acquired": data["acquired"].item(), "labeled_pixels": int((labels != UNKNOWN).sum())}
        return prepare(data["pixels"]), labels, metadata


def collect(workers, cache_only):
    CACHE.mkdir(parents=True, exist_ok=True)
    result = {split: [] for split in AREAS}
    skipped = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}
        for split, areas in AREAS.items():
            for area in areas:
                if cache_only and not (CACHE / f"v1_{split}_{area[0]}.npz").exists():
                    skipped.append({"split": split, "region": area[0], "reason": "sample unavailable in cache"})
                    continue
                pending[executor.submit(sample, split, area)] = (split, area[0])
        for future in as_completed(pending):
            split, name = pending[future]
            try:
                result[split].append(future.result())
                print(f"{split:10} {name}: {result[split][-1][2]['labeled_pixels']}", flush=True)
            except (OSError, RuntimeError, ValueError) as error:
                skipped.append({"split": split, "region": name, "reason": str(error)})
                print(f"Skipped {name}: {error}", flush=True)
    for samples in result.values():
        samples.sort(key=lambda item: item[2]["region"])
    if not all(result.values()):
        raise RuntimeError("Training, validation and test must each contain labeled areas.")
    return result, sorted(skipped, key=lambda item: (item["split"], item["region"]))


def training_patches(samples):
    images, targets = [], []
    for pixels, labels, _ in samples:
        for y in range(0, labels.shape[0] - 63, 32):
            for x in range(0, labels.shape[1] - 63, 32):
                patch = labels[y:y + 64, x:x + 64]
                if (patch != UNKNOWN).mean() >= 0.2:
                    images.append(pixels[:, y:y + 64, x:x + 64])
                    targets.append(patch)
    return TensorDataset(torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(targets)).long())


def evaluate(model, samples):
    count = len(CLASSES)
    confusion = np.zeros((count, count), dtype="int64")
    region_scores = {}
    model.eval()
    with torch.inference_mode():
        for pixels, labels, metadata in samples:
            predicted = model(torch.from_numpy(pixels)[None]).argmax(dim=1)[0].numpy()
            valid = labels != UNKNOWN
            pairs = labels[valid].astype("int64") * count + predicted[valid]
            region = np.bincount(pairs, minlength=count**2).reshape(count, count)
            confusion += region
            region_scores[metadata["region"]] = float(region.trace() / region.sum()) if region.sum() else None
    actual, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    intersection = confusion.diagonal()
    union = actual + predicted - intersection
    iou = [float(hit / total) if support and total else None for hit, total, support in zip(intersection, union, actual)]
    return {
        "macro_iou": float(np.mean([value for value in iou if value is not None])),
        "pixel_accuracy": float(intersection.sum() / actual.sum()),
        "class_iou": dict(zip((item[0] for item in CLASSES), iou)),
        "reference_pixel_counts": dict(zip((item[0] for item in CLASSES), actual.tolist())),
        "confusion": confusion.tolist(), "region_pixel_accuracy": region_scores,
    }


def train(args):
    torch.manual_seed(2021)
    torch.set_num_threads(args.threads)
    splits, skipped = collect(args.workers, args.cache_only)
    dataset = training_patches(splits["train"])
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    targets = dataset.tensors[1].numpy()
    frequency = np.bincount(targets[targets != UNKNOWN], minlength=len(CLASSES))
    if not frequency.all():
        raise RuntimeError(f"Every class needs training pixels. Counts: {frequency}")
    weights = np.clip(np.sqrt(np.median(frequency) / frequency), 0.35, 4)
    loss_function = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32), ignore_index=UNKNOWN)
    model = CoverUNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, labels in loader:
            if torch.rand(()).item() < 0.5:
                images, labels = images.flip((-1,)), labels.flip((-1,))
            if torch.rand(()).item() < 0.5:
                images, labels = images.flip((-2,)), labels.flip((-2,))
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        validation = evaluate(model, splits["validation"])
        score = validation["macro_iou"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation_macro_iou": score})
        print(f"Epoch {epoch:02}/{args.epochs}: loss {np.mean(losses):.4f}, validation mIoU {score:.4f}", flush=True)
        if score > best:
            best = score
            best_epoch, best_validation = epoch, validation
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    test = evaluate(model, splits["test"])
    CHECKPOINT.parent.mkdir(exist_ok=True)
    torch.save(best_weights, CHECKPOINT)
    report = {
        "reference": "ESA WorldCover 2021 v200", "model": "Four-band U-Net",
        "target_date": TARGET.isoformat(), "selected_epoch": best_epoch, "train_patches": len(dataset),
        "validation": best_validation, "test": test, "history": history, "skipped": skipped,
        "areas": {split: [metadata for _, _, metadata in samples] for split, samples in splits.items()},
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Turkey test mIoU: {test['macro_iou']:.4f}; pixel accuracy: {test['pixel_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=13)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-only", action="store_true")
    settings = parser.parse_args()
    if min(settings.epochs, settings.workers, settings.threads) < 1:
        parser.error("epochs, workers and threads must be positive")
    train(settings)
