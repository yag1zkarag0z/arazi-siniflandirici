"""Calibrate an upload checkpoint and evaluate on the unchanged EuroSAT geographic split."""

import argparse
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from egit import bolumleri_oku, veriyi_yukle
from model import MODELLER, SINIFLAR, olcekle

TARGET_ACCURACY = 0.94
MIN_COVERAGE = 0.20
PHOTO_COUNT = 4_000


def yukleme_bozulmasi(girdiler):
    kucuk = F.avg_pool2d(girdiler, 2)
    yeniden = F.interpolate(kucuk, (64, 64), mode="bilinear", align_corners=False)
    renk = girdiler.new_tensor([0.16, 0.04, -0.08])[None, :, None, None]
    return (yeniden * 0.80 + renk).clamp(-1, 1)


@torch.inference_mode()
def logits_for(model, dataset, degraded=False):
    output, labels = [], []
    for images, targets in DataLoader(dataset, batch_size=192):
        inputs = olcekle(images)
        if degraded:
            # Fixed simulation of resizing plus brightness, color and contrast shifts.
            inputs = yukleme_bozulmasi(inputs)
        output.append(model(inputs.contiguous(memory_format=torch.channels_last)).numpy())
        labels.append(targets.numpy())
    return np.concatenate(output), np.concatenate(labels)


def negative_log_likelihood(logits, labels, temperature):
    scaled = logits / temperature
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))


def threshold_for(logits, labels, temperature):
    scores = softmax(logits / temperature, axis=1)
    correct = scores.argmax(axis=1) == labels
    confidence = scores.max(axis=1)
    eligible = []
    for cutoff in np.arange(0.25, 1, 0.01):
        selected = confidence >= cutoff
        if selected.mean() >= MIN_COVERAGE and correct[selected].mean() >= TARGET_ACCURACY:
            eligible.append(cutoff)
    if eligible:
        return round(float(eligible[0]), 2)
    return round(float(np.quantile(confidence, 1 - MIN_COVERAGE)), 2)


def metrics(logits, labels, temperature, cutoff):
    scores = softmax(logits / temperature, axis=1)
    predictions = scores.argmax(axis=1)
    displayed = scores.max(axis=1) >= cutoff
    return {
        "accuracy": float((predictions == labels).mean()),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "nll": negative_log_likelihood(logits, labels, temperature),
        "coverage": float(displayed.mean()),
        "shown_accuracy": float((predictions[displayed] == labels[displayed]).mean()) if displayed.any() else None,
    }


@torch.inference_mode()
def turkey_spot_check(model, cache):
    names = tuple(SINIFLAR)
    proxy_groups = {"tree": ("Forest",), "water": ("SeaLake", "River"), "crop": ("AnnualCrop", "PermanentCrop")}
    mapping = {0: "tree", 2: "crop", 5: "water"}
    groups = {key: {"chips": 0, "correct": 0} for key in proxy_groups}
    for path in sorted(cache.glob("v1_test_*.npz")):
        with np.load(path) as scene:
            labels = scene["labels"]
            pixels = np.clip(scene["pixels"][:3] / 0.30, 0, 1)
            inputs, expected = [], []
            for y in range(0, labels.shape[0] - 63, 64):
                for x in range(0, labels.shape[1] - 63, 64):
                    patch = labels[y:y + 64, x:x + 64]
                    value, count = np.unique(patch, return_counts=True)
                    dominant = int(value[count.argmax()])
                    if count.max() / patch.size >= 0.9 and dominant in mapping:
                        inputs.append(pixels[:, y:y + 64, x:x + 64] * 2 - 1)
                        expected.append(mapping[dominant])
            if inputs:
                predicted = model(torch.from_numpy(np.stack(inputs))).argmax(dim=1).tolist()
                for guess, group in zip(predicted, expected, strict=True):
                    groups[group]["chips"] += 1
                    groups[group]["correct"] += names[guess] in proxy_groups[group]
    return {key: {k: int(v) for k, v in entry.items()} for key, entry in groups.items()}


def collect(model_path, val, test, geo_cache):
    packet = torch.load(model_path, map_location="cpu", weights_only=True)
    model = MODELLER[packet.get("architecture", "cnn")]().to(memory_format=torch.channels_last)
    model.load_state_dict(packet["weights"])
    model.eval()
    val_logits, val_labels = logits_for(model, val)
    optimum = minimize_scalar(lambda t: negative_log_likelihood(val_logits, val_labels, t),
                              bounds=(0.30, 4.0), method="bounded")
    temperature = round(float(optimum.x), 5)
    cutoff = threshold_for(val_logits, val_labels, temperature)
    test_logits, test_labels = logits_for(model, test)
    stress_logits, stress_labels = logits_for(model, test, degraded=True)
    return packet, model, {
        "architecture": packet.get("architecture", "cnn"),
        "temperature": temperature,
        "min_score": cutoff,
        "validation": metrics(val_logits, val_labels, temperature, cutoff),
        "test": metrics(test_logits, test_labels, temperature, cutoff),
        "degraded_test": metrics(stress_logits, stress_labels, temperature, cutoff),
        "turkey_proxy": turkey_spot_check(model, geo_cache),
    }


def read_photos(path):
    record_size = 1 + 3 * 32 * 32
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            if member.name.endswith("/data_batch_1.bin"):
                file = archive.extractfile(member)
                data = file.read(PHOTO_COUNT * record_size)
                break
        else:
            raise ValueError("CIFAR-10 binary archive does not contain data_batch_1.bin.")
    records = np.frombuffer(data, dtype=np.uint8).reshape(PHOTO_COUNT, record_size)
    return torch.from_numpy(records[:, 1:].copy().reshape(-1, 3, 32, 32))


@torch.inference_mode()
def embeddings(model, images, degraded=False):
    result = []
    for batch in images.split(192):
        pixels = olcekle(batch)
        if batch.shape[-1] == 32:
            pixels = F.interpolate(pixels, (64, 64), mode="bilinear", align_corners=False)
        if degraded:
            pixels = yukleme_bozulmasi(pixels)
        result.append(model.embedding(pixels.contiguous(memory_format=torch.channels_last)).numpy())
    return np.concatenate(result)


def train_domain(model, train, val, test, photos):
    rng = np.random.default_rng(2021)
    photo_indices = rng.permutation(len(photos))
    train_photos = photos[photo_indices[:3_000]]
    test_photos = photos[photo_indices[3_000:]]
    train_images = train.tensors[0]
    reference = np.concatenate([embeddings(model, train_images, degraded=blurred) for blurred in (False, True)])
    natural = np.concatenate([embeddings(model, train_photos, degraded=blurred) for blurred in (False, True)])
    features = np.concatenate((reference, natural))
    labels = np.r_[np.ones(len(reference)), np.zeros(len(natural))]
    scaler = StandardScaler().fit(features)
    detector = LogisticRegression(class_weight="balanced", max_iter=600).fit(scaler.transform(features), labels)
    weight = detector.coef_[0] / scaler.scale_
    bias = float(detector.intercept_[0] - weight @ scaler.mean_)

    val_raw = [embeddings(model, val.tensors[0], degraded=blurred) @ weight + bias for blurred in (False, True)]
    cutoff = float(min(np.quantile(scores, 0.02) for scores in val_raw))
    test_raw = [embeddings(model, test.tensors[0], degraded=blurred) @ weight + bias for blurred in (False, True)]
    outside = embeddings(model, test_photos) @ weight + bias
    return {
        "weight": weight.tolist(), "bias": bias, "min_logit": cutoff,
        "train_satellite_images": len(train_images), "train_photo_images": len(train_photos),
        "test_photo_images": len(test_photos), "test_photos_rejected": int((outside < cutoff).sum()),
        "test_cleared_fraction": float((test_raw[0] >= cutoff).mean()),
        "degraded_test_cleared_fraction": float((test_raw[1] >= cutoff).mean()),
    }


def main(args):
    torch.set_num_threads(4)
    with ZipFile(args.archive) as archive:
        files, splits = bolumleri_oku(archive)
        val = veriyi_yukle(archive, files, splits["val"])
        test = veriyi_yukle(archive, files, splits["test"])
        if args.cifar is not None:
            rng = np.random.default_rng(13)
            ids = rng.choice(splits["train"], size=4_000, replace=False).tolist()
            train = veriyi_yukle(archive, files, ids)
    baseline = None
    if args.baseline is not None:
        baseline_packet = torch.load(args.baseline, map_location="cpu", weights_only=True)
        baseline = baseline_packet["report"].get("upload")
        if baseline is None:
            _, _, baseline = collect(args.baseline, val, test, args.geo_cache)
    packet, model, report = collect(args.candidate, val, test, args.geo_cache)
    if args.cifar is not None:
        report["domain"] = train_domain(model, train, val, test, read_photos(args.cifar))
    if baseline is not None:
        report["baseline"] = baseline
    packet["report"]["upload"] = report
    torch.save(packet, args.output)
    visible = dict(report)
    if "domain" in visible:
        visible["domain"] = {key: value for key, value in report["domain"].items() if key not in ("weight", "bias")}
    if args.report is not None:
        args.report.write_text(json.dumps(visible, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(visible, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--cifar", type=Path, help="Path to the binary CIFAR-10 tar.gz archive")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--geo-cache", type=Path, default=Path("data/geo-cache"))
    main(parser.parse_args())
