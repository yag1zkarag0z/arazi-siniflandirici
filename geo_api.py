"""Serve the browser app and the map analysis API."""

import base64
import csv
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from io import BytesIO, StringIO
import json
import logging
import mimetypes
import os
from threading import BoundedSemaphore
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageColor
from pydantic import BaseModel, model_validator
from rasterio.features import shapes
from rasterio.warp import transform_geom
import torch

from geo_data import CRS, Grid, SceneUnavailable, load_scene
from geo_model import CHECKPOINT, CLASSES, REPORT, ROOT, UNKNOWN, predict_cover
from model import BOYUT, MODEL_YOLU, SINIFLAR, modeli_yukle, olcekle

LOGGER = logging.getLogger(__name__)
INFLIGHT = BoundedSemaphore(2)
COVER_LEGEND = [{"id": key, "label": label, "color": color} for key, label, color, _ in CLASSES]
TILE_COLORS = ("#edb860", "#286446", "#94a950", "#9a755b", "#827491",
               "#719b64", "#d5955c", "#cf6957", "#67c7ce", "#479bbf")
TILE_LEGEND = [
    {"id": key, "label": label, "color": color}
    for (key, label), color in zip(SINIFLAR.items(), TILE_COLORS, strict=True)
]


@asynccontextmanager
async def lifespan(_app):
    torch.set_num_threads(2)
    yield


app = FastAPI(title="Arazi Sınıflandırıcı", lifespan=lifespan)
origins = [origin.strip() for origin in os.getenv("MAP_UI_ORIGINS", "").split(",") if origin.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])


class AnalysisRequest(BaseModel):
    bbox: tuple[float, float, float, float]
    first: date
    second: date | None = None
    mode: Literal["pixel", "tile"] = "pixel"

    @model_validator(mode="after")
    def validate_area_and_dates(self):
        west, south, east, north = self.bbox
        if not (-180 < west < east < 180 and -56 <= south < north <= 75):
            raise ValueError("Geçerli ve batıdan doğuya sıralanmış koordinatlar gir.")
        if not date(2018, 1, 1) <= self.first <= date.today():
            raise ValueError("İlk tarih 2018 veya sonrasında ve bugünden ileri olmamalı.")
        if self.second is not None and not self.first < self.second <= date.today():
            raise ValueError("İkinci tarih ilk tarihten sonra ve bugünden ileri olmamalı.")
        if self.second is not None and self.mode != "pixel":
            raise ValueError("Tarih karşılaştırması için piksel modelini seç.")
        return self


def png(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def rgba(rgb, valid, alpha=255):
    return np.dstack((rgb, np.where(valid, alpha, 0).astype(np.uint8)))


def optical_rgb(scene, exposure=0.30):
    return np.rint(np.clip(scene.bands[:3].transpose(1, 2, 0) / exposure, 0, 1) * 255).astype("uint8")


@lru_cache(maxsize=1)
def tile_model():
    return modeli_yukle()[0]


@torch.inference_mode()
def predict_tiles(scene):
    rgb = optical_rgb(scene, exposure=0.275)
    labels = np.full(scene.valid.shape, UNKNOWN, dtype="uint8")
    images, slices = [], []
    height, width = labels.shape
    # Keep cells roughly 640 m wide while avoiding tiny remainders at the edges.
    edges_y = np.linspace(0, height, max(1, round(height / BOYUT)) + 1, dtype=int)
    edges_x = np.linspace(0, width, max(1, round(width / BOYUT)) + 1, dtype=int)
    for y0, y1 in zip(edges_y, edges_y[1:]):
        for x0, x1 in zip(edges_x, edges_x[1:]):
            cell = np.s_[y0:y1, x0:x1]
            if scene.valid[cell].mean() < 0.8:
                continue
            image = Image.fromarray(rgb[cell]).resize((BOYUT, BOYUT), Image.Resampling.BILINEAR)
            images.append(np.array(image))
            slices.append(cell)
    if images:
        inputs = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        outputs = tile_model()(olcekle(inputs)).argmax(dim=1).tolist()
        for cell, label in zip(slices, outputs, strict=True):
            labels[cell] = label
    labels[~scene.valid] = UNKNOWN
    return labels


def scene_response(scene, mask, legend, grid):
    rgb = optical_rgb(scene)
    colors = np.zeros((256, 3), dtype=np.uint8)
    for index, entry in enumerate(legend):
        colors[index] = ImageColor.getrgb(entry["color"])
    counts = np.bincount(mask.ravel(), minlength=256)[:len(legend)]
    return {
        "scene": scene.identifier, "acquired": scene.acquired,
        "clear_fraction": float(scene.valid.mean()), "mapped_fraction": float((mask != UNKNOWN).mean()),
        "rgb": png(rgba(rgb, scene.valid)), "mask": png(rgba(colors[mask], mask != UNKNOWN, 220)),
        "classes": [entry | {"pixels": int(count), "hectares": round(count * grid.pixel_hectares, 2)}
                    for entry, count in zip(legend, counts, strict=True) if count],
    }


def compare(first, second, grid, acquisition_dates):
    common = (first != UNKNOWN) & (second != UNKNOWN)
    changed = common & (first != second)
    if not common.any():
        raise SceneUnavailable("İki görüntünün geçerli pikselleri örtüşmüyor.")
    num_classes = len(COVER_LEGEND)
    pairs = first.astype("int16") * num_classes + second
    counts = np.bincount(pairs[changed], minlength=num_classes**2)
    transitions = []
    lookup = {}
    for pair in np.argsort(-counts, kind="stable"):
        if not counts[pair]:
            break
        start, end = divmod(int(pair), num_classes)
        row = {
            "before": COVER_LEGEND[start]["id"], "after": COVER_LEGEND[end]["id"],
            "before_label": COVER_LEGEND[start]["label"], "after_label": COVER_LEGEND[end]["label"],
            "pixels": int(counts[pair]), "hectares": round(counts[pair] * grid.pixel_hectares, 2),
        }
        lookup[int(pair)] = row
        transitions.append(row)
    features = []
    for geometry, pair in shapes(pairs, mask=changed, transform=grid.transform):
        properties = lookup[int(pair)]
        features.append({
            "type": "Feature",
            "geometry": transform_geom(CRS, "EPSG:4326", geometry, precision=7),
            "properties": {
                key: properties[key] for key in ("before", "after", "before_label", "after_label")
            } | acquisition_dates,
        })
    table = StringIO()
    columns = ("first_date", "second_date", "before", "after", "before_label", "after_label", "pixels", "hectares")
    writer = csv.DictWriter(table, fieldnames=columns)
    writer.writeheader()
    writer.writerows(row | acquisition_dates for row in transitions)
    fill = np.zeros((*first.shape, 3), dtype="uint8")
    fill[common] = (104, 119, 118)
    fill[changed] = (241, 134, 54)
    return {
        "common_pixels": int(common.sum()), "common_fraction": float(common.mean()),
        "changed_pixels": int(changed.sum()), "changed_fraction": float(changed.sum() / common.sum()),
        "changed_hectares": round(changed.sum() * grid.pixel_hectares, 2),
        "mask": png(rgba(fill, common, 220)), "transitions": transitions,
        "geojson": {"type": "FeatureCollection", "features": features}, "csv": table.getvalue(),
    }


@app.get("/api/health")
def health():
    return {"ok": True, "pixel_model": CHECKPOINT.is_file(), "tile_model": MODEL_YOLU.is_file()}


@app.get("/api/model")
def model_report():
    if not REPORT.exists():
        raise HTTPException(503, "Piksel modelinin değerlendirme raporu bulunamadı.")
    return json.loads(REPORT.read_text(encoding="utf-8"))


@app.post("/api/analyze")
def analyze(request: AnalysisRequest):
    if request.mode == "pixel" and not CHECKPOINT.is_file():
        raise HTTPException(503, "Piksel modelinin ağırlıkları bulunamadı.")
    try:
        grid = Grid.from_bbox(request.bbox)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

    if not INFLIGHT.acquire(blocking=False):
        raise HTTPException(429, "Analiz sunucusu meşgul. Biraz sonra tekrar dene.")
    try:
        legend = COVER_LEGEND if request.mode == "pixel" else TILE_LEGEND
        predict = predict_cover if request.mode == "pixel" else predict_tiles
        first = load_scene(grid.bounds, request.first)
        second = load_scene(grid.bounds, request.second) if request.second else None
        if second and first.acquired[:10] >= second.acquired[:10]:
            raise SceneUnavailable("Seçimler aynı güne denk geliyor veya görüntü sırası ters. Tarihleri birbirinden uzaklaştır.")
        mask_first = predict(first)
        output = {"bbox": grid.bounds, "mode": request.mode, "width": grid.width, "height": grid.height,
                  "scenes": [scene_response(first, mask_first, legend, grid)]}
        if second:
            mask_second = predict(second)
            output["scenes"].append(scene_response(second, mask_second, legend, grid))
            days = {"first_date": first.acquired[:10], "second_date": second.acquired[:10]}
            output["comparison"] = compare(mask_first, mask_second, grid, days)
        return output
    except SceneUnavailable as error:
        LOGGER.warning("Imagery unavailable: %s", error)
        message = str(error).split(" (", 1)[0] + "." if str(error).startswith("Sentinel-2 bantları") else str(error)
        raise HTTPException(422, message) from error
    finally:
        INFLIGHT.release()


if (ROOT / "web" / "dist" / "index.html").is_file():
    mimetypes.add_type("text/javascript", ".mjs")
    mimetypes.add_type("application/wasm", ".wasm")
    app.mount("/", StaticFiles(directory=ROOT / "web" / "dist", html=True), name="web")
