"""Spot-check semantic changes against the 2021 Evia mapped fire perimeter."""

from datetime import date
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import requests
from rasterio.features import rasterize
from rasterio.warp import transform_geom
import torch

from geo_data import CRS, Grid, center_bbox, load_scene
from geo_model import ROOT, predict_cover

SOURCE = (
    "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/"
    "EMSR527/EMSR527_AOI01_DEL_MONIT03_r1_RTP01_v1_vector.zip"
)
TARGETS = (date(2021, 7, 24), date(2021, 8, 27))
WINDOWS = ((23.22, 38.82), (23.42, 38.78), (23.18, 38.90))


def spot_check():
    response = requests.get(SOURCE, timeout=(10, 40))
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        name = next(name for name in archive.namelist() if "_observedEventA_" in name and name.endswith(".json"))
        features = json.loads(archive.read(name))["features"]
    fire = [transform_geom("EPSG:4326", CRS, feature["geometry"]) for feature in features]
    results = []
    for lon, lat in WINDOWS:
        bounds = center_bbox(lon, lat, 2400)
        grid = Grid.from_bbox(bounds)
        first, second = (load_scene(bounds, requested) for requested in TARGETS)
        if not first.acquired[:10] < "2021-08-04" < second.acquired[:10]:
            raise RuntimeError("Acquisitions must bracket the fire.")
        perimeter = rasterize(fire, out_shape=(grid.height, grid.width), transform=grid.transform).astype(bool)
        common = first.valid & second.valid
        delta = predict_cover(first) != predict_cover(second)
        inside, outside = common & perimeter, common & ~perimeter
        hits = int((inside & delta).sum())
        spillover = int((outside & delta).sum())
        result = {
            "bbox": bounds, "scene_ids": [first.identifier, second.identifier],
            "acquired": [first.acquired, second.acquired], "common_clear_fraction": float(common.mean()),
            "inside_clear_pixels": int(inside.sum()), "outside_clear_pixels": int(outside.sum()),
            "inside_changed_pixels": hits, "outside_changed_pixels": spillover,
            "inside_change_fraction": hits / int(inside.sum()) if inside.any() else None,
            "outside_change_fraction": spillover / int(outside.sum()) if outside.any() else None,
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {
        "event": "Copernicus EMSR527 wildfires on Evia, Greece, August 2021",
        "source": SOURCE, "reference_layer": name,
        "notes": "Spot check only. Fire perimeter and land-cover class changes describe different outcomes. Outside the perimeter, other changes or errors can occur.",
        "areas": results,
    }
    (ROOT / "artifacts" / "change_spot_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(2)
    spot_check()
