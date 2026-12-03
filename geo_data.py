"""Read public Sentinel-2 and WorldCover rasters on one analysis grid."""

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from math import ceil, cos, floor, radians
from urllib.parse import urlsplit

import certifi
import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio.errors import RasterioIOError
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds as window_from_bounds

STAC = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
CRS = "EPSG:3857"
OPTICAL = ("red", "green", "blue", "nir")


class SceneUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Grid:
    bounds: tuple[float, float, float, float]
    transform: Affine
    width: int
    height: int
    pixel_hectares: float

    @classmethod
    def from_bbox(cls, bounds):
        west, south, east, north = bounds
        projected = transform_bounds("EPSG:4326", CRS, *bounds)
        left, bottom, right, top = projected
        scale = cos(radians((south + north) / 2))
        width_m, height_m = (right - left) * scale, (top - bottom) * scale
        if not (150 <= width_m <= 3800 and 150 <= height_m <= 3800):
            raise ValueError("Alan her iki yönde 150 metre ile 3,8 km arasında olmalı.")
        width, height = round(width_m / 10), round(height_m / 10)
        return cls(bounds, from_bounds(*projected, width, height), width, height,
                   width_m * height_m / (width * height * 10_000))


@dataclass
class Scene:
    identifier: str
    acquired: str
    bands: np.ndarray
    valid: np.ndarray


def center_bbox(lon, lat, meters):
    dx = meters / (222_640 * cos(radians(lat)))
    dy = meters / 222_640
    return (lon - dx, lat - dy, lon + dx, lat + dy)


def _read(url, grid, resampling, dtype):
    target = np.zeros((grid.height, grid.width), dtype=dtype)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_CONNECTTIMEOUT="8", GDAL_HTTP_TIMEOUT="15",
                      GDAL_HTTP_CA_BUNDLE=certifi.where()):
        with rasterio.open(url) as source:
            bounds = transform_bounds("EPSG:4326", source.crs, *grid.bounds)
            estimate = window_from_bounds(*bounds, transform=source.transform)
            x0 = max(0, floor(estimate.col_off) - 2)
            y0 = max(0, floor(estimate.row_off) - 2)
            x1 = min(source.width, ceil(estimate.col_off + estimate.width) + 2)
            y1 = min(source.height, ceil(estimate.row_off + estimate.height) + 2)
            if x1 <= x0 or y1 <= y0:
                return target
            window = Window(x0, y0, x1 - x0, y1 - y0)
            reproject(source.read(1, window=window), target,
                      src_transform=source.window_transform(window), src_crs=source.crs,
                      src_nodata=0, dst_transform=grid.transform, dst_crs=CRS,
                      dst_nodata=0, resampling=resampling)
    return target


def _asset_url(asset):
    url = asset["href"]
    host = urlsplit(url)
    if (host.scheme, host.netloc) != ("https", "sentinel-cogs.s3.us-west-2.amazonaws.com"):
        raise SceneUnavailable("Görüntü için desteklenen bir Sentinel-2 kaynağı bulunamadı.")
    return url


def _catalog(bounds, requested, days):
    query = {
        "bbox": ",".join(map(str, bounds)),
        "datetime": f"{requested - timedelta(days=days)}T00:00:00Z/{requested + timedelta(days=days)}T23:59:59Z",
        "limit": 80,
    }
    try:
        response = requests.get(STAC, params=query, timeout=(8, 15))
        response.raise_for_status()
        return response.json()["features"]
    except (requests.RequestException, ValueError, KeyError) as error:
        raise SceneUnavailable("Sentinel-2 kataloğuna ulaşılamadı. Tekrar dene.") from error


@lru_cache(maxsize=12)
def load_scene(bounds, requested: date, days=15):
    grid = Grid.from_bbox(bounds)
    items = _catalog(bounds, requested, days)
    items.sort(key=lambda item: (
        abs((date.fromisoformat(item["properties"]["datetime"][:10]) - requested).days),
        item["properties"].get("eo:cloud_cover") or 0, item["id"],
    ))
    checked = set()
    raster_error = None
    for item in items:
        acquired = item["properties"]["datetime"]
        imagery = item["assets"]
        identity = (acquired[:10], item["properties"].get("grid:code", item["id"].split("_")[1]))
        if identity in checked or not {"scl", *OPTICAL}.issubset(imagery):
            continue
        checked.add(identity)
        if len(checked) > 10:
            break
        try:
            scl = _read(_asset_url(imagery["scl"]), grid, Resampling.nearest, "uint8")
            valid = np.isin(scl, (4, 5, 6))
            if valid.mean() < 0.5:
                continue
            bands = []
            for name in OPTICAL:
                asset = imagery[name]
                raw = _read(_asset_url(asset), grid, Resampling.bilinear, "float32")
                valid &= raw > 0
                metadata = asset.get("raster:bands", [{}])[0]
                scale = metadata.get("scale", 0.0001)
                offset = metadata.get("offset", 0)
                bands.append(np.clip(raw * scale + offset, 0, 1))
            if valid.mean() >= 0.5:
                pixels = np.stack(bands)
                pixels[:, ~valid] = 0
                return Scene(item["id"], acquired, pixels, valid)
        except RasterioIOError as error:
            raster_error = error
    if raster_error is not None:
        raise SceneUnavailable(f"Sentinel-2 bantları okunamadı ({raster_error}).") from raster_error
    raise SceneUnavailable(f"{requested:%d.%m.%Y} çevresinde (±{days} gün) alanın en az yarısı açık olan görüntü bulunamadı.")


def worldcover(grid):
    west, south, east, north = grid.bounds
    output = np.zeros((grid.height, grid.width), dtype=np.uint8)
    for lat in range(floor(south / 3) * 3, floor(north / 3) * 3 + 1, 3):
        for lon in range(floor(west / 3) * 3, floor(east / 3) * 3 + 1, 3):
            name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02}{'E' if lon >= 0 else 'W'}{abs(lon):03}"
            layer = _read(f"{WORLDCOVER}ESA_WorldCover_10m_2021_v200_{name}_Map.tif",
                          grid, Resampling.nearest, "uint8")
            output[layer > 0] = layer[layer > 0]
    return output
