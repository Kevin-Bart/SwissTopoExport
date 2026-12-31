"""
data_loader.py
==============
Récupération et mise en cache des données altimétriques Swisstopo (swissALTI3D via STAC API),
des contours officiels de lacs (Swisstopo / BAFU `ch.bafu.vec25-seen` + fallback Overpass),
et des limites administratives suisses (Communes & Cantons via `api3.geo.admin.ch`).

Systèmes de coordonnées :
- WGS84 (EPSG:4326) pour la carte interactive (OpenStreetMap / Folium) et GeoJSON.
- CH1903+ / LV95 (EPSG:2056) pour les rasters swissALTI3D et les calculs métriques exacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape
from shapely.ops import polygonize, transform as shapely_transform, unary_union

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# ---------------------------------------------------------------------------
# Constantes & Transformations de coordonnées
# ---------------------------------------------------------------------------
STAC_ITEMS_URL = "https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.swissalti3d/items"
GEO_ADMIN_SEARCH_URL = "https://api3.geo.admin.ch/rest/services/api/SearchServer"
GEO_ADMIN_MAPSERVER_URL = "https://api3.geo.admin.ch/rest/services/api/MapServer"

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
]

def _resolve_cache_dir() -> Path:
    """Utilise `.cache` local si inscriptible, sinon `/tmp/swisstopo_cache` (ex. Streamlit Cloud)."""
    local_dir = Path(__file__).resolve().parent / ".cache"
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        probe = local_dir / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return local_dir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "swisstopo_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


CACHE_DIR = _resolve_cache_dir()
TILES_CACHE_DIR = CACHE_DIR / "swisstopo_tiles"
LAKES_CACHE_DIR = CACHE_DIR / "swiss_lakes"
BOUNDARIES_CACHE_DIR = CACHE_DIR / "swiss_boundaries"

# Transformateurs pyproj (always_xy=True => lon, lat)
_WGS84_TO_LV95 = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
_LV95_TO_WGS84 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)

_HTTP_HEADERS = {"User-Agent": "SwissTopoExport/2.0 (Streamlit 3D Topo Generator)"}


def wgs84_to_lv95(lon: float, lat: float) -> Tuple[float, float]:
    """Convertit (lon, lat) WGS84 vers (E, N) CH1903+ / LV95 (mètres)."""
    return _WGS84_TO_LV95.transform(lon, lat)


def lv95_to_wgs84(e: float, n: float) -> Tuple[float, float]:
    """Convertit (E, N) CH1903+ / LV95 vers (lon, lat) WGS84."""
    return _LV95_TO_WGS84.transform(e, n)


def compute_bbox_from_center_and_size(
    center_lat: float,
    center_lon: float,
    geo_width_m: float,
    aspect_ratio_w_over_h: float,
) -> Dict[str, Any]:
    """
    Calcule l'emprise (bbox) exacte en LV95 et en WGS84 à partir d'un centre,
    d'une largeur géographique en mètres et d'un ratio largeur/hauteur.
    """
    ce, cn = wgs84_to_lv95(center_lon, center_lat)
    geo_height_m = geo_width_m / max(aspect_ratio_w_over_h, 1e-4)

    e_min = ce - geo_width_m / 2.0
    e_max = ce + geo_width_m / 2.0
    n_min = cn - geo_height_m / 2.0
    n_max = cn + geo_height_m / 2.0

    return _build_bbox_dict_from_lv95(e_min, n_min, e_max, n_max)


def _build_bbox_dict_from_lv95(
    e_min: float, n_min: float, e_max: float, n_max: float
) -> Dict[str, Any]:
    sw_lon, sw_lat = lv95_to_wgs84(e_min, n_min)
    se_lon, se_lat = lv95_to_wgs84(e_max, n_min)
    ne_lon, ne_lat = lv95_to_wgs84(e_max, n_max)
    nw_lon, nw_lat = lv95_to_wgs84(e_min, n_max)

    lon_min = min(sw_lon, nw_lon)
    lon_max = max(se_lon, ne_lon)
    lat_min = min(sw_lat, se_lat)
    lat_max = max(nw_lat, ne_lat)

    ce = 0.5 * (e_min + e_max)
    cn = 0.5 * (n_min + n_max)
    clon, clat = lv95_to_wgs84(ce, cn)

    return {
        "lv95": (float(e_min), float(n_min), float(e_max), float(n_max)),
        "wgs84": (float(lon_min), float(lat_min), float(lon_max), float(lat_max)),
        "corners_wgs84": [
            (sw_lat, sw_lon),
            (se_lat, se_lon),
            (ne_lat, ne_lon),
            (nw_lat, nw_lon),
        ],
        "geo_width_m": float(e_max - e_min),
        "geo_height_m": float(n_max - n_min),
        "center_lv95": (float(ce), float(cn)),
        "center_wgs84": (float(clat), float(clon)),
    }


def compute_bbox_from_polygon_wgs84(
    geojson_geom: Dict[str, Any],
    padding_ratio: float = 0.04,
) -> Dict[str, Any]:
    """
    Calcule l'emprise LV95/WGS84 englobant exactement un polygone GeoJSON (WGS84)
    avec une légère marge (`padding_ratio`).
    """
    geom_wgs = shape(geojson_geom)
    geom_lv95 = shapely_transform(lambda x, y, z=None: _WGS84_TO_LV95.transform(x, y), geom_wgs)
    e_min, n_min, e_max, n_max = geom_lv95.bounds
    pad_e = max((e_max - e_min) * padding_ratio, 50.0)
    pad_n = max((n_max - n_min) * padding_ratio, 50.0)
    return _build_bbox_dict_from_lv95(e_min - pad_e, n_min - pad_n, e_max + pad_e, n_max + pad_n)


def polygon_wgs84_to_physical_mm(
    geojson_geom: Dict[str, Any],
    bbox_lv95: Tuple[float, float, float, float],
    total_width_mm: float,
    total_height_mm: float,
):
    """
    Convertit un polygone GeoJSON (WGS84) en géométrie Shapely en mm dans le repère
    physique [0, total_width_mm] × [0, total_height_mm] (Ouest->Est, Sud->Nord).
    """
    e_min, n_min, e_max, n_max = bbox_lv95
    geo_w = max(e_max - e_min, 1e-6)
    geo_h = max(n_max - n_min, 1e-6)

    def _to_mm(x, y, z=None):
        e, n = _WGS84_TO_LV95.transform(x, y)
        return (e - e_min) / geo_w * total_width_mm, (n - n_min) / geo_h * total_height_mm

    geom_wgs = shape(geojson_geom)
    geom_mm = shapely_transform(_to_mm, geom_wgs)
    if not geom_mm.is_valid:
        geom_mm = geom_mm.buffer(0)
    return geom_mm.intersection(box(0.0, 0.0, total_width_mm, total_height_mm))


# ---------------------------------------------------------------------------
# Communes & Cantons suisses (Swisstopo api3.geo.admin.ch)
# ---------------------------------------------------------------------------
def search_swiss_boundaries(query: str, limit: int = 12) -> List[Dict[str, str]]:
    """
    Recherche une commune (`gg25`) ou un canton (`kantone`) suisse via l'API officielle
    Swisstopo `SearchServer`.
    """
    if not query or len(query.strip()) < 2:
        return []
    resp = requests.get(
        GEO_ADMIN_SEARCH_URL,
        params={
            "searchText": query.strip(),
            "type": "locations",
            "origins": "gg25,kantone",
            "limit": limit,
        },
        headers=_HTTP_HEADERS,
        timeout=12,
    )
    resp.raise_for_status()
    data = resp.json()

    results: List[Dict[str, str]] = []
    for item in data.get("results", []):
        attrs = item.get("attrs", {})
        origin = attrs.get("origin", "")
        raw_label = re.sub(r"<[^>]+>", "", attrs.get("label", ""))
        fid = str(attrs.get("featureId", ""))
        if not fid or origin not in ("gg25", "kantone"):
            continue
        kind = "Canton" if origin == "kantone" else "Commune"
        results.append(
            {
                "label": f"{raw_label} ({kind})",
                "name": raw_label,
                "origin": origin,
                "kind": kind,
                "feature_id": fid,
            }
        )
    return results


def fetch_swiss_boundary_geojson(origin: str, feature_id: str) -> Dict[str, Any]:
    """
    Télécharge le polygone officiel GeoJSON (WGS84) d'une commune ou d'un canton suisse
    depuis Swisstopo `swissBOUNDARIES3D`, avec cache disque local.
    """
    layer = (
        "ch.swisstopo.swissboundaries3d-kanton-flaeche.fill"
        if origin == "kantone"
        else "ch.swisstopo.swissboundaries3d-gemeinde-flaeche.fill"
    )
    BOUNDARIES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = BOUNDARIES_CACHE_DIR / f"{origin}_{feature_id}.geojson"

    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"{GEO_ADMIN_MAPSERVER_URL}/{layer}/{feature_id}"
    resp = requests.get(
        url,
        params={"geometryFormat": "geojson", "sr": "4326"},
        headers=_HTTP_HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    feature = payload.get("feature")
    if not feature or not feature.get("geometry"):
        raise RuntimeError(f"Géométrie introuvable pour {origin}/{feature_id}.")

    cache_file.write_text(json.dumps(feature), encoding="utf-8")
    return feature


def fetch_switzerland_geojson() -> Dict[str, Any]:
    """
    Télécharge le polygone officiel GeoJSON (WGS84) de la Suisse entière
    depuis Swisstopo (`ch.swisstopo.swissboundaries3d-land-flaeche.fill/CH`).
    """
    BOUNDARIES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = BOUNDARIES_CACHE_DIR / "land_CH.geojson"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"{GEO_ADMIN_MAPSERVER_URL}/ch.swisstopo.swissboundaries3d-land-flaeche.fill/CH"
    resp = requests.get(
        url,
        params={"geometryFormat": "geojson", "sr": "4326"},
        headers=_HTTP_HEADERS,
        timeout=25,
    )
    resp.raise_for_status()
    feature = resp.json().get("feature")
    if not feature or not feature.get("geometry"):
        raise RuntimeError("Impossible de charger le contour officiel de la Suisse.")

    cache_file.write_text(json.dumps(feature), encoding="utf-8")
    return feature


def fetch_neighboring_communes(
    base_geom_wgs84: Dict[str, Any],
    exclude_names: Optional[List[str]] = None,
    timeout: int = 20,
) -> List[Dict[str, Any]]:
    """
    Recherche toutes les communes suisses limitrophes (adjacentes) au polygone donné
    via Swisstopo `MapServer/identify` sur `ch.swisstopo.swissboundaries3d-gemeinde-flaeche.fill`.
    """
    base_wgs = shape(base_geom_wgs84)
    base_lv95 = shapely_transform(lambda x, y, z=None: _WGS84_TO_LV95.transform(x, y), base_wgs)
    if not base_lv95.is_valid:
        base_lv95 = base_lv95.buffer(0)

    e_min, n_min, e_max, n_max = base_lv95.bounds
    pad = 500.0
    env_str = f"{e_min - pad:.1f},{n_min - pad:.1f},{e_max + pad:.1f},{n_max + pad:.1f}"

    resp = requests.get(
        f"{GEO_ADMIN_MAPSERVER_URL}/identify",
        params={
            "geometryType": "esriGeometryEnvelope",
            "geometry": env_str,
            "layers": "all:ch.swisstopo.swissboundaries3d-gemeinde-flaeche.fill",
            "sr": "2056",
            "geometryFormat": "geojson",
            "returnGeometry": "true",
            "tolerance": "0",
            "mapExtent": env_str,
            "imageDisplay": "500,500,96",
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])

    # Zone tampon de 150 m autour du territoire courant pour détecter les communes limitrophes
    touch_zone = base_lv95.buffer(150.0)
    exclude_set = {n.strip().lower() for n in (exclude_names or [])}

    neighbors_by_name: Dict[str, Dict[str, Any]] = {}
    for res in results:
        props = res.get("properties") or {}
        name = str(props.get("gemname") or props.get("name") or "").strip()
        if not name or name.lower() in exclude_set:
            continue
        geom_raw = res.get("geometry")
        if not geom_raw:
            continue
        try:
            g_lv95 = shape(geom_raw)
            if not g_lv95.is_valid:
                g_lv95 = g_lv95.buffer(0)
            if not g_lv95.intersects(touch_zone):
                continue
            # Ignore une commune déjà quasi-totalement incluse dans le territoire de base
            if g_lv95.area > 0 and (g_lv95.intersection(base_lv95).area / g_lv95.area) > 0.85:
                continue
            g_wgs = shapely_transform(lambda x, y, z=None: _LV95_TO_WGS84.transform(x, y), g_lv95)
            if not g_wgs.is_valid:
                g_wgs = g_wgs.buffer(0)
            if name in neighbors_by_name:
                # Fusionne les éventuelles enclaves portant le même nom de commune
                prev = shape(neighbors_by_name[name]["geometry"])
                merged = unary_union([prev, g_wgs])
                neighbors_by_name[name]["geometry"] = json.loads(json.dumps(merged.__geo_interface__))
            else:
                neighbors_by_name[name] = {
                    "name": name,
                    "feature_id": str(res.get("featureId", name)),
                    "geometry": json.loads(json.dumps(g_wgs.__geo_interface__)),
                }
        except Exception:
            continue

    return sorted(neighbors_by_name.values(), key=lambda x: x["name"])


def merge_geojson_geometries(geoms_wgs84: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fusionne plusieurs géométries GeoJSON (WGS84) en un seul polygone propre."""
    shapes = []
    for g in geoms_wgs84:
        s = shape(g)
        if not s.is_valid:
            s = s.buffer(0)
        if not s.is_empty:
            shapes.append(s)
    if not shapes:
        raise ValueError("Aucune géométrie valide à fusionner.")
    merged = unary_union(shapes)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return json.loads(json.dumps(merged.__geo_interface__))


def compute_circle_polygon_wgs84(
    center_lat: float,
    center_lon: float,
    diameter_m: float,
    resolution: int = 32,
) -> Dict[str, Any]:
    """
    Crée un polygone circulaire métrique parfaitement lisse en LV95 (128 sommets par défaut)
    puis le convertit en GeoJSON WGS84.
    """
    ce, cn = wgs84_to_lv95(center_lon, center_lat)
    circle_lv95 = Point(ce, cn).buffer(diameter_m / 2.0, resolution=resolution)
    circle_wgs = shapely_transform(lambda x, y, z=None: _LV95_TO_WGS84.transform(x, y), circle_lv95)
    return json.loads(json.dumps(circle_wgs.__geo_interface__))


# ---------------------------------------------------------------------------
# Swisstopo STAC API (swissALTI3D) + Fallback / Complément frontalier Terrarium
# ---------------------------------------------------------------------------
def query_swissalti3d_items(
    bbox_wgs84: Tuple[float, float, float, float],
    resolution_m: float = 2.0,
    max_items: int = 300,
    timeout: int = 30,
) -> List[Dict[str, str]]:
    """
    Interroge l'API STAC de Swisstopo pour obtenir les URLs des tuiles GeoTIFF
    swissALTI3D couvrant la bbox WGS84 (lon_min, lat_min, lon_max, lat_max).
    """
    lon_min, lat_min, lon_max, lat_max = bbox_wgs84
    bbox_str = f"{lon_min:.6f},{lat_min:.6f},{lon_max:.6f},{lat_max:.6f}"
    res_tag = "_0.5_" if resolution_m <= 0.5 else "_2_"

    items: List[Dict[str, str]] = []
    next_url: Optional[str] = f"{STAC_ITEMS_URL}?bbox={bbox_str}&limit=100"

    session = requests.Session()
    session.headers.update(_HTTP_HEADERS)

    while next_url and len(items) < max_items:
        resp = session.get(next_url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        for feat in data.get("features", []):
            assets = feat.get("assets", {})
            chosen_url = None
            chosen_name = None

            for name, asset in assets.items():
                if name.endswith(".tif") and res_tag in name:
                    chosen_url = asset["href"]
                    chosen_name = name
                    break

            if not chosen_url:
                for name, asset in assets.items():
                    if name.endswith(".tif"):
                        chosen_url = asset["href"]
                        chosen_name = name
                        break

            if chosen_url and chosen_name:
                items.append({"id": feat["id"], "filename": chosen_name, "url": chosen_url})
                if len(items) >= max_items:
                    break

        next_url = None
        for link in data.get("links", []):
            if link.get("rel") == "next":
                next_url = link.get("href")
                break

    return items


def _download_single_tile(item: Dict[str, str], cache_dir: Path, timeout: int = 45) -> Path:
    """Télécharge une tuile GeoTIFF avec mise en cache locale."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / item["filename"]
    if local_path.exists() and local_path.stat().st_size > 1024:
        return local_path

    tmp_path = local_path.with_suffix(".tif.part")
    resp = requests.get(item["url"], stream=True, headers=_HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=131072):
            if chunk:
                f.write(chunk)
    os.replace(tmp_path, local_path)
    return local_path


def _fill_nodata_nearest(grid: np.ndarray, nodata_mask: np.ndarray) -> np.ndarray:
    if not np.any(nodata_mask):
        return grid
    if np.all(nodata_mask):
        return np.zeros_like(grid, dtype=np.float32)
    indices = distance_transform_edt(nodata_mask, return_distances=False, return_indices=True)
    return grid[tuple(indices)].astype(np.float32)


def _fetch_terrarium_grid(
    bbox_lv95: Tuple[float, float, float, float],
    bbox_wgs84: Tuple[float, float, float, float],
    target_nx: int,
    target_ny: int,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[np.ndarray, int, int]:
    """Charge la grille d'altitudes depuis les tuiles publiques AWS Terrarium."""
    lon_min, lat_min, lon_max, lat_max = bbox_wgs84
    e_min, n_min, e_max, n_max = bbox_lv95

    span_deg = max(lon_max - lon_min, lat_max - lat_min)
    zoom = int(np.clip(round(math.log2(360.0 / max(span_deg, 1e-4)) + 1.5), 8, 12))

    def deg2num(lat_deg: float, lon_deg: float, z: int) -> Tuple[int, int]:
        lat_rad = math.radians(lat_deg)
        n = 2.0 ** z
        xtile = int((lon_deg + 180.0) / 360.0 * n)
        ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
        return xtile, ytile

    x0, y0 = deg2num(lat_max, lon_min, zoom)
    x1, y1 = deg2num(lat_min, lon_max, zoom)
    tx_min, tx_max = min(x0, x1), max(x0, x1)
    ty_min, ty_max = min(y0, y1), max(y0, y1)

    n_tiles_x = tx_max - tx_min + 1
    n_tiles_y = ty_max - ty_min + 1
    mosaic = np.zeros((n_tiles_y * 256, n_tiles_x * 256), dtype=np.float32)

    tile_coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]
    terrarium_cache = CACHE_DIR / "terrarium_tiles"
    terrarium_cache.mkdir(parents=True, exist_ok=True)

    def _get_terrarium(tx: int, ty: int) -> Tuple[int, int, np.ndarray]:
        cpath = terrarium_cache / f"t_{zoom}_{tx}_{ty}.png"
        if cpath.exists():
            img = Image.open(cpath).convert("RGB")
        else:
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{tx}/{ty}.png"
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            cpath.write_bytes(r.content)
            img = Image.open(BytesIO(r.content)).convert("RGB")
        arr = np.asarray(img, dtype=np.float32)
        elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
        return tx, ty, elev

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_get_terrarium, tx, ty) for tx, ty in tile_coords]
        for fut in as_completed(futs):
            tx, ty, tile_elev = fut.result()
            iy = (ty - ty_min) * 256
            ix = (tx - tx_min) * 256
            mosaic[iy : iy + 256, ix : ix + 256] = tile_elev
            done += 1
            if progress_callback:
                progress_callback(0.15 + 0.65 * (done / len(tile_coords)), f"Tuiles MNT : {done}/{len(tile_coords)}")

    n_pow = 2.0 ** zoom
    es = np.linspace(e_min, e_max, target_nx)
    ns = np.linspace(n_max, n_min, target_ny)  # Nord -> Sud
    ee, nn = np.meshgrid(es, ns)
    lons, lats = _LV95_TO_WGS84.transform(ee, nn)

    px = ((lons + 180.0) / 360.0 * n_pow - tx_min) * 256.0
    lat_rad = np.radians(lats)
    py = ((1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * n_pow - ty_min) * 256.0

    px = np.clip(px, 0, mosaic.shape[1] - 1.001)
    py = np.clip(py, 0, mosaic.shape[0] - 1.001)

    interp = RegularGridInterpolator(
        (np.arange(mosaic.shape[0]), np.arange(mosaic.shape[1])),
        mosaic,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    elev_grid = interp(np.stack([py.ravel(), px.ravel()], axis=-1)).reshape(target_ny, target_nx).astype(np.float32)
    return elev_grid, zoom, len(tile_coords)


def fetch_swissalti3d_dem(
    bbox_lv95: Tuple[float, float, float, float],
    bbox_wgs84: Tuple[float, float, float, float],
    target_nx: int,
    target_ny: int,
    resolution_m: float = 2.0,
    max_workers: int = 8,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Télécharge, assemble et rééchantillonne le MNT swissALTI3D sur l'emprise exacte
    `bbox_lv95 = (e_min, n_min, e_max, n_max)` à la grille cible `(target_ny, target_nx)`.
    Complète automatiquement les zones frontalières hors Suisse (ex. côté italien du Cervin)
    avec le MNT Terrarium pour éviter tout aplat artificiel.
    """
    if not HAS_RASTERIO:
        raise RuntimeError("Le module 'rasterio' est requis pour lire les GeoTIFF swissALTI3D.")

    e_min, n_min, e_max, n_max = bbox_lv95
    area_km2 = ((e_max - e_min) * (n_max - n_min)) / 1e6
    effective_res = 2.0 if (area_km2 > 9.0 or resolution_m >= 2.0) else 0.5

    cache_key = hashlib.md5(
        f"v2_{e_min:.1f}_{n_min:.1f}_{e_max:.1f}_{n_max:.1f}_{target_nx}_{target_ny}_{effective_res}".encode()
    ).hexdigest()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    grid_cache_file = CACHE_DIR / f"dem_{cache_key}.npz"

    if grid_cache_file.exists():
        if progress_callback:
            progress_callback(1.0, "MNT chargé depuis le cache local.")
        cached = np.load(grid_cache_file, allow_pickle=True)
        elev = cached["elevation"].astype(np.float32)
        return {
            "elevation": elev,
            "bbox_lv95": bbox_lv95,
            "source": str(cached["source"]),
            "tiles_count": int(cached["tiles_count"]),
            "z_min": float(np.nanmin(elev)),
            "z_max": float(np.nanmax(elev)),
        }

    if area_km2 > 180.0:
        if progress_callback:
            progress_callback(0.1, f"Grande zone ({area_km2:.0f} km²) : chargement MNT multi-échelle rapide...")
        elev_grid, zoom, n_tiles = _fetch_terrarium_grid(
            bbox_lv95, bbox_wgs84, target_nx, target_ny, progress_callback
        )
        source_label = f"AWS Terrarium DEM (zoom {zoom}, grande emprise)"
        np.savez_compressed(grid_cache_file, elevation=elev_grid, source=source_label, tiles_count=n_tiles)
        return {
            "elevation": elev_grid,
            "bbox_lv95": bbox_lv95,
            "source": source_label,
            "tiles_count": n_tiles,
            "z_min": float(np.min(elev_grid)),
            "z_max": float(np.max(elev_grid)),
        }

    if progress_callback:
        progress_callback(0.05, "Interrogation de l'API STAC Swisstopo (swissALTI3D)...")

    items = query_swissalti3d_items(bbox_wgs84, resolution_m=effective_res, max_items=300)
    if not items:
        elev_grid, zoom, n_tiles = _fetch_terrarium_grid(
            bbox_lv95, bbox_wgs84, target_nx, target_ny, progress_callback
        )
        source_label = f"AWS Terrarium DEM (zoom {zoom}, hors Suisse)"
        np.savez_compressed(grid_cache_file, elevation=elev_grid, source=source_label, tiles_count=n_tiles)
        return {
            "elevation": elev_grid,
            "bbox_lv95": bbox_lv95,
            "source": source_label,
            "tiles_count": n_tiles,
            "z_min": float(np.min(elev_grid)),
            "z_max": float(np.max(elev_grid)),
        }

    local_files: List[Path] = []
    total = len(items)
    completed = 0

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, total))) as pool:
        futures = {pool.submit(_download_single_tile, it, TILES_CACHE_DIR): it for it in items}
        for fut in as_completed(futures):
            local_files.append(fut.result())
            completed += 1
            if progress_callback:
                progress_callback(
                    0.10 + 0.62 * (completed / total),
                    f"Tuiles swissALTI3D ({effective_res:g} m) : {completed}/{total}",
                )

    if progress_callback:
        progress_callback(0.76, "Assemblage et rééchantillonnage du MNT...")

    dst_transform = rasterio.transform.from_bounds(e_min, n_min, e_max, n_max, target_nx, target_ny)
    dst_array = np.full((target_ny, target_nx), np.nan, dtype=np.float32)

    for idx, fpath in enumerate(local_files):
        with rasterio.open(fpath) as src:
            sb = src.bounds
            if sb.right < e_min or sb.left > e_max or sb.top < n_min or sb.bottom > n_max:
                continue

            tmp = np.full((target_ny, target_nx), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs or "EPSG:2056",
                src_nodata=src.nodata,
                dst_transform=dst_transform,
                dst_crs="EPSG:2056",
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            valid = ~np.isnan(tmp)
            dst_array[valid] = tmp[valid]

        if progress_callback and (idx + 1) % max(1, len(local_files) // 5) == 0:
            progress_callback(
                0.76 + 0.14 * ((idx + 1) / len(local_files)),
                f"Assemblage raster : {idx + 1}/{len(local_files)}",
            )

    nodata_mask = np.isnan(dst_array)
    source_label = f"Swisstopo swissALTI3D ({effective_res:g} m)"

    if np.all(nodata_mask):
        elev_grid, zoom, n_tiles = _fetch_terrarium_grid(
            bbox_lv95, bbox_wgs84, target_nx, target_ny, progress_callback
        )
        dst_array = elev_grid
        source_label = f"AWS Terrarium DEM (zoom {zoom})"
    elif np.any(nodata_mask):
        nodata_ratio = float(np.mean(nodata_mask))
        # Si zone frontalière (ex. Cervin côté Italie), on complète avec le vrai relief Terrarium !
        if nodata_ratio > 0.005:
            try:
                if progress_callback:
                    progress_callback(0.92, "Complément du relief frontalier hors Suisse...")
                terr_grid, _, _ = _fetch_terrarium_grid(bbox_lv95, bbox_wgs84, target_nx, target_ny, None)
                valid_mask = ~nodata_mask
                offset = float(np.median(dst_array[valid_mask] - terr_grid[valid_mask]))
                dst_array[nodata_mask] = terr_grid[nodata_mask] + offset
                source_label = f"Swisstopo swissALTI3D ({effective_res:g} m) + relief frontalier"
            except Exception:
                dst_array = _fill_nodata_nearest(dst_array, nodata_mask)
        else:
            dst_array = _fill_nodata_nearest(dst_array, nodata_mask)

    np.savez_compressed(
        grid_cache_file,
        elevation=dst_array,
        source=source_label,
        tiles_count=len(local_files),
    )

    if progress_callback:
        progress_callback(1.0, f"MNT prêt ({target_nx} × {target_ny} pts).")

    return {
        "elevation": dst_array,
        "bbox_lv95": bbox_lv95,
        "source": source_label,
        "tiles_count": len(local_files),
        "z_min": float(np.min(dst_array)),
        "z_max": float(np.max(dst_array)),
    }


# ---------------------------------------------------------------------------
# Lacs & Plans d'eau (Swisstopo BAFU officiel + fallback Overpass)
# ---------------------------------------------------------------------------
def fetch_swiss_lakes_geojson(
    bbox_lv95: Tuple[float, float, float, float],
    bbox_wgs84: Tuple[float, float, float, float],
    timeout: int = 25,
) -> Dict[str, Any]:
    """
    Récupère les polygones des lacs officiels de Suisse via Swisstopo / BAFU
    (`ch.bafu.vec25-seen` sur `api3.geo.admin.ch`), rapide et sans limite 429.
    En cas d'absence de résultat (ex. hors Suisse), bascule sur Overpass API.
    """
    e_min, n_min, e_max, n_max = bbox_lv95
    cache_key = hashlib.md5(
        f"bafu_v2_{e_min:.0f}_{n_min:.0f}_{e_max:.0f}_{n_max:.0f}".encode()
    ).hexdigest()
    LAKES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = LAKES_CACHE_DIR / f"{cache_key}.geojson"

    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    env_str = f"{e_min:.1f},{n_min:.1f},{e_max:.1f},{n_max:.1f}"
    try:
        resp = requests.get(
            f"{GEO_ADMIN_MAPSERVER_URL}/identify",
            params={
                "geometryType": "esriGeometryEnvelope",
                "geometry": env_str,
                "layers": "all:ch.bafu.vec25-seen",
                "sr": "2056",
                "geometryFormat": "geojson",
                "returnGeometry": "true",
                "tolerance": "0",
                "mapExtent": env_str,
                "imageDisplay": "500,500,96",
            },
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        features: List[Dict[str, Any]] = []
        for idx, res in enumerate(payload.get("results", []), start=1):
            geom_lv95_raw = res.get("geometry")
            if not geom_lv95_raw:
                continue
            geom_lv95 = shape(geom_lv95_raw)
            if geom_lv95.is_empty:
                continue
            geom_wgs = shapely_transform(
                lambda x, y, z=None: _LV95_TO_WGS84.transform(x, y), geom_lv95
            )
            if not geom_wgs.is_valid:
                geom_wgs = geom_wgs.buffer(0)
            props = res.get("properties") or {}
            lake_name = props.get("name") or props.get("gewaessername") or f"Lac_{idx:02d}"
            features.append(
                {
                    "type": "Feature",
                    "properties": {"name": str(lake_name), "source": "Swisstopo/BAFU"},
                    "geometry": json.loads(json.dumps(geom_wgs.__geo_interface__)),
                }
            )
        geojson = {"type": "FeatureCollection", "features": features}
        cache_file.write_text(json.dumps(geojson), encoding="utf-8")
        return geojson
    except Exception:
        # Fallback Overpass uniquement si Swisstopo échoue
        return fetch_osm_lakes_geojson(bbox_wgs84, timeout=timeout)


def _overpass_elements_to_geojson(elements: List[Dict[str, Any]]) -> Dict[str, Any]:
    features = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", tags.get("name:fr", tags.get("name:de", "")))
        el_type = el.get("type")

        if el_type == "way" and "geometry" in el:
            coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
            if len(coords) >= 4:
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                try:
                    poly = Polygon(coords)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if not poly.is_empty and poly.area > 0:
                        features.append(
                            {
                                "type": "Feature",
                                "properties": {"name": name or f"Lac_{el['id']}", "source": "OpenStreetMap"},
                                "geometry": json.loads(json.dumps(poly.__geo_interface__)),
                            }
                        )
                except Exception:
                    continue

        elif el_type == "relation" and "members" in el:
            outer_lines, inner_lines = [], []
            for m in el["members"]:
                if m.get("type") == "way" and "geometry" in m:
                    line = [(pt["lon"], pt["lat"]) for pt in m["geometry"]]
                    if len(line) >= 2:
                        (inner_lines if m.get("role") == "inner" else outer_lines).append(line)
            if not outer_lines:
                continue
            try:
                outer_polys = list(polygonize(outer_lines))
                if not outer_polys:
                    continue
                geom = unary_union(outer_polys)
                if inner_lines:
                    inner_polys = list(polygonize(inner_lines))
                    if inner_polys:
                        geom = geom.difference(unary_union(inner_polys))
                if not geom.is_valid:
                    geom = geom.buffer(0)
                if not geom.is_empty and geom.area > 0:
                    features.append(
                        {
                            "type": "Feature",
                            "properties": {"name": name or f"Lac_{el['id']}", "source": "OpenStreetMap"},
                            "geometry": json.loads(json.dumps(geom.__geo_interface__)),
                        }
                    )
            except Exception:
                continue

    return {"type": "FeatureCollection", "features": features}


def fetch_osm_lakes_geojson(
    bbox_wgs84: Tuple[float, float, float, float],
    timeout: int = 30,
) -> Dict[str, Any]:
    """Fallback OpenStreetMap / Overpass pour les plans d'eau."""
    lon_min, lat_min, lon_max, lat_max = bbox_wgs84
    cache_key = hashlib.md5(
        f"osm_lakes_{lon_min:.4f}_{lat_min:.4f}_{lon_max:.4f}_{lat_max:.4f}".encode()
    ).hexdigest()
    LAKES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = LAKES_CACHE_DIR / f"{cache_key}.geojson"

    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    query = f"""
    [out:json][timeout:25];
    (
      way["natural"="water"]({lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f});
      relation["natural"="water"]({lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f});
    );
    out geom;
    """

    last_err = None
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, headers=_HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            geojson = _overpass_elements_to_geojson(data.get("elements", []))
            cache_file.write_text(json.dumps(geojson), encoding="utf-8")
            return geojson
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"Impossible de récupérer les lacs via Overpass API : {last_err}")


def parse_lakes_to_physical_mm(
    geojson_data: Dict[str, Any],
    bbox_lv95: Tuple[float, float, float, float],
    total_width_mm: float,
    total_height_mm: float,
    min_area_mm2: float = 4.0,
) -> List[Dict[str, Any]]:
    """
    Convertit une FeatureCollection GeoJSON (WGS84) en polygones Shapely
    en coordonnées physiques de la maquette (mm).
    """
    e_min, n_min, e_max, n_max = bbox_lv95
    geo_w = e_max - e_min
    geo_h = n_max - n_min
    clip_box_mm = box(0.0, 0.0, total_width_mm, total_height_mm)

    def _wgs84_to_mm(x, y, z=None):
        e, n = _WGS84_TO_LV95.transform(x, y)
        mx = (e - e_min) / geo_w * total_width_mm
        my = (n - n_min) / geo_h * total_height_mm
        return mx, my

    features = geojson_data.get("features", [])
    if geojson_data.get("type") in ("Polygon", "MultiPolygon"):
        features = [{"type": "Feature", "properties": {"name": "Lac_01"}, "geometry": geojson_data}]

    lakes: List[Dict[str, Any]] = []
    idx = 1
    for feat in features:
        geom_raw = feat.get("geometry")
        if not geom_raw or geom_raw.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            geom_wgs = shape(geom_raw)
            if geom_wgs.is_empty:
                continue
            geom_mm = shapely_transform(_wgs84_to_mm, geom_wgs)
            if not geom_mm.is_valid:
                geom_mm = geom_mm.buffer(0)
            clipped = geom_mm.intersection(clip_box_mm)
            if clipped.is_empty:
                continue

            if isinstance(clipped, Polygon):
                polys = [clipped]
            elif isinstance(clipped, MultiPolygon):
                polys = list(clipped.geoms)
            else:
                polys = [g for g in getattr(clipped, "geoms", []) if isinstance(g, Polygon)]

            valid_polys = [p for p in polys if p.area >= min_area_mm2]
            if not valid_polys:
                continue

            merged = unary_union(valid_polys)
            props = feat.get("properties") or {}
            raw_name = props.get("name") or props.get("NAME") or f"Lac_{idx:02d}"
            lakes.append(
                {
                    "id": idx,
                    "name": str(raw_name),
                    "geometry_mm": merged,
                    "area_mm2": float(merged.area),
                }
            )
            idx += 1
        except Exception:
            continue

    lakes.sort(key=lambda item: item["area_mm2"], reverse=True)
    for new_i, lake in enumerate(lakes, start=1):
        lake["id"] = new_i
    return lakes
