"""
mesh_generator.py
=================
Génération de maillages 3D étanches (watertight / manifold) pour l'impression 3D
multi-tuiles de cartes topographiques :
- Mode Plein (Solide) et Mode Coque Évidée (Shell) avec cadre périmétrique et paroi constante
- Découpage automatique rectangulaire OU optimal sur forme libre / commune / canton
- Soustraction des lacs dans le relief + inserts séparés avec tolérance XY
- Maillage de prévisualisation sous-échantillonné proprement (zéro trou)
- Colorisation par strates Z (% / mm / Altitude m) incluant mode 1 couleur
- Export ZIP (STL binaire / OBJ) avec noms personnalisés + instructions_couleurs.md
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import Delaunay, cKDTree
from shapely import contains_xy as shapely_contains_xy
from shapely.geometry import MultiPolygon, Polygon, box


# ---------------------------------------------------------------------------
# Structures de configuration
# ---------------------------------------------------------------------------
@dataclass
class ColorStratum:
    name: str
    hex_color: str
    z_start_mm: float
    z_end_mm: float
    filament_code: str = ""


@dataclass
class MeshConfig:
    total_width_mm: float = 200.0
    total_height_mm: float = 200.0
    geo_width_m: float = 4000.0
    geo_height_m: float = 4000.0
    max_tile_w_mm: float = 200.0
    max_tile_h_mm: float = 200.0
    z_factor: float = 1.2
    base_thickness_mm: float = 3.0
    mode: str = "solid"  # "solid", "projection" ou "shell"
    frame_width_mm: float = 5.0
    shell_thickness_mm: float = 3.0
    projection_overhang_deg: float = 48.0
    projection_pad_radius_mm: float = 3.0
    smoothing_sigma: float = 1.0
    lake_depth_mm: float = 0.6
    lake_tolerance_mm: float = 0.2
    lake_rim_margin_mm: float = 3.0
    split_lakes_by_tile: bool = True
    enable_connectors: bool = False
    connectors_per_edge: int = 2
    pin_diameter_mm: float = 3.0
    pin_length_mm: float = 8.0
    pin_tolerance_mm: float = 0.2
    tile_prefix: str = "tuile"


def sanitize_filename(name: str, fallback: str = "tuile") -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    return clean.strip("_")[:40] or fallback


# ---------------------------------------------------------------------------
# Calcul de grille & Découpage optimal sur forme libre
# ---------------------------------------------------------------------------
def compute_tiling_grid(
    total_width_mm: float,
    total_height_mm: float,
    max_tile_w_mm: float,
    max_tile_h_mm: float,
    clip_polygon_mm=None,
) -> Dict[str, Any]:
    """
    Calcule la grille de découpage en tuiles imprimables.
    Si `clip_polygon_mm` est fourni (forme libre, commune ou canton), recherche le
    décalage de grille optimal minimisant le nombre de tuiles non vides !
    """
    if clip_polygon_mm is None or clip_polygon_mm.is_empty:
        n_cols = max(1, int(math.ceil(total_width_mm / max_tile_w_mm - 1e-6)))
        n_rows = max(1, int(math.ceil(total_height_mm / max_tile_h_mm - 1e-6)))
        tile_w = total_width_mm / n_cols
        tile_h = total_height_mm / n_rows
        x_edges = np.linspace(0.0, total_width_mm, n_cols + 1).tolist()
        y_edges = np.linspace(0.0, total_height_mm, n_rows + 1).tolist()
        active_cells = [(r, c) for r in range(n_rows) for c in range(n_cols)]
        return {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "total_tiles": n_rows * n_cols,
            "tile_w_mm": tile_w,
            "tile_h_mm": tile_h,
            "x_edges_mm": x_edges,
            "y_edges_mm": y_edges,
            "active_cells": active_cells,
            "skipped_tiles": 0,
        }

    # Optimisation du placement de la grille pour une forme libre / commune / canton
    min_x, min_y, max_x, max_y = clip_polygon_mm.bounds
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    # Si toute la forme tient dans une seule tuile, pas besoin de découper
    if span_x <= max_tile_w_mm + 1e-3 and span_y <= max_tile_h_mm + 1e-3:
        x_edges = [max(0.0, min_x), min(total_width_mm, max_x)]
        y_edges = [max(0.0, min_y), min(total_height_mm, max_y)]
        return {
            "n_rows": 1,
            "n_cols": 1,
            "total_tiles": 1,
            "tile_w_mm": x_edges[1] - x_edges[0],
            "tile_h_mm": y_edges[1] - y_edges[0],
            "x_edges_mm": x_edges,
            "y_edges_mm": y_edges,
            "active_cells": [(0, 0)],
            "skipped_tiles": 0,
        }

    best = None
    steps = 5
    for sx in range(steps):
        off_x = (sx / steps) * max_tile_w_mm
        xs = [min_x - off_x]
        while xs[-1] < max_x - 1e-6:
            xs.append(xs[-1] + max_tile_w_mm)
        xs = [max(0.0, min(total_width_mm, v)) for v in xs]
        # Dédoublonnage des bords trop proches
        xs_clean = [xs[0]]
        for v in xs[1:]:
            if v - xs_clean[-1] > 1.0:
                xs_clean.append(v)

        for sy in range(steps):
            off_y = (sy / steps) * max_tile_h_mm
            ys = [min_y - off_y]
            while ys[-1] < max_y - 1e-6:
                ys.append(ys[-1] + max_tile_h_mm)
            ys = [max(0.0, min(total_height_mm, v)) for v in ys]
            ys_clean = [ys[0]]
            for v in ys[1:]:
                if v - ys_clean[-1] > 1.0:
                    ys_clean.append(v)

            n_cols = max(1, len(xs_clean) - 1)
            n_rows = max(1, len(ys_clean) - 1)
            active = []
            for r in range(n_rows):
                for c in range(n_cols):
                    tb = box(xs_clean[c], ys_clean[r], xs_clean[c + 1], ys_clean[r + 1])
                    inter = clip_polygon_mm.intersection(tb)
                    if not inter.is_empty and inter.area >= 4.0:
                        active.append((r, c))

            if not active:
                continue
            score = (len(active), n_rows * n_cols)
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "n_rows": n_rows,
                    "n_cols": n_cols,
                    "total_tiles": len(active),
                    "tile_w_mm": max(xs_clean[c + 1] - xs_clean[c] for _, c in active),
                    "tile_h_mm": max(ys_clean[r + 1] - ys_clean[r] for r, _ in active),
                    "x_edges_mm": xs_clean,
                    "y_edges_mm": ys_clean,
                    "active_cells": active,
                    "skipped_tiles": (n_rows * n_cols) - len(active),
                }

    if best is None:
        return compute_tiling_grid(total_width_mm, total_height_mm, max_tile_w_mm, max_tile_h_mm, None)
    best.pop("score", None)
    return best


# ---------------------------------------------------------------------------
# Préparation du champ de hauteur (Heightfield)
# ---------------------------------------------------------------------------
def prepare_heightfield_mm(
    elevation_north_up: np.ndarray,
    cfg: MeshConfig,
    lakes_mm: Optional[List[Dict[str, Any]]] = None,
    clip_polygon_mm=None,
) -> Dict[str, Any]:
    """
    Convertit la grille d'altitudes (mètres, ligne 0 = Nord) en champ de hauteurs
    physiques `Z_mm` (ligne 0 = Sud, +Y = Nord, +X = Est, +Z = Haut).
    Applique le lissage optionnel, le masque de forme libre éventuel et creuse les lacs.
    """
    elev = np.asarray(elevation_north_up[::-1, :], dtype=np.float64)
    if cfg.smoothing_sigma > 0.0:
        elev = gaussian_filter(elev, sigma=cfg.smoothing_sigma)

    ny, nx = elev.shape
    xs = np.linspace(0.0, cfg.total_width_mm, nx)
    ys = np.linspace(0.0, cfg.total_height_mm, ny)

    # Masque optionnel de forme libre / commune / canton (sur les cellules (ny-1, nx-1))
    cell_active_mask: Optional[np.ndarray] = None
    if clip_polygon_mm is not None and not clip_polygon_mm.is_empty:
        xc = 0.5 * (xs[:-1] + xs[1:])
        yc = 0.5 * (ys[:-1] + ys[1:])
        xxc, yyc = np.meshgrid(xc, yc)
        cell_active_mask = shapely_contains_xy(clip_polygon_mm, xxc, yyc)
        if not np.any(cell_active_mask):
            cell_active_mask = None

    # Altitudes min/max calculées sur la zone active
    if cell_active_mask is not None:
        vert_active = np.zeros((ny, nx), dtype=bool)
        vert_active[:-1, :-1] |= cell_active_mask
        vert_active[:-1, 1:] |= cell_active_mask
        vert_active[1:, :-1] |= cell_active_mask
        vert_active[1:, 1:] |= cell_active_mask
        z_min_m = float(np.min(elev[vert_active]))
        z_max_m = float(np.max(elev[vert_active]))
    else:
        z_min_m = float(np.min(elev))
        z_max_m = float(np.max(elev))

    xy_scale = cfg.total_width_mm / max(cfg.geo_width_m, 1e-6)  # mm / m
    z_mm = cfg.base_thickness_mm + (elev - z_min_m) * xy_scale * cfg.z_factor
    z_mm = np.maximum(0.6, z_mm)

    lake_mask_global = np.zeros((ny, nx), dtype=bool)
    lake_support_geoms = []
    carved_lakes: List[Dict[str, Any]] = []

    if lakes_mm and cfg.lake_depth_mm > 0.0:
        xx, yy = np.meshgrid(xs, ys)
        for lake in lakes_mm:
            geom = lake["geometry_mm"]
            if clip_polygon_mm is not None and not clip_polygon_mm.is_empty:
                geom = geom.intersection(clip_polygon_mm)
                if geom.is_empty or geom.area < 2.0:
                    continue
            mask = shapely_contains_xy(geom, xx, yy)
            if not np.any(mask):
                continue
            lake_mask_global |= mask
            z_lake_surface = float(np.median(z_mm[mask]))
            # Plancher solide minimal sous l'empreinte du lac (>= 1.2 mm si possible)
            z_recess = max(1.2, z_lake_surface - cfg.lake_depth_mm) if z_lake_surface > 1.6 else max(0.6, z_lake_surface - cfg.lake_depth_mm)
            z_mm[mask] = z_recess
            # Zone de renfort (lac + bordure périmétrique autour du rivage)
            if cfg.lake_rim_margin_mm > 0.0:
                lake_support_geoms.append(geom.buffer(cfg.lake_rim_margin_mm))
            else:
                lake_support_geoms.append(geom)
            carved_lakes.append(
                {
                    **lake,
                    "geometry_mm": geom,
                    "z_surface_mm": z_lake_surface,
                    "z_recess_mm": z_recess,
                    "pixel_count": int(np.sum(mask)),
                }
            )

    from shapely.ops import unary_union as _unary_union
    lake_support_poly = _unary_union(lake_support_geoms) if lake_support_geoms else None
    lake_support_mask = (
        shapely_contains_xy(lake_support_poly, *np.meshgrid(xs, ys))
        if lake_support_poly is not None
        else None
    )

    max_z_val = float(np.max(z_mm[vert_active])) if cell_active_mask is not None else float(np.max(z_mm))
    min_z_val = float(np.min(z_mm[vert_active])) if cell_active_mask is not None else float(np.min(z_mm))

    return {
        "z_mm": z_mm,
        "xs_mm": xs,
        "ys_mm": ys,
        "z_min_m": z_min_m,
        "z_max_m": z_max_m,
        "max_z_mm": max_z_val,
        "min_z_mm": min_z_val,
        "xy_scale_mm_per_m": xy_scale,
        "lake_mask": lake_mask_global,
        "lake_support_mask": lake_support_mask,
        "lake_support_poly": lake_support_poly,
        "carved_lakes": carved_lakes,
        "cell_active_mask": cell_active_mask,
        "clip_polygon_mm": clip_polygon_mm,
    }


# ---------------------------------------------------------------------------
# Construction de maillages 3D étanches (Watertight / Manifold)
# ---------------------------------------------------------------------------
def _grid_triangles(ny: int, nx: int, vertex_offset: int = 0, flip: bool = False) -> np.ndarray:
    r = np.arange(ny - 1, dtype=np.int64)[:, None]
    c = np.arange(nx - 1, dtype=np.int64)[None, :]

    v00 = r * nx + c + vertex_offset
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

    if not flip:
        t1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
        t2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
    else:
        t1 = np.stack([v00, v11, v10], axis=-1).reshape(-1, 3)
        t2 = np.stack([v00, v01, v11], axis=-1).reshape(-1, 3)

    return np.vstack([t1, t2])


def _perimeter_indices(ny: int, nx: int) -> np.ndarray:
    south = np.arange(0, nx, dtype=np.int64)
    east = np.arange(1, ny, dtype=np.int64) * nx + (nx - 1)
    north = (ny - 1) * nx + np.arange(nx - 2, -1, -1, dtype=np.int64)
    west = np.arange(ny - 2, 0, -1, dtype=np.int64) * nx
    return np.concatenate([south, east, north, west])


def build_solid_tile_mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    z_top: np.ndarray,
    origin_zero: bool = True,
) -> trimesh.Trimesh:
    """Maillage 3D PLEIN (Solide) strictement étanche (watertight)."""
    ny, nx = z_top.shape
    x_shift = xs[0] if origin_zero else 0.0
    y_shift = ys[0] if origin_zero else 0.0

    xx, yy = np.meshgrid(xs - x_shift, ys - y_shift)
    top_verts = np.column_stack([xx.ravel(), yy.ravel(), z_top.ravel()])
    n_top = len(top_verts)

    perim_top = _perimeter_indices(ny, nx)
    n_p = len(perim_top)

    perim_bot_verts = top_verts[perim_top].copy()
    perim_bot_verts[:, 2] = 0.0

    cx = float(0.5 * ((xs[-1] - x_shift) + (xs[0] - x_shift)))
    cy = float(0.5 * ((ys[-1] - y_shift) + (ys[0] - y_shift)))
    center_bot_vert = np.array([[cx, cy, 0.0]], dtype=np.float64)

    vertices = np.vstack([top_verts, perim_bot_verts, center_bot_vert])
    perim_bot = np.arange(n_top, n_top + n_p, dtype=np.int64)
    center_idx = n_top + n_p

    top_faces = _grid_triangles(ny, nx, vertex_offset=0, flip=False)

    a_t = perim_top
    b_t = np.roll(perim_top, -1)
    a_b = perim_bot
    b_b = np.roll(perim_bot, -1)

    wall_faces = np.vstack([
        np.column_stack([a_t, a_b, b_b]),
        np.column_stack([a_t, b_b, b_t]),
    ])

    center_col = np.full(n_p, center_idx, dtype=np.int64)
    bottom_faces = np.column_stack([center_col, b_b, a_b])

    faces = np.vstack([top_faces, wall_faces, bottom_faces])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _compute_projection_underside(
    z_shell: np.ndarray,
    initial_contact: np.ndarray,
    dx: float,
    dy: float,
    overhang_deg: float = 48.0,
    pad_radius_mm: float = 3.0,
    active_mask: Optional[np.ndarray] = None,
    max_iters: int = 80,
) -> np.ndarray:
    """
    Mode PROJECTION (Surface plateau minimale, 100 % sans supports) :
    1. Part du contact minimal initial sur le plateau (cadre périmétrique + lacs + vallées touchant Z=0).
    2. Calcule la voûte auto-porteuse maximale atteignable sans support à l'angle `overhang_deg`
       (`min_slope = tan(90° - overhang_deg)`).
    3. Tant qu'une couche inférieure (`z_shell`) pendrait dans le vide sous la voûte,
       identifie la couche la plus basse qui serait imprimée en premier dans le vide
       et projette un pilier/patin de rayon `pad_radius_mm` jusqu'au plateau `Z = 0`.
    4. Retourne `z_bot = min(z_shell, z_arch)` : 100 % auto-porteur, surface plateau minimisée !
    """
    ny, nx = z_shell.shape
    clamped_angle = float(np.clip(overhang_deg, 30.0, 62.0))
    # Angle mesuré depuis la verticale : 45° => slope=1.0, 50° => slope=0.84, 55° => slope=0.70
    min_slope = math.tan(math.radians(90.0 - clamped_angle))

    contact = initial_contact.copy() | (z_shell <= 0.4)
    if active_mask is not None:
        eval_mask = active_mask
    else:
        eval_mask = np.ones((ny, nx), dtype=bool)

    r_px_y = max(1, int(math.ceil(pad_radius_mm / max(dy, 1e-6))))
    r_px_x = max(1, int(math.ceil(pad_radius_mm / max(dx, 1e-6))))
    yy_k, xx_k = np.ogrid[-r_px_y : r_px_y + 1, -r_px_x : r_px_x + 1]
    disk_r2 = (yy_k * dy) ** 2 + (xx_k * dx) ** 2
    disk_mask = disk_r2 <= (pad_radius_mm ** 2)

    z_arch = min_slope * distance_transform_edt(~contact, sampling=(dy, dx))

    for _ in range(max_iters):
        viol = eval_mask & ((z_arch - z_shell) > 0.35)
        if not np.any(viol):
            break

        # Trouve la toute première couche (z_shell le plus bas) qui s'imprimerait dans le vide
        cand_z = np.where(viol, z_shell, np.inf)
        flat_idx = int(np.argmin(cand_z))
        cy, cx = divmod(flat_idx, nx)

        # Projette une pastille d'appui circulaire sur le plateau autour de cette zone
        y0 = max(0, cy - r_px_y)
        y1 = min(ny, cy + r_px_y + 1)
        x0 = max(0, cx - r_px_x)
        x1 = min(nx, cx + r_px_x + 1)

        ky0 = y0 - (cy - r_px_y)
        ky1 = ky0 + (y1 - y0)
        kx0 = x0 - (cx - r_px_x)
        kx1 = kx0 + (x1 - x0)

        contact[y0:y1, x0:x1] |= disk_mask[ky0:ky1, kx0:kx1]
        z_arch = min_slope * distance_transform_edt(~contact, sampling=(dy, dx))

    return np.minimum(z_shell, z_arch)


def build_shell_tile_mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    z_top: np.ndarray,
    frame_width_mm: float = 5.0,
    shell_thickness_mm: float = 3.0,
    origin_zero: bool = True,
    mode: str = "shell",
    projection_overhang_deg: float = 48.0,
    projection_pad_radius_mm: float = 3.0,
    lake_support_mask: Optional[np.ndarray] = None,
) -> trimesh.Trimesh:
    """
    Maillage 3D strictement étanche en :
    - Mode COQUE ÉVIDÉE (`mode="shell"`) : cadre périmétrique plat + intérieur évidé.
    - Mode PROJECTION (`mode="projection"`) : projette uniquement des appuis sous les premières couches
      pour minimiser la surface sur le plateau tout en restant 100 % sans supports.
    Renforce automatiquement le dessous et le pourtour des lacs (`lake_support_mask`).
    """
    ny, nx = z_top.shape
    x_shift = xs[0] if origin_zero else 0.0
    y_shift = ys[0] if origin_zero else 0.0

    lx = xs - xs[0]
    ly = ys - ys[0]
    tile_w = float(lx[-1])
    tile_h = float(ly[-1])

    xx_local, yy_local = np.meshgrid(lx, ly)
    dist_edge = np.minimum(
        np.minimum(xx_local, tile_w - xx_local),
        np.minimum(yy_local, tile_h - yy_local),
    )

    dx = max(tile_w / max(nx - 1, 1), 1e-6)
    dy = max(tile_h / max(ny - 1, 1), 1e-6)
    gy, gx = np.gradient(z_top, dy, dx)
    slope_factor = np.minimum(2.5, np.sqrt(1.0 + gx * gx + gy * gy))
    vertical_wall_dz = shell_thickness_mm * slope_factor

    z_shell = np.maximum(0.0, z_top - vertical_wall_dz)

    frame_mask = dist_edge <= (frame_width_mm + 1e-6)
    frame_mask[0, :] = True
    frame_mask[-1, :] = True
    frame_mask[:, 0] = True
    frame_mask[:, -1] = True

    base_contact = frame_mask.copy()
    if lake_support_mask is not None and lake_support_mask.shape == z_shell.shape:
        base_contact |= lake_support_mask

    if mode == "projection":
        z_bot = _compute_projection_underside(
            z_shell=z_shell,
            initial_contact=base_contact,
            dx=dx,
            dy=dy,
            overhang_deg=projection_overhang_deg,
            pad_radius_mm=projection_pad_radius_mm,
        )
        z_bot[base_contact] = 0.0
    else:
        z_bot = z_shell.copy()
        z_bot[base_contact] = 0.0

    z_bot = np.minimum(z_bot, np.maximum(0.0, z_top - 0.35))

    xx_out, yy_out = np.meshgrid(xs - x_shift, ys - y_shift)
    top_verts = np.column_stack([xx_out.ravel(), yy_out.ravel(), z_top.ravel()])
    bot_verts = np.column_stack([xx_out.ravel(), yy_out.ravel(), z_bot.ravel()])
    n_top = len(top_verts)

    vertices = np.vstack([top_verts, bot_verts])

    top_faces = _grid_triangles(ny, nx, vertex_offset=0, flip=False)
    bot_faces = _grid_triangles(ny, nx, vertex_offset=n_top, flip=True)

    perim_top = _perimeter_indices(ny, nx)
    perim_bot = perim_top + n_top

    a_t = perim_top
    b_t = np.roll(perim_top, -1)
    a_b = perim_bot
    b_b = np.roll(perim_bot, -1)

    wall_faces = np.vstack([
        np.column_stack([a_t, a_b, b_b]),
        np.column_stack([a_t, b_b, b_t]),
    ])

    faces = np.vstack([top_faces, bot_faces, wall_faces])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _resample_ring(ring, step_mm: float) -> np.ndarray:
    """Rééchantillonne un anneau Shapely à pas régulier `step_mm` pour des bords lisses."""
    length = float(ring.length)
    if length <= 1e-6:
        return np.empty((0, 2), dtype=np.float64)
    n_pts = max(8, int(math.ceil(length / max(step_mm, 0.2))))
    dists = np.linspace(0.0, length, n_pts, endpoint=False)
    pts = [ring.interpolate(float(d)) for d in dists]
    return np.array([[p.x, p.y] for p in pts], dtype=np.float64)


def _extract_polygon_rings_points(geom, step_mm: float) -> np.ndarray:
    """Extrait les points rééchantillonnés de tous les contours (extérieurs + trous)."""
    if geom is None or geom.is_empty:
        return np.empty((0, 2), dtype=np.float64)
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:
        polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]

    chunks = []
    for p in polys:
        if p.is_empty or p.area < 0.5:
            continue
        chunks.append(_resample_ring(p.exterior, step_mm))
        for hole in p.interiors:
            chunks.append(_resample_ring(hole, step_mm))
    if not chunks:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack(chunks)


def build_smooth_clipped_tile_mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    z_top: np.ndarray,
    tile_poly_mm,
    mode: str = "solid",
    frame_width_mm: float = 5.0,
    shell_thickness_mm: float = 3.0,
    projection_overhang_deg: float = 48.0,
    projection_pad_radius_mm: float = 3.0,
    lake_support_poly=None,
    origin_zero: bool = True,
) -> Optional[trimesh.Trimesh]:
    """
    Construit un maillage 3D à bords parfaitement lisses et 100 % étanche (watertight)
    pour n'importe quelle forme (cercle, dessin libre, commune, canton, Suisse)
    en mode Plein (`solid`), Projection (`projection`) ou Coque (`shell`).
    """
    if tile_poly_mm is None or tile_poly_mm.is_empty:
        return None
    if not tile_poly_mm.is_valid:
        tile_poly_mm = tile_poly_mm.buffer(0)
    if tile_poly_mm.is_empty or tile_poly_mm.area < 1.0:
        return None

    ny, nx = z_top.shape
    dx = max(float(xs[-1] - xs[0]) / max(nx - 1, 1), 1e-6)
    dy = max(float(ys[-1] - ys[0]) / max(ny - 1, 1), 1e-6)
    step_mm = max(0.6, min(dx, dy) * 1.05)

    clean_r = min(0.45 * step_mm, 0.8)
    opened = tile_poly_mm.buffer(-clean_r, join_style=2).buffer(clean_r, join_style=2)
    if opened is not None and not opened.is_empty and opened.area >= 1.0:
        tile_poly_mm = opened.simplify(0.2 * step_mm, preserve_topology=True).buffer(0)
    if tile_poly_mm is None or tile_poly_mm.is_empty or tile_poly_mm.area < 1.0:
        return None

    # 1. Points lisses sur le contour extérieur (et éventuels trous)
    boundary_pts = _extract_polygon_rings_points(tile_poly_mm, step_mm)
    if len(boundary_pts) < 3:
        return None

    pt_sets = [boundary_pts]

    # 2. En mode Coque ou Grille, on place DEUX anneaux concentriques :
    #    - Anneau A à `frame_width_mm` (Z_bot = 0.0 -> pourtour 100 % plat de largeur exacte `frame_width_mm`)
    #    - Anneau B à `frame_width_mm + 0.6 mm` (début de la cavité interne -> paroi quasi-verticale, zéro demi-triangle !)
    ring_guard_pts = []
    if mode in ("shell", "projection") and frame_width_mm > 0.4:
        ring_a_poly = tile_poly_mm.buffer(-frame_width_mm)
        if ring_a_poly is not None and not ring_a_poly.is_empty and ring_a_poly.area >= 2.0:
            pts_a = _extract_polygon_rings_points(ring_a_poly, step_mm * 1.1)
            if len(pts_a) >= 3:
                pt_sets.append(pts_a)
                ring_guard_pts.append(pts_a)

        ring_b_poly = tile_poly_mm.buffer(-(frame_width_mm + 0.65))
        if ring_b_poly is not None and not ring_b_poly.is_empty and ring_b_poly.area >= 2.0:
            pts_b = _extract_polygon_rings_points(ring_b_poly, step_mm * 1.1)
            if len(pts_b) >= 3:
                pt_sets.append(pts_b)
                ring_guard_pts.append(pts_b)

    # 3. Points réguliers de la grille intérieure (à distance de sécurité du contour et des anneaux)
    eroded = tile_poly_mm.buffer(-0.45 * step_mm)
    if eroded is not None and not eroded.is_empty:
        xx, yy = np.meshgrid(xs, ys)
        gx_flat = xx.ravel()
        gy_flat = yy.ravel()
        inside = shapely_contains_xy(eroded, gx_flat, gy_flat)
        if np.any(inside):
            grid_pts = np.column_stack([gx_flat[inside], gy_flat[inside]])
            if ring_guard_pts:
                guard_all = np.vstack(ring_guard_pts)
                ring_tree = cKDTree(guard_all)
                d_ring, _ = ring_tree.query(grid_pts)
                grid_pts = grid_pts[d_ring >= 0.35 * step_mm]
            if len(grid_pts) > 0:
                pt_sets.append(grid_pts)

    pts_all = np.vstack(pt_sets)
    # Dédoublonnage robuste au micron (1e-3 mm)
    _, uniq_idx = np.unique(np.round(pts_all, 3), axis=0, return_index=True)
    pts_2d = pts_all[np.sort(uniq_idx)]
    if len(pts_2d) < 3:
        return None

    # 4. Triangulation 2D & filtrage exact par centroïde dans le polygone
    tri = Delaunay(pts_2d)
    simplices = tri.simplices.copy()
    v0 = pts_2d[simplices[:, 0]]
    v1 = pts_2d[simplices[:, 1]]
    v2 = pts_2d[simplices[:, 2]]

    # Orientation CCW stricte et filtrage des triangles dégénérés
    cross = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    flip_mask = cross < 0
    if np.any(flip_mask):
        simplices[flip_mask, 1], simplices[flip_mask, 2] = (
            simplices[flip_mask, 2].copy(),
            simplices[flip_mask, 1].copy(),
        )
    valid_area = np.abs(cross) > 1e-7

    centroids = (v0 + v1 + v2) / 3.0
    in_poly = shapely_contains_xy(tile_poly_mm, centroids[:, 0], centroids[:, 1])
    kept_tris = simplices[valid_area & in_poly]
    if len(kept_tris) == 0:
        return None

    # Compactage des sommets 2D utilisés
    used_2d, inv_2d = np.unique(kept_tris.ravel(), return_inverse=True)
    pts_2d = pts_2d[used_2d]
    kept_tris = inv_2d.reshape(-1, 3)

    # Séparation en composantes connexes par arêtes (élimine tout sommet "papillon" / pinch
    # où deux lobes d'une frontière complexe se touchent en un seul point, garantissant
    # une topologie strictement 2-manifold et 100 % watertight).
    n_t = len(kept_tris)
    edge_to_tris: Dict[Tuple[int, int], List[int]] = {}
    for ti in range(n_t):
        a, b, c = int(kept_tris[ti, 0]), int(kept_tris[ti, 1]), int(kept_tris[ti, 2])
        for u_e, v_e in ((a, b), (b, c), (c, a)):
            key = (u_e, v_e) if u_e < v_e else (v_e, u_e)
            edge_to_tris.setdefault(key, []).append(ti)

    parent = list(range(n_t))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tlist in edge_to_tris.values():
        if len(tlist) == 2:
            ra, rb = _find(tlist[0]), _find(tlist[1])
            if ra != rb:
                parent[ra] = rb

    comp_map: Dict[int, List[int]] = {}
    for ti in range(n_t):
        comp_map.setdefault(_find(ti), []).append(ti)

    # Interpolation préparée une seule fois pour toutes les composantes
    interp_z = RegularGridInterpolator(
        (ys, xs), z_top, method="linear", bounds_error=False, fill_value=None
    )
    interp_slope = None
    interp_proj_bot = None
    bnd_tree = None
    if mode in ("shell", "projection"):
        gy_grid, gx_grid = np.gradient(z_top, dy, dx)
        slope_grid = np.minimum(2.5, np.sqrt(1.0 + gx_grid * gx_grid + gy_grid * gy_grid))
        interp_slope = RegularGridInterpolator(
            (ys, xs), slope_grid, method="linear", bounds_error=False, fill_value=1.0
        )
        bnd_tree = cKDTree(boundary_pts)

        if mode == "projection":
            # Pré-calcule la surface de projection auto-porteuse sur la grille régulière de la tuile
            xx_g, yy_g = np.meshgrid(xs, ys)
            in_poly_g = shapely_contains_xy(tile_poly_mm, xx_g, yy_g)
            z_shell_g = np.maximum(0.0, z_top - shell_thickness_mm * slope_grid)
            eroded_frame = tile_poly_mm.buffer(-frame_width_mm)
            if eroded_frame is not None and not eroded_frame.is_empty:
                init_contact_g = (~in_poly_g) | (~shapely_contains_xy(eroded_frame, xx_g, yy_g))
            else:
                init_contact_g = np.ones((ny, nx), dtype=bool)
            if lake_support_poly is not None and not lake_support_poly.is_empty:
                init_contact_g |= shapely_contains_xy(lake_support_poly, xx_g, yy_g)
            z_proj_g = _compute_projection_underside(
                z_shell=z_shell_g,
                initial_contact=init_contact_g,
                dx=dx,
                dy=dy,
                overhang_deg=projection_overhang_deg,
                pad_radius_mm=projection_pad_radius_mm,
                active_mask=in_poly_g,
            )
            interp_proj_bot = RegularGridInterpolator(
                (ys, xs), z_proj_g, method="linear", bounds_error=False, fill_value=0.0
            )

    x_shift = float(xs[0]) if origin_zero else 0.0
    y_shift = float(ys[0]) if origin_zero else 0.0

    comp_meshes: List[trimesh.Trimesh] = []
    for tri_indices in comp_map.values():
        if len(tri_indices) < 2:
            continue
        sub_tris_raw = kept_tris[tri_indices]
        u_idx, inv_sub = np.unique(sub_tris_raw.ravel(), return_inverse=True)
        sub_pts = pts_2d[u_idx]
        sub_tris = inv_sub.reshape(-1, 3)
        n_v = len(sub_pts)

        # Arêtes dirigées de bord de cette composante
        all_e = np.vstack([sub_tris[:, [0, 1]], sub_tris[:, [1, 2]], sub_tris[:, [2, 0]]])
        e_set = set(map(tuple, all_e.tolist()))
        bnd_e = np.array([(u_e, v_e) for (u_e, v_e) in e_set if (v_e, u_e) not in e_set], dtype=np.int64)
        if len(bnd_e) < 3:
            continue

        # Élimination itérative des sommets papillon (out-degree > 1 sur le bord)
        for _ in range(8):
            out_deg = np.bincount(bnd_e[:, 0], minlength=n_v)
            if not np.any(out_deg > 1):
                break
            pinch_verts = set(np.nonzero(out_deg > 1)[0].tolist())
            # Supprime les triangles dont tous les sommets sont sur le bord et qui touchent un sommet papillon,
            # sinon le plus petit triangle incident à chaque sommet papillon
            bnd_v_set = set(bnd_e.ravel().tolist())
            drop_indices = set()
            for pv in pinch_verts:
                inc = [ti_loc for ti_loc, row in enumerate(sub_tris) if pv in row]
                if not inc:
                    continue
                # Préfère retirer un triangle pont (3 sommets sur le bord) ou le plus petit en aire
                def _tri_key(ti_loc: int) -> Tuple[int, float]:
                    r_v = sub_tris[ti_loc]
                    is_bridge = 0 if all(int(vv) in bnd_v_set for vv in r_v) else 1
                    p0, p1, p2 = sub_pts[r_v[0]], sub_pts[r_v[1]], sub_pts[r_v[2]]
                    area = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
                    return (is_bridge, area)
                drop_indices.add(min(inc, key=_tri_key))

            if not drop_indices or len(sub_tris) - len(drop_indices) < 2:
                break
            keep_mask = np.ones(len(sub_tris), dtype=bool)
            keep_mask[list(drop_indices)] = False
            sub_tris = sub_tris[keep_mask]
            u2, inv2 = np.unique(sub_tris.ravel(), return_inverse=True)
            sub_pts = sub_pts[u2]
            sub_tris = inv2.reshape(-1, 3)
            n_v = len(sub_pts)
            all_e = np.vstack([sub_tris[:, [0, 1]], sub_tris[:, [1, 2]], sub_tris[:, [2, 0]]])
            e_set = set(map(tuple, all_e.tolist()))
            bnd_e = np.array([(u_e, v_e) for (u_e, v_e) in e_set if (v_e, u_e) not in e_set], dtype=np.int64)
            if len(bnd_e) < 3:
                break

        if len(bnd_e) < 3:
            continue

        q_yx = np.column_stack([
            np.clip(sub_pts[:, 1], ys[0], ys[-1]),
            np.clip(sub_pts[:, 0], xs[0], xs[-1]),
        ])
        z_top_v = np.maximum(0.6, interp_z(q_yx))

        if mode in ("shell", "projection") and interp_slope is not None and bnd_tree is not None:
            slope_v = interp_slope(q_yx)
            z_bot_v = np.maximum(0.0, z_top_v - shell_thickness_mm * slope_v)
            dist_bnd, _ = bnd_tree.query(sub_pts)
            if mode == "projection" and interp_proj_bot is not None:
                z_bot_v = np.minimum(z_bot_v, np.maximum(0.0, interp_proj_bot(q_yx)))
            # Pourtour 100 % plat sur toute la largeur `frame_width_mm` (inclut l'anneau A)
            frame_mask = dist_bnd <= (frame_width_mm + 0.08)
            frame_mask[bnd_e.ravel()] = True
            z_bot_v[frame_mask] = 0.0
            # Renfort plein sous les lacs et leur bordure
            if lake_support_poly is not None and not lake_support_poly.is_empty:
                in_lake_sup = shapely_contains_xy(lake_support_poly, sub_pts[:, 0], sub_pts[:, 1])
                z_bot_v[in_lake_sup] = 0.0
            z_bot_v = np.minimum(z_bot_v, np.maximum(0.0, z_top_v - 0.35))
        else:
            z_bot_v = np.zeros(n_v, dtype=np.float64)

        top_v = np.column_stack([sub_pts[:, 0] - x_shift, sub_pts[:, 1] - y_shift, z_top_v])
        bot_v = np.column_stack([sub_pts[:, 0] - x_shift, sub_pts[:, 1] - y_shift, z_bot_v])
        verts_c = np.vstack([top_v, bot_v])

        top_f = sub_tris
        bot_f = sub_tris[:, [0, 2, 1]] + n_v
        u_b, v_b = bnd_e[:, 0], bnd_e[:, 1]
        wall_f1 = np.column_stack([u_b, u_b + n_v, v_b + n_v])
        wall_f2 = np.column_stack([u_b, v_b + n_v, v_b])

        faces_c = np.vstack([top_f, bot_f, wall_f1, wall_f2])
        m_c = trimesh.Trimesh(vertices=verts_c, faces=faces_c, process=False)
        if m_c.volume < 0:
            m_c.invert()
        if m_c.is_watertight:
            comp_meshes.append(m_c)

    if not comp_meshes:
        return None
    mesh = comp_meshes[0] if len(comp_meshes) == 1 else trimesh.util.concatenate(comp_meshes)
    return mesh


def _build_tile_or_preview(
    sub_xs: np.ndarray,
    sub_ys: np.ndarray,
    sub_z: np.ndarray,
    cfg: MeshConfig,
    tile_poly_mm=None,
    sub_lake_support_mask: Optional[np.ndarray] = None,
    lake_support_poly=None,
    max_grid_dim: Optional[int] = None,
) -> Optional[trimesh.Trimesh]:
    """
    Construit un maillage de tuile (plein, coque, grille sans supports ou découpé lisse).
    Si `max_grid_dim` est défini, sous-échantillonne proprement la grille avant
    triangulation pour une prévisualisation 3D fluide et 100 % sans trous.
    """
    ny, nx = sub_z.shape
    if max_grid_dim is not None and max(ny, nx) > max_grid_dim:
        stride = max(1, int(math.ceil(max(ny, nx) / max_grid_dim)))
        ix = np.unique(np.append(np.arange(0, nx, stride), nx - 1))
        iy = np.unique(np.append(np.arange(0, ny, stride), ny - 1))
        sub_xs = sub_xs[ix]
        sub_ys = sub_ys[iy]
        sub_z = sub_z[np.ix_(iy, ix)]
        if sub_lake_support_mask is not None:
            sub_lake_support_mask = sub_lake_support_mask[np.ix_(iy, ix)]

    if tile_poly_mm is not None:
        return build_smooth_clipped_tile_mesh(
            sub_xs,
            sub_ys,
            sub_z,
            tile_poly_mm=tile_poly_mm,
            mode=cfg.mode,
            frame_width_mm=cfg.frame_width_mm,
            shell_thickness_mm=cfg.shell_thickness_mm,
            projection_overhang_deg=cfg.projection_overhang_deg,
            projection_pad_radius_mm=cfg.projection_pad_radius_mm,
            lake_support_poly=lake_support_poly,
            origin_zero=True,
        )
    if cfg.mode in ("shell", "projection"):
        return build_shell_tile_mesh(
            sub_xs,
            sub_ys,
            sub_z,
            frame_width_mm=cfg.frame_width_mm,
            shell_thickness_mm=cfg.shell_thickness_mm,
            origin_zero=True,
            mode=cfg.mode,
            projection_overhang_deg=cfg.projection_overhang_deg,
            projection_pad_radius_mm=cfg.projection_pad_radius_mm,
            lake_support_mask=sub_lake_support_mask,
        )
    return build_solid_tile_mesh(sub_xs, sub_ys, sub_z, origin_zero=True)


# ---------------------------------------------------------------------------
# Génération de toutes les tuiles & inserts de lacs
# ---------------------------------------------------------------------------
def generate_all_tiles(
    hf: Dict[str, Any],
    cfg: MeshConfig,
) -> List[Dict[str, Any]]:
    """
    Découpe le heightfield en tuiles imprimables et génère pour chaque tuile :
    - `mesh` : maillage pleine résolution étanche pour l'export STL/OBJ
    - `preview_mesh` : maillage proprement sous-échantillonné (sans trous) pour Plotly 3D
    """
    z_mm = hf["z_mm"]
    xs = hf["xs_mm"]
    ys = hf["ys_mm"]
    clip_poly = hf.get("clip_polygon_mm")
    lake_sup_mask_global = hf.get("lake_support_mask")
    lake_sup_poly = hf.get("lake_support_poly")

    grid = compute_tiling_grid(
        cfg.total_width_mm,
        cfg.total_height_mm,
        cfg.max_tile_w_mm,
        cfg.max_tile_h_mm,
        clip_polygon_mm=clip_poly,
    )
    n_rows = grid["n_rows"]
    n_cols = grid["n_cols"]
    x_edges = grid["x_edges_mm"]
    y_edges = grid["y_edges_mm"]
    active_set = set(grid["active_cells"])

    prefix = sanitize_filename(cfg.tile_prefix, fallback="tuile")

    x_splits = [int(np.argmin(np.abs(xs - xv))) for xv in x_edges]
    y_splits = [int(np.argmin(np.abs(ys - yv))) for yv in y_edges]

    preview_max_dim = max(60, int(round(150 / math.sqrt(max(1, len(active_set))))))

    tiles: List[Dict[str, Any]] = []
    for row_from_south in range(n_rows):
        row_label = n_rows - row_from_south
        iy0 = y_splits[row_from_south]
        iy1 = y_splits[row_from_south + 1] + 1
        if iy1 - iy0 < 2:
            continue

        for col_from_west in range(n_cols):
            if (row_from_south, col_from_west) not in active_set:
                continue
            col_label = col_from_west + 1
            ix0 = x_splits[col_from_west]
            ix1 = x_splits[col_from_west + 1] + 1
            if ix1 - ix0 < 2:
                continue

            sub_xs = xs[ix0:ix1]
            sub_ys = ys[iy0:iy1]
            sub_z = z_mm[iy0:iy1, ix0:ix1]
            sub_lake_mask = (
                lake_sup_mask_global[iy0:iy1, ix0:ix1] if lake_sup_mask_global is not None else None
            )

            tile_poly_mm = None
            if clip_poly is not None:
                tb = box(float(sub_xs[0]), float(sub_ys[0]), float(sub_xs[-1]), float(sub_ys[-1]))
                tile_poly_mm = clip_poly.intersection(tb)
                if tile_poly_mm.is_empty or tile_poly_mm.area < 2.0:
                    continue

            mesh = _build_tile_or_preview(
                sub_xs,
                sub_ys,
                sub_z,
                cfg,
                tile_poly_mm=tile_poly_mm,
                sub_lake_support_mask=sub_lake_mask,
                lake_support_poly=lake_sup_poly,
                max_grid_dim=None,
            )
            if mesh is None or len(mesh.faces) == 0:
                continue

            preview_mesh = (
                _build_tile_or_preview(
                    sub_xs,
                    sub_ys,
                    sub_z,
                    cfg,
                    tile_poly_mm=tile_poly_mm,
                    sub_lake_support_mask=sub_lake_mask,
                    lake_support_poly=lake_sup_poly,
                    max_grid_dim=preview_max_dim,
                )
                or mesh
            )

            # Estimation de la surface en contact avec le plateau (triangles à Z ≈ 0)
            tris_z = mesh.vertices[mesh.faces][:, :, 2]
            bed_face_mask = np.all(tris_z < 0.15, axis=1)
            bed_area_mm2 = float(np.sum(mesh.area_faces[bed_face_mask])) if np.any(bed_face_mask) else 0.0
            tile_footprint_mm2 = float(tile_poly_mm.area) if tile_poly_mm is not None else float(
                (sub_xs[-1] - sub_xs[0]) * (sub_ys[-1] - sub_ys[0])
            )
            bed_contact_pct = float(np.clip(100.0 * bed_area_mm2 / max(tile_footprint_mm2, 1.0), 0.0, 100.0))

            name = f"{prefix}_R{row_label:02d}_C{col_label:02d}"
            tiles.append(
                {
                    "name": name,
                    "row": row_label,
                    "col": col_label,
                    "mesh": mesh,
                    "preview_mesh": preview_mesh,
                    "bounds_mm": (float(sub_xs[0]), float(sub_ys[0]), float(sub_xs[-1]), float(sub_ys[-1])),
                    "size_mm": (float(sub_xs[-1] - sub_xs[0]), float(sub_ys[-1] - sub_ys[0]), float(mesh.bounds[1][2])),
                    "is_watertight": bool(mesh.is_watertight),
                    "volume_cm3": float(abs(mesh.volume) / 1000.0),
                    "bed_area_cm2": bed_area_mm2 / 100.0,
                    "bed_contact_pct": bed_contact_pct,
                    "triangles": int(len(mesh.faces)),
                }
            )

    tiles.sort(key=lambda t: (t["row"], t["col"]))
    return tiles


# ---------------------------------------------------------------------------
# Système de liaison inter-tuiles par goujons cylindriques (style IKEA)
# ---------------------------------------------------------------------------
def _create_chamfered_pin(
    radius_mm: float,
    length_mm: float,
    chamfer_mm: float = 0.35,
    sections: int = 28,
) -> trimesh.Trimesh:
    """Construit un goujon cylindrique chanfreiné aux deux extrémités, posé sur Z = 0."""
    c = min(chamfer_mm, radius_mm * 0.35, length_mm * 0.2)
    r_tip = max(0.2, radius_mm - c)
    # Profil 2D (rayon, hauteur) pour révolution autour de l'axe Z
    profile = np.array(
        [
            [0.0, 0.0],
            [r_tip, 0.0],
            [radius_mm, c],
            [radius_mm, length_mm - c],
            [r_tip, length_mm],
            [0.0, length_mm],
        ],
        dtype=np.float64,
    )
    pin = trimesh.creation.revolve(profile, sections=sections)
    if pin.volume < 0:
        pin.invert()
    return pin


def build_connector_pins(
    total_pins: int,
    pin_diameter_mm: float,
    pin_length_mm: float,
) -> List[Dict[str, Any]]:
    """
    Génère les fichiers STL prêts à imprimer pour les goujons d'assemblage :
    - `goujon_unitaire` : 1 cylindre chanfreiné (pour rechange ou test d'emboîtement)
    - `planche_XX_goujons` : la planche complète contenant exactement les `total_pins` goujons
      espacés régulièrement sur Z = 0.
    """
    if total_pins <= 0:
        return []

    radius = pin_diameter_mm / 2.0
    unit_pin = _create_chamfered_pin(radius_mm=radius, length_mm=pin_length_mm)
    # Remise à l'origine XY propre
    bmin = unit_pin.bounds[0]
    unit_pin.apply_translation([-bmin[0], -bmin[1], -bmin[2]])

    out: List[Dict[str, Any]] = [
        {
            "name": "goujon_unitaire",
            "count": 1,
            "mesh": unit_pin,
            "diameter_mm": pin_diameter_mm,
            "length_mm": pin_length_mm,
            "is_watertight": bool(unit_pin.is_watertight),
        }
    ]

    if total_pins > 1:
        pitch = pin_diameter_mm + 4.0
        cols = max(1, int(math.ceil(math.sqrt(total_pins))))
        copies = []
        for idx in range(total_pins):
            r = idx // cols
            c = idx % cols
            m = unit_pin.copy()
            m.apply_translation([c * pitch, r * pitch, 0.0])
            copies.append(m)
        batch_mesh = trimesh.util.concatenate(copies)
        out.append(
            {
                "name": f"planche_{total_pins:02d}_goujons",
                "count": total_pins,
                "mesh": batch_mesh,
                "diameter_mm": pin_diameter_mm,
                "length_mm": pin_length_mm,
                "is_watertight": bool(batch_mesh.is_watertight),
            }
        )

    return out


def _make_horizontal_hole_cylinder(
    axis: str,
    x_local: float,
    y_local: float,
    z_local: float,
    radius_mm: float,
    depth_inward_mm: float,
    sign: float,
    sections: int = 24,
) -> trimesh.Trimesh:
    """
    Crée un cylindre horizontal pénétrant dans une paroi latérale de tuile
    (débordant de 1.0 mm à l'extérieur pour une soustraction booléenne propre).
    - axis="x" : perce une paroi Ouest (sign=+1, entre vers +X) ou Est (sign=-1, entre vers -X)
    - axis="y" : perce une paroi Sud (sign=+1, entre vers +Y) ou Nord (sign=-1, entre vers -Y)
    """
    overhang_out = 1.0
    total_len = depth_inward_mm + overhang_out
    cyl = trimesh.creation.cylinder(radius=radius_mm, height=total_len, sections=sections)

    # Centre du cylindre le long de son axe (décalé vers l'intérieur de la tuile)
    shift_along = sign * (depth_inward_mm - overhang_out) / 2.0
    if axis == "x":
        rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0])
        cyl.apply_transform(rot)
        cyl.apply_translation([x_local + shift_along, y_local, z_local])
    else:
        rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
        cyl.apply_transform(rot)
        cyl.apply_translation([x_local, y_local + shift_along, z_local])
    return cyl


def apply_tile_connectors(
    tiles: List[Dict[str, Any]],
    hf: Dict[str, Any],
    cfg: MeshConfig,
) -> Dict[str, Any]:
    """
    Perce des logements cylindriques alignés au micron sur toutes les coutures internes
    entre tuiles voisines (style goujons de meuble IKEA) via booléen exact `manifold3d`,
    et génère les goujons cylindriques chanfreinés prêts à imprimer.
    """
    empty_info = {
        "enabled": False,
        "total_pins": 0,
        "effective_pin_length_mm": cfg.pin_length_mm,
        "pin_diameter_mm": cfg.pin_diameter_mm,
        "pin_tolerance_mm": cfg.pin_tolerance_mm,
        "pins_meshes": [],
    }
    if not cfg.enable_connectors or len(tiles) <= 1:
        return empty_info

    xs = hf["xs_mm"]
    ys = hf["ys_mm"]
    z_mm = hf["z_mm"]
    clip_poly = hf.get("clip_polygon_mm")

    interp_z = RegularGridInterpolator((ys, xs), z_mm, method="linear", bounds_error=False, fill_value=0.0)

    # Profondeur effective par côté : reste strictement contenue dans le cadre plat en modes Coque/Projection
    requested_half = cfg.pin_length_mm / 2.0
    if cfg.mode in ("shell", "projection"):
        eff_half = min(requested_half, max(1.8, cfg.frame_width_mm - 0.8))
    else:
        eff_half = max(2.0, requested_half)
    eff_pin_len = round(2.0 * eff_half, 2)
    socket_depth = eff_half + 0.35  # léger jeu axial pour une jonction sans écart
    hole_radius = (cfg.pin_diameter_mm + cfg.pin_tolerance_mm) / 2.0
    min_required_z = 2.0 * hole_radius + 1.4

    tile_by_rc: Dict[Tuple[int, int], Dict[str, Any]] = {(t["row"], t["col"]): t for t in tiles}
    cutters_per_tile: Dict[str, List[trimesh.Trimesh]] = {t["name"]: [] for t in tiles}
    total_pins = 0

    def _pick_seam_positions(
        fixed_axis: str, fixed_val: float, t_lo: float, t_hi: float, n_holes: int
    ) -> List[Tuple[float, float]]:
        """Sélectionne `n_holes` positions stratégiques (zones les plus épaisses) le long d'une couture."""
        margin = max(cfg.frame_width_mm + 4.0, 10.0)
        if t_hi - t_lo < 2.0 * margin + 4.0:
            margin = (t_hi - t_lo) * 0.2
        if t_hi - t_lo <= 6.0:
            return []

        usable_lo = t_lo + margin
        usable_hi = t_hi - margin
        seg_edges = np.linspace(usable_lo, usable_hi, n_holes + 1)
        chosen: List[Tuple[float, float]] = []

        for s_i in range(n_holes):
            a_s, b_s = float(seg_edges[s_i]), float(seg_edges[s_i + 1])
            samples = np.linspace(a_s, b_s, 11)
            best_t = None
            best_z = -1.0
            for tv in samples:
                gx = fixed_val if fixed_axis == "x" else float(tv)
                gy = float(tv) if fixed_axis == "x" else fixed_val
                if clip_poly is not None and not clip_poly.is_empty:
                    if not shapely_contains_xy(clip_poly, gx, gy):
                        continue
                zv = float(interp_z([[gy, gx]])[0])
                if zv >= min_required_z and zv > best_z:
                    best_z = zv
                    best_t = float(tv)
            if best_t is not None:
                z_hole = min(best_z - hole_radius - 0.8, max(hole_radius + 0.8, best_z * 0.42))
                chosen.append((best_t, float(z_hole)))
        return chosen

    # 1. Coutures Est-Ouest : (row, col) <-> (row, col + 1)
    for (r, c), t_left in tile_by_rc.items():
        t_right = tile_by_rc.get((r, c + 1))
        if t_right is None:
            continue
        lx0, ly0, lx1, ly1 = t_left["bounds_mm"]
        rx0, ry0, rx1, ry1 = t_right["bounds_mm"]
        if abs(lx1 - rx0) > 1.0:
            continue
        ov_lo, ov_hi = max(ly0, ry0), min(ly1, ry1)
        seam_x = 0.5 * (lx1 + rx0)
        holes = _pick_seam_positions("x", seam_x, ov_lo, ov_hi, cfg.connectors_per_edge)
        for y_glob, z_hole in holes:
            # Paroi Est de la tuile gauche (sign = -1 : entre vers -X)
            cutters_per_tile[t_left["name"]].append(
                _make_horizontal_hole_cylinder("x", lx1 - lx0, y_glob - ly0, z_hole, hole_radius, socket_depth, -1.0)
            )
            # Paroi Ouest de la tuile droite (sign = +1 : entre vers +X)
            cutters_per_tile[t_right["name"]].append(
                _make_horizontal_hole_cylinder("x", 0.0, y_glob - ry0, z_hole, hole_radius, socket_depth, +1.0)
            )
            total_pins += 1

    # 2. Coutures Nord-Sud : (row, col) [Nord] <-> (row + 1, col) [Sud]
    for (r, c), t_north in tile_by_rc.items():
        t_south = tile_by_rc.get((r + 1, c))
        if t_south is None:
            continue
        nx0, ny0, nx1, ny1 = t_north["bounds_mm"]
        sx0, sy0, sx1, sy1 = t_south["bounds_mm"]
        if abs(ny0 - sy1) > 1.0:
            continue
        ov_lo, ov_hi = max(nx0, sx0), min(nx1, sx1)
        seam_y = 0.5 * (ny0 + sy1)
        holes = _pick_seam_positions("y", seam_y, ov_lo, ov_hi, cfg.connectors_per_edge)
        for x_glob, z_hole in holes:
            # Paroi Sud de la tuile Nord (sign = +1 : entre vers +Y)
            cutters_per_tile[t_north["name"]].append(
                _make_horizontal_hole_cylinder("y", x_glob - nx0, 0.0, z_hole, hole_radius, socket_depth, +1.0)
            )
            # Paroi Nord de la tuile Sud (sign = -1 : entre vers -Y)
            cutters_per_tile[t_south["name"]].append(
                _make_horizontal_hole_cylinder("y", x_glob - sx0, sy1 - sy0, z_hole, hole_radius, socket_depth, -1.0)
            )
            total_pins += 1

    if total_pins == 0:
        return empty_info

    # 3. Soustraction booléenne exacte par tuile (1 opération groupée via manifold3d)
    for tile in tiles:
        cyls = cutters_per_tile.get(tile["name"]) or []
        if not cyls:
            continue
        combined_cut = cyls[0] if len(cyls) == 1 else trimesh.util.concatenate(cyls)
        try:
            carved = trimesh.boolean.difference([tile["mesh"], combined_cut], engine="manifold")
            if carved is not None and len(carved.faces) > 0 and carved.is_watertight:
                tile["mesh"] = carved
                tile["is_watertight"] = bool(carved.is_watertight)
                tile["volume_cm3"] = float(abs(carved.volume) / 1000.0)
                tile["triangles"] = int(len(carved.faces))
                tile["connector_holes"] = len(cyls)
        except Exception:
            tile["connector_holes"] = 0

        # Applique aussi à l'aperçu 3D pour visualiser les logements sur les tuiles individuelles
        try:
            prev_carved = trimesh.boolean.difference([tile["preview_mesh"], combined_cut], engine="manifold")
            if prev_carved is not None and len(prev_carved.faces) > 0:
                tile["preview_mesh"] = prev_carved
        except Exception:
            pass

    pins_meshes = build_connector_pins(total_pins, cfg.pin_diameter_mm, eff_pin_len)
    return {
        "enabled": True,
        "total_pins": total_pins,
        "effective_pin_length_mm": eff_pin_len,
        "pin_diameter_mm": cfg.pin_diameter_mm,
        "pin_tolerance_mm": cfg.pin_tolerance_mm,
        "pins_meshes": pins_meshes,
    }


def _extrude_shapely_geometry(geom, height_mm: float) -> Tuple[Optional[trimesh.Trimesh], Tuple[float, float]]:
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:
        polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]

    meshes: List[trimesh.Trimesh] = []
    for p in polys:
        if p.is_empty or p.area < 0.5:
            continue
        p_clean = p.simplify(0.05, preserve_topology=True)
        if not p_clean.is_valid:
            p_clean = p_clean.buffer(0)
        if p_clean.is_empty or p_clean.area < 0.5:
            continue
        sub_polys = [p_clean] if isinstance(p_clean, Polygon) else [
            g for g in getattr(p_clean, "geoms", []) if isinstance(g, Polygon)
        ]
        for sp in sub_polys:
            try:
                m = trimesh.creation.extrude_polygon(sp, height=height_mm)
                if m.volume < 0:
                    m.invert()
                meshes.append(m)
            except Exception:
                continue

    if not meshes:
        return None, (0.0, 0.0)
    combined = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    min_x, min_y, min_z = combined.bounds[0]
    combined.apply_translation([-min_x, -min_y, -min_z])
    return combined, (float(min_x), float(min_y))


def generate_lake_inserts(
    carved_lakes: List[Dict[str, Any]],
    tiles: List[Dict[str, Any]],
    cfg: MeshConfig,
) -> List[Dict[str, Any]]:
    inserts: List[Dict[str, Any]] = []
    if not carved_lakes or cfg.lake_depth_mm <= 0.0:
        return inserts

    multi_tile = len(tiles) > 1 and cfg.split_lakes_by_tile

    for idx, lake in enumerate(carved_lakes, start=1):
        geom = lake["geometry_mm"]
        z_recess = float(lake.get("z_recess_mm", cfg.base_thickness_mm))
        slug = sanitize_filename(lake.get("name", f"lac_{idx:02d}"), fallback=f"lac_{idx:02d}")

        if not multi_tile:
            shrunk = geom.buffer(-cfg.lake_tolerance_mm)
            if shrunk.is_empty:
                continue
            mesh, (ox, oy) = _extrude_shapely_geometry(shrunk, cfg.lake_depth_mm)
            if mesh is None:
                continue
            inserts.append(
                {
                    "name": f"lac_{idx:02d}_{slug}_insert",
                    "lake_name": lake.get("name", f"Lac {idx}"),
                    "tile_name": tiles[0]["name"] if tiles else "global",
                    "mesh": mesh,
                    "preview_offset_mm": (ox, oy, z_recess),
                    "is_watertight": bool(mesh.is_watertight),
                    "area_mm2": float(shrunk.area),
                    "depth_mm": cfg.lake_depth_mm,
                    "tolerance_mm": cfg.lake_tolerance_mm,
                }
            )
        else:
            for tile in tiles:
                x0, y0, x1, y1 = tile["bounds_mm"]
                tile_box = box(x0, y0, x1, y1)
                clipped = geom.intersection(tile_box)
                if clipped.is_empty or clipped.area < 2.0:
                    continue
                shrunk = clipped.buffer(-cfg.lake_tolerance_mm)
                if shrunk.is_empty or shrunk.area < 1.0:
                    continue
                mesh, (ox, oy) = _extrude_shapely_geometry(shrunk, cfg.lake_depth_mm)
                if mesh is None:
                    continue
                inserts.append(
                    {
                        "name": f"lac_{idx:02d}_{slug}_{tile['name']}_insert",
                        "lake_name": lake.get("name", f"Lac {idx}"),
                        "tile_name": tile["name"],
                        "mesh": mesh,
                        "preview_offset_mm": (ox, oy, z_recess),
                        "is_watertight": bool(mesh.is_watertight),
                        "area_mm2": float(shrunk.area),
                        "depth_mm": cfg.lake_depth_mm,
                        "tolerance_mm": cfg.lake_tolerance_mm,
                    }
                )

    return inserts


# ---------------------------------------------------------------------------
# Colorisation par strates Z (% / mm / Altitude m) & Mode 1 couleur
# ---------------------------------------------------------------------------
def build_strata_from_spec(
    max_z_mm: float,
    colors: List[Tuple[str, str, str]],  # (nom, hex, code_filament)
    thresholds: List[float],
    mode: str = "percent",
    z_min_m: float = 0.0,
    base_thickness_mm: float = 3.0,
    xy_scale_mm_per_m: float = 1.0,
    z_factor: float = 1.0,
) -> List[ColorStratum]:
    """
    Construit la liste ordonnée des strates de couleur (de 1 à N couleurs).
    Modes de seuils supportés :
    - `percent`  : pourcentage (0..100) de la hauteur totale Z max
    - `mm`       : hauteur physique directe en millimètres (0..max_z_mm)
    - `altitude` : altitude topographique réelle en mètres (convertie en Z mm)
    """
    n = len(colors)
    if n == 0:
        return []
    if n == 1:
        cname, chex, ccode = colors[0]
        return [ColorStratum(cname, chex, 0.0, max_z_mm, ccode)]

    if mode == "percent":
        cuts = [max_z_mm * (float(t) / 100.0) for t in thresholds]
    elif mode == "altitude":
        cuts = [
            base_thickness_mm + (float(alt_m) - z_min_m) * xy_scale_mm_per_m * z_factor
            for alt_m in thresholds
        ]
    else:
        cuts = [float(t) for t in thresholds]

    cuts = sorted(max(0.0, min(max_z_mm, c)) for c in cuts)
    bounds = [0.0] + cuts + [max_z_mm]

    strata: List[ColorStratum] = []
    for i, (cname, chex, ccode) in enumerate(colors):
        strata.append(
            ColorStratum(
                name=cname,
                hex_color=chex,
                z_start_mm=bounds[i],
                z_end_mm=bounds[i + 1],
                filament_code=ccode,
            )
        )
    return strata


# ---------------------------------------------------------------------------
# Instructions de changement de filament & Archive ZIP
# ---------------------------------------------------------------------------
def build_instructions_markdown(
    cfg: MeshConfig,
    hf: Dict[str, Any],
    tiles: List[Dict[str, Any]],
    inserts: List[Dict[str, Any]],
    strata: List[ColorStratum],
    bbox_wgs84: Tuple[float, float, float, float],
    bbox_lv95: Tuple[float, float, float, float],
    dem_source: str,
    project_name: str = "Carte Topographique Suisse",
    layer_height_mm: float = 0.20,
    connectors_info: Optional[Dict[str, Any]] = None,
) -> str:
    scale_denom = int(round((cfg.geo_width_m * 1000.0) / max(cfg.total_width_mm, 1e-6)))
    max_z = hf["max_z_mm"]
    z_min_m = hf["z_min_m"]
    z_max_m = hf["z_max_m"]
    xy_scale = hf["xy_scale_mm_per_m"]
    mode_labels = {
        "solid": "Plein (Solide)",
        "projection": "Projection Auto-Porteuse (Surface plateau minimale, sans supports)",
        "shell": "Coque Évidée (Shell)",
    }

    lines = [
        f"# Instructions d'Impression 3D — {project_name}",
        "",
        "## 1. Informations Générales",
        f"- **Source altimétrique :** {dem_source}",
        f"- **Emprise WGS84 (lon_min, lat_min, lon_max, lat_max) :** `{bbox_wgs84[0]:.5f}, {bbox_wgs84[1]:.5f}, {bbox_wgs84[2]:.5f}, {bbox_wgs84[3]:.5f}`",
        f"- **Emprise LV95 / EPSG:2056 :** `{bbox_lv95[0]:.0f}, {bbox_lv95[1]:.0f}, {bbox_lv95[2]:.0f}, {bbox_lv95[3]:.0f}`",
        f"- **Zone géographique :** {cfg.geo_width_m / 1000.0:.2f} km × {cfg.geo_height_m / 1000.0:.2f} km",
        f"- **Dimensions physiques totales :** {cfg.total_width_mm / 10.0:.1f} cm × {cfg.total_height_mm / 10.0:.1f} cm ({cfg.total_width_mm:.1f} mm × {cfg.total_height_mm:.1f} mm)",
        f"- **Échelle horizontale :** 1 : {scale_denom:,}".replace(",", " "),
        f"- **Altitudes réelles :** {z_min_m:.0f} m à {z_max_m:.0f} m (dénivelé {z_max_m - z_min_m:.0f} m)",
        f"- **Exagération verticale (Facteur Z) :** ×{cfg.z_factor:.2f}",
        f"- **Épaisseur de base :** {cfg.base_thickness_mm:.1f} mm",
        f"- **Hauteur totale du modèle (Z max) :** {max_z:.2f} mm",
        f"- **Mode structurel :** {mode_labels.get(cfg.mode, cfg.mode)}",
    ]
    if cfg.mode in ("shell", "projection"):
        lines.append(f"  - Cadre périmétrique plat : {cfg.frame_width_mm:.1f} mm")
        lines.append(f"  - Épaisseur de coque / paroi : {cfg.shell_thickness_mm:.1f} mm")
    if cfg.mode == "projection":
        lines.append(f"  - Angle de surplomb maximal : {cfg.projection_overhang_deg:.0f}° | Rayon d'appui projeté : {cfg.projection_pad_radius_mm:.1f} mm")

    # Tableau des couches finales par hauteur de couche Slicer
    std_layers = [0.28, 0.24, 0.20, 0.16, 0.12, 0.08]
    lines += [
        "",
        "## 2. Couche Finale Totale selon la Hauteur de Couche Slicer",
        "| Hauteur de couche (mm) | " + " | ".join(f"**{lh:.2f} mm**" for lh in std_layers) + " |",
        "|---|" + "|".join([":---:"] * len(std_layers)) + "|",
        "| **Couche finale (Z max)** | " + " | ".join(f"#{int(math.ceil(max_z / lh))}" for lh in std_layers) + " |",
    ]

    lines += [
        "",
        "## 3. Tuiles à Imprimer",
        f"- **Nombre total de tuiles actives :** {len(tiles)}",
        "",
        "| Fichier | Position | Dimensions (mm) | Volume (cm³) | Étanche |",
        "|---|---|---|---:|:---:|",
    ]
    for t in tiles:
        sx, sy, sz = t["size_mm"]
        ok = "Oui" if t["is_watertight"] else "À vérifier"
        lines.append(
            f"| `{t['name']}` | Rangée {t['row']}, Colonne {t['col']} | {sx:.1f} × {sy:.1f} × {sz:.2f} | {t['volume_cm3']:.1f} | {ok} |"
        )

    total_sel_layers = int(math.ceil(max_z / layer_height_mm))
    lines += [
        "",
        f"## 4. Strates & Changements de Couleur (Hauteur de couche : {layer_height_mm:.2f} mm — Couche finale : #{total_sel_layers})",
        "",
        f"| Strate | Teinte | Hex | Z début–fin (mm) | Couches ({layer_height_mm:.2f} mm) | Altitude (m) |",
        "|:---:|---|---|---:|:---:|---:|",
    ]
    for i, s in enumerate(strata, start=1):
        l_start = 1 if i == 1 else max(1, int(round(s.z_start_mm / layer_height_mm)) + 1)
        l_end = total_sel_layers if i == len(strata) else max(l_start, int(round(s.z_end_mm / layer_height_mm)))
        alt_start = z_min_m + max(0.0, s.z_start_mm - cfg.base_thickness_mm) / max(xy_scale * cfg.z_factor, 1e-9)
        alt_end = z_min_m + max(0.0, s.z_end_mm - cfg.base_thickness_mm) / max(xy_scale * cfg.z_factor, 1e-9)
        lines.append(
            f"| {i} | **{s.name}** | `{s.hex_color}` | {s.z_start_mm:.2f} – {s.z_end_mm:.2f} | #{l_start} → #{l_end} | {alt_start:.0f} – {alt_end:.0f} m |"
        )

    if inserts:
        lines += [
            "",
            "## 5. Inserts de Lacs (Impression Séparée — Bleu Lac `#4DA8DA`)",
            f"- **Profondeur de gravure / épaisseur insert :** {cfg.lake_depth_mm:.2f} mm",
            f"- **Marge de renfort plein autour du lac :** {cfg.lake_rim_margin_mm:.1f} mm",
            f"- **Tolérance d'emboîtement XY (jeu mécanique) :** {cfg.lake_tolerance_mm:.2f} mm",
            "",
            "| Fichier Insert | Lac | Tuile associée | Surface (mm²) |",
            "|---|---|---|---:|",
        ]
        for ins in inserts:
            lines.append(
                f"| `{ins['name']}` | {ins['lake_name']} | `{ins['tile_name']}` | {ins['area_mm2']:.1f} |"
            )

    if connectors_info and connectors_info.get("total_pins", 0) > 0:
        lines += [
            "",
            "## 6. Goujons d'Assemblage Inter-Tuiles (Liaison cylindrique)",
            f"- **Nombre total de goujons requis :** {connectors_info['total_pins']}",
            f"- **Dimensions d'un goujon :** Ø {connectors_info['pin_diameter_mm']:.1f} mm × longueur {connectors_info['effective_pin_length_mm']:.1f} mm (extrémités chanfreinées)",
            f"- **Jeu mécanique dans les logements :** +{connectors_info['pin_tolerance_mm']:.2f} mm (Ø logement = {connectors_info['pin_diameter_mm'] + connectors_info['pin_tolerance_mm']:.2f} mm)",
            "- **Fichiers fournis dans `goujons/` :** un goujon unitaire (test d'ajustement) et la planche complète prête à imprimer en une fois.",
        ]

    lines.append("")
    return "\n".join(lines)


def build_export_zip(
    tiles: List[Dict[str, Any]],
    inserts: List[Dict[str, Any]],
    instructions_md: str,
    export_format: str = "stl",
    tile_prefix_override: Optional[str] = None,
    connector_pins: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """
    Crée l'archive ZIP en mémoire avec tuiles, inserts de lacs, goujons d'assemblage
    et notice d'impression.
    """
    buf = io.BytesIO()
    formats = ["stl", "obj"] if export_format == "both" else [export_format.lower()]
    prefix = sanitize_filename(tile_prefix_override, fallback="tuile") if tile_prefix_override else None

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tile in tiles:
            mesh: trimesh.Trimesh = tile["mesh"]
            out_name = f"{prefix}_R{tile['row']:02d}_C{tile['col']:02d}" if prefix else tile["name"]
            for fmt in formats:
                data = mesh.export(file_type=fmt)
                if isinstance(data, str):
                    data = data.encode("utf-8")
                zf.writestr(f"tuiles/{out_name}.{fmt}", data)

        for ins in inserts:
            mesh = ins["mesh"]
            for fmt in formats:
                data = mesh.export(file_type=fmt)
                if isinstance(data, str):
                    data = data.encode("utf-8")
                zf.writestr(f"lacs/{ins['name']}.{fmt}", data)

        for pin in (connector_pins or []):
            mesh = pin["mesh"]
            for fmt in formats:
                data = mesh.export(file_type=fmt)
                if isinstance(data, str):
                    data = data.encode("utf-8")
                zf.writestr(f"goujons/{pin['name']}.{fmt}", data)

        zf.writestr("instructions_couleurs.md", instructions_md.encode("utf-8"))

    buf.seek(0)
    return buf.getvalue()
