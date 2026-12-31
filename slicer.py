"""
slicer.py
=========
Mini-slicer dédié aux cartes topographiques 3D (SwissTopoExport) :
- Tranchage exact couche par couche (mesh_plane -> polygones 2D avec cavités internes)
- Génération des parcours périmètres + remplissage (infill alterné 45° / -45°)
- Estimation temps d'impression & poids de filament PLA
- Export 3MF standard (compatible avec les principaux slicers 3D)
  incluant les couleurs matériaux et les inserts de lacs optionnels
- Export G-code FDM (M600 ou multi-extrudeur T0/T1/...) avec changements de couleur par strate Z
"""

from __future__ import annotations

import io
import math
import zipfile
from typing import Any, Callable, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import numpy as np
import trimesh
from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import polygonize, unary_union

from mesh_generator import ColorStratum


# ---------------------------------------------------------------------------
# Tranchage exact d'un maillage à une hauteur Z (couche k)
# ---------------------------------------------------------------------------
def _points_inside_mesh_vertical_ray(mesh: trimesh.Trimesh, pts_xy: np.ndarray, z_mm: float) -> np.ndarray:
    """
    Détermine exactement quels points (x, y, z_mm) se trouvent À L'INTÉRIEUR du solide
    étanche par lancer de rayon vertical (+Z) vectorisé (nombre impair d'intersections = solide).
    Permet de distinguer instantanément les régions pleines des cavités creuses
    (modes Coque, Grille, Projection) sans dépendance externe.
    """
    n_pts = len(pts_xy)
    if n_pts == 0:
        return np.zeros(0, dtype=bool)

    tris = mesh.vertices[mesh.faces]  # (F, 3, 3)
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]

    # Pré-filtrage rapide : seuls les triangles qui ont au moins un sommet au-dessus de z_mm
    above_mask = np.max(tris[:, :, 2], axis=1) > z_mm
    if not np.any(above_mask):
        return np.zeros(n_pts, dtype=bool)

    v0, v1, v2 = v0[above_mask], v1[above_mask], v2[above_mask]
    min_x = np.minimum(v0[:, 0], np.minimum(v1[:, 0], v2[:, 0]))
    max_x = np.maximum(v0[:, 0], np.maximum(v1[:, 0], v2[:, 0]))
    min_y = np.minimum(v0[:, 1], np.minimum(v1[:, 1], v2[:, 1]))
    max_y = np.maximum(v0[:, 1], np.maximum(v1[:, 1], v2[:, 1]))

    inside = np.zeros(n_pts, dtype=bool)
    for idx in range(n_pts):
        px, py = float(pts_xy[idx, 0]), float(pts_xy[idx, 1])
        cand = (min_x <= px) & (px <= max_x) & (min_y <= py) & (py <= max_y)
        if not np.any(cand):
            continue

        a = v0[cand]
        b = v1[cand]
        c = v2[cand]

        # Coordonnées barycentriques 2D (projection XY)
        v0x, v0y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        v1x, v1y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
        v2x, v2y = px - a[:, 0], py - a[:, 1]

        denom = v0x * v1y - v1x * v0y
        non_deg = np.abs(denom) > 1e-12
        if not np.any(non_deg):
            continue

        denom = denom[non_deg]
        u = (v2x[non_deg] * v1y[non_deg] - v1x[non_deg] * v2y[non_deg]) / denom
        v = (v0x[non_deg] * v2y[non_deg] - v2x[non_deg] * v0y[non_deg]) / denom
        hit_2d = (u >= -1e-9) & (v >= -1e-9) & ((u + v) <= 1.0 + 1e-9)
        if not np.any(hit_2d):
            continue

        a_h = a[non_deg][hit_2d]
        b_h = b[non_deg][hit_2d]
        c_h = c[non_deg][hit_2d]
        u_h = u[hit_2d]
        v_h = v[hit_2d]
        z_hit = a_h[:, 2] + u_h * (b_h[:, 2] - a_h[:, 2]) + v_h * (c_h[:, 2] - a_h[:, 2])
        hits_above = int(np.sum(z_hit > z_mm))
        inside[idx] = (hits_above % 2) == 1

    return inside


def _filter_solid_polygons(mesh: trimesh.Trimesh, raw_polys: List[Polygon], z_mm: float) -> List[Polygon]:
    """
    Ne conserve que les faces issues de `polygonize` qui correspondent réellement à de la
    matière solide (élimine les cavités creuses), puis les fusionne proprement (trous inclus).
    """
    valid: List[Polygon] = []
    for p in raw_polys:
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area >= 0.05:
            if isinstance(p, Polygon):
                valid.append(p)
            elif isinstance(p, MultiPolygon):
                valid.extend([g for g in p.geoms if g.area >= 0.05])
    if not valid:
        return []

    rep_pts = np.array([[p.representative_point().x, p.representative_point().y] for p in valid], dtype=np.float64)
    is_solid = _points_inside_mesh_vertical_ray(mesh, rep_pts, z_mm)
    solid_polys = [p for p, keep in zip(valid, is_solid) if keep]
    if not solid_polys:
        return []

    merged = unary_union(solid_polys)
    if not merged.is_valid:
        merged = merged.buffer(0)
    if isinstance(merged, Polygon):
        return [merged] if merged.area >= 0.05 else []
    if isinstance(merged, MultiPolygon):
        return [g for g in merged.geoms if g.area >= 0.05]
    return [g for g in getattr(merged, "geoms", []) if isinstance(g, Polygon) and g.area >= 0.05]


def slice_mesh_at_z(mesh: trimesh.Trimesh, z_mm: float) -> Dict[str, Any]:
    """
    Tranche un maillage 3D horizontalement à la hauteur `z_mm` et retourne
    les polygones 2D exacts (contours extérieurs + cavités internes) et l'aire imprimée.
    """
    z_query = max(0.02, float(z_mm))
    segments = trimesh.intersections.mesh_plane(
        mesh, plane_normal=[0.0, 0.0, 1.0], plane_origin=[0.0, 0.0, z_query]
    )
    if segments is None or len(segments) == 0:
        return {"z_mm": z_mm, "polygons": [], "area_mm2": 0.0, "segments_2d": np.empty((0, 2, 2))}

    segs_2d = np.round(segments[:, :, :2], 3)
    lens = np.hypot(segs_2d[:, 1, 0] - segs_2d[:, 0, 0], segs_2d[:, 1, 1] - segs_2d[:, 0, 1])
    segs_2d = segs_2d[lens > 1e-4]
    if len(segs_2d) == 0:
        return {"z_mm": z_mm, "polygons": [], "area_mm2": 0.0, "segments_2d": segs_2d}

    lines = [LineString([tuple(s[0]), tuple(s[1])]) for s in segs_2d]
    raw_polys = list(polygonize(lines))
    polys = _filter_solid_polygons(mesh, raw_polys, z_query)
    area_mm2 = float(sum(p.area for p in polys))

    return {
        "z_mm": z_mm,
        "polygons": polys,
        "area_mm2": area_mm2,
        "segments_2d": segs_2d,
    }


def get_stratum_for_z(z_mm: float, strata: List[ColorStratum]) -> Tuple[int, ColorStratum]:
    """Retourne l'indice (0-based) et la strate de couleur active à la hauteur `z_mm`."""
    if not strata:
        return 0, ColorStratum("Défaut", "#8E9089", 0.0, 100.0, "")
    for i, s in enumerate(strata):
        if z_mm <= s.z_end_mm + 1e-6 or i == len(strata) - 1:
            return i, s
    return len(strata) - 1, strata[-1]


# ---------------------------------------------------------------------------
# Parcours d'extrusion 2D (Périmètres + Remplissage rectiligne 45° / -45°)
# ---------------------------------------------------------------------------
def generate_layer_toolpaths(
    polygons: List[Polygon],
    line_width_mm: float = 0.42,
    wall_loops: int = 2,
    infill_pct: float = 15.0,
    layer_index: int = 1,
    solid_bottom_layers: int = 3,
) -> Dict[str, Any]:
    """
    Génère les trajectoires 2D de la couche :
    - `perimeters` : listes de coordonnées [(x, y), ...] des boucles de parois
    - `infill`     : listes de segments [(x0, y0), (x1, y1)] de remplissage
    - `extrusion_length_mm` : longueur totale de trajet extrudé sur cette couche
    """
    if not polygons:
        return {"perimeters": [], "infill": [], "extrusion_length_mm": 0.0}

    geom = unary_union(polygons)
    if geom.is_empty:
        return {"perimeters": [], "infill": [], "extrusion_length_mm": 0.0}

    perimeters: List[List[Tuple[float, float]]] = []
    total_len = 0.0

    def _collect_rings(g) -> None:
        nonlocal total_len
        if g is None or g.is_empty:
            return
        ps = [g] if isinstance(g, Polygon) else [
            x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)
        ]
        for p in ps:
            ext = list(p.exterior.coords)
            if len(ext) >= 3:
                perimeters.append(ext)
                total_len += float(p.exterior.length)
            for hole in p.interiors:
                hc = list(hole.coords)
                if len(hc) >= 3:
                    perimeters.append(hc)
                    total_len += float(hole.length)

    for w in range(max(1, wall_loops)):
        offset = -(w + 0.5) * line_width_mm
        eroded = geom.buffer(offset)
        if eroded.is_empty:
            break
        _collect_rings(eroded)

    # Zone intérieure à remplir
    infill_lines: List[List[Tuple[float, float]]] = []
    infill_region = geom.buffer(-max(1, wall_loops) * line_width_mm)

    effective_infill = 100.0 if layer_index <= solid_bottom_layers else float(infill_pct)
    if not infill_region.is_empty and effective_infill > 0.5:
        spacing = line_width_mm / (min(100.0, effective_infill) / 100.0)
        spacing = max(line_width_mm, spacing)
        angle = 45.0 if (layer_index % 2 == 1) else -45.0

        rot_region = shapely_rotate(infill_region, -angle, origin=(0.0, 0.0))
        minx, miny, maxx, maxy = rot_region.bounds
        xs = np.arange(minx + spacing * 0.5, maxx, spacing)

        # Limite de sécurité pour la prévisualisation ultra-fluide
        if len(xs) > 400:
            xs = np.linspace(minx, maxx, 400)

        hatch_lines = MultiLineString([[(float(x), float(miny - 1.0)), (float(x), float(maxy + 1.0))] for x in xs])
        clipped = rot_region.intersection(hatch_lines)
        if not clipped.is_empty:
            unrot = shapely_rotate(clipped, angle, origin=(0.0, 0.0))
            geoms_l = [unrot] if isinstance(unrot, LineString) else [
                g for g in getattr(unrot, "geoms", []) if isinstance(g, LineString)
            ]
            for idx_l, ln in enumerate(geoms_l):
                coords = list(ln.coords)
                if len(coords) >= 2:
                    if idx_l % 2 == 1:
                        coords = coords[::-1]  # zigzag pour minimiser les déplacements à vide
                    infill_lines.append(coords)
                    total_len += float(ln.length)

    return {
        "perimeters": perimeters,
        "infill": infill_lines,
        "extrusion_length_mm": total_len,
    }


def estimate_print_stats(
    tile_mesh: trimesh.Trimesh,
    layer_height_mm: float = 0.20,
    wall_loops: int = 2,
    infill_pct: float = 15.0,
    print_speed_mm_s: float = 120.0,
    line_width_mm: float = 0.42,
) -> Dict[str, float]:
    """
    Estime rapidement le temps d'impression et le poids de filament PLA (densité 1.24 g/cm³)
    d'une tuile en tenant compte du volume de parois et du taux de remplissage.
    """
    vol_cm3 = float(abs(tile_mesh.volume) / 1000.0)
    surf_cm2 = float(tile_mesh.area / 100.0)
    shell_vol_cm3 = min(vol_cm3, surf_cm2 * (wall_loops * line_width_mm / 10.0))
    interior_vol_cm3 = max(0.0, vol_cm3 - shell_vol_cm3)
    plastic_vol_cm3 = shell_vol_cm3 + interior_vol_cm3 * (infill_pct / 100.0)

    weight_g = plastic_vol_cm3 * 1.24
    # Filament 1.75 mm : aire section = pi * (0.875)^2 ≈ 2.405 mm²
    filament_m = (plastic_vol_cm3 * 1000.0) / (math.pi * (1.75 / 2.0) ** 2) / 1000.0

    # Estimation temps : longueur extrudée / vitesse effective (facteur accélération ~0.62)
    extruded_path_mm = (plastic_vol_cm3 * 1000.0) / max(line_width_mm * layer_height_mm, 1e-4)
    eff_speed = max(25.0, print_speed_mm_s * 0.62)
    z_max = float(tile_mesh.bounds[1][2])
    n_layers = int(math.ceil(z_max / max(layer_height_mm, 0.04)))
    time_min = (extruded_path_mm / eff_speed) / 60.0 + (n_layers * 0.6) / 60.0

    return {
        "n_layers": float(n_layers),
        "plastic_vol_cm3": plastic_vol_cm3,
        "weight_g": weight_g,
        "filament_m": filament_m,
        "time_min": time_min,
    }


# ---------------------------------------------------------------------------
# Export 3MF standard (Bambu Studio / OrcaSlicer / PrusaSlicer / Cura)
# ---------------------------------------------------------------------------
def _mesh_to_3mf_xml_object(obj_id: int, name: str, mesh: trimesh.Trimesh, mat_id: int, mat_idx: int) -> str:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_lines = [f'          <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}" />' for v in verts]
    t_lines = [
        f'          <triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}" pid="{mat_id}" p1="{mat_idx}" />'
        for f in faces
    ]
    return (
        f'    <object id="{obj_id}" name="{escape(name)}" type="model" pid="{mat_id}" pindex="{mat_idx}">\n'
        f'      <mesh>\n'
        f'        <vertices>\n'
        + "\n".join(v_lines)
        + "\n        </vertices>\n"
        f'        <triangles>\n'
        + "\n".join(t_lines)
        + "\n        </triangles>\n"
        f'      </mesh>\n'
        f'    </object>'
    )


def export_tile_3mf(
    tile: Dict[str, Any],
    strata: List[ColorStratum],
    lake_inserts: Optional[List[Dict[str, Any]]] = None,
    layer_height_mm: float = 0.20,
    project_name: str = "SwissTopo3D",
) -> bytes:
    """
    Exporte une tuile (et éventuellement ses inserts de lacs alignés dans le même projet)
    au format standard `.3mf` (XML + ZIP) directement ouvrable dans les slicers 3D courants,
    avec matériaux de couleur et métadonnées de strates.
    """
    base_hex = strata[0].hex_color if strata else "#8E9089"
    base_name = strata[0].name if strata else "Terrain PLA"

    strata_summary = "; ".join(
        f"S{i+1}:{s.name}({s.hex_color})@{s.z_start_mm:.2f}-{s.z_end_mm:.2f}mm"
        for i, s in enumerate(strata)
    )

    objects_xml: List[str] = []
    build_items_xml: List[str] = []

    # Objet 1 : Tuile terrain (matériau 0 = couleur de base)
    objects_xml.append(_mesh_to_3mf_xml_object(2, tile["name"], tile["mesh"], mat_id=1, mat_idx=0))
    build_items_xml.append('    <item objectid="2" />')

    # Objets suivants : Inserts de lacs alignés dans leurs empreintes (matériau 1 = Bleu Lac)
    next_id = 3
    if lake_inserts:
        tx0, ty0 = tile["bounds_mm"][0], tile["bounds_mm"][1]
        for ins in lake_inserts:
            ox, oy, oz = ins.get("preview_offset_mm", (0.0, 0.0, 0.0))
            m_copy = ins["mesh"].copy()
            m_copy.apply_translation([ox - tx0, oy - ty0, oz])
            objects_xml.append(_mesh_to_3mf_xml_object(next_id, ins["name"], m_copy, mat_id=1, mat_idx=1))
            build_items_xml.append(f'    <item objectid="{next_id}" />')
            next_id += 1

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="fr-CH" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        f'  <metadata name="Title">{escape(project_name)} — {escape(tile["name"])}</metadata>\n'
        '  <metadata name="Application">SwissTopo 3D Export</metadata>\n'
        f'  <metadata name="LayerHeightMM">{layer_height_mm:.2f}</metadata>\n'
        f'  <metadata name="ColorStrata">{escape(strata_summary)}</metadata>\n'
        '  <resources>\n'
        '    <basematerials id="1">\n'
        f'      <base name="{escape(base_name)}" displaycolor="{base_hex.upper()}" />\n'
        '      <base name="Bleu Lac" displaycolor="#4DA8DA" />\n'
        '    </basematerials>\n'
        + "\n".join(objects_xml)
        + "\n  </resources>\n"
        '  <build>\n'
        + "\n".join(build_items_xml)
        + "\n  </build>\n"
        '</model>\n'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />\n'
        '</Types>\n'
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />\n'
        '</Relationships>\n'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", rels_xml.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", model_xml.encode("utf-8"))
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Export G-code FDM optimisé (M600 ou Bambu AMS T0/T1/...)
# ---------------------------------------------------------------------------
def generate_gcode_for_tile(
    mesh: trimesh.Trimesh,
    strata: List[ColorStratum],
    layer_height_mm: float = 0.20,
    nozzle_mm: float = 0.40,
    wall_loops: int = 2,
    infill_pct: float = 15.0,
    nozzle_temp: int = 220,
    bed_temp: int = 60,
    print_speed_mm_s: float = 100.0,
    travel_speed_mm_s: float = 180.0,
    bed_size_x: float = 256.0,
    bed_size_y: float = 256.0,
    color_change_mode: str = "M600",  # "M600" ou "AMS"
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> str:
    """
    Génère un fichier G-code FDM complet (extrusion relative M83) pour la tuile,
    centré sur le plateau (`bed_size_x × bed_size_y`), avec changements de filament
    automatiques (`M600` ou `T0/T1/...` multi-extrudeur) aux hauteurs exactes des strates.
    """
    line_width = round(nozzle_mm * 1.05, 3)
    filament_area = math.pi * (1.75 / 2.0) ** 2  # ~2.405 mm²
    e_per_mm = (line_width * layer_height_mm) / filament_area

    bounds = mesh.bounds
    size_x = float(bounds[1][0] - bounds[0][0])
    size_y = float(bounds[1][1] - bounds[0][1])
    z_max = float(bounds[1][2])
    n_layers = max(1, int(math.ceil(z_max / max(layer_height_mm, 0.04))))

    # Centrage sur le plateau d'impression
    offset_x = max(5.0, (bed_size_x - size_x) / 2.0) - float(bounds[0][0])
    offset_y = max(5.0, (bed_size_y - size_y) / 2.0) - float(bounds[0][1])

    f_print = int(print_speed_mm_s * 60)
    f_first = int(min(print_speed_mm_s, 40.0) * 60)
    f_travel = int(travel_speed_mm_s * 60)

    out: List[str] = [
        "; =============================================================",
        "; G-code généré par SwissTopo 3D Export (Slicer intégré)",
        f"; Hauteur de couche : {layer_height_mm:.2f} mm | Couches totales : {n_layers}",
        f"; Buse : {nozzle_mm:.2f} mm | Parois : {wall_loops} | Remplissage : {infill_pct:.0f}%",
        f"; Changement couleur : {color_change_mode} | Plateau : {bed_size_x:.0f}x{bed_size_y:.0f} mm",
        "; Conseil : vérifiez l'aperçu dans votre slicer habituel avant impression.",
        "; =============================================================",
        "G90 ; Coordonnées absolues",
        "M83 ; Extrusion relative",
        f"M140 S{bed_temp} ; Chauffe plateau",
        f"M104 S{nozzle_temp} ; Chauffe buse",
        "G28 ; Home XYZ",
        f"M190 S{bed_temp} ; Attente plateau",
        f"M109 S{nozzle_temp} ; Attente buse",
        "G1 Z2.0 F1200",
        "; Ligne de purge",
        "G0 X5.0 Y5.0 Z0.3 F6000",
        f"G1 X85.0 Y5.0 E{80.0 * e_per_mm * 1.4:.4f} F1500",
        "G1 E-0.8 F2400",
    ]

    last_stratum_idx: Optional[int] = None
    retracted = True

    for layer_idx in range(1, n_layers + 1):
        z_layer = min(z_max, layer_idx * layer_height_mm)
        z_slice = max(0.02, (layer_idx - 0.5) * layer_height_mm)
        s_idx, stratum = get_stratum_for_z(z_slice, strata)

        out.append(f";LAYER:{layer_idx}/{n_layers} Z={z_layer:.2f}mm FILAMENT={stratum.name}")

        # Changement de couleur automatique lors d'une transition de strate
        if last_stratum_idx is not None and s_idx != last_stratum_idx:
            out.append(f"; --- CHANGEMENT DE FILAMENT -> {stratum.name} ({stratum.hex_color}) ---")
            if color_change_mode == "AMS":
                out.append(f"T{s_idx} ; Sélection slot AMS #{s_idx + 1}")
            else:
                out.append("M600 ; Pause changement de filament")
        last_stratum_idx = s_idx

        sl = slice_mesh_at_z(mesh, z_slice)
        tp = generate_layer_toolpaths(
            sl["polygons"],
            line_width_mm=line_width,
            wall_loops=wall_loops,
            infill_pct=infill_pct,
            layer_index=layer_idx,
            solid_bottom_layers=2,
        )

        f_cur = f_first if layer_idx == 1 else f_print
        out.append(f"G0 Z{z_layer:.3f} F1200")

        for path_group in (tp["perimeters"], tp["infill"]):
            for poly_pts in path_group:
                if len(poly_pts) < 2:
                    continue
                x0 = poly_pts[0][0] + offset_x
                y0 = poly_pts[0][1] + offset_y
                if not retracted:
                    out.append("G1 E-0.8 F2400")
                    retracted = True
                out.append(f"G0 X{x0:.3f} Y{y0:.3f} F{f_travel}")
                out.append("G1 E0.8 F2400")
                retracted = False

                px, py = x0, y0
                for pt in poly_pts[1:]:
                    nx = pt[0] + offset_x
                    ny = pt[1] + offset_y
                    dist = math.hypot(nx - px, ny - py)
                    if dist > 1e-4:
                        out.append(f"G1 X{nx:.3f} Y{ny:.3f} E{dist * e_per_mm:.5f} F{f_cur}")
                        px, py = nx, ny

        if progress_callback and (layer_idx % max(1, n_layers // 25) == 0 or layer_idx == n_layers):
            progress_callback(layer_idx / n_layers, f"Tranchage G-code : couche {layer_idx}/{n_layers}")

    out += [
        "; --- FIN D'IMPRESSION ---",
        "G1 E-2.0 F2400",
        f"G0 Z{min(z_max + 15.0, 240.0):.2f} F1200",
        "G0 X10.0 Y200.0 F6000",
        "M104 S0 ; Extinction buse",
        "M140 S0 ; Extinction plateau",
        "M84 ; Désactivation moteurs",
        "",
    ]
    return "\n".join(out)
