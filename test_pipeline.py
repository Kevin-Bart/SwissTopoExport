"""
test_pipeline.py
================
Tests de vérification complets (version prête à déployer) :
1. Vérification des 3 modes (Plein, Projection, Coque) avec les nouveaux défauts
   (exagération 1.2, coque 3.0 mm, sigma 1.0) sur relief réel Swisstopo (Lac d'Oeschinen)
2. Mode Projection sur forme ronde (Cercle) & forme libre concave (100% watertight)
3. Slicer intégré : tranchage couche par couche (cavités creuses), 3MF & G-code
4. Vérification absence totale de références de marque dans les textes exportés
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from shapely.geometry import Polygon

from data_loader import (
    compute_bbox_from_center_and_size,
    compute_circle_polygon_wgs84,
    fetch_swiss_lakes_geojson,
    fetch_swissalti3d_dem,
    parse_lakes_to_physical_mm,
    polygon_wgs84_to_physical_mm,
)
from mesh_generator import (
    MeshConfig,
    apply_tile_connectors,
    build_export_zip,
    build_instructions_markdown,
    build_strata_from_spec,
    generate_all_tiles,
    generate_lake_inserts,
    prepare_heightfield_mm,
)
from slicer import (
    estimate_print_stats,
    export_tile_3mf,
    generate_gcode_for_tile,
    generate_layer_toolpaths,
    slice_mesh_at_z,
)


def main() -> None:
    print("1) Test des 3 modes (Plein, Projection, Coque) avec nouveaux défauts (Z=1.2, Coque=3mm, sigma=1.0)...")
    # Exemple d'échelle 1:10 000 sur maquette carrée 40×40 cm -> 4.0 km × 4.0 km
    width_cm = 40.0
    scale_denom = 10000
    geo_w_m = (width_cm / 100.0) * scale_denom
    assert abs(geo_w_m - 4000.0) < 1e-6

    bbox = compute_bbox_from_center_and_size(46.4989, 7.7294, geo_w_m, 1.0)
    dem = fetch_swissalti3d_dem(bbox["lv95"], bbox["wgs84"], 100, 100, 2.0)
    lakes_gj = fetch_swiss_lakes_geojson(bbox["lv95"], bbox["wgs84"])
    lakes_mm = parse_lakes_to_physical_mm(lakes_gj, bbox["lv95"], 200.0, 200.0)

    results = {}
    for mode in ("solid", "projection", "shell"):
        cfg = MeshConfig(
            total_width_mm=200.0, total_height_mm=200.0,
            geo_width_m=bbox["geo_width_m"], geo_height_m=bbox["geo_height_m"],
            max_tile_w_mm=200.0, max_tile_h_mm=200.0,
            z_factor=1.2, base_thickness_mm=3.0,
            mode=mode, frame_width_mm=5.0, shell_thickness_mm=3.0,
            projection_overhang_deg=48.0, projection_pad_radius_mm=3.0,
            smoothing_sigma=1.0,
            lake_depth_mm=0.6, lake_tolerance_mm=0.2, lake_rim_margin_mm=3.0,
        )
        hf = prepare_heightfield_mm(dem["elevation"], cfg, lakes_mm=lakes_mm)
        tiles = generate_all_tiles(hf, cfg)
        assert len(tiles) == 1 and tiles[0]["is_watertight"], f"Mode {mode} non étanche !"
        results[mode] = (tiles[0], hf, cfg)
        print(
            f"   Mode {mode:10s} : vol={tiles[0]['volume_cm3']:6.1f} cm³ | "
            f"plateau={tiles[0]['bed_contact_pct']:5.1f}% | watertight=True"
        )

    proj_tile, proj_hf, proj_cfg = results["projection"]
    solid_tile = results["solid"][0]
    assert proj_tile["bed_contact_pct"] < solid_tile["bed_contact_pct"] * 0.65

    print("2) Test Mode Projection sur Cercle & Forme libre concave...")
    circle_geom = compute_circle_polygon_wgs84(46.4989, 7.7294, 3000.0, resolution=32)
    bbox_c = compute_bbox_from_center_and_size(46.4989, 7.7294, 3000.0, 1.0)
    poly_c_mm = polygon_wgs84_to_physical_mm(circle_geom, bbox_c["lv95"], 200.0, 200.0)
    free_poly = Polygon([(15, 15), (185, 25), (190, 95), (105, 90), (110, 185), (25, 175), (15, 15)])

    yy, xx = np.mgrid[0:100, 0:100]
    mtn = (1200.0 + 2200.0 * np.exp(-((xx - 50) ** 2 + (yy - 50) ** 2) / 900.0)).astype(np.float32)
    for lbl, poly in (("Cercle", poly_c_mm), ("Forme libre", free_poly)):
        cfg_p = MeshConfig(
            total_width_mm=200.0, total_height_mm=200.0,
            geo_width_m=3000.0, geo_height_m=3000.0,
            max_tile_w_mm=200.0, max_tile_h_mm=200.0,
            z_factor=1.2, mode="projection", frame_width_mm=5.0, shell_thickness_mm=3.0,
            smoothing_sigma=1.0, lake_depth_mm=0.0,
        )
        hf_p = prepare_heightfield_mm(mtn, cfg_p, clip_polygon_mm=poly)
        t_p = generate_all_tiles(hf_p, cfg_p)
        assert len(t_p) == 1 and t_p[0]["is_watertight"]
        print(f"   {lbl} (Projection) : watertight=True | plateau={t_p[0]['bed_contact_pct']:.1f}%")

    print("3) Test Slicer, Export 3MF, G-code & Neutralité de la palette...")
    strata = build_strata_from_spec(
        proj_hf["max_z_mm"],
        [("Vert Sapin", "#2B5B3F", ""), ("Gris Alpin", "#8E9089", ""), ("Blanc Neige", "#F4F4F0", "")],
        [33, 66],
        mode="percent",
    )
    inserts = generate_lake_inserts(proj_hf["carved_lakes"], [proj_tile], proj_cfg)

    sl1 = slice_mesh_at_z(proj_tile["mesh"], 0.10)
    assert len(sl1["polygons"]) >= 1 and sl1["area_mm2"] < (200.0 * 200.0 * 0.70)
    tp1 = generate_layer_toolpaths(sl1["polygons"], layer_index=1)
    assert len(tp1["perimeters"]) >= 1

    md = build_instructions_markdown(
        proj_cfg, proj_hf, [proj_tile], inserts, strata, bbox["wgs84"], bbox["lv95"], dem["source"], "Oeschinen", 0.20
    )
    assert "bambu" not in md.lower()

    bytes_3mf = export_tile_3mf(proj_tile, strata, lake_inserts=inserts, layer_height_mm=0.20, project_name="Oeschinen")
    with zipfile.ZipFile(io.BytesIO(bytes_3mf), "r") as zf:
        xml_txt = zf.read("3D/3dmodel.model").decode("utf-8")
        assert "bambu" not in xml_txt.lower()
        root = ET.fromstring(xml_txt)
        assert root.tag.endswith("model")

    gcode = generate_gcode_for_tile(proj_tile["mesh"], strata, layer_height_mm=1.0, color_change_mode="M600")
    assert "G28" in gcode and "M600" in gcode and "bambu" not in gcode.lower()
    stats = estimate_print_stats(proj_tile["mesh"], layer_height_mm=0.20)
    assert stats["weight_g"] > 0

    print("   Slicer, 3MF, G-code & Instructions neutres (sans marque) OK")

    print("4) Test Liaison inter-tuiles par goujons cylindriques (style IKEA) sur 2×2 tuiles...")
    cfg_conn = MeshConfig(
        total_width_mm=300.0, total_height_mm=300.0,
        geo_width_m=bbox["geo_width_m"], geo_height_m=bbox["geo_height_m"],
        max_tile_w_mm=180.0, max_tile_h_mm=180.0,
        z_factor=1.2, base_thickness_mm=3.5,
        mode="projection", frame_width_mm=5.0, shell_thickness_mm=3.0,
        smoothing_sigma=1.0, lake_depth_mm=0.0,
        enable_connectors=True, connectors_per_edge=2,
        pin_diameter_mm=3.0, pin_length_mm=8.0, pin_tolerance_mm=0.20,
    )
    hf_conn = prepare_heightfield_mm(dem["elevation"], cfg_conn)
    tiles_conn = generate_all_tiles(hf_conn, cfg_conn)
    assert len(tiles_conn) == 4
    vols_before = [t["volume_cm3"] for t in tiles_conn]
    conn_info = apply_tile_connectors(tiles_conn, hf_conn, cfg_conn)
    assert conn_info["enabled"] and conn_info["total_pins"] == 8, f"Attendu 8 goujons, reçu {conn_info}"
    for t, vb in zip(tiles_conn, vols_before):
        assert t["is_watertight"], f"Tuile percée non étanche : {t['name']}"
        assert t.get("connector_holes", 0) == 4, f"Attendu 4 trous par tuile en 2×2, reçu {t.get('connector_holes')}"
        assert t["volume_cm3"] < vb, "Les trous cylindriques doivent bien retirer de la matière !"
    pins = conn_info["pins_meshes"]
    assert len(pins) == 2 and all(p["is_watertight"] for p in pins)
    md_conn = build_instructions_markdown(
        cfg_conn, hf_conn, tiles_conn, [], strata, bbox["wgs84"], bbox["lv95"], dem["source"], "Oeschinen", 0.20,
        connectors_info=conn_info,
    )
    assert "Goujons d'Assemblage" in md_conn
    z_conn = build_export_zip(tiles_conn, [], md_conn, export_format="stl", connector_pins=pins)
    with zipfile.ZipFile(io.BytesIO(z_conn), "r") as zf:
        znames = zf.namelist()
        assert "goujons/goujon_unitaire.stl" in znames
        assert "goujons/planche_08_goujons.stl" in znames
    print(f"   4 tuiles percées 100% watertight + {conn_info['total_pins']} goujons chanfreinés (ZIP OK)")

    print("\nTOUS LES TESTS FINAUX ONT REUSSI !")


if __name__ == "__main__":
    main()
