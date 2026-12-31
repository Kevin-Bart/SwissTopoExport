"""
app.py
======
Application Streamlit — Générateur de Cartes Topographiques 3D (Suisse)
Style éditorial néo-vintage suisse (presse financière, carnet d'architecte & planche topographique).
- Onglet 0 : Notice & Méthode
- Onglet I : Carte OpenStreetMap / Swisstopo (boussole N/S/O/E à gauche, panneau Configuration à droite)
- Onglet II : Modèle 3D & Strates de couleurs (pleine largeur)
- Onglet III : Export STL / OBJ & Archive ZIP (pleine largeur)
- Onglet IV : Slicer couche par couche, 3MF & G-code (pleine largeur)
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import folium
from folium.plugins import Draw
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from data_loader import (
    compute_bbox_from_center_and_size,
    compute_bbox_from_polygon_wgs84,
    compute_circle_polygon_wgs84,
    fetch_neighboring_communes,
    fetch_swiss_boundary_geojson,
    fetch_swiss_lakes_geojson,
    fetch_swissalti3d_dem,
    fetch_switzerland_geojson,
    lv95_to_wgs84,
    merge_geojson_geometries,
    parse_lakes_to_physical_mm,
    polygon_wgs84_to_physical_mm,
    search_swiss_boundaries,
)
from mesh_generator import (
    ColorStratum,
    MeshConfig,
    apply_tile_connectors,
    build_export_zip,
    build_instructions_markdown,
    build_solid_tile_mesh,
    build_strata_from_spec,
    compute_tiling_grid,
    generate_all_tiles,
    generate_lake_inserts,
    prepare_heightfield_mm,
    sanitize_filename,
)
from slicer import (
    estimate_print_stats,
    export_tile_3mf,
    generate_gcode_for_tile,
    generate_layer_toolpaths,
    get_stratum_for_z,
    slice_mesh_at_z,
)


# ---------------------------------------------------------------------------
# Configuration de page & CSS Éditorial Néo-Vintage Suisse
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SwissTopo 3D — Planche Topographique",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,400&family=JetBrains+Mono:wght@400;500;600&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,400;1,600&display=swap');

:root {
    --bg-paper: #F6F3EC;
    --bg-panel: #EFECE2;
    --ink: #161614;
    --muted: #6B6860;
    --rule: #D8D4C8;
    --sage: #2E7D5E;
    --brick: #B84A44;
    --ochre-soft: rgba(230, 213, 168, 0.38);
}

/* Fond global parchemin chaud — jamais blanc pur */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
    background-color: var(--bg-paper) !important;
    color: var(--ink) !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stHeader"] {
    background-color: var(--bg-paper) !important;
    border-bottom: 1px solid var(--rule);
}

.block-container {
    padding-top: 2.8rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 97% !important;
}

/* Géométrie stricte : border-radius 0px & zéro ombre portée partout */
*, *::before, *::after {
    border-radius: 0px !important;
    box-shadow: none !important;
}

/* Typographie éditoriale */
h1, h2, h3, .editorial-title {
    font-family: 'Playfair Display', Georgia, serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.015em !important;
    line-height: 1.15 !important;
}

/* En-tête journal / planche suisse */
.masthead {
    border-top: 3px solid var(--ink);
    border-bottom: 1px solid var(--ink);
    padding: 0.75rem 0 0.85rem 0;
    margin-bottom: 1.1rem;
    background-color: var(--bg-paper);
}
.masthead-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: var(--muted);
    margin-bottom: 0.30rem;
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0.35rem;
}
.masthead-headline {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.95rem;
    font-weight: 600;
    line-height: 1.12;
    color: var(--ink);
    margin: 0.25rem 0 0 0;
}
.masthead-headline em {
    font-style: italic;
    font-weight: 400;
}

/* Notes d'explication éditoriales en tête d'onglet */
.plate-intro {
    border-left: 3px solid var(--ink);
    border-top: 1px solid var(--rule);
    border-right: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    background-color: var(--bg-panel);
    padding: 0.65rem 0.95rem;
    margin-bottom: 0.95rem;
    font-size: 0.90rem;
    color: var(--ink);
}
.plate-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--muted);
    display: block;
    margin-bottom: 0.18rem;
}

/* Fond papier millimétré subtil pour planches & cartes de données */
.graph-paper {
    background-color: var(--bg-paper);
    background-image:
        linear-gradient(to right, rgba(216, 212, 200, 0.45) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(216, 212, 200, 0.45) 1px, transparent 1px);
    background-size: 20px 20px;
    border: 1px solid var(--ink);
    padding: 1.05rem 1.2rem;
    margin-bottom: 1.0rem;
}

/* Cartes éditoriales bento */
.bento-card {
    background-color: var(--bg-panel);
    border: 1px solid var(--ink);
    padding: 0.95rem 1.05rem;
    height: 100%;
}
.bento-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--sage);
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0.25rem;
    margin-bottom: 0.45rem;
}
.bento-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.18rem;
    font-weight: 600;
    margin-bottom: 0.4rem;
    color: var(--ink);
}
.bento-body {
    font-size: 0.87rem;
    line-height: 1.48;
    color: var(--ink);
}

/* Étiquettes de section monospace */
.sec-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--ink);
    border-bottom: 1px solid var(--ink);
    padding-bottom: 0.22rem;
    margin: 0.85rem 0 0.55rem 0;
}

/* Zone de légende anatomique hachurée */
.legend-strip {
    border: 1px solid var(--ink);
    background-color: var(--bg-panel);
    padding: 0.55rem 0.85rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.04em;
    color: var(--ink);
    margin-top: 0.55rem;
}
.swatch-inline {
    display: inline-block;
    width: 11px;
    height: 11px;
    border: 1px solid var(--ink);
    vertical-align: middle;
    margin-right: 4px;
}
.swatch-hatch {
    background: repeating-linear-gradient(
        -45deg,
        #E6D5A8,
        #E6D5A8 3px,
        #F6F3EC 3px,
        #F6F3EC 6px
    );
}

/* Onglets éditoriaux */
[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid var(--ink) !important;
    gap: 1.10rem !important;
}
[data-testid="stTabs"] button[role="tab"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.12em !important;
    color: var(--muted) !important;
    background-color: transparent !important;
    border: 1px solid transparent !important;
    border-bottom: 2px solid transparent !important;
    padding: 0.65rem 1.30rem !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--ink) !important;
    background-color: var(--bg-panel) !important;
    border-top: 1px solid var(--ink) !important;
    border-left: 1px solid var(--ink) !important;
    border-right: 1px solid var(--ink) !important;
    border-bottom: 2px solid var(--ink) !important;
    font-weight: 600 !important;
}

/* Boutons : Primaire encre noire / Secondaire transparent bordé 1px */
button[kind="primary"], [data-testid="baseButton-primary"], .stDownloadButton button[kind="primary"] {
    background-color: var(--ink) !important;
    color: var(--bg-paper) !important;
    border: 1px solid var(--ink) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.74rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.12em !important;
    padding: 0.55rem 0.9rem !important;
}
button[kind="primary"]:hover, [data-testid="baseButton-primary"]:hover {
    background-color: #2D2C28 !important;
    color: var(--bg-paper) !important;
}

button[kind="secondary"], [data-testid="baseButton-secondary"] {
    background-color: transparent !important;
    color: var(--ink) !important;
    border: 1px solid var(--ink) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.10em !important;
}
button[kind="secondary"]:hover, [data-testid="baseButton-secondary"]:hover {
    background-color: var(--ochre-soft) !important;
}

/* Conteneurs bordés & Expanders */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--ink) !important;
    background-color: var(--bg-panel) !important;
}
[data-testid="stExpander"] {
    border: 1px solid var(--rule) !important;
    background-color: var(--bg-paper) !important;
}
[data-testid="stExpander"] summary {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.74rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}

/* Métriques typographiques */
[data-testid="stMetric"] {
    border: 1px solid var(--rule) !important;
    background-color: var(--bg-paper) !important;
    padding: 0.55rem 0.75rem !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.11em !important;
    color: var(--muted) !important;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.22rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
}

/* Inputs & Labels */
label, .stRadio label, .stCheckbox label {
    font-size: 0.84rem !important;
    color: var(--ink) !important;
}
[data-baseweb="input"], [data-baseweb="select"] > div {
    background-color: var(--bg-paper) !important;
    border: 1px solid var(--ink) !important;
}
[data-testid="stAlert"] {
    background-color: var(--ochre-soft) !important;
    border: 1px solid var(--ink) !important;
    color: var(--ink) !important;
}

hr {
    border-color: var(--rule) !important;
}
</style>
"""

st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Données de référence : Sites suisses, Ratios, Échelles & Palette neutre
# ---------------------------------------------------------------------------
SWISS_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "Lac d'Oeschinen (Kandersteg)": (46.4989, 7.7294, 4.5),
    "Cervin / Matterhorn (Zermatt)": (45.9765, 7.6586, 8.0),
    "Eiger, Mönch & Jungfrau": (46.5670, 7.9950, 9.0),
    "Glacier d'Aletsch (Valais)": (46.4400, 8.0550, 12.0),
    "Vallée de Lauterbrunnen": (46.5850, 7.9080, 6.0),
    "Lac de Brienz & Giessbach": (46.7290, 7.9700, 10.0),
    "Lac de Thoune & Niesen": (46.6650, 7.7000, 12.0),
    "Pilatus & Lac des Quatre-Cantons": (46.9790, 8.2600, 8.0),
    "Rigi & Lac de Zoug": (47.0567, 8.4853, 9.0),
    "Mythen (Schwyz)": (47.0298, 8.6890, 5.0),
    "Säntis / Alpstein (Appenzell)": (47.2494, 9.3432, 8.0),
    "Lac de Klöntal (Glaris)": (47.0265, 8.9790, 6.0),
    "Piz Bernina & Morteratsch": (46.3823, 9.9080, 10.0),
    "Lac de Sils (Engadine)": (46.4250, 9.7400, 9.0),
    "Lac de Cauma & Gorges du Rhin (Flims)": (46.8180, 9.2950, 6.0),
    "Creux du Van (Neuchâtel)": (46.9367, 6.7283, 4.0),
    "Le Moléson & Gruyères": (46.5489, 7.0172, 6.0),
    "Lavaux & Lac Léman (Montreux)": (46.4650, 6.8400, 10.0),
    "Vallée de la Verzasca (Tessin)": (46.2600, 8.8350, 8.0),
    "Lac d'Émosson (Trient)": (46.0660, 6.9250, 6.0),
}

# Ordre exact demandé : carré, portrait, paysage, photo, pano, perso
RATIO_PRESETS: Dict[str, Optional[float]] = {
    "1:1 (Carré)": 1.0,
    "3:4 (Portrait)": 3.0 / 4.0,
    "4:3 (Paysage)": 4.0 / 3.0,
    "3:2 (Photo)": 3.0 / 2.0,
    "16:9 (Panoramique)": 16.0 / 9.0,
    "Personnalisé": None,
}

SCALE_PRESETS: Dict[str, Optional[int]] = {
    "1 : 5 000": 5000,
    "1 : 10 000": 10000,
    "1 : 25 000": 25000,
    "1 : 50 000": 50000,
    "1 : 100 000": 100000,
    "Échelle libre": None,
}

# Palette sourde / mate (mêmes teintes exactes, sans référence de marque)
TOPO_COLORS: Dict[str, str] = {
    "Blanc Neige": "#F4F4F0",
    "Gris Alpin": "#8E9089",
    "Noir Encre": "#1E1E1E",
    "Bleu Lac": "#4DA8DA",
    "Vert Alpage": "#5DBB63",
    "Vert Sapin": "#2B5B3F",
    "Beige Calcaire": "#E6D3B3",
    "Sable Moraine": "#C9A978",
    "Terre / Chocolat": "#6B442A",
    "Personnalisé...": "#808080",
}

TOPO_PALETTES: Dict[str, List[str]] = {
    "Alpes Classique (4 teintes)": ["Vert Sapin", "Sable Moraine", "Gris Alpin", "Blanc Neige"],
    "Alpes Détaillé (5 teintes)": ["Vert Sapin", "Vert Alpage", "Beige Calcaire", "Gris Alpin", "Blanc Neige"],
    "Terre & Sommets (4 teintes)": ["Terre / Chocolat", "Beige Calcaire", "Gris Alpin", "Blanc Neige"],
    "Minimaliste (3 teintes)": ["Vert Sapin", "Gris Alpin", "Blanc Neige"],
    "Monochrome Blanc (1 teinte)": ["Blanc Neige"],
    "Monochrome Encre (1 teinte)": ["Noir Encre"],
}

LAKE_HEX = "#4DA8DA"


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "center_lat": 46.4989,
        "center_lon": 7.7294,
        "geo_width_km": 4.0,
        "map_zoom": 13,
        "project_slug": "oeschinen",
        "selection_mode": "rect",  # "rect" | "circle" | "boundary" | "freehand"
        "boundary_results": [],
        "selected_boundaries": [],
        "available_neighbors": [],
        "active_polygon_wgs84": None,
        "active_polygon_label": "",
        "clip_to_polygon": True,
        "dem_result": None,
        "lakes_geojson": None,
        "hf": None,
        "tiles": None,
        "inserts": None,
        "connectors_info": None,
        "mesh_cfg": None,
        "bbox_info": None,
        "solid_ref_volume_cm3": None,
        "slicer_layer_height": 0.20,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Carte Interactive Folium (Emprise, Grille, Lacs, Dessin libre)
# ---------------------------------------------------------------------------
def build_selection_map(
    bbox_info: Dict[str, Any],
    grid: Dict[str, Any],
    zoom: int,
    lakes_geojson: Optional[Dict[str, Any]] = None,
    active_polygon_wgs84: Optional[Dict[str, Any]] = None,
    enable_draw_tool: bool = False,
) -> folium.Map:
    clat, clon = bbox_info["center_wgs84"]
    m = folium.Map(location=[clat, clon], zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)

    folium.TileLayer(
        tiles="https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-farbe/default/current/3857/{z}/{x}/{y}.jpeg",
        attr="© swisstopo",
        name="Swisstopo (Carte Nationale)",
        overlay=False,
        control=True,
    ).add_to(m)

    if enable_draw_tool:
        Draw(
            export=False,
            position="topleft",
            draw_options={
                "polyline": False,
                "circle": False,
                "marker": False,
                "circlemarker": False,
                "rectangle": True,
                "polygon": {"allowIntersection": False, "shapeOptions": {"color": "#161614", "weight": 2.5}},
            },
            edit_options={"edit": False, "remove": True},
        ).add_to(m)

    if lakes_geojson and lakes_geojson.get("features"):
        folium.GeoJson(
            lakes_geojson,
            name="Lacs (Swisstopo/BAFU)",
            style_function=lambda _: {
                "fillColor": LAKE_HEX,
                "color": "#161614",
                "weight": 1.2,
                "fillOpacity": 0.45,
            },
        ).add_to(m)

    if active_polygon_wgs84:
        folium.GeoJson(
            {"type": "Feature", "properties": {}, "geometry": active_polygon_wgs84},
            name="Contour actif",
            style_function=lambda _: {
                "fillColor": "#E6D5A8",
                "color": "#161614",
                "weight": 2.5,
                "fillOpacity": 0.30,
            },
        ).add_to(m)

    corners = bbox_info["corners_wgs84"]
    folium.Polygon(
        locations=corners + [corners[0]],
        color="#161614",
        weight=2.2,
        fill=not bool(active_polygon_wgs84),
        fill_color="#E6D5A8",
        fill_opacity=0.18,
        tooltip=f"Emprise : {bbox_info['geo_width_m']/1000:.2f} km × {bbox_info['geo_height_m']/1000:.2f} km",
    ).add_to(m)

    e_min, n_min, e_max, n_max = bbox_info["lv95"]
    x_edges_mm = grid["x_edges_mm"]
    y_edges_mm = grid["y_edges_mm"]
    total_w_mm = max(x_edges_mm[-1], 1e-6)
    total_h_mm = max(y_edges_mm[-1], 1e-6)
    n_rows = grid["n_rows"]
    active_set = set(grid["active_cells"])

    grid_group = folium.FeatureGroup(name=f"Tuiles actives ({grid['total_tiles']})")
    for (r_south, c_west) in active_set:
        r_label = n_rows - r_south
        c_label = c_west + 1
        te0 = e_min + (x_edges_mm[c_west] / total_w_mm) * (e_max - e_min)
        te1 = e_min + (x_edges_mm[c_west + 1] / total_w_mm) * (e_max - e_min)
        tn0 = n_min + (y_edges_mm[r_south] / total_h_mm) * (n_max - n_min)
        tn1 = n_min + (y_edges_mm[r_south + 1] / total_h_mm) * (n_max - n_min)

        c_sw = lv95_to_wgs84(te0, tn0)
        c_se = lv95_to_wgs84(te1, tn0)
        c_ne = lv95_to_wgs84(te1, tn1)
        c_nw = lv95_to_wgs84(te0, tn1)

        tile_poly = [
            (c_sw[1], c_sw[0]),
            (c_se[1], c_se[0]),
            (c_ne[1], c_ne[0]),
            (c_nw[1], c_nw[0]),
            (c_sw[1], c_sw[0]),
        ]
        folium.PolyLine(locations=tile_poly, color="#B84A44", weight=1.7, dash_array="5, 4").add_to(grid_group)

        if len(active_set) <= 30:
            t_lon, t_lat = lv95_to_wgs84(0.5 * (te0 + te1), 0.5 * (tn0 + tn1))
            folium.Marker(
                location=[t_lat, t_lon],
                icon=folium.DivIcon(
                    html=(
                        '<div style="font-family:JetBrains Mono,monospace;font-size:10px;font-weight:600;'
                        'color:#161614;background:#F6F3EC;padding:1px 4px;'
                        'border:1px solid #161614;white-space:nowrap;'
                        'transform:translate(-50%,-50%);">'
                        f"R{r_label:02d}·C{c_label:02d}</div>"
                    )
                ),
            ).add_to(grid_group)

    grid_group.add_to(m)

    folium.CircleMarker(
        location=[clat, clon],
        radius=4.5,
        color="#161614",
        fill=True,
        fill_color="#B84A44",
        fill_opacity=1.0,
        tooltip=f"Centre : {clat:.5f}, {clon:.5f}",
    ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ---------------------------------------------------------------------------
# Visualiseurs Plotly (Esthétique planche d'étude parchemin & encre)
# ---------------------------------------------------------------------------
def build_plotly_3d_figure(
    meshes_with_offsets: List[Tuple[str, Any, Tuple[float, float]]],
    strata: List[ColorStratum],
    lake_inserts_with_offsets: Optional[List[Tuple[str, Any, Tuple[float, float, float]]]] = None,
) -> go.Figure:
    fig = go.Figure()

    for label, mesh, (ox, oy) in meshes_with_offsets:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)

        if len(strata) == 1:
            face_colors = [strata[0].hex_color] * len(faces)
        elif len(strata) > 1:
            tri_z = verts[faces][:, :, 2].mean(axis=1)
            cuts = np.array([s.z_end_mm for s in strata[:-1]], dtype=np.float64)
            idx = np.clip(np.searchsorted(cuts, tri_z, side="right"), 0, len(strata) - 1)
            palette = np.array([s.hex_color for s in strata], dtype=object)
            face_colors = palette[idx].tolist()
        else:
            face_colors = ["#8E9089"] * len(faces)

        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0] + ox,
                y=verts[:, 1] + oy,
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                facecolor=face_colors,
                flatshading=True,
                lighting=dict(ambient=0.48, diffuse=0.72, specular=0.10, roughness=0.78),
                lightposition=dict(x=120, y=200, z=320),
                name=label,
                hoverinfo="x+y+z+name",
            )
        )

    if lake_inserts_with_offsets:
        for l_label, l_mesh, (lx, ly, lz) in lake_inserts_with_offsets:
            lv = np.asarray(l_mesh.vertices, dtype=np.float64)
            lf = np.asarray(l_mesh.faces, dtype=np.int64)
            fig.add_trace(
                go.Mesh3d(
                    x=lv[:, 0] + lx,
                    y=lv[:, 1] + ly,
                    z=lv[:, 2] + lz + 0.05,
                    i=lf[:, 0],
                    j=lf[:, 1],
                    k=lf[:, 2],
                    color=LAKE_HEX,
                    flatshading=True,
                    lighting=dict(ambient=0.55, diffuse=0.70, specular=0.25, roughness=0.40),
                    name=f"Lac : {l_label}",
                    hoverinfo="x+y+z+name",
                )
            )

    axis_style = dict(
        backgroundcolor="#EFECE2",
        gridcolor="#D8D4C8",
        zerolinecolor="#161614",
        showbackground=True,
        tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6B6860"),
        title_font=dict(family="JetBrains Mono, monospace", size=11, color="#161614"),
    )
    fig.update_layout(
        paper_bgcolor="#F6F3EC",
        scene=dict(
            xaxis=dict(title="X (MM) — OUEST → EST", **axis_style),
            yaxis=dict(title="Y (MM) — SUD → NORD", **axis_style),
            zaxis=dict(title="Z (MM) — ÉLÉVATION", **axis_style),
            aspectmode="data",
            bgcolor="#F6F3EC",
            camera=dict(eye=dict(x=1.45, y=-1.45, z=1.15)),
        ),
        margin=dict(l=0, r=0, t=8, b=0),
        height=640,
        showlegend=False,
    )
    return fig


def build_plotly_layer_2d_figure(
    slice_data: Dict[str, Any],
    toolpaths: Optional[Dict[str, Any]],
    stratum: ColorStratum,
    tile_w_mm: float,
    tile_h_mm: float,
    show_toolpaths: bool = True,
) -> go.Figure:
    """Planche 2D de la couche tranchée sur fond papier millimétré parchemin."""
    fig = go.Figure()

    fig.add_shape(
        type="rect",
        x0=0,
        y0=0,
        x1=tile_w_mm,
        y1=tile_h_mm,
        line=dict(color="#161614", width=1.4),
        fillcolor="#F6F3EC",
        layer="below",
    )

    polys = slice_data.get("polygons") or []
    fill_color = stratum.hex_color if stratum.hex_color.lower() != "#f4f4f0" else "#DDD8C8"

    for p in polys:
        ext_x, ext_y = p.exterior.xy
        fig.add_trace(
            go.Scatter(
                x=list(ext_x),
                y=list(ext_y),
                mode="lines",
                fill="toself",
                fillcolor=fill_color,
                opacity=0.42 if show_toolpaths else 0.85,
                line=dict(color="#161614", width=1.4),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        for hole in p.interiors:
            hx, hy = hole.xy
            fig.add_trace(
                go.Scatter(
                    x=list(hx),
                    y=list(hy),
                    mode="lines",
                    fill="toself",
                    fillcolor="#F6F3EC",
                    line=dict(color="#6B6860", width=1.1, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    if show_toolpaths and toolpaths:
        inf_x: List[Optional[float]] = []
        inf_y: List[Optional[float]] = []
        for seg in toolpaths.get("infill", []):
            for pt in seg:
                inf_x.append(pt[0])
                inf_y.append(pt[1])
            inf_x.append(None)
            inf_y.append(None)
        if inf_x:
            fig.add_trace(
                go.Scatter(
                    x=inf_x,
                    y=inf_y,
                    mode="lines",
                    line=dict(color="#B84A44", width=0.95),
                    name="REMPLISSAGE (INFILL)",
                    hoverinfo="skip",
                )
            )

        per_x: List[Optional[float]] = []
        per_y: List[Optional[float]] = []
        for ring in toolpaths.get("perimeters", []):
            for pt in ring:
                per_x.append(pt[0])
                per_y.append(pt[1])
            per_x.append(None)
            per_y.append(None)
        if per_x:
            fig.add_trace(
                go.Scatter(
                    x=per_x,
                    y=per_y,
                    mode="lines",
                    line=dict(color="#161614", width=1.5),
                    name="PAROIS (PÉRIMÈTRES)",
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        paper_bgcolor="#F6F3EC",
        plot_bgcolor="#F6F3EC",
        xaxis=dict(
            title="X (MM)",
            range=[-5, tile_w_mm + 5],
            constrain="domain",
            gridcolor="#D8D4C8",
            dtick=max(10, round(tile_w_mm / 10, -1)),
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6B6860"),
            title_font=dict(family="JetBrains Mono, monospace", size=11, color="#161614"),
        ),
        yaxis=dict(
            title="Y (MM)",
            range=[-5, tile_h_mm + 5],
            scaleanchor="x",
            scaleratio=1,
            gridcolor="#D8D4C8",
            dtick=max(10, round(tile_h_mm / 10, -1)),
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6B6860"),
            title_font=dict(family="JetBrains Mono, monospace", size=11, color="#161614"),
        ),
        margin=dict(l=12, r=12, t=28, b=12),
        height=560,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(family="JetBrains Mono, monospace", size=10, color="#161614"),
        ),
    )
    return fig


def build_plotly_3d_cutaway(
    mesh: Any,
    strata: List[ColorStratum],
    z_cut_mm: float,
) -> go.Figure:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tri_z_min = verts[faces][:, :, 2].min(axis=1)
    faces_k = faces[tri_z_min <= (z_cut_mm + 0.05)]
    if len(faces_k) == 0:
        return go.Figure()

    verts_clamped = verts.copy()
    verts_clamped[:, 2] = np.minimum(verts_clamped[:, 2], z_cut_mm)
    tri_z = verts_clamped[faces_k][:, :, 2].mean(axis=1)

    if len(strata) == 1:
        face_colors = [strata[0].hex_color] * len(faces_k)
    elif len(strata) > 1:
        cuts = np.array([s.z_end_mm for s in strata[:-1]], dtype=np.float64)
        idx = np.clip(np.searchsorted(cuts, tri_z, side="right"), 0, len(strata) - 1)
        palette = np.array([s.hex_color for s in strata], dtype=object)
        face_colors = palette[idx].tolist()
    else:
        face_colors = ["#8E9089"] * len(faces_k)

    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=verts_clamped[:, 0],
                y=verts_clamped[:, 1],
                z=verts_clamped[:, 2],
                i=faces_k[:, 0],
                j=faces_k[:, 1],
                k=faces_k[:, 2],
                facecolor=face_colors,
                flatshading=True,
                lighting=dict(ambient=0.50, diffuse=0.70, specular=0.10, roughness=0.78),
                lightposition=dict(x=120, y=200, z=320),
            )
        ]
    )
    z_max_total = float(verts[:, 2].max())
    axis_style = dict(
        backgroundcolor="#EFECE2",
        gridcolor="#D8D4C8",
        showbackground=True,
        tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6B6860"),
        title_font=dict(family="JetBrains Mono, monospace", size=10, color="#161614"),
    )
    fig.update_layout(
        paper_bgcolor="#F6F3EC",
        scene=dict(
            xaxis=dict(title="X (MM)", **axis_style),
            yaxis=dict(title="Y (MM)", **axis_style),
            zaxis=dict(title="Z (MM)", range=[0, max(z_max_total, 1.0)], **axis_style),
            aspectmode="data",
            bgcolor="#F6F3EC",
            camera=dict(eye=dict(x=1.45, y=-1.45, z=1.15)),
        ),
        margin=dict(l=0, r=0, t=8, b=0),
        height=560,
    )
    return fig


def _update_merged_boundaries() -> None:
    sel = st.session_state.get("selected_boundaries") or []
    if not sel:
        st.session_state["active_polygon_wgs84"] = None
        st.session_state["active_polygon_label"] = ""
        return
    merged_geom = merge_geojson_geometries([b["geometry"] for b in sel])
    poly_bbox = compute_bbox_from_polygon_wgs84(merged_geom, padding_ratio=0.04)
    st.session_state["active_polygon_wgs84"] = merged_geom
    names = [b["name"] for b in sel]
    st.session_state["active_polygon_label"] = ", ".join(names[:3]) + (f" (+{len(names)-3})" if len(names) > 3 else "")
    st.session_state["center_lat"] = poly_bbox["center_wgs84"][0]
    st.session_state["center_lon"] = poly_bbox["center_wgs84"][1]
    st.session_state["geo_width_km"] = round(poly_bbox["geo_width_m"] / 1000.0, 2)
    span_km = max(poly_bbox["geo_width_m"], poly_bbox["geo_height_m"]) / 1000.0
    if span_km > 150:
        st.session_state["map_zoom"] = 7
    elif span_km > 45:
        st.session_state["map_zoom"] = 9
    elif span_km > 14:
        st.session_state["map_zoom"] = 11
    else:
        st.session_state["map_zoom"] = 12
    st.session_state["project_slug"] = sanitize_filename(names[0].lower(), "territoire")


# ---------------------------------------------------------------------------
# Interface Principale
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()

    # En-tête éditorial suisse
    st.markdown(
        """
        <div class="masthead">
            <div class="masthead-kicker">
                <span>CONFÉDÉRATION SUISSE · MNT SWISSALTI3D &amp; BAFU</span>
                <span>PLANCHE D'ÉTUDE CARTOGRAPHIQUE · IMPRESSION 3D MULTI-TUILES</span>
            </div>
            <div class="masthead-headline">
                Atelier de Cartes <em>Topographiques</em> 3D
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_guide, tab_map, tab_3d, tab_export, tab_slicer = st.tabs(
        [
            "0 · Notice & Méthode",
            "I · Carte & Configuration",
            "II · Modèle 3D & Strates",
            "III · Export STL / OBJ & ZIP",
            "IV · Slicer — Couches, 3MF & G-code",
        ]
    )

    # =======================================================================
    # ONGLET 0 : NOTICE & MÉTHODE (FRONTISPICE ÉDITORIAL)
    # =======================================================================
    with tab_guide:
        st.markdown(
            """
            <div class="graph-paper">
                <span class="plate-tag">PLANCHE 00 — PRÉSENTATION DU PROTOCOLE</span>
                <h2 style="margin-top:0.2rem;margin-bottom:0.5rem;">De la donnée altimétrique <em>Swisstopo</em> à la maquette imprimée</h2>
                <p style="font-size:0.95rem;line-height:1.55;max-width:920px;margin-bottom:0;">
                    Cet atelier assemble les modèles numériques de terrain officiels <strong>swissALTI3D</strong> (résolution 2&nbsp;m ou 0,5&nbsp;m)
                    et les contours hydrographiques <strong>BAFU</strong> pour produire des maillages 3D strictement étanches (<em>watertight</em>),
                    découpés en tuiles prêtes pour le plateau d'impression, avec inserts de lacs séparés et strates de changement de couleur.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        g1, g2, g3, g4 = st.columns(4, gap="medium")
        with g1:
            st.markdown(
                """
                <div class="bento-card">
                    <div class="bento-num">ÉTAPE 01 · ONGLET I</div>
                    <div class="bento-title">Sélection &amp; <em>Emprise</em></div>
                    <div class="bento-body">
                        Choisissez un cadre (carré, portrait, paysage…), un <strong>cercle</strong>, une ou plusieurs
                        <strong>communes suisses</strong>, un canton, la <strong>Suisse entière</strong> ou un <strong>dessin libre</strong>.
                        Fixez soit la largeur terrain (km), soit l'<strong>échelle exacte</strong> (1:5&nbsp;000, 1:10&nbsp;000…).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="bento-card">
                    <div class="bento-num">ÉTAPE 02 · ONGLET I</div>
                    <div class="bento-title">Relief &amp; <em>Structure</em></div>
                    <div class="bento-body">
                        Réglez l'exagération verticale (défaut ×1,2), le lissage gaussien (σ=1,0), la densité (2&nbsp;pts/mm)
                        et les lacs (empreinte creusée + insert séparé). Trois modes structurels :
                        <strong>Plein</strong>, <strong>Projection</strong> (plateau minimal, sans supports) ou <strong>Coque Évidée</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                """
                <div class="bento-card">
                    <div class="bento-num">ÉTAPE 03 · ONGLET II</div>
                    <div class="bento-title">Strates &amp; <em>Aperçu 3D</em></div>
                    <div class="bento-body">
                        Définissez de 1 à 6 couleurs par <strong>altitude (m)</strong>, <strong>pourcentage (%)</strong> ou
                        <strong>millimètres</strong>. Comparez immédiatement la <strong>couche finale</strong> avec votre slicer
                        selon la hauteur de couche (0,28 à 0,08&nbsp;mm) et prévisualisez les lacs en bleu.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g4:
            st.markdown(
                """
                <div class="bento-card">
                    <div class="bento-num">ÉTAPE 04 · ONGLETS III &amp; IV</div>
                    <div class="bento-title">Export &amp; <em>Slicer</em></div>
                    <div class="bento-body">
                        Téléchargez l'archive <strong>ZIP</strong> nommée sur mesure (tuiles STL/OBJ, inserts de lacs et
                        <code>instructions_couleurs.md</code>), ou inspectez chaque <strong>couche 2D</strong> dans le Slicer
                        intégré avec export direct <strong>.3mf</strong> et <strong>.gcode</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sec-label">COMPARATIF DES MODES STRUCTURELS</div>', unsafe_allow_html=True)
        st.dataframe(
            [
                {
                    "Mode": "Plein (Solide)",
                    "Surface sur le plateau": "100 %",
                    "Supports requis": "Aucun",
                    "Usage recommandé": "Petites pièces ou robustesse maximale.",
                },
                {
                    "Mode": "Projection (Plateau minimal)",
                    "Surface sur le plateau": "Minimale (~10 – 35 %)",
                    "Supports requis": "Aucun (voûtes auto-porteuses)",
                    "Usage recommandé": "Compromis optimal : premières couches rapides, économie de matière, zéro support.",
                },
                {
                    "Mode": "Coque Évidée (Shell)",
                    "Surface sur le plateau": "Pourtour plat uniquement",
                    "Supports requis": "Oui sous grandes vallées hautes",
                    "Usage recommandé": "Économie maximale de filament sur grands reliefs à forte dénivellation.",
                },
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            """
            <div class="legend-strip" style="margin-top:1.1rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <span><strong>COLOPHON · CONCEPTION &amp; DÉVELOPPEMENT :</strong> KEVIN BART</span>
                <span>
                    <a href="https://www.linkedin.com/in/kevin-bart-60814b146/" target="_blank"
                       style="color:#161614;text-decoration:none;border-bottom:1px solid #161614;font-weight:600;letter-spacing:0.10em;">
                        KEVIN BART · LINKEDIN ↗
                    </a>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =======================================================================
    # ONGLET I : CARTE (BOUSSOLE À GAUCHE) + CONFIGURATION (À DROITE UNIQUEMENT ICI)
    # =======================================================================
    with tab_map:
        st.markdown(
            """
            <div class="plate-intro">
                <span class="plate-tag">PLANCHE I · SÉLECTION GÉOGRAPHIQUE &amp; PARAMÉTRAGE</span>
                Déplacez l'emprise en cliquant sur la carte ou à l'aide de la boussole à gauche, ajustez vos paramètres
                dans le panneau de droite, puis lancez la génération des maillages 3D.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_map_zone, col_config = st.columns([2.55, 1.35], gap="medium")

        # --- PANNEAU CONFIGURATION (DROITE, MENUS DÉPLIANTS UNIQUEMENT DANS ONGLET I) ---
        with col_config:
            with st.container(border=True):
                st.markdown('<div class="sec-label" style="margin-top:0;margin-bottom:0.6rem;">PARAMÈTRES DE LA PLANCHE</div>', unsafe_allow_html=True)

                # --- 01. ZONE GÉOGRAPHIQUE ---
                with st.expander("01 · ZONE GÉOGRAPHIQUE", expanded=True):
                    mode_labels = [
                        "Cadre rectangulaire",
                        "Forme ronde (Cercle)",
                        "Commune / Canton / Suisse",
                        "Dessin libre (polygone)",
                    ]
                    mode_keys = ["rect", "circle", "boundary", "freehand"]
                    sel_mode_label = st.radio(
                        "Mode de sélection",
                        mode_labels,
                        index=mode_keys.index(st.session_state["selection_mode"]),
                        label_visibility="collapsed",
                    )
                    new_mode = mode_keys[mode_labels.index(sel_mode_label)]
                    if new_mode != st.session_state["selection_mode"]:
                        st.session_state["selection_mode"] = new_mode
                        if new_mode in ("rect", "circle"):
                            st.session_state["active_polygon_wgs84"] = None
                            st.session_state["active_polygon_label"] = ""
                            st.session_state["selected_boundaries"] = []
                            st.session_state["available_neighbors"] = []

                    st.markdown('<div class="sec-label" style="margin-top:0.5rem;">SITES REMARQUABLES (20)</div>', unsafe_allow_html=True)
                    preset_name = st.selectbox("Aller à un site suisse :", list(SWISS_PRESETS.keys()), label_visibility="collapsed")
                    if st.button("Centrer sur ce site", use_container_width=True):
                        plat, plon, pwidth = SWISS_PRESETS[preset_name]
                        st.session_state["center_lat"] = plat
                        st.session_state["center_lon"] = plon
                        st.session_state["geo_width_km"] = pwidth
                        st.session_state["map_zoom"] = 13 if pwidth <= 6 else 12
                        st.session_state["project_slug"] = sanitize_filename(preset_name.split("(")[0].lower(), "swisstopo")
                        if st.session_state["selection_mode"] not in ("rect", "circle"):
                            st.session_state["selection_mode"] = "rect"
                        st.session_state["active_polygon_wgs84"] = None
                        st.session_state["active_polygon_label"] = ""
                        st.session_state["selected_boundaries"] = []
                        st.rerun()

                    if st.session_state["selection_mode"] == "boundary":
                        st.divider()
                        if st.button("Sélectionner la Suisse entière (CH)", use_container_width=True):
                            try:
                                feat_ch = fetch_switzerland_geojson()
                                st.session_state["selected_boundaries"] = [
                                    {"name": "Suisse", "geometry": feat_ch["geometry"], "kind": "Pays"}
                                ]
                                st.session_state["available_neighbors"] = []
                                _update_merged_boundaries()
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Erreur chargement Suisse : {exc}")

                        q = st.text_input("Commune ou canton suisse", placeholder="ex : Lausanne, Zermatt, Valais…")
                        if st.button("Rechercher sur Swisstopo", use_container_width=True) and q.strip():
                            try:
                                st.session_state["boundary_results"] = search_swiss_boundaries(q)
                                if not st.session_state["boundary_results"]:
                                    st.warning("Aucune commune ou canton trouvé.")
                            except Exception as exc:
                                st.error(f"Erreur recherche : {exc}")

                        if st.session_state["boundary_results"]:
                            labels = [r["label"] for r in st.session_state["boundary_results"]]
                            chosen_idx = st.selectbox("Résultats officiels", range(len(labels)), format_func=lambda i: labels[i])
                            if st.button("Charger ce territoire", type="primary", use_container_width=True):
                                chosen = st.session_state["boundary_results"][chosen_idx]
                                try:
                                    feat = fetch_swiss_boundary_geojson(chosen["origin"], chosen["feature_id"])
                                    st.session_state["selected_boundaries"] = [
                                        {"name": chosen["name"], "geometry": feat["geometry"], "kind": chosen["kind"]}
                                    ]
                                    st.session_state["available_neighbors"] = []
                                    _update_merged_boundaries()
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Erreur chargement : {exc}")

                        if st.session_state["selected_boundaries"] and st.session_state["selected_boundaries"][0]["kind"] == "Commune":
                            st.info(f"Territoire actif : **{st.session_state['active_polygon_label']}**")
                            if st.button("Chercher les communes voisines", use_container_width=True):
                                try:
                                    cur_names = [b["name"] for b in st.session_state["selected_boundaries"]]
                                    nbs = fetch_neighboring_communes(
                                        st.session_state["active_polygon_wgs84"], exclude_names=cur_names
                                    )
                                    st.session_state["available_neighbors"] = nbs
                                    if not nbs:
                                        st.info("Aucune autre commune limitrophe trouvée.")
                                except Exception as exc:
                                    st.error(f"Erreur communes voisines : {exc}")

                            if st.session_state["available_neighbors"]:
                                nb_map = {n["name"]: n for n in st.session_state["available_neighbors"]}
                                picked_nbs = st.multiselect("Ajouter des communes autour :", options=list(nb_map.keys()))
                                if picked_nbs and st.button("Fusionner ces communes", type="primary", use_container_width=True):
                                    for nm in picked_nbs:
                                        st.session_state["selected_boundaries"].append(
                                            {"name": nm, "geometry": nb_map[nm]["geometry"], "kind": "Commune"}
                                        )
                                    st.session_state["available_neighbors"] = []
                                    _update_merged_boundaries()
                                    st.rerun()
                        elif st.session_state["active_polygon_wgs84"]:
                            st.info(f"Territoire actif : **{st.session_state['active_polygon_label']}**")

                        if st.session_state["active_polygon_wgs84"]:
                            st.session_state["clip_to_polygon"] = st.checkbox(
                                "Découper la maquette à la forme exacte",
                                value=st.session_state["clip_to_polygon"],
                            )

                    elif st.session_state["selection_mode"] == "freehand":
                        st.info("Utilisez l'outil Polygone ou Rectangle (en haut à gauche de la carte) pour tracer votre emprise.")
                        if st.session_state["active_polygon_wgs84"]:
                            st.session_state["clip_to_polygon"] = st.checkbox(
                                "Découper la maquette à la forme dessinée",
                                value=st.session_state["clip_to_polygon"],
                            )
                            if st.button("Effacer la forme dessinée", use_container_width=True):
                                st.session_state["active_polygon_wgs84"] = None
                                st.session_state["active_polygon_label"] = ""
                                st.rerun()

                # --- 02. DIMENSIONS, ÉCHELLE & TUILES ---
                with st.expander("02 · DIMENSIONS, ÉCHELLE & TUILES", expanded=False):
                    unlock_large_dims = st.checkbox(
                        "Débloquer grands formats (> 120 cm / tuiles > 40 cm)",
                        value=False,
                        help="⚠️ Seulement en local / hors-ligne (risque de dépassement mémoire en ligne).",
                    )
                    if unlock_large_dims:
                        st.caption("⚠️ Mode grands formats : **seulement en local / hors-ligne** (jusqu'à 300 cm, tuiles 50 cm).")

                    max_total_cm = 300.0 if unlock_large_dims else 120.0
                    max_tile_cm = 50.0 if unlock_large_dims else 40.0

                    sel_mode = st.session_state["selection_mode"]
                    if sel_mode == "circle":
                        width_cm = st.number_input("Diamètre final (cm)", min_value=5.0, max_value=max_total_cm, value=30.0, step=2.0)
                        height_cm = width_cm

                        sizing_mode = st.radio(
                            "Dimensionnement terrain",
                            ["Diamètre (km)", "Échelle (1 : N)"],
                            horizontal=True,
                            key="circle_sizing_mode",
                        )
                        if sizing_mode == "Échelle (1 : N)":
                            sc_lbl = st.selectbox("Échelle cartographique", list(SCALE_PRESETS.keys()), index=1, key="circle_scale_preset")
                            preset_sc = SCALE_PRESETS[sc_lbl]
                            if preset_sc is None:
                                scale_val = int(st.number_input("Dénominateur d'échelle (1 : N)", 1000, 500000, 10000, 1000, key="circle_scale_free"))
                            else:
                                scale_val = preset_sc
                            geo_width_km = round((width_cm / 100.0) * scale_val / 1000.0, 3)
                            st.caption(f"Diamètre terrain calculé : **{geo_width_km:.2f} km**")
                        else:
                            geo_width_km = st.slider(
                                "Diamètre géographique (km)",
                                min_value=0.5,
                                max_value=60.0,
                                value=float(min(max(st.session_state["geo_width_km"], 0.5), 60.0)),
                                step=0.5,
                            )
                        st.session_state["geo_width_km"] = geo_width_km

                        c_lat, c_lon = st.columns(2)
                        with c_lat:
                            center_lat = st.number_input(
                                "Latitude", min_value=45.5, max_value=48.0, value=float(st.session_state["center_lat"]), format="%.5f", step=0.005
                            )
                        with c_lon:
                            center_lon = st.number_input(
                                "Longitude", min_value=5.8, max_value=10.7, value=float(st.session_state["center_lon"]), format="%.5f", step=0.005
                            )
                        st.session_state["center_lat"] = center_lat
                        st.session_state["center_lon"] = center_lon

                        circle_geom = compute_circle_polygon_wgs84(center_lat, center_lon, geo_width_km * 1000.0, resolution=32)
                        st.session_state["active_polygon_wgs84"] = circle_geom
                        st.session_state["active_polygon_label"] = f"Cercle Ø {geo_width_km:g} km"
                        st.session_state["clip_to_polygon"] = True
                        bbox_info = compute_bbox_from_center_and_size(center_lat, center_lon, geo_width_km * 1000.0, 1.0)
                        has_active_poly = True

                    elif st.session_state["active_polygon_wgs84"] is not None:
                        poly_bbox = compute_bbox_from_polygon_wgs84(st.session_state["active_polygon_wgs84"], padding_ratio=0.03)
                        poly_aspect = poly_bbox["geo_width_m"] / max(poly_bbox["geo_height_m"], 1.0)
                        width_cm = st.number_input("Largeur totale (cm)", min_value=5.0, max_value=max_total_cm, value=40.0, step=5.0)
                        height_cm = round(width_cm / poly_aspect, 2)
                        st.caption(f"Hauteur proportionnelle : **{height_cm:.1f} cm**")
                        bbox_info = poly_bbox
                        has_active_poly = True

                    else:
                        ratio_label = st.selectbox("Ratio de la carte", list(RATIO_PRESETS.keys()), index=0)
                        fixed_ratio = RATIO_PRESETS[ratio_label]

                        col_w, col_h = st.columns(2)
                        with col_w:
                            width_cm = st.number_input("Largeur (cm)", min_value=5.0, max_value=max_total_cm, value=40.0, step=5.0)
                        with col_h:
                            if fixed_ratio is not None:
                                height_cm = round(width_cm / fixed_ratio, 2)
                                st.number_input("Hauteur (cm)", value=height_cm, disabled=True)
                            else:
                                height_cm = st.number_input("Hauteur (cm)", min_value=5.0, max_value=max_total_cm, value=40.0, step=5.0)

                        aspect_ratio = width_cm / max(height_cm, 0.1)

                        sizing_mode = st.radio(
                            "Dimensionnement terrain",
                            ["Largeur (km)", "Échelle (1 : N)"],
                            horizontal=True,
                            key="rect_sizing_mode",
                        )
                        if sizing_mode == "Échelle (1 : N)":
                            sc_lbl = st.selectbox("Échelle cartographique", list(SCALE_PRESETS.keys()), index=1, key="rect_scale_preset")
                            preset_sc = SCALE_PRESETS[sc_lbl]
                            if preset_sc is None:
                                scale_val = int(st.number_input("Dénominateur d'échelle (1 : N)", 1000, 500000, 10000, 1000, key="rect_scale_free"))
                            else:
                                scale_val = preset_sc
                            geo_width_km = round((width_cm / 100.0) * scale_val / 1000.0, 3)
                            st.caption(f"Largeur terrain calculée : **{geo_width_km:.2f} km**")
                        else:
                            geo_width_km = st.slider(
                                "Largeur géographique (km)",
                                min_value=0.5,
                                max_value=60.0,
                                value=float(min(max(st.session_state["geo_width_km"], 0.5), 60.0)),
                                step=0.5,
                            )
                        st.session_state["geo_width_km"] = geo_width_km

                        c_lat, c_lon = st.columns(2)
                        with c_lat:
                            center_lat = st.number_input(
                                "Latitude", min_value=45.5, max_value=48.0, value=float(st.session_state["center_lat"]), format="%.5f", step=0.005
                            )
                        with c_lon:
                            center_lon = st.number_input(
                                "Longitude", min_value=5.8, max_value=10.7, value=float(st.session_state["center_lon"]), format="%.5f", step=0.005
                            )
                        st.session_state["center_lat"] = center_lat
                        st.session_state["center_lon"] = center_lon

                        bbox_info = compute_bbox_from_center_and_size(
                            center_lat=center_lat,
                            center_lon=center_lon,
                            geo_width_m=geo_width_km * 1000.0,
                            aspect_ratio_w_over_h=aspect_ratio,
                        )
                        has_active_poly = False

                    t_col1, t_col2 = st.columns(2)
                    with t_col1:
                        max_tile_w_cm = st.number_input("Tuile max X (cm)", min_value=5.0, max_value=max_tile_cm, value=20.0, step=1.0)
                    with t_col2:
                        max_tile_h_cm = st.number_input("Tuile max Y (cm)", min_value=5.0, max_value=max_tile_cm, value=20.0, step=1.0)

                    clip_poly_mm = None
                    if has_active_poly and st.session_state["clip_to_polygon"]:
                        clip_poly_mm = polygon_wgs84_to_physical_mm(
                            st.session_state["active_polygon_wgs84"],
                            bbox_info["lv95"],
                            width_cm * 10.0,
                            height_cm * 10.0,
                        )

                    grid = compute_tiling_grid(
                        width_cm * 10.0, height_cm * 10.0, max_tile_w_cm * 10.0, max_tile_h_cm * 10.0, clip_polygon_mm=clip_poly_mm
                    )
                    skipped_note = f" ({grid['skipped_tiles']} vide(s) ignorée(s))" if grid["skipped_tiles"] > 0 else ""
                    st.info(
                        f"GRILLE : **{grid['total_tiles']} tuile(s)**{skipped_note} "
                        f"— max {grid['tile_w_mm']/10:.1f} × {grid['tile_h_mm']/10:.1f} cm"
                    )

                # --- 03. RELIEF & STRUCTURE 3D ---
                with st.expander("03 · RELIEF & STRUCTURE 3D", expanded=False):
                    z_factor = st.slider("Exagération verticale (Facteur Z)", 0.5, 5.0, 1.2, 0.1)
                    base_thickness_mm = st.slider("Épaisseur de base (mm)", 1.0, 15.0, 3.0, 0.5)

                    struct_mode_label = st.radio(
                        "Mode structurel",
                        [
                            "Mode Plein (Solide)",
                            "Mode Projection (Plateau minimal, sans supports)",
                            "Mode Coque Évidée (Shell)",
                        ],
                        index=1,
                        help=(
                            "• Plein : base 100 % pleine sur le plateau.\n"
                            "• Projection : repère les premières couches basses et projette uniquement des appuis auto-porteurs vers le plateau (0 support).\n"
                            "• Coque Évidée : creux maximal sous les montagnes avec cadre plat."
                        ),
                    )
                    if "Projection" in struct_mode_label:
                        struct_mode = "projection"
                    elif "Coque" in struct_mode_label:
                        struct_mode = "shell"
                    else:
                        struct_mode = "solid"

                    frame_width_mm = 5.0
                    shell_thickness_mm = 3.0
                    proj_overhang_deg = 48.0
                    proj_pad_radius_mm = 3.0
                    if struct_mode in ("shell", "projection"):
                        sc1, sc2 = st.columns(2)
                        with sc1:
                            frame_width_mm = st.number_input("Cadre plat (mm)", 1.5, 20.0, 5.0, 0.5)
                        with sc2:
                            shell_thickness_mm = st.number_input("Coque (mm)", 0.8, 10.0, 3.0, 0.2)
                    if struct_mode == "projection":
                        pc1, pc2 = st.columns(2)
                        with pc1:
                            proj_overhang_deg = st.number_input(
                                "Surplomb max (°)", 35.0, 58.0, 48.0, 1.0,
                                help="Angle maximal imprimable sans support depuis la verticale.",
                            )
                        with pc2:
                            proj_pad_radius_mm = st.number_input(
                                "Rayon appuis (mm)", 1.5, 10.0, 3.0, 0.5,
                                help="Rayon des appuis projetés sur le plateau sous les premières couches basses.",
                            )

                # --- 04. RÉSOLUTION & LISSAGE ---
                with st.expander("04 · RÉSOLUTION & LISSAGE (σ)", expanded=False):
                    unlock_high_res = st.checkbox(
                        "Débloquer haute résolution (jusqu'à 3 pts/mm)",
                        value=False,
                        help="⚠️ Seulement en local (risque de dépassement mémoire sur le cloud).",
                    )
                    if unlock_high_res:
                        st.caption("⚠️ Mode haute densité : **seulement en local**.")

                    max_pts = 3.0 if unlock_high_res else 1.0

                    pts_per_mm = st.slider(
                        "Densité de maillage (points / mm)",
                        min_value=0.25,
                        max_value=max_pts,
                        value=1.0,
                        step=0.05,
                        help=(
                            "Nombre de points d'altitude par millimètre imprimé (défaut : 1,0"
                            " pts/mm)."
                        ),
                    )

                    dem_res_m = st.selectbox(
                        "Source swissALTI3D",
                        [2.0, 0.5],
                        index=0,
                        format_func=lambda v: f"{v:g} m / pixel",
                    )

                    smoothing_sigma = st.slider(
                        "Lissage gaussien (sigma)",
                        0.0,
                        2.5,
                        1.0,
                        0.1,
                        help=(
                            "Filtre gaussien appliqué au relief avant triangulation. • 0.0 :"
                            " relief brut exact Swisstopo. • 0.5 – 1.0 : atténue les"
                            " micro-aspérités pour une surface propre (défaut : 1,0). • 1.5 – 2.5"
                            " : rendu très adouci et esthétique."
                        ),
                    )

                # --- 05. LACS & INSERTS ---
                with st.expander("05 · LACS & INSERTS AMOVIBLES", expanded=False):
                    enable_lakes = st.checkbox("Activer la découpe des lacs", value=True)
                    lake_source = "swisstopo"
                    uploaded_geojson = None
                    lake_depth_mm = 0.6
                    lake_tolerance_mm = 0.2
                    lake_rim_margin_mm = 3.0
                    split_lakes_by_tile = True

                    if enable_lakes:
                        lake_source = st.radio(
                            "Source des lacs",
                            ["swisstopo", "upload"],
                            format_func=lambda v: "Officiel Swisstopo / BAFU" if v == "swisstopo" else "Fichier GeoJSON / JSON",
                        )
                        if lake_source == "upload":
                            uploaded_geojson = st.file_uploader("Fichier GeoJSON", type=["geojson", "json"])

                        lc1, lc2 = st.columns(2)
                        with lc1:
                            lake_depth_mm = st.number_input("Profondeur (mm)", 0.2, 5.0, 0.6, 0.1)
                        with lc2:
                            lake_tolerance_mm = st.number_input("Jeu XY (mm)", 0.0, 1.0, 0.2, 0.05)
                        lake_rim_margin_mm = st.number_input(
                            "Renfort plein autour des lacs (mm)",
                            0.0,
                            12.0,
                            3.0,
                            0.5,
                            help="Garantit un plancher plein épais sous et autour de chaque lac en modes Projection et Coque.",
                        )
                        split_lakes_by_tile = st.checkbox("Découper les inserts par tuile", value=True)

                # --- 06. LIAISON INTER-TUILES (GOUJONS STYLE IKEA) ---
                with st.expander("06 · ASSEMBLAGE INTER-TUILES (GOUJONS)", expanded=False):
                    enable_connectors = st.checkbox(
                        "Ajouter des logements & goujons cylindriques",
                        value=False,
                        help=(
                            "Perce des trous cylindriques alignés sur les parois internes entre tuiles voisines "
                            "et génère automatiquement les petits cylindres chanfreinés à imprimer (style assemblage IKEA)."
                        ),
                    )
                    connectors_per_edge = 2
                    pin_diameter_mm = 3.0
                    pin_length_mm = 8.0
                    pin_tolerance_mm = 0.20
                    if enable_connectors:
                        if grid["total_tiles"] <= 1:
                            st.caption("Actif dès que la carte est découpée en au moins 2 tuiles.")
                        cn1, cn2 = st.columns(2)
                        with cn1:
                            connectors_per_edge = st.number_input("Goujons / couture", 1, 4, 2, 1)
                            pin_length_mm = st.number_input("Longueur goujon (mm)", 5.0, 16.0, 8.0, 1.0)
                        with cn2:
                            pin_diameter_mm = st.number_input("Ø goujon (mm)", 2.0, 6.0, 3.0, 0.5)
                            pin_tolerance_mm = st.number_input("Jeu Ø logement (mm)", 0.05, 0.50, 0.20, 0.05)

        target_nx = int(np.clip(round(width_cm * 10.0 * pts_per_mm), 40, 1200))
        target_ny = int(np.clip(round(height_cm * 10.0 * pts_per_mm), 40, 1200))
        eff_m_per_px = bbox_info["geo_width_m"] / max(target_nx - 1, 1)

        # --- ZONE CARTE (GAUCHE : BOUSSOLE N/S/O/E À GAUCHE + CARTE CARRÉE HAUTE) ---
        with col_map_zone:
            if st.session_state["selection_mode"] in ("rect", "circle"):
                col_compass, col_folium = st.columns([0.13, 0.87], gap="small")
                with col_compass:
                    st.markdown('<div class="sec-label" style="margin-top:0;text-align:center;">DIR.</div>', unsafe_allow_html=True)
                    clat_now = st.session_state["center_lat"]
                    step_deg_lat = (bbox_info["geo_height_m"] / 111320.0) * 0.25
                    step_deg_lon = (bbox_info["geo_width_m"] / (111320.0 * math.cos(math.radians(clat_now)))) * 0.25
                    if st.button("↑ N", use_container_width=True, help="Déplacer vers le Nord"):
                        st.session_state["center_lat"] += step_deg_lat
                        st.rerun()
                    if st.button("↓ S", use_container_width=True, help="Déplacer vers le Sud"):
                        st.session_state["center_lat"] -= step_deg_lat
                        st.rerun()
                    if st.button("← O", use_container_width=True, help="Déplacer vers l'Ouest"):
                        st.session_state["center_lon"] -= step_deg_lon
                        st.rerun()
                    if st.button("→ E", use_container_width=True, help="Déplacer vers l'Est"):
                        st.session_state["center_lon"] += step_deg_lon
                        st.rerun()
            else:
                col_folium = st.container()

            with col_folium:
                fmap = build_selection_map(
                    bbox_info=bbox_info,
                    grid=grid,
                    zoom=st.session_state["map_zoom"],
                    lakes_geojson=st.session_state.get("lakes_geojson"),
                    active_polygon_wgs84=st.session_state.get("active_polygon_wgs84"),
                    enable_draw_tool=(st.session_state["selection_mode"] == "freehand"),
                )
                # Carte plus haute en format carré (680 px)
                map_out = st_folium(fmap, height=680, use_container_width=True, key="swiss_osm_map")

            if st.session_state["selection_mode"] == "freehand" and map_out and map_out.get("last_active_drawing"):
                drawn = map_out["last_active_drawing"]
                geom = drawn.get("geometry")
                if geom and geom.get("type") in ("Polygon", "MultiPolygon"):
                    if geom != st.session_state.get("active_polygon_wgs84"):
                        st.session_state["active_polygon_wgs84"] = geom
                        st.session_state["active_polygon_label"] = "Forme libre dessinée"
                        st.session_state["project_slug"] = "forme_libre"
                        if map_out.get("zoom"):
                            st.session_state["map_zoom"] = int(map_out["zoom"])
                        st.rerun()

            if st.session_state["selection_mode"] in ("rect", "circle") and map_out and map_out.get("last_clicked"):
                clicked = map_out["last_clicked"]
                new_lat = round(float(clicked["lat"]), 5)
                new_lon = round(float(clicked["lng"]), 5)
                if abs(new_lat - st.session_state["center_lat"]) > 1e-4 or abs(new_lon - st.session_state["center_lon"]) > 1e-4:
                    st.session_state["center_lat"] = new_lat
                    st.session_state["center_lon"] = new_lon
                    if map_out.get("zoom"):
                        st.session_state["map_zoom"] = int(map_out["zoom"])
                    st.rerun()

            generate_clicked = st.button(
                "GÉNÉRER LES MAILLAGES 3D — SWISSALTI3D",
                type="primary",
                use_container_width=True,
            )

            # Métriques & Légende anatomique sous la carte
            m1, m2, m3, m4 = st.columns(4)
            scale_denom = int(round((bbox_info["geo_width_m"] * 1000.0) / (width_cm * 10.0)))
            m1.metric("ZONE TERRAIN", f"{bbox_info['geo_width_m']/1000:.2f} × {bbox_info['geo_height_m']/1000:.2f} km")
            m2.metric("MAQUETTE FINALE", f"{width_cm:.1f} × {height_cm:.1f} cm")
            m3.metric("ÉCHELLE", f"1 : {scale_denom:,}".replace(",", " "))
            m4.metric("GRILLE MNT", f"{target_nx} × {target_ny} ({eff_m_per_px:.1f} m/px)")

            st.markdown(
                """
                <div class="legend-strip">
                    <strong>FIG. 01 · LÉGENDE :</strong>&nbsp;&nbsp;
                    <span class="swatch-inline swatch-hatch"></span>EMPRISE SÉLECTIONNÉE &nbsp;·&nbsp;
                    <span class="swatch-inline" style="background:#B84A44;"></span>DÉCOUPAGE TUILES (R01·C01…) &nbsp;·&nbsp;
                    <span class="swatch-inline" style="background:#4DA8DA;"></span>LACS (BAFU) &nbsp;·&nbsp;
                    CLIC CARTE = DÉPLACER LE CENTRE
                </div>
                """,
                unsafe_allow_html=True,
            )

            if generate_clicked:
                progress_bar = st.progress(0.0, text="Initialisation…")
                try:
                    def _cb(frac: float, msg: str) -> None:
                        progress_bar.progress(min(max(frac, 0.0), 1.0), text=msg)

                    dem_res = fetch_swissalti3d_dem(
                        bbox_lv95=bbox_info["lv95"],
                        bbox_wgs84=bbox_info["wgs84"],
                        target_nx=target_nx,
                        target_ny=target_ny,
                        resolution_m=dem_res_m,
                        progress_callback=_cb,
                    )

                    lakes_geojson = None
                    lakes_mm: List[Dict[str, Any]] = []
                    if enable_lakes:
                        progress_bar.progress(0.84, text="Récupération des lacs (Swisstopo / BAFU)…")
                        if lake_source == "upload" and uploaded_geojson is not None:
                            lakes_geojson = json.loads(uploaded_geojson.getvalue().decode("utf-8"))
                        elif lake_source == "swisstopo":
                            try:
                                lakes_geojson = fetch_swiss_lakes_geojson(bbox_info["lv95"], bbox_info["wgs84"])
                            except Exception as lake_err:
                                st.warning(f"Lacs indisponibles ({lake_err}). Poursuite sans lacs.")
                                lakes_geojson = None

                        if lakes_geojson:
                            lakes_mm = parse_lakes_to_physical_mm(
                                lakes_geojson,
                                bbox_lv95=bbox_info["lv95"],
                                total_width_mm=width_cm * 10.0,
                                total_height_mm=height_cm * 10.0,
                            )

                    progress_bar.progress(0.92, text="Construction des maillages 3D étanches…")
                    cfg = MeshConfig(
                        total_width_mm=width_cm * 10.0,
                        total_height_mm=height_cm * 10.0,
                        geo_width_m=bbox_info["geo_width_m"],
                        geo_height_m=bbox_info["geo_height_m"],
                        max_tile_w_mm=max_tile_w_cm * 10.0,
                        max_tile_h_mm=max_tile_h_cm * 10.0,
                        z_factor=z_factor,
                        base_thickness_mm=base_thickness_mm,
                        mode=struct_mode,
                        frame_width_mm=frame_width_mm,
                        shell_thickness_mm=shell_thickness_mm,
                        projection_overhang_deg=proj_overhang_deg,
                        projection_pad_radius_mm=proj_pad_radius_mm,
                        smoothing_sigma=smoothing_sigma,
                        lake_depth_mm=lake_depth_mm if enable_lakes else 0.0,
                        lake_tolerance_mm=lake_tolerance_mm,
                        lake_rim_margin_mm=lake_rim_margin_mm,
                        split_lakes_by_tile=split_lakes_by_tile,
                        enable_connectors=enable_connectors,
                        connectors_per_edge=int(connectors_per_edge),
                        pin_diameter_mm=float(pin_diameter_mm),
                        pin_length_mm=float(pin_length_mm),
                        pin_tolerance_mm=float(pin_tolerance_mm),
                        tile_prefix=st.session_state.get("project_slug", "tuile"),
                    )

                    hf = prepare_heightfield_mm(
                        dem_res["elevation"], cfg, lakes_mm=lakes_mm, clip_polygon_mm=clip_poly_mm
                    )
                    tiles = generate_all_tiles(hf, cfg)
                    inserts = generate_lake_inserts(hf["carved_lakes"], tiles, cfg) if enable_lakes else []

                    connectors_info = None
                    if enable_connectors and len(tiles) > 1:
                        progress_bar.progress(0.96, text="Perçage des logements de goujons inter-tuiles…")
                        connectors_info = apply_tile_connectors(tiles, hf, cfg)

                    solid_ref_vol = None
                    if cfg.mode in ("shell", "projection") and clip_poly_mm is None:
                        ref_mesh = build_solid_tile_mesh(hf["xs_mm"], hf["ys_mm"], hf["z_mm"], origin_zero=True)
                        solid_ref_vol = float(abs(ref_mesh.volume) / 1000.0)

                    st.session_state["dem_result"] = dem_res
                    st.session_state["lakes_geojson"] = lakes_geojson
                    st.session_state["hf"] = hf
                    st.session_state["tiles"] = tiles
                    st.session_state["inserts"] = inserts
                    st.session_state["connectors_info"] = connectors_info
                    st.session_state["mesh_cfg"] = cfg
                    st.session_state["bbox_info"] = bbox_info
                    st.session_state["solid_ref_volume_cm3"] = solid_ref_vol

                    progress_bar.progress(1.0, text="Maillages 3D générés avec succès.")
                    pins_msg = (
                        f", **{connectors_info['total_pins']} goujon(s) d'assemblage**"
                        if connectors_info and connectors_info.get("total_pins", 0) > 0
                        else ""
                    )
                    st.success(
                        f"**{len(tiles)} tuile(s)** générée(s) depuis **{dem_res['source']}** "
                        f"(altitudes : {hf['z_min_m']:.0f} m – {hf['z_max_m']:.0f} m, "
                        f"hauteur 3D : {hf['max_z_mm']:.1f} mm"
                        + (f", **{len(inserts)} insert(s) de lac**" if inserts else "")
                        + pins_msg
                        + "). Poursuivez dans l'onglet **II · Modèle 3D & Strates**."
                    )
                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"Erreur lors de la génération : {exc}")

    # =======================================================================
    # ONGLET II : MODÈLE 3D & STRATES DE COULEURS (PLEINE LARGEUR)
    # =======================================================================
    with tab_3d:
        st.markdown(
            """
            <div class="plate-intro">
                <span class="plate-tag">PLANCHE II · VISUALISATION 3D &amp; STRATES CHROMATIQUES</span>
                Configurez la répartition des couleurs par altitude (m), pourcentage (%) ou millimètres (mm),
                vérifiez la couche finale selon votre hauteur de couche et inspectez les inserts de lacs en bleu.
            </div>
            """,
            unsafe_allow_html=True,
        )

        tiles = st.session_state.get("tiles")
        hf = st.session_state.get("hf")
        cfg: Optional[MeshConfig] = st.session_state.get("mesh_cfg")
        inserts = st.session_state.get("inserts") or []

        if not tiles or not hf or not cfg:
            st.info("Sélectionnez votre zone dans l'onglet **I · Carte & Configuration** puis cliquez sur **Générer les maillages 3D**.")
        else:
            max_z = hf["max_z_mm"]
            z_min_m = hf["z_min_m"]
            z_max_m = hf["z_max_m"]

            c_pal, c_num, c_mode = st.columns([2, 1, 1.5])
            with c_pal:
                pal_name = st.selectbox("Palette topographique", list(TOPO_PALETTES.keys()), index=0)
            default_color_names = TOPO_PALETTES[pal_name]
            with c_num:
                n_strata = st.slider("Nombre de couleurs", min_value=1, max_value=6, value=len(default_color_names))
            with c_mode:
                threshold_mode = st.radio(
                    "Unité des seuils",
                    ["altitude", "percent", "mm"],
                    format_func=lambda v: {
                        "altitude": "Altitude (m)",
                        "percent": "Pourcentage (%)",
                        "mm": "Millimètres (mm)",
                    }[v],
                    horizontal=True,
                )

            color_options = list(TOPO_COLORS.keys())
            color_cols = st.columns(n_strata)
            chosen_colors: List[Tuple[str, str, str]] = []

            for i in range(n_strata):
                def_c = default_color_names[min(i, len(default_color_names) - 1)]
                def_idx = color_options.index(def_c) if def_c in color_options else 0
                with color_cols[i]:
                    c_choice = st.selectbox(
                        f"Strate {i + 1}",
                        color_options,
                        index=def_idx,
                        key=f"col_{pal_name}_{n_strata}_{i}",
                    )
                    c_hex = TOPO_COLORS[c_choice]
                    if c_choice == "Personnalisé...":
                        picked_hex = st.color_picker("Teinte", value=c_hex, key=f"cp_{pal_name}_{n_strata}_{i}", label_visibility="collapsed")
                        chosen_colors.append((f"Teinte {i + 1}", picked_hex, ""))
                    else:
                        st.markdown(
                            f'<div style="height:18px;background:{c_hex};border:1px solid #161614;margin-top:-8px;margin-bottom:6px;"></div>',
                            unsafe_allow_html=True,
                        )
                        chosen_colors.append((c_choice, c_hex, ""))

            thresholds: List[float] = []
            if n_strata > 1:
                st.caption("Seuils de transition entre chaque couche de couleur :")
                th_cols = st.columns(n_strata - 1)
                for i in range(n_strata - 1):
                    with th_cols[i]:
                        if threshold_mode == "percent":
                            default_pct = round(100.0 * (i + 1) / n_strata)
                            val = st.slider(
                                f"Seuil {i + 1}→{i + 2} (%)",
                                min_value=1,
                                max_value=99,
                                value=default_pct,
                                key=f"th_pct_{n_strata}_{i}",
                            )
                        elif threshold_mode == "altitude":
                            alt_lo = int(math.floor(z_min_m))
                            alt_hi = max(alt_lo + 10, int(math.ceil(z_max_m)))
                            default_alt = int(round(alt_lo + (alt_hi - alt_lo) * (i + 1) / n_strata))
                            val = st.slider(
                                f"Seuil {i + 1}→{i + 2} (m)",
                                min_value=alt_lo,
                                max_value=alt_hi,
                                value=default_alt,
                                step=25 if (alt_hi - alt_lo) > 500 else 10,
                                key=f"th_alt_{n_strata}_{i}_{alt_lo}_{alt_hi}",
                            )
                        else:
                            default_mm = round(max_z * (i + 1) / n_strata, 1)
                            val = st.slider(
                                f"Seuil {i + 1}→{i + 2} (mm)",
                                min_value=0.2,
                                max_value=float(round(max_z, 1)),
                                value=float(min(max(default_mm, 0.2), round(max_z, 1))),
                                step=0.2,
                                key=f"th_mm_{n_strata}_{i}",
                            )
                        thresholds.append(float(val))

            strata = build_strata_from_spec(
                max_z_mm=max_z,
                colors=chosen_colors,
                thresholds=thresholds,
                mode=threshold_mode,
                z_min_m=z_min_m,
                base_thickness_mm=cfg.base_thickness_mm,
                xy_scale_mm_per_m=hf["xy_scale_mm_per_m"],
                z_factor=cfg.z_factor,
            )
            st.session_state["strata"] = strata

            v_col1, v_col2, v_col3, v_col4, v_col5 = st.columns([1.8, 1.0, 0.9, 1.0, 1.0])
            view_options = ["Carte complète assemblée"] + [t["name"] for t in tiles]
            with v_col1:
                selected_view = st.selectbox("Élément à prévisualiser en 3D", view_options)

            with v_col2:
                slicer_lh = st.selectbox(
                    "Couche Slicer (mm)",
                    [0.28, 0.24, 0.20, 0.16, 0.12, 0.08],
                    index=2,
                    format_func=lambda v: f"{v:.2f} mm",
                )
                st.session_state["slicer_layer_height"] = slicer_lh

            total_layers = int(math.ceil(max_z / slicer_lh))
            total_vol_cm3 = sum(t["volume_cm3"] for t in tiles)
            all_wt = all(t["is_watertight"] for t in tiles)
            avg_bed_pct = float(np.mean([t.get("bed_contact_pct", 100.0) for t in tiles]))

            with v_col3:
                st.metric("COUCHE FINALE", f"#{total_layers}", help=f"Z max = {max_z:.2f} mm à {slicer_lh:.2f} mm/couche")
            with v_col4:
                delta_str = None
                solid_ref = st.session_state.get("solid_ref_volume_cm3")
                if cfg.mode in ("shell", "projection") and solid_ref and solid_ref > 0:
                    saved_pct = (1.0 - total_vol_cm3 / solid_ref) * 100.0
                    delta_str = f"-{saved_pct:.0f} % vs Plein"
                st.metric("VOLUME", f"{total_vol_cm3:.0f} cm³", delta=delta_str)
            with v_col5:
                st.metric(
                    "SURFACE PLATEAU",
                    f"{avg_bed_pct:.0f} %",
                    delta="ÉTANCHE" if all_wt else "À VÉRIFIER",
                )

            show_lakes_3d = False
            if inserts:
                show_lakes_3d = st.checkbox(
                    f"Afficher les inserts de lacs en bleu ({len(inserts)} insert(s))",
                    value=True,
                    help="Décochez pour inspecter les empreintes creusées directement dans le relief.",
                )

            lake_meshes_to_plot: List[Tuple[str, Any, Tuple[float, float, float]]] = []
            if selected_view == "Carte complète assemblée":
                meshes_to_plot = [
                    (t["name"], t.get("preview_mesh", t["mesh"]), (t["bounds_mm"][0], t["bounds_mm"][1]))
                    for t in tiles
                ]
                if show_lakes_3d:
                    for ins in inserts:
                        ox, oy, oz = ins.get("preview_offset_mm", (0.0, 0.0, 0.0))
                        lake_meshes_to_plot.append((ins["lake_name"], ins["mesh"], (ox, oy, oz)))
            else:
                chosen_tile = next(t for t in tiles if t["name"] == selected_view)
                meshes_to_plot = [
                    (chosen_tile["name"], chosen_tile.get("preview_mesh", chosen_tile["mesh"]), (0.0, 0.0))
                ]
                if show_lakes_3d:
                    tx0, ty0 = chosen_tile["bounds_mm"][0], chosen_tile["bounds_mm"][1]
                    for ins in inserts:
                        if ins["tile_name"] == chosen_tile["name"] or len(tiles) == 1:
                            ox, oy, oz = ins.get("preview_offset_mm", (0.0, 0.0, 0.0))
                            lake_meshes_to_plot.append((ins["lake_name"], ins["mesh"], (ox - tx0, oy - ty0, oz)))

            fig = build_plotly_3d_figure(meshes_to_plot, strata, lake_inserts_with_offsets=lake_meshes_to_plot)
            st.plotly_chart(fig, use_container_width=True)

            with st.expander(
                f"TABLEAU DES CHANGEMENTS DE COULEUR — {slicer_lh:.2f} MM (COUCHE FINALE : #{total_layers})",
                expanded=True,
            ):
                xy_scale = hf["xy_scale_mm_per_m"]
                rows = []
                for idx, s in enumerate(strata, start=1):
                    l_start = 1 if idx == 1 else max(1, int(round(s.z_start_mm / slicer_lh)) + 1)
                    l_end = total_layers if idx == len(strata) else max(l_start, int(round(s.z_end_mm / slicer_lh)))
                    alt_s = z_min_m + max(0.0, s.z_start_mm - cfg.base_thickness_mm) / max(xy_scale * cfg.z_factor, 1e-9)
                    alt_e = z_min_m + max(0.0, s.z_end_mm - cfg.base_thickness_mm) / max(xy_scale * cfg.z_factor, 1e-9)
                    rows.append(
                        {
                            "Strate": idx,
                            "Teinte": s.name,
                            "Hex": s.hex_color,
                            "Z début (mm)": round(s.z_start_mm, 2),
                            "Z fin (mm)": round(s.z_end_mm, 2),
                            "Altitude (m)": f"{alt_s:.0f} – {alt_e:.0f} m",
                            f"Couches ({slicer_lh:.2f} mm)": f"#{l_start} → #{l_end}",
                        }
                    )
                st.dataframe(rows, use_container_width=True, hide_index=True)

                std_lhs = [0.28, 0.24, 0.20, 0.16, 0.12, 0.08]
                st.caption(
                    "COUCHE FINALE TOTALE SELON LA HAUTEUR DE COUCHE : "
                    + " · ".join(f"`{lh:.2f} mm` → **#{int(math.ceil(max_z / lh))}**" for lh in std_lhs)
                )

    # =======================================================================
    # ONGLET III : EXPORT STL / OBJ & ARCHIVE ZIP (PLEINE LARGEUR)
    # =======================================================================
    with tab_export:
        st.markdown(
            """
            <div class="plate-intro">
                <span class="plate-tag">PLANCHE III · ARCHIVE DE FABRICATION (STL / OBJ / NOTICE)</span>
                Personnalisez le préfixe de nommage des tuiles et le nom de l'archive ZIP avant téléchargement.
                Chaque archive inclut les tuiles étanches, les inserts de lacs séparés et le fichier <code>instructions_couleurs.md</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        tiles = st.session_state.get("tiles")
        hf = st.session_state.get("hf")
        cfg = st.session_state.get("mesh_cfg")
        dem_res = st.session_state.get("dem_result")
        saved_bbox = st.session_state.get("bbox_info")
        inserts = st.session_state.get("inserts") or []
        connectors_info = st.session_state.get("connectors_info")
        connector_pins = (connectors_info or {}).get("pins_meshes") or []

        if not tiles or not hf or not cfg or not dem_res or not saved_bbox:
            st.info("Générez d'abord vos maillages dans l'onglet **I · Carte & Configuration**.")
        else:
            default_strata = build_strata_from_spec(
                hf["max_z_mm"],
                [(k, TOPO_COLORS[k], "") for k in TOPO_PALETTES["Alpes Classique (4 teintes)"]],
                [25, 55, 80],
                mode="percent",
            )
            strata = st.session_state.get("strata") or default_strata

            n_col1, n_col2 = st.columns(2)
            default_slug = st.session_state.get("project_slug", "swisstopo_3d")
            with n_col1:
                custom_tile_prefix = st.text_input(
                    "Préfixe des fichiers de tuiles",
                    value=default_slug,
                    help="Ex : 'cervin' génèrera cervin_R01_C01.stl, cervin_R01_C02.stl, etc.",
                )
            with n_col2:
                default_zip_name = f"{sanitize_filename(custom_tile_prefix, 'swisstopo')}_{int(cfg.total_width_mm/10)}x{int(cfg.total_height_mm/10)}cm_{cfg.mode}"
                custom_zip_name = st.text_input("Nom de l'archive ZIP (sans .zip)", value=default_zip_name)

            ex_c1, ex_c2 = st.columns([2.2, 1])
            with ex_c1:
                export_fmt = st.radio(
                    "Format des fichiers 3D",
                    ["stl", "obj", "both"],
                    format_func=lambda v: {
                        "stl": "STL binaire (recommandé pour slicers)",
                        "obj": "OBJ (Wavefront)",
                        "both": "STL binaire + OBJ",
                    }[v],
                    horizontal=True,
                )

            clean_prefix = sanitize_filename(custom_tile_prefix, fallback="tuile")
            clean_zip = sanitize_filename(custom_zip_name, fallback="swisstopo_3d")

            renamed_tiles = [
                {**t, "name": f"{clean_prefix}_R{t['row']:02d}_C{t['col']:02d}"} for t in tiles
            ]
            instructions_md = build_instructions_markdown(
                cfg=cfg,
                hf=hf,
                tiles=renamed_tiles,
                inserts=inserts,
                strata=strata,
                bbox_wgs84=saved_bbox["wgs84"],
                bbox_lv95=saved_bbox["lv95"],
                dem_source=dem_res["source"],
                project_name=custom_zip_name or clean_zip,
                layer_height_mm=float(st.session_state.get("slicer_layer_height", 0.20)),
                connectors_info=connectors_info,
            )

            zip_bytes = build_export_zip(
                tiles=tiles,
                inserts=inserts,
                instructions_md=instructions_md,
                export_format=export_fmt,
                tile_prefix_override=clean_prefix,
                connector_pins=connector_pins,
            )

            with ex_c2:
                st.metric("TAILLE ARCHIVE ZIP", f"{len(zip_bytes) / (1024 * 1024):.2f} Mo")

            pins_total = int((connectors_info or {}).get("total_pins", 0))
            pins_lbl = f" · {pins_total} GOUJON(S)" if pins_total > 0 else ""
            st.download_button(
                label=f"TÉLÉCHARGER {clean_zip}.zip ({len(tiles)} TUILE(S) · {len(inserts)} LAC(S){pins_lbl} · NOTICE)",
                data=zip_bytes,
                file_name=f"{clean_zip}.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
            )

            st.divider()
            col_t, col_l = st.columns(2)
            with col_t:
                st.markdown('<div class="sec-label">TUILES DE TERRAIN</div>', unsafe_allow_html=True)
                tile_rows = [
                    {
                        "Fichier": t["name"],
                        "Dimensions (mm)": f"{t['size_mm'][0]:.1f} × {t['size_mm'][1]:.1f} × {t['size_mm'][2]:.1f}",
                        "Plateau": f"{t.get('bed_contact_pct', 100.0):.0f} %",
                        "Volume (cm³)": round(t["volume_cm3"], 1),
                        "Étanche": "OUI" if t["is_watertight"] else "NON",
                    }
                    for t in renamed_tiles
                ]
                st.dataframe(tile_rows, use_container_width=True, hide_index=True)

            with col_l:
                st.markdown('<div class="sec-label">INSERTS DE LACS SÉPARÉS</div>', unsafe_allow_html=True)
                if inserts:
                    lake_rows = [
                        {
                            "Fichier": ins["name"],
                            "Lac": ins["lake_name"],
                            "Tuile": ins["tile_name"],
                            "Épaisseur (mm)": ins["depth_mm"],
                            "Étanche": "OUI" if ins["is_watertight"] else "NON",
                        }
                        for ins in inserts
                    ]
                    st.dataframe(lake_rows, use_container_width=True, hide_index=True)
                else:
                    st.caption("Aucun insert de lac généré pour cette zone.")

                if connector_pins:
                    st.markdown('<div class="sec-label">GOUJONS D\'ASSEMBLAGE INTER-TUILES</div>', unsafe_allow_html=True)
                    pin_rows = [
                        {
                            "Fichier": p["name"],
                            "Quantité": p["count"],
                            "Dimensions": f"Ø {p['diameter_mm']:.1f} × {p['length_mm']:.1f} mm",
                            "Étanche": "OUI" if p["is_watertight"] else "NON",
                        }
                        for p in connector_pins
                    ]
                    st.dataframe(pin_rows, use_container_width=True, hide_index=True)

            with st.expander("APERÇU DE INSTRUCTIONS_COULEURS.MD", expanded=False):
                st.markdown(instructions_md)

    # =======================================================================
    # ONGLET IV : SLICER INTÉGRÉ (PLEINE LARGEUR — SANS BOUTONS DE SAUT)
    # =======================================================================
    with tab_slicer:
        st.markdown(
            """
            <div class="plate-intro">
                <span class="plate-tag">PLANCHE IV · SLICER — COUPE COUCHE PAR COUCHE, 3MF &amp; G-CODE</span>
                Inspectez chaque tranche horizontale de vos tuiles (notamment la couche 1 en mode Projection ou Coque),
                vérifiez les parois et le remplissage, puis exportez directement en <strong>.3mf</strong> ou en <strong>.gcode</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        tiles = st.session_state.get("tiles")
        hf = st.session_state.get("hf")
        cfg = st.session_state.get("mesh_cfg")
        inserts = st.session_state.get("inserts") or []

        if not tiles or not hf or not cfg:
            st.info("Générez d'abord vos maillages dans l'onglet **I · Carte & Configuration** pour utiliser le Slicer.")
        else:
            default_strata = build_strata_from_spec(
                hf["max_z_mm"],
                [(k, TOPO_COLORS[k], "") for k in TOPO_PALETTES["Alpes Classique (4 teintes)"]],
                [25, 55, 80],
                mode="percent",
            )
            strata = st.session_state.get("strata") or default_strata

            sl_c1, sl_c2, sl_c3, sl_c4, sl_c5 = st.columns([1.8, 1.0, 0.8, 0.9, 0.9])
            with sl_c1:
                tile_names = [t["name"] for t in tiles]
                chosen_sl_name = st.selectbox("Tuile à trancher", tile_names, key="slicer_tile_select")
                sl_tile = next(t for t in tiles if t["name"] == chosen_sl_name)
            with sl_c2:
                std_lhs = [0.28, 0.24, 0.20, 0.16, 0.12, 0.08]
                cur_lh = float(st.session_state.get("slicer_layer_height", 0.20))
                lh_idx = std_lhs.index(cur_lh) if cur_lh in std_lhs else 2
                sl_lh = st.selectbox(
                    "Hauteur de couche",
                    std_lhs,
                    index=lh_idx,
                    format_func=lambda v: f"{v:.2f} mm",
                    key="slicer_lh_select",
                )
                st.session_state["slicer_layer_height"] = sl_lh
            with sl_c3:
                sl_walls = st.number_input("Parois", 1, 5, 2, 1, key="slicer_walls")
            with sl_c4:
                sl_infill = st.number_input("Remplissage (%)", 0, 100, 15, 5, key="slicer_infill")
            with sl_c5:
                sl_speed = st.number_input("Vitesse (mm/s)", 30, 300, 120, 10, key="slicer_speed")

            tile_mesh = sl_tile["mesh"]
            tile_w_mm, tile_h_mm, tile_z_max = sl_tile["size_mm"]
            n_layers = max(1, int(math.ceil(tile_z_max / sl_lh)))

            stats = estimate_print_stats(
                tile_mesh,
                layer_height_mm=sl_lh,
                wall_loops=int(sl_walls),
                infill_pct=float(sl_infill),
                print_speed_mm_s=float(sl_speed),
            )
            est_h = int(stats["time_min"] // 60)
            est_m = int(round(stats["time_min"] % 60))

            sm1, sm2, sm3, sm4, sm5 = st.columns(5)
            sm1.metric("COUCHE FINALE", f"#{n_layers}")
            sm2.metric("SURFACE PLATEAU (Z=0)", f"{sl_tile.get('bed_contact_pct', 100.0):.0f} %", help=f"{sl_tile.get('bed_area_cm2', 0.0):.1f} cm²")
            sm3.metric("POIDS PLA ESTIMÉ", f"{stats['weight_g']:.0f} g", help=f"{stats['filament_m']:.1f} m de filament 1,75 mm")
            sm4.metric("TEMPS ESTIMÉ", f"{est_h}h {est_m:02d}m")
            sm5.metric("MODE STRUCTUREL", cfg.mode.upper())

            # Curseur unique de couche (sans boutons de saut)
            opt_l1, opt_l2 = st.columns([2.2, 1.8])
            with opt_l1:
                layer_idx = st.slider(
                    f"Couche inspectée (1 à {n_layers})",
                    min_value=1,
                    max_value=n_layers,
                    value=1,
                    key=f"slicer_layer_slider_{chosen_sl_name}_{n_layers}",
                )
            with opt_l2:
                st.write("")
                cb_col1, cb_col2 = st.columns(2)
                with cb_col1:
                    show_tp = st.checkbox("Parcours (parois + infill)", value=True)
                with cb_col2:
                    show_3d_cut = st.checkbox("Coupe 3D côte à côte", value=False)

            z_layer_top = min(tile_z_max, layer_idx * sl_lh)
            z_slice = max(0.02, (layer_idx - 0.5) * sl_lh)
            _, cur_stratum = get_stratum_for_z(z_slice, strata)

            slice_data = slice_mesh_at_z(tile_mesh, z_slice)
            tp_data = (
                generate_layer_toolpaths(
                    slice_data["polygons"],
                    line_width_mm=0.42,
                    wall_loops=int(sl_walls),
                    infill_pct=float(sl_infill),
                    layer_index=layer_idx,
                    solid_bottom_layers=2,
                )
                if show_tp
                else None
            )

            layer_area_cm2 = slice_data["area_mm2"] / 100.0
            tile_area_cm2 = max((tile_w_mm * tile_h_mm) / 100.0, 0.01)
            layer_fill_pct = min(100.0, 100.0 * layer_area_cm2 / tile_area_cm2)

            st.markdown(
                f"""
                <div class="legend-strip" style="margin-bottom:0.55rem;">
                    <strong>COUCHE #{layer_idx} / {n_layers}</strong> &nbsp;·&nbsp;
                    Z = <strong>{z_layer_top:.2f} mm</strong> &nbsp;·&nbsp;
                    SURFACE IMPRIMÉE : <strong>{layer_area_cm2:.1f} cm² ({layer_fill_pct:.1f} %)</strong> &nbsp;·&nbsp;
                    TEINTE ACTIVE : <span class="swatch-inline" style="background:{cur_stratum.hex_color};"></span>
                    <strong>{cur_stratum.name.upper()}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if show_3d_cut:
                vc_l, vc_r = st.columns(2)
                with vc_l:
                    fig_2d = build_plotly_layer_2d_figure(slice_data, tp_data, cur_stratum, tile_w_mm, tile_h_mm, show_toolpaths=show_tp)
                    st.plotly_chart(fig_2d, use_container_width=True)
                with vc_r:
                    fig_cut = build_plotly_3d_cutaway(sl_tile.get("preview_mesh", tile_mesh), strata, z_layer_top)
                    st.plotly_chart(fig_cut, use_container_width=True)
            else:
                fig_2d = build_plotly_layer_2d_figure(slice_data, tp_data, cur_stratum, tile_w_mm, tile_h_mm, show_toolpaths=show_tp)
                st.plotly_chart(fig_2d, use_container_width=True)

            st.divider()
            st.markdown('<div class="sec-label">EXPORT DIRECT DEPUIS LE SLICER (3MF &amp; G-CODE)</div>', unsafe_allow_html=True)
            exp_3mf_col, exp_gc_col = st.columns(2, gap="large")

            with exp_3mf_col:
                st.markdown("**Projet 3D standard `.3mf`**")
                tile_lakes = [ins for ins in inserts if ins["tile_name"] == sl_tile["name"] or len(tiles) == 1]
                inc_lakes_3mf = st.checkbox(
                    f"Inclure les inserts de lacs alignés ({len(tile_lakes)})",
                    value=bool(tile_lakes),
                    disabled=not bool(tile_lakes),
                )
                bytes_3mf = export_tile_3mf(
                    tile=sl_tile,
                    strata=strata,
                    lake_inserts=tile_lakes if inc_lakes_3mf else None,
                    layer_height_mm=sl_lh,
                    project_name=st.session_state.get("project_slug", "SwissTopo3D"),
                )
                st.download_button(
                    label=f"TÉLÉCHARGER {sl_tile['name']}.3mf ({len(bytes_3mf)/1024:.0f} Ko)",
                    data=bytes_3mf,
                    file_name=f"{sl_tile['name']}.3mf",
                    mime="model/3mf",
                    type="primary",
                    use_container_width=True,
                )

            with exp_gc_col:
                st.markdown("**Fichier machine `.gcode`**")
                gc_p1, gc_p2, gc_p3 = st.columns(3)
                with gc_p1:
                    gc_swap = st.selectbox(
                        "Changement couleur",
                        ["AMS", "M600"],
                        format_func=lambda v: "Multi-extrudeur (T0/T1)" if v == "AMS" else "Pause (M600)",
                        key="gc_swap_mode",
                    )
                with gc_p2:
                    gc_nozzle_t = st.number_input("Buse (°C)", 180, 260, 220, 5, key="gc_nozzle_t")
                with gc_p3:
                    gc_bed_t = st.number_input("Plateau (°C)", 0, 110, 60, 5, key="gc_bed_t")

                if st.button("GÉNÉRER LE G-CODE DE CETTE TUILE", use_container_width=True):
                    gc_bar = st.progress(0.0, text="Tranchage des couches en G-code…")
                    try:
                        gcode_txt = generate_gcode_for_tile(
                            mesh=tile_mesh,
                            strata=strata,
                            layer_height_mm=sl_lh,
                            wall_loops=int(sl_walls),
                            infill_pct=float(sl_infill),
                            nozzle_temp=int(gc_nozzle_t),
                            bed_temp=int(gc_bed_t),
                            print_speed_mm_s=float(sl_speed),
                            color_change_mode=gc_swap,
                            progress_callback=lambda f, msg: gc_bar.progress(min(max(f, 0.0), 1.0), text=msg),
                        )
                        st.session_state["last_gcode_bytes"] = gcode_txt.encode("utf-8")
                        st.session_state["last_gcode_name"] = f"{sl_tile['name']}_{sl_lh:.2f}mm.gcode"
                        gc_bar.progress(1.0, text="G-code prêt.")
                    except Exception as exc:
                        gc_bar.empty()
                        st.error(f"Erreur génération G-code : {exc}")

                if st.session_state.get("last_gcode_bytes"):
                    gc_bytes = st.session_state["last_gcode_bytes"]
                    gc_name = st.session_state["last_gcode_name"]
                    st.download_button(
                        label=f"TÉLÉCHARGER {gc_name} ({len(gc_bytes)/1024:.0f} Ko)",
                        data=gc_bytes,
                        file_name=gc_name,
                        mime="text/plain",
                        type="primary",
                        use_container_width=True,
                    )
                    st.caption("Vérifiez toujours l'aperçu d'un fichier G-code dans votre slicer habituel avant lancement.")


if __name__ == "__main__":
    main()
