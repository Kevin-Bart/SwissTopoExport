# SwissTopo 3D Export — Générateur de Cartes Topographiques 3D (Suisse)

Application web interactive **Streamlit** permettant de sélectionner une zone géographique en Suisse sur **OpenStreetMap**, de récupérer le relief haute précision **Swisstopo (`swissALTI3D`)**, de configurer le découpage multi-tuiles, la structure (**Plein** ou **Coque Évidée**), les **inserts de lacs** (Overpass / GeoJSON) et les **strates de couleurs**, puis d'exporter une archive **ZIP** prête pour l'impression 3D (**STL / OBJ**).

## Installation & Lancement

```powershell
# Créer l'environnement virtuel et installer les dépendances
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# Lancer l'application Streamlit
.venv\Scripts\streamlit.exe run app.py
```

## Architecture du Projet

- `data_loader.py` : API STAC Swisstopo (`ch.swisstopo.swissalti3d`), téléchargement parallèle et cache disque local (`.cache/`), transformations WGS84 ↔ LV95 (`EPSG:2056`), récupération des lacs (Overpass API ou GeoJSON importé).
- `mesh_generator.py` : Construction de maillages 3D strictement étanches (*watertight / manifold*), mode Plein et mode Coque Évidée (cadre périmétrique + paroi constante), découpage multi-tuiles à coutures partagées (`tuile_R01_C01`), soustraction des lacs et génération d'inserts avec tolérance XY, export ZIP + `instructions_couleurs.md`.
- `app.py` : Interface Streamlit (carte Folium OpenStreetMap + Swisstopo, grille de tuiles en temps réel, prévisualisation 3D Plotly par strates de couleurs, téléchargement ZIP).
- `test_pipeline.py` : Tests automatisés de bout en bout (Swisstopo réel, étanchéité des maillages Plein/Coque, inserts de lacs et validation de l'archive ZIP).
