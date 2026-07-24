"""
test_data_environment.py
------------------------
Test de la Partie B (select_variables_for_species) de data_environment.py
pour "Ramonda myconi", sans appel réseau.

Le test utilise :
  1. outputs/layers_cut_current_1km.tif si déjà présent (issu du script R ou run précédent)
  2. Sinon, un raster synthétique 19 bandes (valeurs aléatoires corrélées)
     pour valider la logique de sélection de variables indépendamment du téléchargement.

Exécution (depuis Script_Pyrenees_Python/) :
    python -m tests.test_data_environment
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, setup_logger, get_species_dir, write_csv_output


# ---------------------------------------------------------------------------
# Raster factice  (si layers_cut_current_1km.tif absent)
# ---------------------------------------------------------------------------

def _make_dummy_raster(config: dict) -> Path:
    """Crée un raster synthétique 19 bandes sur la bounding box Pyrénées."""
    import rasterio
    from rasterio.transform import from_bounds

    out_dir = Path(config["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "layers_cut_current_1km.tif"

    if out_path.exists():
        return out_path

    bounds = config["study_area"]["bounds_inat"]   # [sw_lat, sw_lng, ne_lat, ne_lng]
    west, south, east, north = bounds[1], bounds[0], bounds[3], bounds[2]

    # Résolution ~0.05° (~5km) pour un raster léger
    res = 0.05
    cols = int((east - west) / res) + 1
    rows = int((north - south) / res) + 1
    n_bands = 19

    rng = np.random.default_rng(42)
    # Crée 19 bandes avec quelques corrélations artificielles (bio_1/bio_10 corrélés)
    base = rng.normal(size=(rows, cols))
    data = np.stack(
        [base + rng.normal(scale=0.05, size=(rows, cols)) for _ in range(n_bands)],
        axis=0,
    ).astype(np.float32)

    transform = from_bounds(west, south, east, north, cols, rows)
    band_names = [f"bio_{i}" for i in range(1, n_bands + 1)]

    meta = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": np.nan,
        "width": cols,
        "height": rows,
        "count": n_bands,
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "lzw",
    }
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(data)
        for i, name in enumerate(band_names, start=1):
            dst.set_band_description(i, name)

    print(f"[Test] Raster factice créé : {out_path}  ({rows}×{cols} px, {n_bands} bandes)")
    return out_path


def _make_dummy_occurrences(species: str, config: dict) -> None:
    """Crée un final_occ_data.csv factice si absent (points aléatoires dans les Pyrénées)."""
    species_dir = get_species_dir(species, config)
    occ_file    = species_dir / "final_occ_data.csv"

    if occ_file.exists():
        return

    rng = np.random.default_rng(99)
    bounds = config["study_area"]["bounds_inat"]
    n = 40
    lons = rng.uniform(bounds[1], bounds[3], n)
    lats = rng.uniform(bounds[0], bounds[2], n)
    df = pd.DataFrame({"lon": lons, "lat": lats})
    write_csv_output(df, occ_file)
    print(f"[Test] Occurrences factices créées : {occ_file}  ({n} points)")


# ---------------------------------------------------------------------------
# Test principal
# ---------------------------------------------------------------------------

def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)

    species = config["run"]["test_species"][0]   # "Ramonda myconi"
    logger  = setup_logger(species, config)

    print(f"\n=== Test data_environment — Partie B : select_variables_for_species ===")
    print(f"    Espèce : {species}\n")

    # Prépare le raster (réel ou factice)
    out_dir = Path(config["paths"]["output_dir"])
    raster_path = out_dir / "layers_cut_current_1km.tif"
    if not raster_path.exists():
        print("[Test] layers_cut_current_1km.tif absent → utilisation d'un raster factice.")
        raster_path = _make_dummy_raster(config)
    else:
        print(f"[Test] Raster réel détecté : {raster_path}")

    # Prépare les occurrences (réelles ou factices)
    species_dir = get_species_dir(species, config)
    occ_file    = species_dir / "final_occ_data.csv"
    if not occ_file.exists():
        print("[Test] final_occ_data.csv absent → utilisation de coordonnées factices.")
        _make_dummy_occurrences(species, config)
    else:
        df_occ = pd.read_csv(occ_file)
        print(f"[Test] Occurrences réelles détectées : {len(df_occ)} points dans {occ_file.name}")

    # Import tardif (après ajout du sys.path)
    from src.data_environment import select_variables_for_species

    vars_sel = select_variables_for_species(species, raster_path, config, logger)

    # ---- Affichage des résultats ----
    print(f"\n{'='*55}")
    print(f"RÉSULTAT — selected_variables.csv pour '{species}'")
    print(f"  Nombre de variables sélectionnées : {len(vars_sel)}")
    print(f"  Variables :")
    for v in vars_sel:
        print(f"    • {v}")

    csv_out = species_dir / "selected_variables.csv"
    if csv_out.exists():
        df_out = pd.read_csv(csv_out)
        print(f"\n  Aperçu du CSV :")
        print(df_out.to_string(index=False))
    else:
        print(f"\n  [AVERTISSEMENT] {csv_out} non créé.")

    # Vérifications basiques
    assert len(vars_sel) > 0, "ERREUR : aucune variable sélectionnée"
    assert csv_out.exists(),  "ERREUR : selected_variables.csv non créé"
    print(f"\n[Test] OK — {len(vars_sel)} variables sélectionnées et CSV sauvegardé.")


if __name__ == "__main__":
    main()
