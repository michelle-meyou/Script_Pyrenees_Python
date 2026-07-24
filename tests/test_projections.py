"""
test_projections.py
--------------------
Tests de compute_mess() et calculate_suitable_area() sur rasters synthétiques.

Exécution (depuis Script_Pyrenees_Python/) :
    python -m tests.test_projections
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.utils import load_config, setup_logger, get_species_dir, write_csv_output
from src.projections import compute_mess, calculate_suitable_area, _messi
import pandas as pd


def _write_raster(path, data, bounds, band_names):
    west, south, east, north = bounds
    H, W = data.shape[1], data.shape[2]
    transform = from_bounds(west, south, east, north, W, H)
    meta = {
        "driver": "GTiff", "dtype": "float32", "nodata": np.nan,
        "width": W, "height": H, "count": data.shape[0],
        "crs": "EPSG:4326", "transform": transform,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(data.astype(np.float32))
        for i, n in enumerate(band_names, 1):
            dst.set_band_description(i, n)


def test_messi():
    print("\n--- test _messi (algorithme MESS par variable) ---")
    ref = np.arange(0, 100, dtype=float)  # référence 0..99
    # point à la médiane → ~100 ; en dessous du min → négatif ; au-dessus du max → négatif
    p = np.array([49.5, -10.0, 110.0])
    res = _messi(p, ref)
    print(f"  médiane≈{res[0]:.1f}  sous-min={res[1]:.1f}  sur-max={res[2]:.1f}")
    assert res[0] > 90, "valeur à la médiane devrait être proche de 100"
    assert res[1] < 0 and res[2] < 0, "hors intervalle → MESS négatif"
    print("  OK")


def test_compute_mess():
    print("\n--- test compute_mess ---")
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)
    # Réduire à 1 ssp / 1 période pour le test
    config["environment"]["ssps"] = ["126"]
    config["environment"]["periods"] = ["2030"]

    species = config["run"]["test_species"][0]
    logger = setup_logger(species, config)

    bounds = (config["study_area"]["bounds_inat"][1], config["study_area"]["bounds_inat"][0],
              config["study_area"]["bounds_inat"][3], config["study_area"]["bounds_inat"][2])
    out_dir = Path(config["paths"]["output_dir"])
    rng = np.random.default_rng(3)

    # Couche actuelle 3 bandes
    band_names = ["bio_1", "bio_5", "bio_12"]
    H, W = 20, 25
    cur = rng.normal(10, 2, (3, H, W)).astype(np.float32)
    _write_raster(out_dir / "layers_cut_current_1km.tif", cur, bounds, band_names)

    # Couche future : décalée (pour générer de l'extrapolation = MESS < 0)
    fut = (cur + rng.normal(8, 1, (3, H, W))).astype(np.float32)
    _write_raster(out_dir / "future_median_layers_1km" / "median_layers_126_2030.tif",
                  fut, bounds, band_names)

    # selected_variables.csv
    species_dir = get_species_dir(species, config)
    write_csv_output(pd.DataFrame({"x": band_names}), species_dir / "selected_variables.csv")

    # Besoin d'un shapefile zone d'étude — on teste sans crop si absent
    shp = Path(config["paths"]["study_area_shp"])
    if not shp.exists():
        print(f"  [info] {shp} absent → test compute_mess ignoré (nécessite le shapefile).")
        return

    produced = compute_mess(species, config, logger)
    print(f"  rasters MESS produits : {list(produced.keys())}")
    assert "126_2030" in produced
    with rasterio.open(produced["126_2030"]) as src:
        vals = src.read(1)
    finite = vals[np.isfinite(vals)]
    print(f"  cellules MESS non-NA : {finite.size} (toutes < 0 attendu : {np.all(finite < 0)})")
    assert finite.size == 0 or np.all(finite < 0)
    print("  OK")


def test_calculate_suitable_area():
    print("\n--- test calculate_suitable_area ---")
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)
    species = config["run"]["test_species"][0]
    species_dir = get_species_dir(species, config)

    bounds = (0.0, 42.0, 1.0, 43.0)  # 1° × 1° autour de 42.5°N
    H, W = 10, 10
    # moitié des cellules = 0.8 (favorable), moitié = 0.2
    arr = np.full((1, H, W), 0.2, dtype=np.float32)
    arr[0, :5, :] = 0.8
    tif = species_dir / "pred_maps" / "test_suitability.tif"
    _write_raster(tif, arr, bounds, ["suit"])

    binar_path = species_dir / "binarised_maps" / "test_suitability_binarised.tif"
    area = calculate_suitable_area(tif, threshold=0.5, save_binarised_to=binar_path)
    print(f"  surface favorable (seuil 0.5) : {area:.1f} km²")
    # 50 cellules favorables sur une grille ~1°×1° à 42.5°N
    # surface totale ~1° lon × 1° lat ≈ 9100 km² → moitié ≈ 4550 km²
    assert 3000 < area < 6000, f"surface hors plage attendue : {area}"
    assert binar_path.exists(), "raster binarisé non sauvegardé"
    with rasterio.open(binar_path) as src:
        b = src.read(1)
    assert set(np.unique(b[np.isfinite(b)])).issubset({0.0, 1.0})
    print("  OK — surface cohérente + raster binarisé 1/0 sauvegardé.")


class _FakeMXT:
    """Faux modèle MXT : .predict renvoie une suitabilité cloglog dans [0,1]."""
    def __init__(self, vars_sel):
        self.vars_sel = vars_sel
    def predict(self, X):
        # suitabilité = sigmoïde de la somme centrée des variables
        s = X[self.vars_sel].sum(axis=1).values
        return 1.0 / (1.0 + np.exp(-(s - np.mean(s))))


def test_project_to_future():
    print("\n--- test project_to_future ---")
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from src.projections import project_to_future

    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)
    config["environment"]["ssps"] = ["126"]
    config["environment"]["periods"] = ["2030"]

    species = config["run"]["test_species"][0]
    logger = setup_logger(species, config)
    species_dir = get_species_dir(species, config)

    shp = Path(config["paths"]["study_area_shp"])
    if not shp.exists():
        print(f"  [info] {shp} absent → test ignoré.")
        return

    band_names = ["bio_1", "bio_5", "bio_12"]
    bounds = (config["study_area"]["bounds_inat"][1], config["study_area"]["bounds_inat"][0],
              config["study_area"]["bounds_inat"][3], config["study_area"]["bounds_inat"][2])
    out_dir = Path(config["paths"]["output_dir"])
    rng = np.random.default_rng(11)

    # Couche future
    H, W = 18, 22
    fut = rng.normal(12, 3, (3, H, W)).astype(np.float32)
    _write_raster(out_dir / "future_median_layers_1km" / "median_layers_126_2030.tif",
                  fut, bounds, band_names)

    # Entraîner un RF factice + créer un faux MXT
    Xtrain = pd.DataFrame(rng.normal(12, 3, (60, 3)), columns=band_names)
    ytrain = (Xtrain["bio_1"] + Xtrain["bio_12"] > 24).astype(int).values
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(Xtrain[band_names], ytrain)

    models_folder = species_dir / "pred_models_current"
    models_folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"algo": "RF", "model": rf, "vars_sel": band_names,
                 "prevalence": float(ytrain.mean())},
                models_folder / "rf_mod1.pkl")
    joblib.dump({"algo": "MXT", "model": _FakeMXT(band_names), "vars_sel": band_names,
                 "prevalence": float(ytrain.mean())},
                models_folder / "mxt_mod1.pkl")

    # Fichier des modèles retenus (RF + MXT)
    write_csv_output(
        pd.DataFrame({"x": [str(species_dir / "pred_maps" / "rf_fav1.tif"),
                            str(species_dir / "pred_maps" / "mxt_pred1.tif")]}),
        species_dir / "filtered_model_used_for_ensemble&projections.csv",
    )

    produced = project_to_future(species, config, logger)
    print(f"  cartes produites : {list(produced.keys())}")
    assert "126_2030" in produced
    out_tif = produced["126_2030"]
    assert out_tif.exists() and out_tif.name == "126_2030_median.tif"
    with rasterio.open(out_tif) as src:
        vals = src.read(1)
    finite = vals[np.isfinite(vals)]
    print(f"  cellules valides : {finite.size}, plage [{finite.min():.3f}, {finite.max():.3f}]")
    assert finite.size > 0 and finite.min() >= 0 and finite.max() <= 1
    print("  OK — projection future (RF Fav + MXT cloglog) → médiane sauvegardée.")


def main():
    test_messi()
    test_calculate_suitable_area()
    test_compute_mess()
    test_project_to_future()
    print("\n=== Tests projections (MESS + suitable_area + projections) terminés ===")


if __name__ == "__main__":
    main()
