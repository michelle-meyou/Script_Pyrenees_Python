"""
test_ensemble.py
----------------
Test des 3 fonctions de ensemble.py pour "Ramonda myconi" (n_loops=1).

Les sorties réelles de sdm_modeling n'existant pas encore, ce test synthétise
les entrées attendues (cartes pred_maps/*.tif, raw_evaluation_all_loop.csv,
tables raw_data_modeling/) puis exécute filter → median → summary.

Exécution (depuis Script_Pyrenees_Python/) :
    python -m tests.test_ensemble
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, setup_logger, get_species_dir, write_csv_output
from src.ensemble import (
    filter_models_by_boyce,
    compute_median_ensemble,
    summarize_filtered_evaluation,
)

_ALGOS = {
    "gbm_fav": "GBM", "rf_fav": "RF", "gam_fav": "GAM",
    "mxt_pred": "MXT", "glm_fav": "GLM",
}


def _make_fake_sdm_outputs(species: str, config: dict) -> None:
    """Crée des cartes synthétiques + raw_evaluation_all_loop.csv (1 loop)."""
    species_dir = get_species_dir(species, config)
    pred_dir = species_dir / "pred_maps"
    pred_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = species_dir / "raw_data_modeling"
    raw_dir.mkdir(parents=True, exist_ok=True)

    bounds = config["study_area"]["bounds_inat"]
    west, south, east, north = bounds[1], bounds[0], bounds[3], bounds[2]
    res = 0.1
    cols = int((east - west) / res) + 1
    rows = int((north - south) / res) + 1
    transform = from_bounds(west, south, east, north, cols, rows)
    rng = np.random.default_rng(7)

    meta = {
        "driver": "GTiff", "dtype": "float32", "nodata": np.nan,
        "width": cols, "height": rows, "count": 1,
        "crs": "EPSG:4326", "transform": transform,
    }

    # Une carte par algo, loop 1
    for prefix in _ALGOS:
        arr = rng.uniform(0, 1, (rows, cols)).astype(np.float32)
        with rasterio.open(pred_dir / f"{prefix}1.tif", "w", **meta) as dst:
            dst.write(arr, 1)

    # raw_evaluation_all_loop.csv : 1 ligne (loop 1), Boyce variés
    # GBM et MXT < 0.5 → exclus ; GAM, GLM, RF ≥ 0.5 → retenus
    eval_row = {
        "GAM_AUC_PR": 0.80, "GAM_Boyce_Index": 0.70, "GAM_Sensitivity": 0.85,
        "GBM_AUC_PR": 0.60, "GBM_Boyce_Index": 0.30, "GBM_Sensitivity": 0.65,
        "GLM_AUC_PR": 0.82, "GLM_Boyce_Index": 0.90, "GLM_Sensitivity": 0.88,
        "MXT_AUC_PR": 0.55, "MXT_Boyce_Index": np.nan, "MXT_Sensitivity": 0.60,
        "RF_AUC_PR":  0.78, "RF_Boyce_Index":  0.55, "RF_Sensitivity":  0.80,
    }
    df_eval = pd.DataFrame([eval_row])
    # Reproduire l'index de loop écrit par write.csv R (1ère colonne)
    df_eval.index = [1]
    df_eval.to_csv(species_dir / "raw_evaluation_all_loop.csv", index=True)

    # Tables de modélisation : x, y, presence (pour seuil maxSSS)
    n = 20
    dat = pd.DataFrame({
        "x": rng.uniform(west, east, n),
        "y": rng.uniform(south, north, n),
        "presence": np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int),
    })
    write_csv_output(dat, raw_dir / "dat_env_const_loop_1.csv")
    write_csv_output(dat, raw_dir / "dat_random_loop_1.csv")

    print(f"[Test] Sorties SDM factices créées dans {species_dir}")


def main():
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)
    config["modeling"]["n_loops"] = 1  # phase de test

    species = config["run"]["test_species"][0]
    logger = setup_logger(species, config)

    _make_fake_sdm_outputs(species, config)

    print("\n--- 1. filter_models_by_boyce ---")
    retained = filter_models_by_boyce(species, config, logger)
    names = sorted(p.name for p in retained)
    print(f"  Cartes retenues : {names}")
    # GBM (0.30) et MXT (NA) doivent être exclus
    assert not any("gbm" in n for n in names), "GBM aurait dû être exclu"
    assert not any("mxt" in n for n in names), "MXT aurait dû être exclu"
    assert any("glm" in n for n in names) and any("gam" in n for n in names)
    assert any("rf" in n for n in names)
    print("  OK — GBM et MXT exclus, GAM/GLM/RF retenus.")

    print("\n--- 2. compute_median_ensemble ---")
    res = compute_median_ensemble(species, config, logger)
    print(f"  median_path      : {res['median_path'].name}")
    print(f"  n_maps           : {res['n_maps']}")
    print(f"  seuil maxSSS      : {res['maxSSS_threshold']}")
    assert res["median_path"].exists()
    assert res["n_maps"] == 3
    print("  OK — Median_current_projection.tif créé.")

    print("\n--- 3. summarize_filtered_evaluation ---")
    summ = summarize_filtered_evaluation(species, config, logger)
    print("  Figure_4AB_data_filtered_mean_evaluation.csv :")
    print(summ["mean_df"].to_string(index=False))
    # GBM/MXT non retenus → moyennes NaN
    gbm_mean = summ["mean_df"].query("Metric == 'GBM_Boyce_Index'")["Mean"].iloc[0]
    glm_mean = summ["mean_df"].query("Metric == 'GLM_Boyce_Index'")["Mean"].iloc[0]
    assert np.isnan(gbm_mean), "GBM devrait être NaN (non retenu)"
    assert abs(glm_mean - 0.90) < 1e-9, "GLM Boyce devrait valoir 0.90"
    print("  OK — résumés cohérents (GBM NaN, GLM=0.90).")

    print("\n=== Tous les tests ensemble.py passent ===")


if __name__ == "__main__":
    main()
