"""
test_sdm_modeling.py
--------------------
Tests minimaux des fonctions de sdm_modeling.py sur données factices
(10 présences, 10 absences, 2 variables), un algorithme à la fois.

Exécution (depuis Script_Pyrenees_Python/) :
    python -m tests.test_sdm_modeling
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, write_csv_output
from src import sdm_metrics
from src.sdm_modeling import (
    make_spatial_blocks,
    compute_metrics,
    fit_and_evaluate_glm,
    fit_and_evaluate_rf,
    fit_and_evaluate_gbm,
    fit_and_evaluate_gam,
    fit_and_evaluate_maxent,
)


def _make_fake_data(seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    """10 présences + 10 absences, 2 variables séparables (bio_1, bio_12)."""
    rng = np.random.default_rng(seed)
    n = 10
    # Présences : valeurs élevées ; absences : valeurs basses (signal détectable)
    pres = pd.DataFrame({
        "x": rng.uniform(0, 2, n),
        "y": rng.uniform(42, 43, n),
        "bio_1":  rng.normal(15, 1, n),
        "bio_12": rng.normal(1200, 50, n),
        "presence": 1,
    })
    absc = pd.DataFrame({
        "x": rng.uniform(0, 2, n),
        "y": rng.uniform(42, 43, n),
        "bio_1":  rng.normal(5, 1, n),
        "bio_12": rng.normal(600, 50, n),
        "presence": 0,
    })
    df = pd.concat([absc, pres], ignore_index=True)
    return df, ["bio_1", "bio_12"]


def _fake_config() -> dict:
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    cfg = load_config(config_path)
    # Bloc plus petit pour que des folds variés apparaissent sur données factices
    cfg["modeling"]["block_size"] = 1.5 * 0.3 * 111_320  # ~0.3° de côté
    return cfg


def test_metrics():
    print("\n--- test compute_metrics + sdm_metrics ---")
    obs = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    pred = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.7, 0.8, 0.9, 0.6, 0.85])

    fav = sdm_metrics.favourability(pred, sdm_metrics.sample_prevalence(obs))
    print(f"  prévalence       = {sdm_metrics.sample_prevalence(obs):.3f}")
    print(f"  favourability[0] = {fav[0]:.3f}  favourability[-1] = {fav[-1]:.3f}")
    m = compute_metrics(obs, pred)
    print(f"  Sensitivity = {m['Sensitivity']:.3f}")
    print(f"  Boyce_Index = {m['Boyce_Index']:.3f}")
    print(f"  AUC_PR      = {m['AUC_PR']:.3f}")
    assert 0 <= m["Sensitivity"] <= 1
    assert -1 <= m["Boyce_Index"] <= 1
    assert 0 <= m["AUC_PR"] <= 1
    print("  OK")


def test_spatial_blocks():
    print("\n--- test make_spatial_blocks ---")
    df, _ = _make_fake_data()
    cfg = _fake_config()
    folds = make_spatial_blocks(df, cfg, seed=123)
    print(f"  folds : {folds}")
    assert len(folds) == len(df)
    assert set(np.unique(folds)).issubset(set(range(1, cfg["modeling"]["cv_k"] + 1)))
    print("  OK")


def test_glm():
    print("\n--- test fit_and_evaluate_glm ---")
    df, vars_sel = _make_fake_data()
    cfg = _fake_config()
    folds = make_spatial_blocks(df, cfg, seed=123)
    result = fit_and_evaluate_glm(df, vars_sel, folds, cfg)
    print(f"  termes retenus : {result['design_cols']}")
    print(f"  métriques      : {result['metrics']}")
    assert result["model"] is not None
    assert "Performance" in result["metrics"]
    print("  OK — GLM ajusté et évalué sans erreur.")


def test_rf():
    print("\n--- test fit_and_evaluate_rf ---")
    df, vars_sel = _make_fake_data()
    cfg = _fake_config()
    folds = make_spatial_blocks(df, cfg, seed=123)
    result = fit_and_evaluate_rf(df, vars_sel, folds, cfg)
    print(f"  best_params : {result['best_params']}")
    print(f"  métriques   : {result['metrics']}")
    assert result["model"] is not None
    assert "Performance" in result["metrics"]
    print("  OK — RF ajusté et évalué sans erreur.")


def test_gbm():
    print("\n--- test fit_and_evaluate_gbm ---")
    df, vars_sel = _make_fake_data()
    cfg = _fake_config()
    # Grille réduite pour un test rapide
    cfg["modeling"]["gbm_grid"] = {
        "n_trees": [50, 100], "interaction_depth": [1, 2],
        "shrinkage": [0.1], "n_minobsinnode": [5], "bag_fraction": [0.5],
    }
    folds = make_spatial_blocks(df, cfg, seed=123)
    result = fit_and_evaluate_gbm(df, vars_sel, folds, cfg)
    print(f"  best_params : {result['best_params']}")
    print(f"  métriques   : {result['metrics']}")
    assert result["model"] is not None
    assert "Performance" in result["metrics"]
    print("  OK — GBM ajusté et évalué sans erreur.")


def test_gam():
    print("\n--- test fit_and_evaluate_gam ---")
    df, vars_sel = _make_fake_data()
    cfg = _fake_config()
    folds = make_spatial_blocks(df, cfg, seed=123)
    result = fit_and_evaluate_gam(df, vars_sel, folds, cfg)
    print(f"  best_params : {result['best_params']}")
    print(f"  métriques   : {result['metrics']}")
    assert result["model"] is not None
    print("  OK — GAM ajusté et évalué sans erreur.")


def test_maxent():
    print("\n--- test fit_and_evaluate_maxent ---")
    df, vars_sel = _make_fake_data()
    cfg = _fake_config()
    folds = make_spatial_blocks(df, cfg, seed=123)
    result = fit_and_evaluate_maxent(df, vars_sel, folds, cfg)
    print(f"  best_params : {result['best_params']}")
    print(f"  métriques   : {result['metrics']}")
    assert result["model"] is not None
    print("  OK — MaxEnt ajusté et évalué sans erreur.")


def test_run_sdm_for_species():
    print("\n--- test run_sdm_for_species (end-to-end factice, n_loops=1) ---")
    import rasterio
    from rasterio.transform import from_bounds
    from src.utils import get_species_dir
    from src.sdm_modeling import run_sdm_for_species

    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    cfg = load_config(config_path)
    cfg["modeling"]["n_loops"] = 1
    cfg["modeling"]["block_size"] = 1.5 * 0.3 * 111_320
    cfg["modeling"]["gbm_grid"] = {
        "n_trees": [50], "interaction_depth": [1], "shrinkage": [0.1],
        "n_minobsinnode": [5], "bag_fraction": [0.5],
    }
    species = cfg["run"]["test_species"][0]
    species_dir = get_species_dir(species, cfg)

    # Petit raster 3 bandes (signal : favorabilité augmente avec bio_1/bio_12)
    bounds = (0.0, 42.0, 1.5, 43.0)
    H, W = 30, 40
    rng = np.random.default_rng(5)
    band_names = ["bio_1", "bio_5", "bio_12"]
    grid_y = np.linspace(0, 1, H)[:, None] * np.ones((1, W))
    data = np.stack([
        (10 + 8 * grid_y + rng.normal(0, 0.3, (H, W))),   # bio_1 gradient
        rng.normal(10, 2, (H, W)),                          # bio_5 bruit
        (800 + 600 * grid_y + rng.normal(0, 20, (H, W))),  # bio_12 gradient
    ], axis=0).astype(np.float32)
    transform = from_bounds(*bounds, W, H)
    raster_path = species_dir / "layers_cut_current_1km_test.tif"
    meta = {"driver": "GTiff", "dtype": "float32", "nodata": np.nan, "width": W,
            "height": H, "count": 3, "crs": "EPSG:4326", "transform": transform}
    with rasterio.open(raster_path, "w", **meta) as dst:
        dst.write(data)
        for i, n in enumerate(band_names, 1):
            dst.set_band_description(i, n)

    # Occurrences (zone nord = bio favorable) + selected_variables
    n = 25
    occ = pd.DataFrame({"lon": rng.uniform(0.0, 1.5, n), "lat": rng.uniform(42.6, 43.0, n)})
    write_csv_output(occ, species_dir / "final_occ_data.csv")
    write_csv_output(pd.DataFrame({"x": band_names}), species_dir / "selected_variables.csv")

    summary = run_sdm_for_species(species, cfg, layer_env_current=raster_path)
    print(f"  résumé : {summary}")

    # Vérifs des sorties
    expected = [
        "raw_evaluation_all_loop.csv", "raw_mean_evaluation.csv",
        "raw_mean_sd_evaluation.csv", "parameters_best_model_all_loop.csv",
        "variable_importance_all_loop.csv", "variable_importance_mean.csv",
    ]
    for f in expected:
        assert (species_dir / f).exists(), f"manquant : {f}"
    for algo in ["glm", "rf", "gbm", "gam", "mxt"]:
        assert (species_dir / "pred_models_current" / f"{algo}_mod1.pkl").exists(), f"pkl {algo}"
    maps = ["glm_fav1", "rf_fav1", "gbm_fav1", "gam_fav1", "mxt_pred1"]
    for m in maps:
        assert (species_dir / "pred_maps" / f"{m}.tif").exists(), f"tif {m}"

    ev = pd.read_csv(species_dir / "raw_evaluation_all_loop.csv", index_col=0)
    print(f"  colonnes raw_evaluation : {list(ev.columns)}")
    print("  OK — pipeline end-to-end : 5 .pkl + 5 .tif + 6 CSV produits.")


def main():
    test_metrics()
    test_spatial_blocks()
    test_glm()
    test_rf()
    test_gbm()
    test_gam()
    test_maxent()
    test_run_sdm_for_species()
    print("\n=== Tous les tests sdm_modeling passent ===")


if __name__ == "__main__":
    main()
