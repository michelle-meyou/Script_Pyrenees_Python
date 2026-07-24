"""
ensemble.py
-----------
Adaptation Python du script R "SDMs_endemic_species.R" (section 3, lignes 1955-2225)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]

Filtrage des modèles par Boyce Index, construction de l'ensemble médian, et
résumé des métriques d'évaluation des modèles retenus. Prend le relais de
sdm_modeling.py (qui produit raw_evaluation_all_loop.csv et pred_maps/*.tif).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol

from src import sdm_metrics
from src.utils import (
    get_species_dir,
    read_csv_safe,
    setup_logger,
    write_csv_output,
)

# Correspondance algorithme → préfixe de fichier carte (R l.1973-1987)
# Tous en "_fav" sauf MaxEnt en "_pred".
_ALGO_FILE_PREFIX = {
    "GBM": "gbm_fav",
    "RF":  "rf_fav",
    "GAM": "gam_fav",
    "MXT": "mxt_pred",
    "GLM": "glm_fav",
}

_METRICS = ["AUC_PR", "Boyce_Index", "Sensitivity"]
_MODELS  = ["GAM", "GBM", "GLM", "MXT", "RF"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_crossval(species_dir: Path) -> pd.DataFrame:
    """Charge raw_evaluation_all_loop.csv (R l.1967).

    Le R écrit ce CSV avec les noms de ligne = numéro de loop (1..n) dans une
    première colonne sans nom. On la lit en index 1-based pour reproduire
    l'accès crossval_results[i, "<COL>"].
    """
    csv = species_dir / "raw_evaluation_all_loop.csv"
    df = read_csv_safe(csv)
    # Première colonne = index de loop écrit par write.csv (R)
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.set_index(df.columns[0])
        df.index = range(1, len(df) + 1)  # forcer 1-based
    else:
        df.index = range(1, len(df) + 1)
    return df


# ---------------------------------------------------------------------------
# 1. Filtrage par Boyce Index  (R l.1955-1993)
# ---------------------------------------------------------------------------

def filter_models_by_boyce(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> list[Path]:
    """Filtre les cartes de prédiction selon le Boyce Index (< 0.5 ou NA exclus).

    Reproduit R l.1955-1993 :
    1. Liste les fichiers de pred_maps/ (hors Median_current_projection).
    2. Garde ceux dont le numéro de loop <= n_loops.
    3. Lit raw_evaluation_all_loop.csv ; pour chaque loop i et chaque algorithme,
       exclut la carte si <ALGO>_Boyce_Index est NA ou < boyce_threshold_ensemble.
    4. Sauvegarde la liste retenue → filtered_model_used_for_ensemble&projections.csv

    Retourne la liste des chemins de cartes retenues.
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    pred_dir    = species_dir / "pred_maps"
    n_loops     = config["modeling"]["n_loops"]
    boyce_thr   = config["modeling"]["boyce_threshold_ensemble"]

    if not pred_dir.exists():
        logger.error(f"[Filter] {pred_dir} introuvable.")
        return []

    # 1. Lister les cartes, exclure l'ensemble médian (R l.1956-1958)
    pred_files = [
        p for p in pred_dir.glob("*.tif")
        if "Median_current_projection" not in p.name
    ]

    # 2. Numéro de loop ≤ n_loops (R l.1960-1964)
    def loop_num(p: Path) -> int | None:
        m = re.search(r"_(?:fav|pred)(\d+)\.tif$", p.name)
        return int(m.group(1)) if m else None

    valid_files = [p for p in pred_files
                   if (ln := loop_num(p)) is not None and ln <= n_loops]

    # 3. Filtrage par Boyce Index (R l.1966-1989)
    crossval = _load_crossval(species_dir)

    for i in range(1, n_loops + 1):
        if i not in crossval.index:
            continue
        for algo, prefix in _ALGO_FILE_PREFIX.items():
            col = f"{algo}_Boyce_Index"
            boyce = crossval.loc[i, col] if col in crossval.columns else np.nan
            if pd.isna(boyce) or boyce < boyce_thr:
                # Exclure la carte <prefix><i>.tif (insensible à la casse, R tolower)
                target = f"{prefix}{i}".lower()
                before = len(valid_files)
                valid_files = [
                    p for p in valid_files
                    if not p.name.lower().startswith(target + ".")
                    and p.stem.lower() != target
                ]
                if len(valid_files) < before:
                    logger.info(
                        f"[Filter] Exclu {algo} loop {i} "
                        f"(Boyce={boyce} < {boyce_thr})."
                    )

    # 4. Sauvegarde (R l.1992-1993) — colonne 'x' avec les chemins (comme R)
    out_csv = species_dir / "filtered_model_used_for_ensemble&projections.csv"
    df_out = pd.DataFrame({"x": [str(p) for p in valid_files]})
    write_csv_output(df_out, out_csv)

    logger.info(
        f"[Filter] '{species}' : {len(valid_files)}/{len(pred_files)} cartes "
        f"retenues (Boyce ≥ {boyce_thr}) → {out_csv.name}"
    )

    # dat_evaluation_ensemble_modeling.csv (R l.2050-2057)
    # Fusionne les dat_*_loop_*.csv des loops retenues uniquement, déduplique (x, y)
    retained_loops = sorted({ln for p in valid_files if (ln := loop_num(p)) is not None})
    raw_dir = species_dir / "raw_data_modeling"
    if raw_dir.exists() and retained_loops:
        import pandas as _pd
        dat_frames = []
        for i in retained_loops:
            for pattern in [f"dat_env_const_loop_{i}.csv", f"dat_random_loop_{i}.csv"]:
                f = raw_dir / pattern
                if f.exists():
                    dat_frames.append(_pd.read_csv(f))
        if dat_frames:
            combined = _pd.concat(dat_frames, ignore_index=True).drop_duplicates(subset=["x", "y"])
            combined.to_csv(raw_dir / "dat_evaluation_ensemble_modeling.csv", index=True)
            logger.info(
                f"[Filter] dat_evaluation_ensemble_modeling.csv : "
                f"{len(combined)} lignes ({len(retained_loops)} loop(s) retenue(s))."
            )

    return valid_files


# ---------------------------------------------------------------------------
# 2. Ensemble médian  (R l.1995-2074)
# ---------------------------------------------------------------------------

def compute_median_ensemble(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Construit l'ensemble médian des cartes retenues + variance + seuil maxSSS.

    Reproduit R l.1995-2074 :
    1. Charge les cartes filtrées (filtered_model_used_for_ensemble&projections.csv).
    2. Calcule la médiane pixel-à-pixel → Median_current_projection.tif (R l.2003/2030).
    3. Calcule la variance pixel-à-pixel, identifie les cellules à variance ≥ 0.05
       (R l.2004-2006).
    4. Produit la figure Appendix_D_Median_current_projection.pdf (R l.2015-2027).
    5. Calcule le seuil maxSSS de l'ensemble sur les données de modélisation
       (R l.2062-2074).

    Retourne {median_path, maxSSS_threshold, n_maps} ou None.
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    pred_dir    = species_dir / "pred_maps"
    filt_csv    = species_dir / "filtered_model_used_for_ensemble&projections.csv"

    if not filt_csv.exists():
        logger.error(f"[Median] {filt_csv} introuvable — lancer filter_models_by_boyce.")
        return None

    filtered_files = [Path(p) for p in read_csv_safe(filt_csv)["x"].tolist()]
    filtered_files = [p for p in filtered_files if p.exists()]

    if not filtered_files:
        logger.warning(f"[Median] Aucune carte retenue pour '{species}'.")
        return None

    # 1-2. Empilement + médiane / variance (R l.1995-2004)
    arrays = []
    profile = None
    ref_shape = None
    for fp in filtered_files:
        if not fp.exists():
            logger.warning(f"[Median] Carte absente, ignorée : {fp.name}")
            continue
        with rasterio.open(fp) as src:
            arr = src.read(1).astype(float)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            if ref_shape is None:
                ref_shape = arr.shape
                profile = src.profile.copy()
            elif arr.shape != ref_shape:
                logger.warning(f"[Median] Shape incompatible ({arr.shape} vs {ref_shape}), ignorée : {fp.name}")
                continue
            arrays.append(arr)

    if not arrays:
        logger.error(f"[Median] Aucune carte valide pour '{species}'.")
        return None

    stack = np.stack(arrays, axis=0)  # (n_maps, H, W)
    median_map = np.nanmedian(stack, axis=0)
    var_map    = np.nanvar(stack, axis=0)

    # 3. Cellules à forte variance (R l.2005)
    high_var_mask = var_map >= 0.05
    n_high_var = int(np.nansum(high_var_mask))

    # 2bis. Sauvegarde Median_current_projection.tif (R l.2030)
    profile.update(dtype="float32", count=1, compress="lzw")
    median_path = pred_dir / "Median_current_projection.tif"
    with rasterio.open(median_path, "w", **profile) as dst:
        dst.write(median_map.astype(np.float32), 1)
        dst.set_band_description(1, "median")

    logger.info(
        f"[Median] '{species}' : médiane sur {len(filtered_files)} cartes "
        f"→ {median_path.name} ({n_high_var} cellules variance ≥ 0.05)."
    )

    # 5. Seuil maxSSS de l'ensemble (R l.2062-2074)
    maxsss = _ensemble_maxsss_threshold(species, config, median_path, logger)

    # 4. Figure PDF (R l.2015-2027)
    _plot_median_pdf(species, config, median_map, var_map, high_var_mask,
                     median_path, logger)

    return {
        "median_path": median_path,
        "maxSSS_threshold": maxsss,
        "n_maps": len(filtered_files),
    }


def _ensemble_maxsss_threshold(
    species: str,
    config: dict,
    median_path: Path,
    logger: logging.Logger,
) -> float | None:
    """Seuil maxSSS de l'ensemble médian (R l.2062-2074).

    Charge les données de modélisation (dat_*_loop_*.csv), déduplique sur (x, y),
    extrait la valeur médiane du raster à ces points, calcule le seuil maxSSS.
    """
    species_dir = get_species_dir(species, config)
    raw_dir = species_dir / "raw_data_modeling"
    if not raw_dir.exists():
        logger.warning("[Median] raw_data_modeling absent — seuil maxSSS ignoré.")
        return None

    # Combiner toutes les tables de modélisation, dédupliquer sur (x, y) (R l.2050-2057)
    frames = [pd.read_csv(f) for f in sorted(raw_dir.glob("dat_*_loop_*.csv"))]
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["x", "y"])

    # Extraire la valeur médiane prédite aux points (R l.2063-2067)
    with rasterio.open(median_path) as src:
        rows, cols = rowcol(src.transform, combined["x"].values, combined["y"].values)
        rows = np.clip(np.array(rows, dtype=int), 0, src.height - 1)
        cols = np.clip(np.array(cols, dtype=int), 0, src.width - 1)
        band = src.read(1).astype(float)
        if src.nodata is not None:
            band[band == src.nodata] = np.nan
        pred_median = band[rows, cols]

    combined = combined.assign(pred_median=pred_median).dropna(subset=["pred_median"])
    if combined.empty:
        return None

    thr = sdm_metrics.max_sss_threshold(
        combined["presence"].values, combined["pred_median"].values
    )
    logger.info(f"[Median] '{species}' : seuil maxSSS de l'ensemble = {thr:.4f}")
    return thr


def _plot_median_pdf(
    species: str,
    config: dict,
    median_map: np.ndarray,
    var_map: np.ndarray,
    high_var_mask: np.ndarray,
    median_path: Path,
    logger: logging.Logger,
) -> None:
    """Figure de la carte de suitabilité médiane (R l.2015-2027)."""
    import matplotlib.pyplot as plt

    species_dir = get_species_dir(species, config)
    pdf_path = species_dir / "Appendix_D_Median_current_projection.pdf"

    try:
        with rasterio.open(median_path) as src:
            extent = [src.bounds.left, src.bounds.right,
                      src.bounds.bottom, src.bounds.top]

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(median_map, extent=extent, origin="upper",
                       cmap="viridis", vmin=0, vmax=1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.7)
        cbar.set_label("Bioclimatic Suitability", fontweight="bold")

        # Cellules à forte variance — carrés noirs (R l.2018)
        if np.nansum(high_var_mask) > 0:
            with rasterio.open(median_path) as src:
                hv_rows, hv_cols = np.where(high_var_mask)
                xs, ys = rasterio.transform.xy(src.transform, hv_rows, hv_cols)
            ax.scatter(xs, ys, s=2, c="black", marker="s",
                       label="Variability >=5% among predictions", zorder=4)

        # Points d'observation terrain — carrés rouges (R l.2020)
        occ_file = species_dir / "final_occ_data.csv"
        if occ_file.exists():
            occ = read_csv_safe(occ_file)
            ax.scatter(occ["lon"], occ["lat"], s=4, c="red", marker="s",
                       label="Field observation", zorder=5)

        ax.set_title(
            f"Current bioclimatic suitability in the Pyrenees for {species}",
            fontstyle="italic", fontweight="bold",
        )

        # Légende en bas (R style)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05),
                  ncol=2, frameon=False, fontsize=9,
                  title="Symbols:", title_fontsize=10)

        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"[Median] Figure sauvegardée : {pdf_path.name}")
    except Exception as exc:
        logger.warning(f"[Median] Échec génération PDF : {exc}")


# ---------------------------------------------------------------------------
# 3. Résumé des métriques filtrées  (R l.2122-2225)
# ---------------------------------------------------------------------------

def summarize_filtered_evaluation(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Résume les métriques d'évaluation des modèles retenus (filtrés Boyce).

    Reproduit R l.2122-2225 :
    1. Extrait les numéros de loop par algorithme depuis les fichiers filtrés.
    2. Pour chaque (algo, métrique), calcule la moyenne sur les loops retenus
       → Figure_4AB_data_filtered_mean_evaluation.csv (R l.2164)
    3. Idem avec moyenne ET écart-type → Filtered_mean_sd_evaluation.csv (R l.2225)

    Retourne {mean_df, mean_sd_df}.
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    filt_csv    = species_dir / "filtered_model_used_for_ensemble&projections.csv"

    if not filt_csv.exists():
        logger.error(f"[Summary] {filt_csv} introuvable.")
        return None

    filtered_files = read_csv_safe(filt_csv)["x"].tolist()
    crossval = _load_crossval(species_dir)

    # 1. Indices (numéros de loop) par algorithme (R l.2124-2135)
    def extract_indices(prefix: str) -> list[int]:
        idx = []
        for f in filtered_files:
            name = Path(f).name.lower()
            m = re.search(rf"{prefix}(\d+)\.tif$", name)
            if m:
                idx.append(int(m.group(1)))
        return sorted(idx)

    indices = {
        "GAM": extract_indices("gam_fav"),
        "GBM": extract_indices("gbm_fav"),
        "GLM": extract_indices("glm_fav"),
        "MXT": extract_indices("mxt_pred"),
        "RF":  extract_indices("rf_fav"),
    }

    # 2-3. Moyennes (et SD) par (algo, métrique) (R l.2138-2222)
    rows_mean, rows_mean_sd = [], []
    for model in _MODELS:
        idx = indices[model]
        for metric in _METRICS:
            col = f"{model}_{metric}"
            label = f"{model}_{metric}"
            if idx and col in crossval.columns:
                vals = crossval.loc[crossval.index.isin(idx), col].values
                mean_v = float(np.nanmean(vals)) if len(vals) else np.nan
                sd_v   = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else np.nan
            else:
                mean_v, sd_v = np.nan, np.nan
            rows_mean.append({"Metric": label, "Mean": mean_v})
            rows_mean_sd.append({"Metric": label, "Mean": mean_v, "SD": sd_v})

    mean_df    = pd.DataFrame(rows_mean)
    mean_sd_df = pd.DataFrame(rows_mean_sd)

    # Sauvegardes (mêmes noms que R)
    write_csv_output(mean_df,
                     species_dir / "Figure_4AB_data_filtered_mean_evaluation.csv")
    write_csv_output(mean_sd_df,
                     species_dir / "Filtered_mean_sd_evaluation.csv")

    # Figure_3AB : moyennes sur TOUS les loops (non filtrés) — R l.2548
    rows_3ab = []
    for model in _MODELS:
        for metric in _METRICS:
            col = f"{model}_{metric}"
            if col in crossval.columns:
                mean_v = float(np.nanmean(crossval[col].values))
            else:
                mean_v = np.nan
            rows_3ab.append({"Metric": f"{model}_{metric}", "Mean": mean_v})
    mean_3ab_df = pd.DataFrame(rows_3ab)
    write_csv_output(mean_3ab_df,
                     species_dir / "Figure_3AB_data_filtered_mean_evaluation.csv")

    logger.info(
        f"[Summary] '{species}' : résumés filtrés sauvegardés "
        f"(Figure_4AB_data_filtered_mean_evaluation.csv, Filtered_mean_sd_evaluation.csv)."
    )
    return {"mean_df": mean_df, "mean_sd_df": mean_sd_df}
