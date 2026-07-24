"""
projections.py
--------------
Adaptation Python du script R "SDMs_endemic_species.R" (sections 2-3,
lignes 670-750 [MESS] et 2227-2454 [projections futures + surfaces favorables])
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]

Contenu de cette première étape :
- compute_mess()            : MESS par SSP × période (R l.684-748)
- calculate_suitable_area() : surface favorable en km² au seuil maxSSS (R l.2407-2413)
- project_to_future()       : projection des modèles retenus + Fav + médiane (R l.2252-2335)
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
from shapely.geometry import mapping

from src.utils import (
    get_species_dir,
    load_study_area,
    read_csv_safe,
    setup_logger,
)

# Rayon terrestre moyen (m) pour le calcul de surface géodésique
_EARTH_RADIUS_M = 6_371_007.181


# ===========================================================================
# 1. MESS — Multivariate Environmental Similarity Surface (R l.670-748)
# ===========================================================================

def _messi(p: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Similarité MESS d'UNE variable (Elith et al. 2010), portage de dismo/predicts::mess.

    Reproduit l'algorithme `.messi` de dismo (utilisé par predicts::mess) :

        f   = 100 * (rang d'insertion de p dans ref trié) / n_ref
        res = 2*f                       si f <= 50
            = 200 - 2*f                 si f  > 50
        res = 100 * (p - min_ref)/(max_ref - min_ref)   si p < min_ref
        res = 100 * (max_ref - p)/(max_ref - min_ref)   si p > max_ref

    Interprétation :
    - res = 100  → p tombe à la médiane de la distribution de référence
    - res = 0    → p est exactement aux bornes (min ou max) de la référence
    - res < 0    → p est HORS de l'intervalle de référence (extrapolation)

    Paramètres
    ----------
    p   : valeurs à projeter (cellules futures) — vecteur 1D
    ref : valeurs de référence (cellules actuelles) pour cette variable — vecteur 1D
    """
    ref = ref[~np.isnan(ref)]
    n = len(ref)
    if n == 0:
        return np.full_like(p, np.nan, dtype=float)

    ref_sorted = np.sort(ref)
    minv, maxv = ref_sorted[0], ref_sorted[-1]
    rng = maxv - minv

    # f = 100 * findInterval(p, sort(ref)) / n
    f = 100.0 * np.searchsorted(ref_sorted, p, side="right") / n

    res = 2.0 * f
    mask_hi = f > 50.0
    res[mask_hi] = 200.0 - res[mask_hi]

    if rng > 0:
        below = p < minv
        above = p > maxv
        res[below] = 100.0 * (p[below] - minv) / rng
        res[above] = 100.0 * (maxv - p[above]) / rng
    else:
        # référence constante : tout point différent est une extrapolation
        res[p != minv] = -np.inf

    res[np.isnan(p)] = np.nan
    return res


def compute_mess(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Calcule le MESS pour chaque SSP × période et sauvegarde les rasters reclassés.

    Reproduit R l.708-748 :
    - Référence x = couches actuelles[[vars_sel]] (layers_cut_current_1km.tif)
    - Pour chaque (scenario, period) : v = valeurs futures[[vars_sel]]
    - MESS par cellule = min sur les variables de _messi (full = FALSE)
    - Reclass : valeurs >= 0 → NA (R l.734 : seules les zones d'extrapolation
      MESS < 0 sont pertinentes)
    - Sortie : outputs/<species>/MESS_layers/mess_<scenario>_<period>.tif

    Retourne {"<ssp>_<period>": chemin_tif}.
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir   = get_species_dir(species, config)
    out_dir       = Path(config["paths"]["output_dir"])
    current_path  = out_dir / "layers_cut_current_1km.tif"
    future_dir    = out_dir / "future_median_layers_1km"
    vars_file     = species_dir / "selected_variables.csv"
    mess_folder   = species_dir / "MESS_layers"
    mess_folder.mkdir(parents=True, exist_ok=True)

    if not current_path.exists() or not vars_file.exists():
        logger.error(f"[MESS] Couches actuelles ou variables manquantes pour '{species}'.")
        return {}

    vars_sel = read_csv_safe(vars_file).iloc[:, 0].tolist()
    ssps     = config["environment"]["ssps"]
    periods  = config["environment"]["periods"]

    study_area = load_study_area(config)
    shapes = [mapping(g) for g in study_area.geometry]

    # Charge la référence (couches actuelles) cropée à la zone d'étude (comme R)
    with rasterio.open(current_path) as src:
        cur_descs = [src.descriptions[i] if src.descriptions[i] else f"bio_{i+1}"
                     for i in range(src.count)]
        cur_idx = {name: i for i, name in enumerate(cur_descs)}
        cur_data, _ = rasterio.mask.mask(src, shapes, crop=True)
        cur_data = cur_data.astype(float)
        if src.nodata is not None:
            cur_data[cur_data == src.nodata] = np.nan

    use_vars = [v for v in vars_sel if v in cur_idx]
    ref_per_var = {v: cur_data[cur_idx[v]].ravel() for v in use_vars}

    produced: dict[str, Path] = {}

    for period in periods:
        for scenario in ssps:
            fpath = future_dir / f"median_layers_{scenario}_{period}.tif"
            if not fpath.exists():
                logger.warning(f"[MESS] Couche future absente : {fpath.name}")
                continue

            # Crop de la couche future à la zone d'étude (R l.728)
            with rasterio.open(fpath) as fsrc:
                fdescs = [fsrc.descriptions[i] if fsrc.descriptions[i] else f"bio_{i+1}"
                          for i in range(fsrc.count)]
                fidx = {name: i for i, name in enumerate(fdescs)}
                fut_img, fut_transform = rasterio.mask.mask(fsrc, shapes, crop=True)
                fut_meta = fsrc.meta.copy()
                if fsrc.nodata is not None:
                    fut_img = fut_img.astype(float)
                    fut_img[fut_img == fsrc.nodata] = np.nan

            H, W = fut_img.shape[1], fut_img.shape[2]

            # MESS = min sur les variables de _messi (R full=FALSE)
            mess_min = np.full((H * W,), np.inf, dtype=float)
            for v in use_vars:
                if v not in fidx:
                    continue
                p_vals = fut_img[fidx[v]].astype(float).ravel()
                similarity = _messi(p_vals, ref_per_var[v])
                mess_min = np.fmin(mess_min, similarity)

            mess_min[np.isinf(mess_min)] = np.nan
            mess_grid = mess_min.reshape(H, W)

            # Reclass : >= 0 → NA (R l.734)
            mess_grid = np.where(mess_grid >= 0, np.nan, mess_grid)

            out_meta = fut_meta.copy()
            out_meta.update({
                "driver": "GTiff", "count": 1, "dtype": "float32",
                "height": H, "width": W, "transform": fut_transform,
                "nodata": np.nan, "compress": "lzw",
            })
            out_path = mess_folder / f"mess_{scenario}_{period}.tif"
            with rasterio.open(out_path, "w", **out_meta) as dst:
                dst.write(mess_grid.astype(np.float32), 1)
                dst.set_band_description(1, "MESS")

            produced[f"{scenario}_{period}"] = out_path
            logger.info(f"[MESS] '{species}' : {out_path.name} sauvegardé.")

    return produced


# ===========================================================================
# 2. Surface favorable (R l.2402-2454)
# ===========================================================================

def _cell_area_km2(transform, height: int, width: int, crs) -> np.ndarray:
    """Surface (km²) de chaque cellule, géodésique si CRS géographique.

    Reproduit terra::expanse(..., unit="km") qui tient compte de la latitude
    pour les rasters en degrés (lon/lat). Surface d'une cellule entre deux
    latitudes (formule de la calotte sphérique) :
        A = R² · Δλ · (sin φ_haut − sin φ_bas)
    Pour un CRS projeté (mètres), surface = |pixel_x · pixel_y| / 1e6.
    """
    px_w = transform.a
    px_h = transform.e  # négatif en général

    is_geographic = crs is not None and crs.is_geographic
    if not is_geographic:
        area = abs(px_w * px_h) / 1e6  # m² → km²
        return np.full((height, width), area, dtype=float)

    # CRS géographique : surface variable selon la latitude (par ligne)
    dlon_rad = math.radians(abs(px_w))
    row_areas = np.empty(height, dtype=float)
    for r in range(height):
        lat_top = transform.f + px_h * r
        lat_bot = transform.f + px_h * (r + 1)
        phi_top = math.radians(lat_top)
        phi_bot = math.radians(lat_bot)
        a = (_EARTH_RADIUS_M ** 2) * dlon_rad * abs(math.sin(phi_top) - math.sin(phi_bot))
        row_areas[r] = a / 1e6  # m² → km²
    return np.repeat(row_areas[:, None], width, axis=1)


def calculate_suitable_area(
    raster_path: str | Path,
    threshold: float,
    save_binarised_to: str | Path | None = None,
) -> float:
    """Surface favorable (km²) : cellules >= seuil maxSSS.

    Reproduit R l.2407-2413 (calculate_suitable_area) :
    - Binarise : cellules >= threshold → 1, sinon NA
    - Surface = expanse(as.polygons(...), unit="km")
      → ici : somme des surfaces géodésiques des cellules favorables

    Si save_binarised_to est fourni, sauvegarde aussi le raster binarisé 1/0
    (reproduit calculate_and_save_thresholded_raster, R l.2425-2429).

    Retourne la surface favorable en km².
    """
    raster_path = Path(raster_path)
    with rasterio.open(raster_path) as src:
        data = src.read(1).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        transform = src.transform
        crs = src.crs
        profile = src.profile.copy()

    suitable = data >= threshold  # NaN >= x → False (cellules NA exclues)
    cell_areas = _cell_area_km2(transform, data.shape[0], data.shape[1], crs)
    area_km2 = float(np.nansum(cell_areas[suitable]))

    if save_binarised_to is not None:
        # Raster binaire 1/0 (R l.2427 : >= seuil → 1, sinon 0)
        binar = np.where(np.isnan(data), np.nan, np.where(suitable, 1.0, 0.0))
        out_path = Path(save_binarised_to)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        profile.update(dtype="float32", count=1, compress="lzw")
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(binar.astype(np.float32), 1)

    return area_km2


# ===========================================================================
# 3. project_to_future — EN ATTENTE DE VALIDATION (R l.2252-2300)
# ===========================================================================
#
# Logique de favorabilité (fonction fuzzySim::Fav du script R, Real et al. 2006)
# ----------------------------------------------------------------------------
# La favorabilité retire l'effet de la prévalence de l'échantillon des
# probabilités prédites, rendant comparables des modèles à prévalences
# différentes. Formule (Real, Barbosa & Vargas 2006) :
#
#       F = (P / (1 - P)) / ( n1/n0  +  P / (1 - P) )
#
#   où  P     = probabilité prédite par le modèle sur la cellule future
#       n1/n0 = ratio prévalence/(1-prévalence) de l'échantillon d'entraînement
#             = sample_preval / (1 - sample_preval)
#
# → Déjà implémentée et testée dans src/sdm_metrics.favourability().
#
# Logique de projection future (R l.2252-2300) prévue pour project_to_future :
#   1. Charger les modèles retenus (.pkl) listés dans
#      filtered_model_used_for_ensemble&projections.csv
#   2. Pour chaque couche future median_layers_<ssp>_<period>.tif (16 combinaisons),
#      crop zone d'étude, standardiser les noms de bandes.
#   3. Prédire avec chaque modèle retenu :
#        - MXT : predict cloglog (PAS de conversion Fav — R l.2267)
#        - GLM/GAM/GBM : predict response → Fav (prévalence du modèle)
#        - RF : predict prob classe "1" → Fav
#   4. Empiler les cartes Fav des modèles retenus → médiane (R l.2297-2300)
#      par combinaison SSP×période.
#   5. Sauvegarder pred_maps_futur_<period>/<ssp>_<period>_median.tif (R l.2317-2335).
#
# ⚠️ Conformément à ta consigne, je n'implémente PAS encore project_to_future :
#    je te demande de valider la formule Fav et la logique ci-dessus avant.
# ----------------------------------------------------------------------------

# Contrat de sérialisation des modèles (.pkl) attendu par project_to_future,
# que sdm_modeling devra produire via joblib.dump :
#   payload = {
#       "algo":        "GLM" | "GAM" | "GBM" | "RF" | "MXT",
#       "model":       estimateur ajusté,
#       "vars_sel":    list[str]  (noms des variables, = bandes du raster),
#       "prevalence":  float      (prévalence d'échantillon du modèle final),
#       "design_cols": list[str]  (GLM uniquement : termes retenus par stepAIC),
#   }
# Convention de nommage (R l.2231) : <algo>_mod<i>.pkl dans pred_models_current/.


def _predict_proba_on_matrix(payload: dict, X: pd.DataFrame) -> np.ndarray:
    """Prédit la probabilité/suitabilité d'un modèle sur une matrice de variables.

    Dispatche selon payload["algo"] (R l.2265-2283) :
      - MXT : suitabilité cloglog directe (elapid .predict)
      - RF / GBM : proba de la classe présence (predict_proba[:, 1])
      - GAM : proba (pyGAM predict_proba / predict_mu)
      - GLM : matrice poly2 + interactions (design_cols) puis predict (statsmodels)
    """
    algo = payload["algo"]
    model = payload["model"]
    vars_sel = payload["vars_sel"]

    if algo == "MXT":
        # elapid MaxentModel.predict → suitabilité cloglog (PAS de Fav, R l.2267)
        return np.asarray(model.predict(X[vars_sel])).ravel()

    if algo in ("RF", "GBM"):
        return model.predict_proba(X[vars_sel])[:, 1]

    if algo == "GAM":
        X_gam = X[vars_sel].values if hasattr(X, "values") else np.asarray(X[vars_sel])
        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(X_gam)).ravel()
        return np.asarray(model.predict_mu(X_gam)).ravel()

    if algo == "GLM":
        import statsmodels.api as sm
        from src.sdm_modeling import _build_glm_design
        design_cols = payload["design_cols"]
        X_design = _build_glm_design(X, vars_sel)
        X_pred = sm.add_constant(X_design[design_cols], has_constant="add")
        return np.asarray(model.predict(X_pred)).ravel()

    raise ValueError(f"Algorithme inconnu : {algo}")


def _predict_model_on_raster(payload: dict, raster_path: Path, study_shapes) -> np.ndarray:
    """Applique un modèle à une couche raster future → carte de favorabilité (ou cloglog MXT).

    Reproduit R l.2267-2282 : prédiction sur le raster, puis conversion en
    favorabilité (Fav, Real et al. 2006) sauf pour MXT (cloglog conservé).
    Retourne un tableau 2D (H, W) avec NaN hors zone valide.
    """
    from src import sdm_metrics

    with rasterio.open(raster_path) as src:
        img, transform = rasterio.mask.mask(src, study_shapes, crop=True)
        descs = [src.descriptions[i] if src.descriptions[i] else f"bio_{i+1}"
                 for i in range(src.count)]
        nodata = src.nodata

    img = img.astype(float)
    if nodata is not None:
        img[img == nodata] = np.nan

    n_bands, H, W = img.shape
    band_idx = {name: i for i, name in enumerate(descs)}

    # Matrice (cellules × variables) pour les cellules valides
    flat = {name: img[band_idx[name]].ravel() for name in payload["vars_sel"]
            if name in band_idx}
    X = pd.DataFrame(flat)
    valid = ~X.isna().any(axis=1).values

    out = np.full(H * W, np.nan, dtype=float)
    if valid.sum() > 0:
        proba = _predict_proba_on_matrix(payload, X.loc[valid])
        if payload["algo"] == "MXT":
            out[valid] = proba  # cloglog, pas de Fav (R l.2267)
        else:
            out[valid] = sdm_metrics.favourability(proba, payload["prevalence"])

    return out.reshape(H, W), transform


def project_to_future(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Projette les modèles retenus sur les climats futurs et calcule la médiane.

    Reproduit R l.2252-2335 :
    1. Charge les modèles retenus (.pkl) listés dans
       filtered_model_used_for_ensemble&projections.csv (noms <algo>_mod<i>).
    2. Pour chaque couche future median_layers_<ssp>_<period>.tif :
       crop zone d'étude, prédiction par modèle, conversion Fav (sauf MXT cloglog).
    3. Médiane des cartes des modèles retenus → carte par combinaison SSP×période
       (R l.2297-2300).
    4. Sauvegarde pred_maps_futur_<period>/<ssp>_<period>_median.tif (R l.2317-2335).

    Note de fidélité : le R écrase la carte par algorithme s'il y a plusieurs loops
    retenus pour un même algo (quirk de la boucle assign()). Ici on empile TOUTES
    les cartes retenues avant la médiane (identique pour n_loops=1, plus correct
    sinon). Voir migration_notes.md.

    Retourne {"<ssp>_<period>": chemin_tif}.
    """
    if logger is None:
        logger = setup_logger(species, config)

    import joblib

    species_dir   = get_species_dir(species, config)
    models_folder = species_dir / "pred_models_current"
    future_dir    = Path(config["paths"]["output_dir"]) / "future_median_layers_1km"
    filt_csv      = species_dir / "filtered_model_used_for_ensemble&projections.csv"
    ssps    = config["environment"]["ssps"]
    periods = config["environment"]["periods"]

    if not filt_csv.exists():
        logger.error(f"[Project] {filt_csv} introuvable — lancer filter_models_by_boyce.")
        return {}

    # 1. Modèles retenus : <algo>_fav<i>/<algo>_pred<i> → <algo>_mod<i> (R l.2231)
    filtered_files = read_csv_safe(filt_csv)["x"].tolist()
    retained_model_names = [
        Path(f).stem.lower().replace("fav", "mod").replace("pred", "mod")
        for f in filtered_files
    ]

    payloads = []
    for name in retained_model_names:
        pkl = models_folder / f"{name}.pkl"
        if pkl.exists():
            payloads.append(joblib.load(pkl))
        else:
            logger.warning(f"[Project] Modèle manquant : {pkl.name}")

    if not payloads:
        logger.error(f"[Project] Aucun modèle retenu chargé pour '{species}'.")
        return {}

    study_area = load_study_area(config)
    shapes = [mapping(g) for g in study_area.geometry]

    produced: dict[str, Path] = {}

    for ssp in ssps:
        for period in periods:
            fpath = future_dir / f"median_layers_{ssp}_{period}.tif"
            if not fpath.exists():
                logger.warning(f"[Project] Couche future absente : {fpath.name}")
                continue

            # 2. Prédiction de chaque modèle retenu (R l.2265-2287)
            fav_maps, transform = [], None
            for payload in payloads:
                fav_map, transform = _predict_model_on_raster(payload, fpath, shapes)
                fav_maps.append(fav_map)

            # 3. Médiane sur les modèles retenus (R l.2297-2300)
            stack = np.stack(fav_maps, axis=0)
            median_map = np.nanmedian(stack, axis=0).astype(np.float32)

            # 4. Sauvegarde (R l.2304-2335)
            out_folder = species_dir / f"pred_maps_futur_{period}"
            out_folder.mkdir(parents=True, exist_ok=True)
            out_path = out_folder / f"{ssp}_{period}_median.tif"

            with rasterio.open(fpath) as src:
                profile = src.profile.copy()
            H, W = median_map.shape
            profile.update({
                "driver": "GTiff", "count": 1, "dtype": "float32",
                "height": H, "width": W, "transform": transform,
                "nodata": np.nan, "compress": "lzw",
            })
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(median_map, 1)
                dst.set_band_description(1, "median")

            produced[f"{ssp}_{period}"] = out_path
            logger.info(
                f"[Project] '{species}' {ssp}/{period} : médiane sur "
                f"{len(fav_maps)} modèle(s) → {out_path.name}"
            )

    return produced
