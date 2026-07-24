"""
sdm_modeling.py
---------------
Adaptation Python du script R "SDMs_endemic_species.R" (section 3, lignes 1115-1953)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]

Périmètre : préparation des données, blocs spatiaux, métriques, et ajustement
des 5 algorithmes (GLM, RF, GBM, GAM, MXT) avec grid-search et évaluation par
validation croisée spatiale. S'arrête à l'agrégation des CSV (R l.1953).
Le filtrage Boyce et l'ensemble médian (R l.1955-2120) sont dans ensemble.py.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import statsmodels.api as sm
from rasterio.transform import rowcol, xy as rasterio_xy

from src import sdm_metrics
from src.data_environment import _grid_records
from src.utils import (
    get_species_dir,
    read_csv_safe,
    setup_logger,
    timer,
    write_csv_output,
)

# Métriques évaluées (R l.1200)
MEASURES = ["Sensitivity", "Boyce_Index", "AUC_PR"]


# ===========================================================================
# A — Préparation de la table de modélisation  (R l.1165-1196)
# ===========================================================================

def _sample_env_const_pseudoabs(
    layer_env_current: Path,
    presences: pd.DataFrame,
    n: int,
    vars_for_constraint: list[str],
    seed: int = 123,
) -> pd.DataFrame:
    """Génère des pseudo-absences sous contrainte environnementale (env_const).

    Reproduit fidèlement flexsdm::sample_pseudoabs(method="env_const") :
    1. inv_bio() : construit un modèle Bioclim (enveloppe par percentiles) sur
       les présences, prédit la suitabilité sur chaque cellule du raster, et
       retourne un masque des zones à faible suitabilité (< 0.1).
    2. sample_background(random) : échantillonne UNIFORMÉMENT dans ce masque.

    Le modèle Bioclim calcule pour chaque variable le percentile de la valeur
    dans la distribution des présences. La suitabilité d'une cellule est
    min(2 * min(pctile, 1-pctile)) sur toutes les variables. Les cellules
    avec suitabilité < 0.1 sont celles où au moins une variable sort de
    l'intervalle [5e, 95e percentile] des présences.
    """
    rng = np.random.default_rng(seed)

    with rasterio.open(layer_env_current) as src:
        data = src.read().astype(float)
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
        descs = [
            src.descriptions[i] if src.descriptions[i] else f"bio_{i+1}"
            for i in range(src.count)
        ]
        lons = presences["lon"].values
        lats = presences["lat"].values
        rows, cols = rowcol(src.transform, lons, lats)
        rows = np.clip(np.array(rows, dtype=int), 0, src.height - 1)
        cols = np.clip(np.array(cols, dtype=int), 0, src.width - 1)

        band_idx = {name: i for i, name in enumerate(descs)}
        use_vars = [v for v in vars_for_constraint if v in band_idx]

        H, W = data.shape[1], data.shape[2]
        valid = np.ones((H, W), dtype=bool)
        for v in use_vars:
            valid &= ~np.isnan(data[band_idx[v]])

        # --- Bioclim suitability (inv_bio) ---
        # Pour chaque variable, calculer le percentile de chaque cellule
        # dans la distribution des présences, puis suitabilité Bioclim.
        bioclim_suit = np.ones((H, W), dtype=float)
        for v in use_vars:
            bi = band_idx[v]
            pres_vals = data[bi, rows, cols]
            pres_vals = pres_vals[~np.isnan(pres_vals)]
            if len(pres_vals) == 0:
                continue
            pres_sorted = np.sort(pres_vals)
            n_pres = len(pres_sorted)
            # Percentile de chaque cellule dans la distribution des présences
            cell_vals = data[bi]
            pctile = np.searchsorted(pres_sorted, cell_vals, side="right") / n_pres
            # Suitabilité Bioclim par variable : 2 * min(pctile, 1-pctile)
            var_suit = 2.0 * np.minimum(pctile, 1.0 - pctile)
            # Suitabilité globale = min sur les variables
            bioclim_suit = np.fmin(bioclim_suit, var_suit)

        bioclim_suit[~valid] = np.nan

        # Masque inv_bio : zones à faible suitabilité (< 0.1)
        low_suit_mask = valid & (bioclim_suit < 0.1)

        # Exclure les cellules de présence
        pres_mask = np.zeros((H, W), dtype=bool)
        pres_mask[rows, cols] = True
        cand_mask = low_suit_mask & ~pres_mask

        cand_rows, cand_cols = np.where(cand_mask)

        if len(cand_rows) == 0:
            # Repli : toutes les cellules valides hors présences
            cand_rows, cand_cols = np.where(valid & ~pres_mask)

        # Échantillonnage UNIFORME (random) dans la zone masquée
        n_take = min(n, len(cand_rows))
        chosen = rng.choice(len(cand_rows), size=n_take, replace=False)
        sel_rows = cand_rows[chosen]
        sel_cols = cand_cols[chosen]

        xs, ys = rasterio_xy(src.transform, sel_rows, sel_cols)

    return pd.DataFrame({"lon": np.asarray(xs), "lat": np.asarray(ys)})


def build_modeling_table(
    species: str,
    layer_env_current: Path,
    config: dict,
    loop_index: int,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Construit les tables de modélisation pour une itération.

    Reproduit R l.1165-1196 :
    1. gridRecords(présences) → dat_presence (colonne 'presence' = 1)
    2. sample_pseudoabs(env_const, n = nrow(dat_presence)) → pseudo-absences
    3. gridRecords(pseudo-absences) → dat_absence (colonne 'presence' = 0)
    4. dat_env_const = concat(dat_absence, dat_presence)
    5. dat_random = copie de dat_env_const
    6. Sauvegarde dat_env_const_loop_<i>.csv et dat_random_loop_<i>.csv
    7. Chargement de vars_sel

    Retourne un dict : {dat_env_const, dat_random, vars_sel} ou None si échec.
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    occ_file    = species_dir / "final_occ_data.csv"
    vars_file   = species_dir / "selected_variables.csv"

    if not occ_file.exists() or not vars_file.exists():
        logger.error(f"[BuildTable] Fichiers manquants pour '{species}'.")
        return None

    occurrences = read_csv_safe(occ_file)
    vars_sel = read_csv_safe(vars_file).iloc[:, 0].tolist()

    seed = config["modeling"]["seed"]

    # 1. gridRecords présences (R l.1167)
    dat_presence = _grid_records(layer_env_current, occurrences)
    if dat_presence.empty:
        logger.error(f"[BuildTable] gridRecords présences vide pour '{species}'.")
        return None
    # gridRecords renvoie 'Pres' ; on l'aligne sur 'presence' (convention R)
    dat_presence = dat_presence.rename(columns={"Pres": "presence"})
    dat_presence["presence"] = 1

    n_pres = len(dat_presence)
    logger.info(f"[BuildTable] loop {loop_index} : {n_pres} présences gridées.")

    # 2-3. Pseudo-absences env_const, autant que de présences (R l.1170-1175)
    pseudo_abs = _sample_env_const_pseudoabs(
        layer_env_current, occurrences, n=n_pres,
        vars_for_constraint=vars_sel, seed=seed + loop_index,
    )
    dat_absence = _grid_records(layer_env_current, pseudo_abs)
    dat_absence = dat_absence.rename(columns={"Pres": "presence"})
    dat_absence["presence"] = 0

    # 4. Combinaison (R l.1178)
    dat_env_const = pd.concat([dat_absence, dat_presence], ignore_index=True)

    # Cellules nodata (bord de raster cropé) : équivalent na.omit() implicite du R
    n_before = len(dat_env_const)
    dat_env_const = dat_env_const.dropna(subset=vars_sel).reset_index(drop=True)
    n_dropped = n_before - len(dat_env_const)
    if n_dropped:
        logger.warning(
            f"[BuildTable] loop {loop_index} : {n_dropped} ligne(s) avec NaN "
            f"(cellules nodata) supprimée(s)."
        )

    # 5. dat_random : MÊMES présences, mais pseudo-absences ALÉATOIRES (R l.1180)
    # En R, dat_random et dat_env_const sont identiques car le même jeu de
    # pseudo-absences (env_const) est utilisé pour les deux. Cependant le code R
    # crée dat_random = dat_env_const, ce qui signifie les mêmes données.
    # On reproduit fidèlement ce comportement.
    dat_random = dat_env_const.copy()

    # 6. Sauvegarde (R l.1182-1190)
    raw_dir = species_dir / "raw_data_modeling"
    write_csv_output(dat_env_const, raw_dir / f"dat_env_const_loop_{loop_index}.csv")
    write_csv_output(dat_random, raw_dir / f"dat_random_loop_{loop_index}.csv")

    logger.info(
        f"[BuildTable] loop {loop_index} : {n_pres} présences + "
        f"{len(dat_absence)} pseudo-absences. vars_sel = {vars_sel}"
    )

    return {
        "dat_env_const": dat_env_const,
        "dat_random": dat_random,
        "vars_sel": vars_sel,
    }


# ===========================================================================
# B — Blocs spatiaux  (R l.1208-1231)
# ===========================================================================

def make_spatial_blocks(
    data: pd.DataFrame,
    config: dict,
    seed: int | None = None,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Assigne un fold de validation croisée spatiale à chaque ligne.

    Reproduit blockCV::cv_spatial (R l.1211/1219) :
    - Grille de blocs de côté `block_size/1.5` (mètres), convertie en degrés
      avec correction de latitude pour la longitude.
    - iteration=1000 : teste 1000 permutations aléatoires de l'assignation
      bloc→fold et retient la plus équilibrée (min du max des tailles de fold).
    - k=4 folds, selection="random".

    Retourne un vecteur d'IDs de fold (1..k) aligné sur `data`.
    """
    import math
    if logger is None:
        logger = logging.getLogger("sdm")

    block_size = config["modeling"]["block_size"]
    k = config["modeling"]["cv_k"]
    n_iterations = config["modeling"].get("cv_iteration", 1000)
    if seed is None:
        seed = config["modeling"]["seed"]

    side_m = block_size / 1.5

    x = data["x"].values
    y = data["y"].values

    mean_lat = np.mean(y)
    side_deg_lat = side_m / 111_320.0
    side_deg_lon = side_m / (111_320.0 * math.cos(math.radians(mean_lat)))

    col_block = np.floor((x - x.min()) / side_deg_lon).astype(int)
    row_block = np.floor((y - y.min()) / side_deg_lat).astype(int)
    block_id = row_block * (col_block.max() + 1) + col_block

    unique_blocks = np.unique(block_id)
    n_blocks = len(unique_blocks)
    rng = np.random.default_rng(seed)

    best_folds = None
    best_imbalance = np.inf

    for _ in range(n_iterations):
        perm = rng.permutation(n_blocks)
        fold_for_block = {unique_blocks[j]: (perm[j] % k) + 1 for j in range(n_blocks)}
        candidate = np.array([fold_for_block[b] for b in block_id], dtype=int)
        counts = np.array([np.sum(candidate == f) for f in range(1, k + 1)])
        imbalance = counts.max() - counts.min()
        if imbalance < best_imbalance:
            best_imbalance = imbalance
            best_folds = candidate
            if imbalance == 0:
                break

    folds = best_folds
    counts = {f: int(np.sum(folds == f)) for f in sorted(np.unique(folds))}
    logger.info(
        f"[Blocks] {n_blocks} blocs → {k} folds. "
        f"Répartition des points : {counts}"
    )
    return folds


# ===========================================================================
# C — Métriques  (R l.1200-1315) — wrapper sur sdm_metrics
# ===========================================================================

def compute_metrics(obs: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Calcule les 3 métriques d'évaluation pour un fold.

    Reproduit R l.1306-1308 :
    - Sensitivity au seuil maxSSS (threshMeasures)
    - Boyce Index (modEvA::Boyce)
    - AUC-PR (PRROC::pr.curve → average_precision_score)

    Retourne {Sensitivity, Boyce_Index, AUC_PR}.
    """
    return {
        "Sensitivity": sdm_metrics.sensitivity_maxsss(obs, pred),
        "Boyce_Index": sdm_metrics.boyce_index(obs, pred),
        "AUC_PR":      sdm_metrics.auc_pr(obs, pred),
    }


def _evaluate_cv(
    data: pd.DataFrame,
    folds: np.ndarray,
    pred_col_template: str,
) -> dict[str, float]:
    """Moyenne des métriques sur les folds + score de performance.

    Reproduit la boucle d'évaluation R (ex. l.1299-1317) : pour chaque fold f,
    les prédictions sont dans la colonne pred_col_template.format(f=f),
    évaluées sur le sous-ensemble du fold f, puis moyennées.
    """
    unique_folds = sorted(np.unique(folds))
    per_fold = {m: [] for m in MEASURES}

    for f in unique_folds:
        col = pred_col_template.format(f=f)
        if col not in data.columns:
            continue
        sub = data[folds == f]
        obs = sub["presence"].values
        pred = sub[col].values
        m = compute_metrics(obs, pred)
        for key in MEASURES:
            per_fold[key].append(m[key])

    mean_sens = np.nanmean(per_fold["Sensitivity"]) if per_fold["Sensitivity"] else np.nan
    mean_boyce = np.nanmean(per_fold["Boyce_Index"]) if per_fold["Boyce_Index"] else np.nan
    mean_auc  = np.nanmean(per_fold["AUC_PR"]) if per_fold["AUC_PR"] else np.nan

    return {
        "Sensitivity": mean_sens,
        "Boyce_Index": mean_boyce,
        "AUC_PR":      mean_auc,
        "Performance": sdm_metrics.performance_score(mean_sens, mean_boyce, mean_auc),
    }


# ===========================================================================
# D1 — GLM  (R l.1634-1697, 1766-1776)
# ===========================================================================

def _build_glm_design(df: pd.DataFrame, vars_sel: list[str]) -> pd.DataFrame:
    """Construit la matrice de conception GLM : poly(var,2) + interaction globale.

    Reproduit la formule R (l.1638) :
      presence ~ poly(var1, 2) + poly(var2, 2) + ... + var1:var2:...:varN
    Utilise des polynômes bruts (var, var²) au lieu d'orthogonaux car
    R réapplique transparently les coefficients d'orthogonalisation lors
    du predict via predict.poly(), ce que statsmodels ne fait pas.
    Les polynômes bruts ont le même espace vectoriel, donc les prédictions
    finales sont équivalentes.
    L'interaction est le produit de TOUTES les variables (unique terme, R l.1638).
    """
    X = pd.DataFrame(index=df.index)
    for v in vars_sel:
        X[v] = df[v].values
        X[f"{v}_sq"] = df[v].values ** 2
    if len(vars_sel) > 1:
        interaction = np.ones(len(df), dtype=float)
        for v in vars_sel:
            interaction = interaction * df[v].values
        X[":".join(vars_sel)] = interaction
    return X


def _stepwise_aic(
    y: np.ndarray,
    X: pd.DataFrame,
    logger: logging.Logger,
) -> list[str]:
    """Sélection stepwise bidirectionnelle par AIC.

    Reproduit MASS::stepAIC(glm_full, direction="both") (R l.1643).
    Part du modèle complet et ajoute/retire des termes pour minimiser l'AIC.
    """
    def fit_aic(cols: list[str]) -> float:
        if not cols:
            Xc = sm.add_constant(pd.DataFrame(index=X.index))
        else:
            Xc = sm.add_constant(X[cols], has_constant="add")
        try:
            model = sm.GLM(y, Xc, family=sm.families.Binomial()).fit()
            return model.aic
        except Exception:
            return np.inf

    all_cols = list(X.columns)
    current = all_cols.copy()
    best_aic = fit_aic(current)

    improved = True
    while improved:
        improved = False
        candidates: list[tuple[float, str, str]] = []

        # Retraits
        for c in current:
            trial = [x for x in current if x != c]
            candidates.append((fit_aic(trial), "drop", c))
        # Ajouts
        for c in all_cols:
            if c not in current:
                trial = current + [c]
                candidates.append((fit_aic(trial), "add", c))

        if not candidates:
            break
        candidates.sort(key=lambda t: t[0])
        cand_aic, action, col = candidates[0]

        if cand_aic < best_aic - 1e-6:
            best_aic = cand_aic
            if action == "drop":
                current.remove(col)
            else:
                current.append(col)
            improved = True

    logger.info(f"[GLM] stepAIC : {len(current)} termes retenus (AIC={best_aic:.2f}).")
    return current


def fit_and_evaluate_glm(
    dat_random: pd.DataFrame,
    vars_sel: list[str],
    folds: np.ndarray,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict:
    """Ajuste et évalue le GLM (poly2 + interactions + stepAIC).

    Reproduit R l.1634-1697 (évaluation CV) et l.1766-1776 (modèle final) :
    1. Formule complète poly(var,2) + interactions, stepAIC bidirectionnel.
    2. CV : pour chaque fold, réajuster sur train, prédire, convertir Fav.
    3. Modèle final sur toutes les données AVEC poids weights_GLM.

    Retourne {model, metrics, design_cols, prevalence, weights}.
    """
    if logger is None:
        logger = logging.getLogger("sdm")

    df = dat_random.copy()
    y_all = df["presence"].values.astype(int)

    # Poids GLM (R l.1228-1230)
    n_pres = int(np.sum(y_all == 1))
    n_abs  = int(np.sum(y_all == 0))
    weights_glm = np.where(y_all == 1, 1.0 / n_pres, 1.0 / n_abs)

    # Matrice de conception complète + stepAIC (R l.1638-1645)
    X_full = _build_glm_design(df, vars_sel)
    with timer("[GLM] stepAIC", logger):
        sel_cols = _stepwise_aic(y_all, X_full, logger)
    if not sel_cols:
        sel_cols = list(X_full.columns)  # repli : modèle complet

    preval = sdm_metrics.sample_prevalence(y_all)

    # --- Évaluation CV (R l.1662-1684) ---
    for f in sorted(np.unique(folds)):
        train_mask = folds != f
        X_tr = sm.add_constant(X_full.loc[train_mask, sel_cols], has_constant="add")
        y_tr = y_all[train_mask]
        try:
            model_cv = sm.GLM(y_tr, X_tr, family=sm.families.Binomial()).fit()
            X_pred = sm.add_constant(X_full[sel_cols], has_constant="add")
            pred = model_cv.predict(X_pred)
            fav = sdm_metrics.favourability(pred, sdm_metrics.sample_prevalence(y_tr))
            df[f"GLM_fold{f}_fav"] = fav
        except Exception as exc:
            logger.warning(f"[GLM] échec fold {f} : {exc}")

    metrics = _evaluate_cv(df, folds, "GLM_fold{f}_fav")
    logger.info(
        f"[GLM] CV : Sens={metrics['Sensitivity']:.3f} "
        f"Boyce={metrics['Boyce_Index']:.3f} AUC-PR={metrics['AUC_PR']:.3f} "
        f"Perf={metrics['Performance']:.3f}"
    )

    # --- Modèle final sur toutes les données avec poids (R l.1769) ---
    X_final = sm.add_constant(X_full[sel_cols], has_constant="add")
    final_model = sm.GLM(
        y_all, X_final, family=sm.families.Binomial(),
        freq_weights=weights_glm,
    ).fit()

    return {
        "model": final_model,
        "metrics": metrics,
        "design_cols": sel_cols,
        "prevalence": preval,
        "weights": weights_glm,
        "algo": "GLM",
    }


# ===========================================================================
# Helper générique : évaluation CV d'une combinaison de paramètres
# ===========================================================================

def _evaluate_param_combo(
    data: pd.DataFrame,
    folds: np.ndarray,
    fit_fn,
    predict_fn,
    algo_prefix: str,
    use_fav: bool = True,
) -> dict | None:
    """Évalue une combinaison de paramètres par validation croisée spatiale.

    Reproduit le motif R des fonctions fit_gbm/fit_mxt/fit_rf (l.1261-1317…) :
    pour chaque fold f, ajuste sur (fold != f), prédit sur tout le jeu, convertit
    en favorabilité (sauf MXT), puis moyenne les métriques sur les folds.

    fit_fn(train_df)   → modèle ajusté (ou lève une exception si échec)
    predict_fn(model, df) → proba/suitabilité (vecteur aligné sur df)

    Retourne le dict de métriques (_evaluate_cv) ou None si une combinaison échoue
    (R : "If the model cannot be built with a given parameter set, it is ignored").
    """
    df = data.copy().reset_index(drop=True)
    folds = np.asarray(folds)

    for f in sorted(np.unique(folds)):
        train = df[folds != f]
        try:
            model = fit_fn(train)
            proba = predict_fn(model, df)
            if use_fav:
                fav = sdm_metrics.favourability(
                    proba, sdm_metrics.sample_prevalence(train["presence"].values)
                )
            else:
                fav = np.asarray(proba)
            df[f"{algo_prefix}_fold{f}_fav"] = fav
        except Exception:
            return None  # combinaison ignorée

    return _evaluate_cv(df, folds, f"{algo_prefix}_fold{{f}}_fav")


# ===========================================================================
# D2 — Random Forest  (R l.1431-1528, 1805-1817)
# ===========================================================================

def fit_and_evaluate_rf(
    dat_env_const: pd.DataFrame,
    vars_sel: list[str],
    folds: np.ndarray,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict:
    """Ajuste et évalue le Random Forest avec grid-search.

    Reproduit R l.1431-1528 (grid-search CV) et l.1805-1817 (modèle final) :
    - Grille : ntree {500,1000} × mtry {√p, p/2, p} × nodesize {5,10,20}
    - Mapping R→sklearn : ntree→n_estimators, mtry→max_features, nodesize→min_samples_leaf
    - Sélection du meilleur jeu par Performance, refit sur toutes les données.

    Retourne {model, metrics, best_params, prevalence, vars_sel, algo}.
    """
    from sklearn.ensemble import RandomForestClassifier
    if logger is None:
        logger = logging.getLogger("sdm")

    seed = config["modeling"]["seed"]
    p = len(vars_sel)
    ntree_vals    = [500, 1000]
    mtry_vals     = sorted({max(1, int(np.sqrt(p))), max(1, p // 2), p})
    nodesize_vals = [5, 10, 20]

    best = None
    for ntree, mtry, nodesize in itertools.product(ntree_vals, mtry_vals, nodesize_vals):
        def fit_fn(train, _n=ntree, _m=mtry, _ns=nodesize):
            m = RandomForestClassifier(
                n_estimators=_n, max_features=min(_m, p),
                min_samples_leaf=_ns, random_state=seed, n_jobs=1,
            )
            m.fit(train[vars_sel], train["presence"].astype(int))
            return m

        def predict_fn(model, df):
            return model.predict_proba(df[vars_sel])[:, 1]

        metrics = _evaluate_param_combo(dat_env_const, folds, fit_fn, predict_fn, "RF", use_fav=True)
        if metrics and (best is None or metrics["Performance"] > best["metrics"]["Performance"]):
            best = {"params": {"ntree": ntree, "mtry": mtry, "nodesize": nodesize},
                    "metrics": metrics}

    if best is None:
        logger.error("[RF] Aucune combinaison n'a abouti.")
        return {"model": None, "metrics": _nan_metrics(), "best_params": {},
                "prevalence": np.nan, "vars_sel": vars_sel, "algo": "RF"}

    bp = best["params"]
    final = RandomForestClassifier(
        n_estimators=bp["ntree"], max_features=min(bp["mtry"], p),
        min_samples_leaf=bp["nodesize"], random_state=seed, n_jobs=1,
    ).fit(dat_env_const[vars_sel], dat_env_const["presence"].astype(int))

    logger.info(f"[RF] best={bp} Perf={best['metrics']['Performance']:.3f}")
    return {
        "model": final, "metrics": best["metrics"], "best_params": bp,
        "prevalence": sdm_metrics.sample_prevalence(dat_env_const["presence"].values),
        "vars_sel": vars_sel, "algo": "RF",
    }


# ===========================================================================
# D3 — GBM (Gradient Boosting)  (R l.1236-1339, 1790-1803)
# ===========================================================================

def fit_and_evaluate_gbm(
    dat_env_const: pd.DataFrame,
    vars_sel: list[str],
    folds: np.ndarray,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict:
    """Ajuste et évalue le GBM avec grid-search.

    Reproduit R l.1236-1339 (grid-search CV) et l.1790-1803 (modèle final) :
    - Grille (config['modeling']['gbm_grid']) : n_trees × interaction_depth ×
      shrinkage × n_minobsinnode × bag_fraction
    - Mapping R→sklearn : n.trees→n_estimators, interaction.depth→max_depth,
      shrinkage→learning_rate, n.minobsinnode→min_samples_leaf, bag.fraction→subsample

    Retourne {model, metrics, best_params, prevalence, vars_sel, algo}.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    if logger is None:
        logger = logging.getLogger("sdm")

    seed = config["modeling"]["seed"]
    grid = config["modeling"]["gbm_grid"]

    combos = list(itertools.product(
        grid["n_trees"], grid["interaction_depth"], grid["shrinkage"],
        grid["n_minobsinnode"], grid["bag_fraction"],
    ))
    logger.info(f"[GBM] grid-search : {len(combos)} combinaisons.")

    best = None
    for n_trees, depth, shrink, minobs, bag in combos:
        def fit_fn(train, _n=n_trees, _d=depth, _s=shrink, _mo=minobs, _b=bag):
            m = GradientBoostingClassifier(
                n_estimators=_n, max_depth=_d, learning_rate=_s,
                min_samples_leaf=_mo, subsample=_b, random_state=seed,
            )
            m.fit(train[vars_sel], train["presence"].astype(int))
            return m

        def predict_fn(model, df):
            return model.predict_proba(df[vars_sel])[:, 1]

        metrics = _evaluate_param_combo(dat_env_const, folds, fit_fn, predict_fn, "GBM", use_fav=True)
        if metrics and (best is None or metrics["Performance"] > best["metrics"]["Performance"]):
            best = {"params": {"n.trees": n_trees, "interaction.depth": depth,
                               "shrinkage": shrink, "n.minobsinnode": minobs,
                               "bag.fraction": bag}, "metrics": metrics}

    if best is None:
        logger.error("[GBM] Aucune combinaison n'a abouti.")
        return {"model": None, "metrics": _nan_metrics(), "best_params": {},
                "prevalence": np.nan, "vars_sel": vars_sel, "algo": "GBM"}

    bp = best["params"]
    final = GradientBoostingClassifier(
        n_estimators=bp["n.trees"], max_depth=bp["interaction.depth"],
        learning_rate=bp["shrinkage"], min_samples_leaf=bp["n.minobsinnode"],
        subsample=bp["bag.fraction"], random_state=seed,
    ).fit(dat_env_const[vars_sel], dat_env_const["presence"].astype(int))

    logger.info(f"[GBM] best={bp} Perf={best['metrics']['Performance']:.3f}")
    return {
        "model": final, "metrics": best["metrics"], "best_params": bp,
        "prevalence": sdm_metrics.sample_prevalence(dat_env_const["presence"].values),
        "vars_sel": vars_sel, "algo": "GBM",
    }


def _nan_metrics() -> dict:
    """Métriques NaN (combinaison/algo en échec)."""
    return {"Sensitivity": np.nan, "Boyce_Index": np.nan,
            "AUC_PR": np.nan, "Performance": np.nan}


# ===========================================================================
# D4 — GAM (Generalized Additive Model)  (R l.1530-1633, 1778-1788)
# ===========================================================================

def fit_and_evaluate_gam(
    dat_random: pd.DataFrame,
    vars_sel: list[str],
    folds: np.ndarray,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict:
    """Ajuste et évalue le GAM (pyGAM) avec grid-search sur le lissage.

    Reproduit R l.1530-1633 (grid-search CV) et l.1778-1788 (modèle final) :
    - Grille : sp {0.1, 0.5, 1, 2, 5} → terme de lissage s(var, sp=…)
    - Mapping R→pyGAM : mgcv `sp` ↔ pyGAM `lam` (lissage). Mapping APPROXIMATIF,
      documenté dans migration_notes.md.
    - Modèle final ajusté avec poids weights_GAM (R l.1781).

    Retourne {model, metrics, best_params, prevalence, vars_sel, algo}.
    """
    from pygam import LogisticGAM, s
    if logger is None:
        logger = logging.getLogger("sdm")

    p = len(vars_sel)
    sp_vals = [0.1, 0.5, 1, 2, 5]

    def make_terms(lam):
        terms = s(0, lam=lam)
        for i in range(1, p):
            terms = terms + s(i, lam=lam)
        return terms

    best = None
    for sp in sp_vals:
        def fit_fn(train, _lam=sp):
            return LogisticGAM(make_terms(_lam)).fit(
                train[vars_sel].values, train["presence"].astype(int).values
            )

        def predict_fn(model, df):
            return np.asarray(model.predict_proba(df[vars_sel].values)).ravel()

        metrics = _evaluate_param_combo(dat_random, folds, fit_fn, predict_fn, "GAM", use_fav=True)
        if metrics and (best is None or metrics["Performance"] > best["metrics"]["Performance"]):
            best = {"params": {"sp": sp}, "metrics": metrics}

    if best is None:
        logger.error("[GAM] Aucune valeur de sp n'a abouti.")
        return {"model": None, "metrics": _nan_metrics(), "best_params": {},
                "prevalence": np.nan, "vars_sel": vars_sel, "algo": "GAM"}

    # Poids GAM (R l.1228-1231 : weights_GAM = weights_GLM / mean(weights_GLM))
    y_all = dat_random["presence"].astype(int).values
    n_pres = int(np.sum(y_all == 1)); n_abs = int(np.sum(y_all == 0))
    w_glm = np.where(y_all == 1, 1.0 / n_pres, 1.0 / n_abs)
    w_gam = w_glm / np.mean(w_glm)

    bp = best["params"]
    final = LogisticGAM(make_terms(bp["sp"])).fit(
        dat_random[vars_sel].values, y_all, weights=w_gam
    )

    logger.info(f"[GAM] best={bp} Perf={best['metrics']['Performance']:.3f}")
    return {
        "model": final, "metrics": best["metrics"], "best_params": bp,
        "prevalence": sdm_metrics.sample_prevalence(y_all),
        "vars_sel": vars_sel, "algo": "GAM",
    }


# ===========================================================================
# D5 — MaxEnt (MXT)  (R l.1341-1429, 1758-1764)
# ===========================================================================

# Mapping des classes MaxEnt R (maxnet) → feature_types elapid
_MXT_FEATURE_MAP = {
    "l": "linear", "q": "quadratic", "h": "hinge",
    "p": "product", "t": "threshold",
}


def fit_and_evaluate_maxent(
    dat_random: pd.DataFrame,
    vars_sel: list[str],
    folds: np.ndarray,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict:
    """Ajuste et évalue MaxEnt (elapid) avec grid-search.

    Reproduit R l.1341-1429 (grid-search CV) et l.1758-1764 (modèle final) :
    - Grille : regmult {0.5,1,2,3} × classes {l,q,lq,lqh,lqhp,lqhpt}
    - Mapping R→elapid : regmult→beta_multiplier, classes→feature_types
      (l→linear, q→quadratic, h→hinge, p→product, t→threshold)
    - MaxEnt utilise la suitabilité cloglog DIRECTE (PAS de conversion Fav, R l.2267) :
      use_fav=False dans l'évaluation CV.

    Retourne {model, metrics, best_params, prevalence, vars_sel, algo}.
    """
    import elapid
    if logger is None:
        logger = logging.getLogger("sdm")

    regmult_vals = [0.5, 1, 2, 3]
    classes_vals = ["l", "q", "lq", "lqh", "lqhp", "lqhpt"]

    best = None
    for regmult in regmult_vals:
        for classes in classes_vals:
            feats = [_MXT_FEATURE_MAP[c] for c in classes]

            def fit_fn(train, _f=feats, _r=regmult):
                m = elapid.MaxentModel(feature_types=_f, beta_multiplier=_r)
                m.fit(train[vars_sel], train["presence"].astype(int))
                return m

            def predict_fn(model, df):
                return np.asarray(model.predict(df[vars_sel])).ravel()

            metrics = _evaluate_param_combo(dat_random, folds, fit_fn, predict_fn, "MXT", use_fav=False)
            if metrics and (best is None or metrics["Performance"] > best["metrics"]["Performance"]):
                best = {"params": {"regmult": regmult, "classes": classes}, "metrics": metrics}

    if best is None:
        logger.error("[MXT] Aucune combinaison n'a abouti.")
        return {"model": None, "metrics": _nan_metrics(), "best_params": {},
                "prevalence": np.nan, "vars_sel": vars_sel, "algo": "MXT"}

    bp = best["params"]
    feats = [_MXT_FEATURE_MAP[c] for c in bp["classes"]]
    final = elapid.MaxentModel(feature_types=feats, beta_multiplier=bp["regmult"])
    final.fit(dat_random[vars_sel], dat_random["presence"].astype(int))

    logger.info(f"[MXT] best={bp} Perf={best['metrics']['Performance']:.3f}")
    return {
        "model": final, "metrics": best["metrics"], "best_params": bp,
        "prevalence": sdm_metrics.sample_prevalence(dat_random["presence"].values),
        "vars_sel": vars_sel, "algo": "MXT",
    }


# ===========================================================================
# E — Helpers de sortie : payload, prédiction raster, importance
# ===========================================================================

def _result_to_payload(result: dict) -> dict:
    """Construit le payload de sérialisation (.pkl) à partir d'un résultat d'algo.

    Contrat consommé par projections.project_to_future :
        {algo, model, vars_sel, prevalence, design_cols (GLM uniquement)}
    """
    payload = {
        "algo": result["algo"],
        "model": result["model"],
        "vars_sel": result.get("vars_sel"),
        "prevalence": result["prevalence"],
    }
    if result["algo"] == "GLM":
        payload["vars_sel"] = _glm_vars_from_design(result["design_cols"])
        payload["design_cols"] = result["design_cols"]
        payload["_glm_full_vars"] = result.get("vars_sel")
    return payload


def _glm_vars_from_design(design_cols: list[str]) -> list[str]:
    """Récupère les variables de base depuis les colonnes de design GLM."""
    base = []
    for c in design_cols:
        for token in c.replace("_sq", "").split(":"):
            token = token.strip()
            if token and token not in base:
                base.append(token)
    return base


def _predict_payload_to_raster(
    payload: dict,
    raster_path: Path,
    out_path: Path,
    glm_full_vars: list[str] | None = None,
) -> None:
    """Prédit un modèle sur le raster courant → carte de favorabilité (.tif).

    Reproduit R l.1761/1770/1782/1795/1810 : predict(layer_env_current, model)
    puis Fav (sauf MXT cloglog). Le raster est supposé déjà découpé sur la zone.
    """
    from src.projections import _predict_proba_on_matrix

    with rasterio.open(raster_path) as src:
        img = src.read().astype(float)
        if src.nodata is not None:
            img[img == src.nodata] = np.nan
        descs = [src.descriptions[i] if src.descriptions[i] else f"bio_{i+1}"
                 for i in range(src.count)]
        profile = src.profile.copy()

    n_bands, H, W = img.shape
    band_idx = {name: i for i, name in enumerate(descs)}

    # Variables nécessaires (GLM : variables de base pour reconstruire le design)
    needed = glm_full_vars if (payload["algo"] == "GLM" and glm_full_vars) else payload["vars_sel"]
    flat = {v: img[band_idx[v]].ravel() for v in needed if v in band_idx}
    X = pd.DataFrame(flat)
    valid = ~X.isna().any(axis=1).values

    # Pour GLM, _predict_proba_on_matrix attend les variables de base sous "vars_sel"
    pred_payload = dict(payload)
    if payload["algo"] == "GLM" and glm_full_vars:
        pred_payload["vars_sel"] = glm_full_vars

    out = np.full(H * W, np.nan, dtype=float)
    if valid.sum() > 0:
        proba = _predict_proba_on_matrix(pred_payload, X.loc[valid])
        if payload["algo"] == "MXT":
            out[valid] = proba
        else:
            out[valid] = sdm_metrics.favourability(proba, payload["prevalence"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile.update({"driver": "GTiff", "count": 1, "dtype": "float32",
                    "nodata": np.nan, "compress": "lzw"})
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out.reshape(H, W).astype(np.float32), 1)


def _permutation_importance(
    payload: dict,
    data: pd.DataFrame,
    vars_sel: list[str],
    seed: int = 123,
    n_repeats: int = 5,
) -> dict[str, float]:
    """Importance des variables par permutation (baisse moyenne de l'AUC).

    Approche unifiée pour tous les algorithmes (R utilise predicts::varImportance
    pour GLM/GAM/MXT et MeanDecreaseAccuracy pour RF — ici une seule méthode de
    permutation, documentée dans migration_notes.md).

    Pour chaque variable : on permute sa colonne et on mesure la baisse de l'AUC
    (ROC) des prédictions vis-à-vis des présences observées, moyennée sur n_repeats.
    """
    from sklearn.metrics import roc_auc_score
    from src.projections import _predict_proba_on_matrix

    rng = np.random.default_rng(seed)
    y = data["presence"].astype(int).values

    pred_payload = dict(payload)
    use_vars = payload.get("_glm_full_vars") if payload["algo"] == "GLM" else vars_sel
    if payload["algo"] == "GLM" and use_vars:
        pred_payload["vars_sel"] = use_vars

    try:
        base = _predict_proba_on_matrix(pred_payload, data)
        base_auc = roc_auc_score(y, base)
    except Exception:
        return {v: np.nan for v in vars_sel}

    importances = {}
    for v in (use_vars or vars_sel):
        drops = []
        for _ in range(n_repeats):
            dd = data.copy()
            dd[v] = rng.permutation(dd[v].values)
            try:
                s_auc = roc_auc_score(y, _predict_proba_on_matrix(pred_payload, dd))
                drops.append(base_auc - s_auc)
            except Exception:
                pass
        importances[v] = float(np.mean(drops)) if drops else np.nan
    return importances


# ===========================================================================
# F — Orchestrateur : run_sdm_for_species  (R l.1152-1953)
# ===========================================================================

def run_sdm_for_species(
    species: str,
    config: dict,
    layer_env_current: str | Path | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Exécute le pipeline SDM complet pour une espèce (boucle de modélisation).

    Reproduit R l.1152-1953 :
    - Pour chaque loop i (1..n_loops) :
        build_modeling_table → blocs spatiaux → 5 algos (GBM/RF sur env_const,
        MXT/GAM/GLM sur random) → modèles finaux → cartes .tif + modèles .pkl
        → importance des variables.
    - Agrégation finale : CSV (mêmes noms que le R).

    Sorties (outputs/<species>/) :
        raw_data_modeling/dat_{env_const,random}_loop_<i>.csv
        pred_models_current/{glm,rf,gbm,gam,mxt}_mod<i>.pkl
        pred_maps/{glm,rf,gbm,gam}_fav<i>.tif, mxt_pred<i>.tif
        raw_evaluation_all_loop.csv, raw_mean_evaluation.csv,
        raw_mean_sd_evaluation.csv, parameters_best_model_all_loop.csv,
        variable_importance_all_loop.csv, variable_importance_mean.csv

    Retourne un résumé {species, n_loops, output_dir}.
    """
    import joblib
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    n_loops = config["modeling"]["n_loops"]
    if layer_env_current is None:
        layer_env_current = Path(config["paths"]["output_dir"]) / "layers_cut_current_1km.tif"
    layer_env_current = Path(layer_env_current)

    models_dir = species_dir / "pred_models_current"
    preds_dir  = species_dir / "pred_maps"
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    # Mapping algo → (préfixe fichier carte, donnée d'entraînement)
    map_prefix = {"GBM": "gbm_fav", "RF": "rf_fav", "GAM": "gam_fav",
                  "GLM": "glm_fav", "MXT": "mxt_pred"}

    # Reprise après coupure : recharge les loops déjà agrégés (indexés par loop)
    crossval_by_loop, params_by_loop, var_imp_by_loop = _load_existing_aggregates(species_dir)

    with timer(f"[SDM] {species} ({n_loops} loop(s))", logger):
        for i in range(1, n_loops + 1):
            logger.info(f"[SDM] === {species} — loop {i}/{n_loops} ===")

            # Idempotence : reprise après coupure (.pkl des 5 algos déjà présents)
            existing_pkls = [models_dir / f"{a.lower()}_mod{i}.pkl" for a in map_prefix]
            if all(p.exists() for p in existing_pkls):
                logger.info(f"[SDM] loop {i} déjà traité (.pkl présents) — ignoré.")
                continue

            # --- Setup table + blocs (échec = skip cette loop) ---
            try:
                table = build_modeling_table(species, layer_env_current, config, i, logger)
                if table is None:
                    logger.error(f"[SDM] build_modeling_table a échoué (loop {i}).")
                    continue
                dat_env_const = table["dat_env_const"]
                dat_random    = table["dat_random"]
                vars_sel      = table["vars_sel"]
                folds_env_const = make_spatial_blocks(dat_env_const, config, seed=config["modeling"]["seed"], logger=logger)
                folds_random    = make_spatial_blocks(dat_random, config, seed=config["modeling"]["seed"], logger=logger)
            except Exception as exc:
                logger.error(f"[SDM] loop {i} setup échoué : {exc}", exc_info=True)
                continue

            # --- Ajustement des 5 algorithmes — try/except individuel par algo ---
            _null = {"model": None, "metrics": {m: np.nan for m in MEASURES}, "best_params": {}}
            results = {a: dict(_null) for a in map_prefix}
            data_for_algo = {"GBM": dat_env_const, "RF": dat_env_const,
                             "MXT": dat_random, "GAM": dat_random, "GLM": dat_random}
            algo_calls = {
                "GBM": lambda: fit_and_evaluate_gbm(dat_env_const, vars_sel, folds_env_const, config, logger),
                "MXT": lambda: fit_and_evaluate_maxent(dat_random, vars_sel, folds_random, config, logger),
                "RF":  lambda: fit_and_evaluate_rf(dat_env_const, vars_sel, folds_env_const, config, logger),
                "GAM": lambda: fit_and_evaluate_gam(dat_random, vars_sel, folds_random, config, logger),
                "GLM": lambda: fit_and_evaluate_glm(dat_random, vars_sel, folds_random, config, logger),
            }
            for algo, call in algo_calls.items():
                try:
                    results[algo] = call()
                except Exception as exc:
                    logger.error(f"[SDM] {algo} loop {i} a échoué : {exc}", exc_info=True)
                    # results[algo] reste _null : model=None, métriques=NaN

            # --- Métriques par loop (colonnes <ALGO>_<METRIC>) ---
            row = {}
            for algo, res in results.items():
                for metric in MEASURES:
                    row[f"{algo}_{metric}"] = res["metrics"].get(metric, np.nan)
            crossval_by_loop[i] = row

            # --- Paramètres + métriques du meilleur modèle (R l.1726-1753) ---
            prow = {"Loop": i}
            for algo, res in results.items():
                for k, v in res.get("best_params", {}).items():
                    prow[f"Best_{algo}_{k}"] = v
                for metric in MEASURES:
                    prow[f"Best_{algo}_{metric}"] = res["metrics"].get(metric, np.nan)
            params_by_loop[i] = prow

            # --- Sauvegarde modèles (.pkl), cartes (.tif), importance ---
            for algo, res in results.items():
                if res["model"] is None:
                    continue
                payload = _result_to_payload(res)

                joblib.dump(payload, models_dir / f"{algo.lower()}_mod{i}.pkl")

                out_tif = preds_dir / f"{map_prefix[algo]}{i}.tif"
                try:
                    _predict_payload_to_raster(
                        payload, layer_env_current, out_tif,
                        glm_full_vars=payload.get("_glm_full_vars"),
                    )
                except Exception as exc:
                    logger.warning(f"[SDM] carte {algo} loop {i} échouée : {exc}")

                imp = _permutation_importance(payload, data_for_algo[algo], vars_sel,
                                              seed=config["modeling"]["seed"])
                var_imp_by_loop[i] = [
                    {"variable": var, "importance": val, "model": algo, "loop": i}
                    for var, val in imp.items()
                ] + var_imp_by_loop.get(i, [])

            logger.info(f"[SDM] loop {i} terminé pour {species}.")

            # Sauvegarde incrémentale (résiste à une coupure avant la fin des n_loops)
            _write_aggregated_outputs(species_dir, crossval_by_loop, params_by_loop, var_imp_by_loop)

    # --- Agrégation finale (R l.1921-1953) ---
    _write_aggregated_outputs(species_dir, crossval_by_loop, params_by_loop, var_imp_by_loop)

    logger.info(f"[SDM] {species} : pipeline terminé ({n_loops} loop(s)).")
    return {"species": species, "n_loops": n_loops, "output_dir": str(species_dir)}


def _load_existing_aggregates(species_dir: Path) -> tuple[dict, dict, list]:
    """Recharge les agrégats déjà écrits (reprise après coupure), indexés par loop."""
    crossval_by_loop: dict[int, dict] = {}
    params_by_loop: dict[int, dict] = {}
    var_imp_by_loop: dict[int, list] = {}

    eval_path = species_dir / "raw_evaluation_all_loop.csv"
    if eval_path.exists():
        df = pd.read_csv(eval_path, index_col=0)
        for loop, row in df.iterrows():
            crossval_by_loop[int(loop)] = row.to_dict()

    params_path = species_dir / "parameters_best_model_all_loop.csv"
    if params_path.exists():
        df = pd.read_csv(params_path, index_col=0)
        for _, row in df.iterrows():
            prow = row.to_dict()
            params_by_loop[int(prow["Loop"])] = prow

    vi_path = species_dir / "variable_importance_all_loop.csv"
    if vi_path.exists():
        df = pd.read_csv(vi_path)
        for loop, sub in df.groupby("loop"):
            var_imp_by_loop[int(loop)] = sub.to_dict("records")

    return crossval_by_loop, params_by_loop, var_imp_by_loop


def _write_aggregated_outputs(
    species_dir: Path,
    crossval_by_loop: dict,
    params_by_loop: dict,
    var_imp_by_loop: dict,
) -> None:
    """Écrit les CSV agrégés (R l.1921-1953) à partir des dicts indexés par loop."""
    if crossval_by_loop:
        crossval_df = pd.DataFrame(
            [crossval_by_loop[i] for i in sorted(crossval_by_loop)],
            index=sorted(crossval_by_loop),
        )
        crossval_df = crossval_df[sorted(crossval_df.columns)]
        crossval_df.to_csv(species_dir / "raw_evaluation_all_loop.csv", index=True)

        mean_series = crossval_df.mean(axis=0, skipna=True)
        pd.DataFrame({"x": mean_series.values}, index=mean_series.index).to_csv(
            species_dir / "raw_mean_evaluation.csv", index=True)

        sd_series = crossval_df.std(axis=0, ddof=1, skipna=True)
        pd.DataFrame({"Metric": mean_series.index, "Mean": mean_series.values,
                      "SD": sd_series.values}, index=mean_series.index).to_csv(
            species_dir / "raw_mean_sd_evaluation.csv", index=True)

    if params_by_loop:
        pd.DataFrame([params_by_loop[i] for i in sorted(params_by_loop)]).to_csv(
            species_dir / "parameters_best_model_all_loop.csv", index=True)

    if var_imp_by_loop:
        vi_df = pd.DataFrame(
            [rec for i in sorted(var_imp_by_loop) for rec in var_imp_by_loop[i]]
        )
        write_csv_output(vi_df, species_dir / "variable_importance_all_loop.csv")
        vi_mean = vi_df.groupby(["variable", "model"], as_index=False)["importance"].mean()
        write_csv_output(vi_mean, species_dir / "variable_importance_mean.csv")
