"""
postprocessing.py
-----------------
Adaptation Python du script R "SDMs_endemic_species.R" (sorties de niveau 2)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]

Sorties complémentaires non couvertes par sdm_modeling / ensemble / projections :
- generate_response_curves()      : courbes de réponse par modèle (R l.1896-1917)
- binarise_and_suitable_area()    : binarisation + surfaces favorables + maxSSS_threshold.csv
                                    (R l.2402-2508)
- plot_future_projection_pdfs()   : PDF 4×4 des projections futures, avec/sans masque MESS
                                    (R l.2338-2400)
- plot_current_without_variability(): variante du PDF courant sans indication de variabilité
- run_postprocessing()            : orchestrateur des fonctions ci-dessus
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap

from src import sdm_metrics, projections, ensemble
from src.utils import get_species_dir, setup_logger, timer, write_csv_output


# ---------------------------------------------------------------------------
# Helpers communs
# ---------------------------------------------------------------------------

def _input_vars(payload: dict) -> list[str]:
    """Variables d'ENTRÉE attendues par le modèle (base GLM = variables complètes)."""
    if payload["algo"] == "GLM":
        return payload.get("_glm_full_vars") or payload["vars_sel"]
    return payload["vars_sel"]


def _predict_fav(payload: dict, X: pd.DataFrame) -> np.ndarray:
    """Prédit la favorabilité (ou cloglog pour MXT) d'un payload sur une matrice X.

    Réutilise projections._predict_proba_on_matrix, en normalisant le payload GLM
    (vars_sel = variables de base) comme le fait _predict_payload_to_raster.
    """
    pp = dict(payload)
    iv = _input_vars(payload)
    if payload["algo"] == "GLM":
        pp["vars_sel"] = iv
    proba = projections._predict_proba_on_matrix(pp, X)
    if payload["algo"] == "MXT":
        return np.asarray(proba).ravel()
    return sdm_metrics.favourability(np.asarray(proba).ravel(), payload["prevalence"])


# ---------------------------------------------------------------------------
# 1. Courbes de réponse  (R l.1896-1917)
# ---------------------------------------------------------------------------

def generate_response_curves(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> list[Path]:
    """Trace les courbes de réponse de chaque modèle sauvegardé (.pkl).

    Reproduit R l.1896-1917 (plot/plotmo par modèle) :
    pour chaque variable, on fait varier sa valeur sur sa gamme observée en
    maintenant les autres variables à leur médiane, et on trace la favorabilité
    prédite. Une figure par modèle, un sous-graphe par variable.

    Sorties : outputs/<species>/response_curves/response_curves_<ALGO>_loop<i>.png
    """
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    models_dir  = species_dir / "pred_models_current"
    raw_dir     = species_dir / "raw_data_modeling"
    curves_dir  = species_dir / "response_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    if not models_dir.exists():
        logger.error(f"[Curves] {models_dir} introuvable — lancer la modélisation d'abord.")
        return []

    produced = []
    for pkl in sorted(models_dir.glob("*_mod*.pkl")):
        try:
            algo_str, loop_str = pkl.stem.split("_mod")
            algo = algo_str.upper()
            payload = joblib.load(pkl)
            iv = _input_vars(payload)

            # Jeu d'entraînement correspondant (env_const pour RF/GBM, random sinon)
            which = "env_const" if algo in ("RF", "GBM") else "random"
            dat_csv = raw_dir / f"dat_{which}_loop_{loop_str}.csv"
            if not dat_csv.exists():
                # repli : n'importe quelle table de ce loop
                alt = list(raw_dir.glob(f"dat_*_loop_{loop_str}.csv"))
                if not alt:
                    logger.warning(f"[Curves] Données d'entraînement absentes pour {pkl.name}.")
                    continue
                dat_csv = alt[0]
            dat = pd.read_csv(dat_csv)

            medians = {v: float(dat[v].median()) for v in iv if v in dat.columns}
            n_pts = 100
            n_vars = len(iv)
            ncols = min(4, n_vars)
            nrows = int(np.ceil(n_vars / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows),
                                     squeeze=False)

            for k, v in enumerate(iv):
                ax = axes[k // ncols][k % ncols]
                if v not in dat.columns:
                    ax.set_visible(False)
                    continue
                grid = np.linspace(dat[v].min(), dat[v].max(), n_pts)
                X = pd.DataFrame({vv: np.full(n_pts, medians.get(vv, 0.0)) for vv in iv})
                X[v] = grid
                try:
                    fav = _predict_fav(payload, X)
                except Exception as exc:
                    logger.warning(f"[Curves] {algo} loop {loop_str} var {v} : {exc}")
                    ax.set_visible(False)
                    continue
                ax.plot(grid, fav, color="#2c7fb8")
                ax.set_title(v, fontsize=8)
                ax.set_ylim(0, 1)
                ax.tick_params(labelsize=6)

            # Masquer les axes vides
            for k in range(n_vars, nrows * ncols):
                axes[k // ncols][k % ncols].set_visible(False)

            algo_label = "MaxEnt" if algo == "MXT" else algo
            fig.suptitle(f"Response curves — {algo_label} (loop {loop_str}) — {species}",
                         fontsize=10)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            out_png = curves_dir / f"response_curves_{algo_label}_loop{loop_str}.png"
            fig.savefig(out_png, dpi=150, facecolor="white")
            plt.close(fig)
            produced.append(out_png)
        except Exception as exc:
            logger.warning(f"[Curves] Échec pour {pkl.name} : {exc}")

    logger.info(f"[Curves] '{species}' : {len(produced)} figure(s) de courbes de réponse.")
    return produced


# ---------------------------------------------------------------------------
# 2. Binarisation + surfaces favorables + maxSSS_threshold.csv  (R l.2402-2508)
# ---------------------------------------------------------------------------

def binarise_and_suitable_area(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Binarise les cartes (seuil maxSSS) et calcule les surfaces favorables.

    Reproduit R l.2402-2508 :
    1. Seuil maxSSS de l'ensemble (réutilise ensemble._ensemble_maxsss_threshold).
    2. Pour la carte courante (Median_current_projection) et les 16 projections
       futures : binarise (≥ seuil → 1, sinon 0) → binarised_maps_pyrenees/<name>_binarised.tif
       et calcule la surface favorable (km²).
    3. Écrit :
       - maxSSS_threshold.csv               (seuil de l'espèce)
       - Figure_5_data_1km_Predicted_extent_changes.csv  (matrice 4 SSP × {current,4 périodes})

    Retourne {maxSSS, areas, matrix_path} ou None.
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    pred_dir    = species_dir / "pred_maps"
    binar_dir   = species_dir / "binarised_maps_pyrenees"
    binar_dir.mkdir(parents=True, exist_ok=True)

    median_path = pred_dir / "Median_current_projection.tif"
    if not median_path.exists():
        logger.error(f"[SuitArea] {median_path} introuvable — lancer compute_median_ensemble.")
        return None

    # 1. Seuil maxSSS de l'ensemble (R l.2072-2074)
    threshold = ensemble._ensemble_maxsss_threshold(species, config, median_path, logger)
    if threshold is None or np.isnan(threshold):
        logger.error(f"[SuitArea] Seuil maxSSS indisponible pour '{species}'.")
        return None

    # maxSSS_threshold.csv
    write_csv_output(
        pd.DataFrame({"Species": [species], "maxSSS_threshold": [threshold]}),
        species_dir / "maxSSS_threshold.csv",
    )

    ssps    = config["environment"]["ssps"]
    periods = config["environment"]["periods"]

    areas: dict[str, float] = {}

    # 2a. Carte courante (nom interne "pred_cond_median")
    areas["current"] = projections.calculate_suitable_area(
        median_path, threshold,
        save_binarised_to=binar_dir / "pred_cond_median_binarised.tif",
    )

    # 2b. Projections futures
    for ssp in ssps:
        for period in periods:
            ftif = species_dir / f"pred_maps_futur_{period}" / f"{ssp}_{period}_median.tif"
            if not ftif.exists():
                logger.warning(f"[SuitArea] Projection absente : {ftif.name}")
                areas[f"{ssp}_{period}"] = 0.0
                continue
            areas[f"{ssp}_{period}"] = projections.calculate_suitable_area(
                ftif, threshold,
                save_binarised_to=binar_dir / f"model_{ssp}_{period}_median_binarised.tif",
            )

    # 3. Matrice 4 SSP × {current, 2030, 2050, 2070, 2090} (R l.2463-2508)
    rows = []
    for ssp in ssps:
        row = {"SSP": f"SSP_{ssp}", "Species": species, "current": round(areas["current"], 2)}
        for period in periods:
            row[period] = round(areas.get(f"{ssp}_{period}", 0.0), 2)
        rows.append(row)
    matrix = pd.DataFrame(rows)[["SSP", "Species", "current"] + list(periods)]

    matrix_path = species_dir / "Figure_5_data_1km_Predicted_extent_changes.csv"
    write_csv_output(matrix, matrix_path)

    logger.info(
        f"[SuitArea] '{species}' : seuil maxSSS={threshold:.4f}, surface actuelle="
        f"{areas['current']:.1f} km² → {binar_dir.name}/ + {matrix_path.name}"
    )
    return {"maxSSS": threshold, "areas": areas, "matrix_path": matrix_path}


# ---------------------------------------------------------------------------
# 3. PDF des projections futures (4×4)  (R l.2338-2400)
# ---------------------------------------------------------------------------

def plot_future_projection_pdfs(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> list[Path]:
    """Génère les PDF multi-panneaux 4×4 (SSP × période) des projections futures.

    Reproduit R l.2338-2400 :
    - Appendix_D_Median_future_projection.pdf : grille 4×4 de la suitabilité future.
    - Appendix_D_Median_future_projection_with_MESS.pdf : idem + masque gris des
      zones non analogues (MESS < 0).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    mess_dir    = species_dir / "MESS_layers"
    ssps    = config["environment"]["ssps"]
    periods = config["environment"]["periods"]

    def _draw(with_mess: bool, out_path: Path):
        fig, axes = plt.subplots(len(ssps), len(periods),
                                 figsize=(4 * len(periods), 3 * len(ssps)),
                                 squeeze=False)
        any_panel = False
        for r, ssp in enumerate(ssps):
            for c, period in enumerate(periods):
                ax = axes[r][c]
                ftif = species_dir / f"pred_maps_futur_{period}" / f"{ssp}_{period}_median.tif"
                if not ftif.exists():
                    ax.set_visible(False)
                    continue
                with rasterio.open(ftif) as src:
                    arr = src.read(1).astype(float)
                    if src.nodata is not None:
                        arr[arr == src.nodata] = np.nan
                    extent = [src.bounds.left, src.bounds.right,
                              src.bounds.bottom, src.bounds.top]
                im_panel = ax.imshow(arr, extent=extent, origin="upper", cmap="viridis",
                                     vmin=0, vmax=1)
                fig.colorbar(im_panel, ax=ax, shrink=0.7)
                any_panel = True

                if with_mess:
                    mtif = mess_dir / f"mess_{ssp}_{period}.tif"
                    if mtif.exists():
                        with rasterio.open(mtif) as msrc:
                            mess = msrc.read(1).astype(float)
                            if msrc.nodata is not None:
                                mess[mess == msrc.nodata] = np.nan
                        # Superpose le gris uniquement là où MESS < 0 (R l.2381-2384).
                        # masked_where masque (= transparent) les pixels NON non-analogues.
                        mask_nonanalog = np.isfinite(mess) & (mess < 0)
                        grey = np.ma.masked_where(~mask_nonanalog, np.ones_like(arr))
                        ax.imshow(grey,
                                  cmap=ListedColormap(["#9e9e9e"]),
                                  vmin=0, vmax=1, alpha=1.0,
                                  extent=extent, origin="upper")

                ax.set_title(f"SSP {ssp} {period}", fontsize=9)
                ax.tick_params(labelsize=6)

        if not any_panel:
            plt.close(fig)
            logger.warning(f"[FuturePDF] Aucune projection trouvée — {out_path.name} non créé.")
            return None
        title = f"Future bioclimatic suitability in the Pyrenees by 2090 for {species}"
        fig.suptitle(title, fontsize=13, fontstyle="italic", fontweight="bold")
        if with_mess:
            from matplotlib.patches import Patch
            legend_handle = Patch(facecolor="#9e9e9e", edgecolor="gray",
                                  label="Non-analogous bioclimatic conditions (MESS < 0)")
            fig.legend(handles=[legend_handle], loc="lower center",
                       fontsize=9, framealpha=0.9,
                       bbox_to_anchor=(0.5, 0.005), ncol=1)
            fig.tight_layout(rect=[0, 0.04, 1, 0.97])
        else:
            fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(out_path, facecolor="white")
        plt.close(fig)
        return out_path

    produced = []
    p1 = _draw(False, species_dir / "Appendix_D_Median_future_projection.pdf")
    p2 = _draw(True,  species_dir / "Appendix_D_Median_future_projection_with_MESS.pdf")
    produced = [p for p in (p1, p2) if p]
    logger.info(f"[FuturePDF] '{species}' : {len(produced)} PDF de projections futures.")
    return produced


# ---------------------------------------------------------------------------
# 4. PDF courant sans indication de variabilité
# ---------------------------------------------------------------------------

def plot_current_without_variability(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Variante du PDF de suitabilité courante SANS les points de variabilité.

    Complément de ensemble.compute_median_ensemble (qui produit la version AVEC
    indication de variabilité).
    Sortie : Appendix_D_Median_current_projection_without_variability_indication.pdf
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    median_path = species_dir / "pred_maps" / "Median_current_projection.tif"
    if not median_path.exists():
        logger.error(f"[CurrentPDF] {median_path} introuvable.")
        return None

    with rasterio.open(median_path) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        extent = [src.bounds.left, src.bounds.right,
                  src.bounds.bottom, src.bounds.top]

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(arr, extent=extent, origin="upper", cmap="viridis", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("Bioclimatic Suitability", fontweight="bold")
    ax.set_title(f"Current bioclimatic suitability in the Pyrenees for {species}",
                 fontstyle="italic", fontweight="bold")
    out_path = species_dir / "Appendix_D_Median_current_projection_without_variability_indication.pdf"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"[CurrentPDF] '{species}' : {out_path.name} créé.")
    return out_path


# ---------------------------------------------------------------------------
# 5. PDF composite MESS (4×4 périodes × SSP)
# ---------------------------------------------------------------------------

def plot_mess_composite_pdf(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Génère le PDF composite MESS 4x4 (lignes=périodes, colonnes=SSP).

    Reproduit le PDF R avec :
    - Palette blanc→rouge pour les valeurs MESS négatives
    - Contours d'élévation si disponibles
    - Layout : lignes=périodes (2030-2090), colonnes=SSP (126-585)
    - Titre : "Multivariate environmental similarity surface in Pyrenees for {species}"
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    mess_dir    = species_dir / "MESS_layers"
    ssps    = config["environment"]["ssps"]
    periods = config["environment"]["periods"]

    # Palette blanc → rouge (MESS négatif)
    mess_cmap = LinearSegmentedColormap.from_list("mess_wr", ["white", "red"])

    # Raster d'élévation pour les contours (optionnel)
    elev_path = Path(config["paths"]["output_dir"]) / "pyrenees_elevation_1km.tif"
    elev_data, elev_extent = None, None
    if elev_path.exists():
        with rasterio.open(elev_path) as esrc:
            elev_data = esrc.read(1).astype(float)
            if esrc.nodata is not None:
                elev_data[elev_data == esrc.nodata] = np.nan
            elev_extent = [esrc.bounds.left, esrc.bounds.right,
                           esrc.bounds.bottom, esrc.bounds.top]

    # Layout : lignes=périodes, colonnes=SSP (transposé vs projections)
    fig, axes = plt.subplots(len(periods), len(ssps),
                             figsize=(4 * len(ssps), 3 * len(periods)),
                             squeeze=False)
    any_panel = False
    for r, period in enumerate(periods):
        for c, ssp in enumerate(ssps):
            ax = axes[r][c]
            mtif = mess_dir / f"mess_{ssp}_{period}.tif"
            if not mtif.exists():
                ax.set_visible(False)
                continue
            with rasterio.open(mtif) as src:
                mess = src.read(1).astype(float)
                if src.nodata is not None:
                    mess[mess == src.nodata] = np.nan
                extent = [src.bounds.left, src.bounds.right,
                          src.bounds.bottom, src.bounds.top]

            # MESS non-reclassé : afficher les valeurs négatives
            # Les valeurs >= 0 sont déjà NA dans le raster reclassé
            vmin = np.nanmin(mess) if np.any(np.isfinite(mess)) else -40
            vmin = min(vmin, -40)
            im_m = ax.imshow(mess, extent=extent, origin="upper",
                             cmap=mess_cmap, vmin=vmin, vmax=0)
            fig.colorbar(im_m, ax=ax, shrink=0.7)
            any_panel = True

            # Contours d'élévation (1000m, 2000m) si disponible
            if elev_data is not None and elev_extent is not None:
                ax.contour(elev_data, levels=[1000, 2000],
                           colors="gray", linewidths=0.5, origin="upper",
                           extent=elev_extent)

            ax.set_title(f"SSP {ssp} – {period}", fontsize=9)
            ax.tick_params(labelsize=6)

    if not any_panel:
        plt.close(fig)
        logger.warning(f"[MESS-PDF] Aucune couche MESS trouvée.")
        return None

    fig.suptitle(
        f"Multivariate environmental similarity surface in Pyrenees for {species}\n"
        f"Across different periods and SSP",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = species_dir / f"{species}_MESS_maps.pdf"
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    logger.info(f"[MESS-PDF] '{species}' : {out_path.name} créé.")
    return out_path


# ---------------------------------------------------------------------------
# Orchestrateur niveau 2
# ---------------------------------------------------------------------------

def run_postprocessing(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> dict:
    """Enchaîne toutes les sorties de niveau 2 pour une espèce.

    À lancer APRÈS ensemble + projections (run_step3).
    """
    if logger is None:
        logger = setup_logger(species, config)

    summary = {"species": species}
    with timer("[PostProc] response_curves", logger):
        summary["response_curves"] = len(generate_response_curves(species, config, logger))
    with timer("[PostProc] binarise + suitable area", logger):
        summary["suitable_area"] = binarise_and_suitable_area(species, config, logger)
    with timer("[PostProc] future PDFs", logger):
        summary["future_pdfs"] = len(plot_future_projection_pdfs(species, config, logger))
    with timer("[PostProc] MESS composite PDF", logger):
        plot_mess_composite_pdf(species, config, logger)
    with timer("[PostProc] current PDF (without variability)", logger):
        plot_current_without_variability(species, config, logger)

    logger.info(f"[PostProc] '{species}' : post-traitement terminé.")
    return summary
