"""
data_environment.py
-------------------
Adaptation Python du script R "SDMs_endemic_species.R" (section 1-2, lignes 426-668)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
import requests
from rasterio.transform import rowcol, xy as rasterio_xy
from shapely.geometry import mapping

from src.utils import (
    get_species_dir,
    load_study_area,
    read_csv_safe,
    setup_logger,
    timer,
    write_csv_output,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# URL WorldClim bioclimatiques actuels 0.5 arc-min (~1 km)
# Source : https://worldclim.org/data/worldclim21.html
_WORLDCLIM_CURRENT_URL = (
    "https://biogeo.ucdavis.edu/data/worldclim/v2.1/base/wc2.1_30s_bio.zip"
)

# URL CMIP6 futures (pattern geodata R package)
# https://geodata.ucdavis.edu/cmip6/30s/{model}/ssp{ssp}/{period}/wc2.1_30s_bioc_{model}_ssp{ssp}_{period}.tif
_WORLDCLIM_FUTURE_URL_TPL = (
    "https://geodata.ucdavis.edu/cmip6/30s/{model}/ssp{ssp}/{period}/"
    "wc2.1_30s_bioc_{model}_ssp{ssp}_{period}.tif"
)

# Correspondance indice période → année sortie (R l.492 : 2030 + (i-1)*20)
_PERIOD_STRINGS = ["2021-2040", "2041-2060", "2061-2080", "2081-2100"]
_PERIOD_LABELS  = ["2030", "2050", "2070", "2090"]


# ===========================================================================
# PARTIE A — Couches globales indépendantes de l'espèce (R l.426-494)
# ===========================================================================

# ---------------------------------------------------------------------------
# Helpers internes
# ---------------------------------------------------------------------------

def _rename_bands(band_names: list[str]) -> list[str]:
    """Extrait le numéro de variable en fin de nom de bande → 'bio_{n}'.

    Reproduit R l.447-452 (rename_layers) :
      gsub(".*_(\\d+)$", "\\1", names(layer))  → paste0("bio_", numbers)
    Exemple : 'wc2.1_30s_bioc_ACCESS-CM2_ssp126_2021-2040_1' → 'bio_1'
    """
    renamed = []
    for name in band_names:
        m = re.search(r"_(\d+)$", name)
        renamed.append(f"bio_{m.group(1)}" if m else name)
    return renamed


def _get_study_area_geom(config: dict) -> list[dict]:
    """Retourne la géométrie de la zone d'étude au format GeoJSON (pour rasterio.mask)."""
    gdf = load_study_area(config)
    return [mapping(geom) for geom in gdf.geometry]


def _crop_raster_to_study_area(
    src_path: Path,
    dst_path: Path,
    config: dict,
    band_names: list[str] | None = None,
) -> None:
    """Découpe un raster sur la zone d'étude et sauvegarde avec noms de bandes.

    Reproduit terra::crop(layer, study_area, mask=TRUE) du R.
    """
    shapes = _get_study_area_geom(config)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(src_path) as src:
        out_image, out_transform = rasterio.mask.mask(src, shapes, crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": out_image.shape[1],
            "width":  out_image.shape[2],
            "transform": out_transform,
            "compress": "lzw",
        })
        with rasterio.open(dst_path, "w", **out_meta) as dst:
            dst.write(out_image)
            if band_names:
                for i, name in enumerate(band_names, start=1):
                    dst.update_tags(i, name=name)
                    dst.set_band_description(i, name)


# ---------------------------------------------------------------------------
# A1 — WorldClim courant  (R l.426-436)
# ---------------------------------------------------------------------------

def download_current_worldclim(
    config: dict,
    logger: logging.Logger | None = None,
) -> Path:
    """Télécharge les variables bioclimatiques WorldClim actuelles et découpe sur la zone d'étude.

    Reproduit R l.429-436 :
      geodata::worldclim_global(var="bio", res=0.5, ...)
      names(layer) <- gsub("wc2.1_30s_", "", names(layer))
      layer_cut <- terra::crop(layer, study_area, mask=TRUE)
      writeRaster(layer_cut, "layers_cut_current_1km.tif")

    Attention : le fichier source fait ~3.5 Go. Si 'layers_cut_current_1km.tif'
    existe déjà (issu du script R ou d'un run précédent), il est réutilisé.

    Sortie : outputs/layers_cut_current_1km.tif
    """
    if logger is None:
        logger = logging.getLogger("environment")

    out_dir  = Path(config["paths"]["output_dir"])
    out_path = out_dir / "layers_cut_current_1km.tif"

    if out_path.exists():
        logger.info(f"[Env-Current] Raster existant réutilisé : {out_path}")
        return out_path

    clim_dir = Path(config["paths"]["climate_dir"])
    clim_dir.mkdir(parents=True, exist_ok=True)

    zip_path = clim_dir / "wc2.1_30s_bio.zip"

    # Téléchargement si nécessaire
    if not zip_path.exists():
        logger.info(
            f"[Env-Current] Téléchargement WorldClim 0.5 arc-min (~3.5 Go)…\n"
            f"  URL : {_WORLDCLIM_CURRENT_URL}\n"
            f"  Destination : {zip_path}"
        )
        with timer("[Env-Current] téléchargement", logger):
            resp = requests.get(_WORLDCLIM_CURRENT_URL, stream=True, timeout=600)
            resp.raise_for_status()
            with open(zip_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)

    # Extraction
    raw_tif = clim_dir / "wc2.1_30s_bio.tif"
    if not raw_tif.exists():
        logger.info(f"[Env-Current] Extraction de {zip_path}…")
        with zipfile.ZipFile(zip_path) as zf:
            tif_names = [n for n in zf.namelist() if n.endswith(".tif")]
            if len(tif_names) == 1:
                zf.extract(tif_names[0], clim_dir)
                (clim_dir / tif_names[0]).rename(raw_tif)
            else:
                # Plusieurs TIF (un par variable) → VRT ou lecture bande par bande
                # Pour simplifier, extraction vers un sous-dossier
                zf.extractall(clim_dir / "wc2.1_30s_bio_bands")
                raw_tif = None  # sera géré ci-dessous

    # Découpe + renommage des bandes (R l.431+435)
    with timer("[Env-Current] crop + sauvegarde", logger):
        if raw_tif and raw_tif.exists():
            with rasterio.open(raw_tif) as src:
                orig_names = list(src.descriptions)
            # R l.431 : gsub("wc2.1_30s_", "", names(layer))
            clean_names = [
                re.sub(r"wc2\.1_30s_", "", n) if n else f"bio_{i}"
                for i, n in enumerate(orig_names, start=1)
            ]
            _crop_raster_to_study_area(raw_tif, out_path, config, clean_names)
        else:
            # Cas multi-fichiers : empiler les bandes individuelles
            band_dir = clim_dir / "wc2.1_30s_bio_bands"
            tif_files = sorted(band_dir.glob("*.tif"),
                                key=lambda p: int(re.search(r"(\d+)", p.stem).group()))
            _stack_and_crop_bands(tif_files, out_path, config, logger)

    logger.info(f"[Env-Current] Raster sauvegardé : {out_path}")
    return out_path


def _stack_and_crop_bands(
    tif_files: list[Path],
    out_path: Path,
    config: dict,
    logger: logging.Logger,
) -> None:
    """Empile des TIF mono-bande en un seul GeoTIFF multi-bandes découpé."""
    shapes = _get_study_area_geom(config)
    arrays, meta, names = [], None, []

    for tf in tif_files:
        with rasterio.open(tf) as src:
            masked, transform = rasterio.mask.mask(src, shapes, crop=True)
            if meta is None:
                meta = src.meta.copy()
                meta.update({
                    "height": masked.shape[1],
                    "width":  masked.shape[2],
                    "transform": transform,
                    "count": len(tif_files),
                    "compress": "lzw",
                })
            arrays.append(masked[0])
            raw_name = re.sub(r"wc2\.1_30s_", "", tf.stem)
            names.append(raw_name)

    with rasterio.open(out_path, "w", **meta) as dst:
        for i, (arr, name) in enumerate(zip(arrays, names), start=1):
            dst.write(arr, i)
            dst.set_band_description(i, name)
    logger.info(f"[Env-Current] {len(tif_files)} bandes empilées → {out_path.name}")


# ---------------------------------------------------------------------------
# A2 — WorldClim futurs  (R l.438-494)
# ---------------------------------------------------------------------------

def download_future_worldclim(
    config: dict,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Calcule les médianes multi-GCM des projections futures et les sauvegarde.

    Reproduit R l.454-494 (get_layers_future + rename_layers + tapp médiane) :
    - Pour chaque SSP et chaque GCM, charge les 4 périodes.
    - Regroupe par période, empile les GCM, calcule la médiane pixel-à-pixel.
    - Sorties : outputs/future_median_layers_1km/median_layers_{ssp}_{periode}.tif

    Les fichiers pré-téléchargés doivent être placés dans config["paths"]["climate_dir"]
    avec le schéma de nommage R :
      wc2.1_30s_bioc_{model}_ssp{ssp}_{period}_crop_pyrenees.tif
    ou (téléchargement brut WorldClim) :
      wc2.1_30s_bioc_{model}_ssp{ssp}_{period}.tif
    Si aucun fichier local n'est trouvé, un téléchargement est tenté.
    """
    if logger is None:
        logger = logging.getLogger("environment")

    out_dir     = Path(config["paths"]["output_dir"]) / "future_median_layers_1km"
    clim_dir    = Path(config["paths"]["climate_dir"])
    models      = config["environment"]["gcm_models"]
    ssps        = config["environment"]["ssps"]
    out_dir.mkdir(parents=True, exist_ok=True)

    produced: dict[str, Path] = {}

    for ssp in ssps:
        logger.info(f"[Env-Future] SSP {ssp} — traitement de {len(models)} GCM × 4 périodes")

        # Chargement de tous les rasters : [model_idx][period_idx] → array (bands, H, W)
        # Correspondance R : layers_future_list[(i-1)*4 + 1:(i*4)]
        model_period_arrays: list[list[np.ndarray | None]] = [
            [None] * 4 for _ in range(len(models))
        ]
        model_period_meta: rasterio.profiles.Profile | None = None
        band_names_ref: list[str] = []

        for m_idx, model in enumerate(models):
            for p_idx, (period_str, period_label) in enumerate(
                zip(_PERIOD_STRINGS, _PERIOD_LABELS)
            ):
                tif = _locate_or_download_future_tif(
                    clim_dir, model, ssp, period_str, period_label, logger
                )
                if tif is None:
                    logger.warning(
                        f"[Env-Future] Fichier manquant : {model} ssp{ssp} {period_str}"
                    )
                    continue

                with rasterio.open(tif) as src:
                    data = src.read().astype(np.float32)
                    data[data == src.nodata] = np.nan
                    if model_period_meta is None:
                        model_period_meta = src.meta.copy()
                        # Noms de bandes : rename_layers (R l.449-451)
                        raw_desc = list(src.descriptions)
                        band_names_ref = _rename_bands(
                            [d if d else f"band_{i}" for i, d in enumerate(raw_desc, 1)]
                        )
                    model_period_arrays[m_idx][p_idx] = data

        if model_period_meta is None:
            logger.error(f"[Env-Future] Aucun fichier disponible pour SSP {ssp} — ignoré.")
            continue

        n_bands = model_period_meta["count"]

        # Médiane par période (R l.483-492 : stack_list[j] + tapp médiane)
        for p_idx, period_label in enumerate(_PERIOD_LABELS):
            out_path = out_dir / f"median_layers_{ssp}_{period_label}.tif"
            if out_path.exists():
                logger.info(f"[Env-Future] Déjà présent, ignoré : {out_path.name}")
                produced[f"{ssp}_{period_label}"] = out_path
                continue

            # Collect arrays for this period across all models
            stacks: list[np.ndarray] = [
                model_period_arrays[m][p_idx]
                for m in range(len(models))
                if model_period_arrays[m][p_idx] is not None
            ]

            if not stacks:
                logger.warning(f"[Env-Future] Aucun modèle disponible ssp{ssp} {period_label}")
                continue

            # Stack shape : (n_models_ok, n_bands, H, W) → médiane sur axe 0
            # Équivalent R : tapp(stack, names(stack), median)
            stack_arr = np.stack(stacks, axis=0)  # (n_models, bands, H, W)
            median_arr = np.nanmedian(stack_arr, axis=0).astype(np.float32)

            out_meta = model_period_meta.copy()
            out_meta.update({
                "count": n_bands,
                "dtype": "float32",
                "compress": "lzw",
            })
            with rasterio.open(out_path, "w", **out_meta) as dst:
                dst.write(median_arr)
                for i, name in enumerate(band_names_ref, start=1):
                    dst.set_band_description(i, name)

            logger.info(
                f"[Env-Future] ssp{ssp} {period_label} : médiane sur {len(stacks)} GCM"
                f" → {out_path.name}"
            )
            produced[f"{ssp}_{period_label}"] = out_path

    return produced


def _locate_or_download_future_tif(
    clim_dir: Path,
    model: str,
    ssp: str,
    period_str: str,
    period_label: str,
    logger: logging.Logger,
) -> Path | None:
    """Localise un TIF futur pré-téléchargé ou le télécharge si absent."""
    # Cherche d'abord les fichiers pré-découpés (convention R)
    candidates = [
        clim_dir / f"wc2.1_30s_bioc_{model}_ssp{ssp}_{period_str}_crop_pyrenees.tif",
        clim_dir / f"wc2.1_30s_bioc_{model}_ssp{ssp}_{period_str}.tif",
        clim_dir / model / f"wc2.1_30s_bioc_{model}_ssp{ssp}_{period_str}.tif",
    ]
    for c in candidates:
        if c.exists():
            return c

    # Tentative de téléchargement
    url = _WORLDCLIM_FUTURE_URL_TPL.format(
        model=model, ssp=ssp, period=period_str
    )
    dest = clim_dir / f"wc2.1_30s_bioc_{model}_ssp{ssp}_{period_str}.tif"
    try:
        logger.info(f"[Env-Future] Téléchargement : {url}")
        resp = requests.get(url, timeout=300, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
        return dest
    except Exception as exc:
        logger.warning(f"[Env-Future] Téléchargement échoué ({url}) : {exc}")
        return None


# ===========================================================================
# PARTIE B — Sélection de variables par espèce (R l.570-668)
# ===========================================================================

# ---------------------------------------------------------------------------
# Helper : gridRecords  (équivalent fuzzySim::gridRecords, R l.578)
# ---------------------------------------------------------------------------

def _grid_records(
    raster_path: Path,
    presences: pd.DataFrame,
) -> pd.DataFrame:
    """Accroche les présences aux cellules raster et déduplique (1 ligne / cellule).

    Reproduit fuzzySim::gridRecords(rst, pres.coords, absences=FALSE) :
    - Trouve la cellule raster de chaque point (row/col)
    - Déduplique par cellule (thinning spatial à la résolution du raster)
    - Extrait les valeurs de toutes les bandes aux cellules retenues
    - Retourne un DataFrame avec colonnes : Pres, x, y, cells, bio_1, ..., bio_19
      (équivalent des colonnes renvoyées par gridRecords dans R)
    """
    lons = presences["lon"].values
    lats = presences["lat"].values

    with rasterio.open(raster_path) as src:
        rows, cols = rowcol(src.transform, lons, lats)
        rows = np.array(rows, dtype=int)
        cols = np.array(cols, dtype=int)

        # Numéro de cellule unique (R : cellnr)
        cellnr = rows * src.width + cols

        # Dédoublonnage
        df_idx = pd.DataFrame({"row": rows, "col": cols, "cellnr": cellnr})
        df_idx = df_idx.drop_duplicates(subset=["cellnr"])

        # Conserver uniquement les cellules dans les limites du raster
        in_bounds = (
            (df_idx["row"] >= 0) & (df_idx["row"] < src.height) &
            (df_idx["col"] >= 0) & (df_idx["col"] < src.width)
        )
        df_idx = df_idx[in_bounds].copy()

        if df_idx.empty:
            return pd.DataFrame()

        # Coordonnées des centres de cellule (x=lon, y=lat)
        r_arr = df_idx["row"].values
        c_arr = df_idx["col"].values
        xs, ys = rasterio_xy(src.transform, r_arr, c_arr)

        # Lecture fenêtrée : ne charger que le rectangle couvrant les occurrences
        row_min, row_max = int(r_arr.min()), int(r_arr.max())
        col_min, col_max = int(c_arr.min()), int(c_arr.max())
        window = rasterio.windows.Window.from_slices(
            (row_min, row_max + 1), (col_min, col_max + 1)
        )
        data = src.read(window=window)  # (bands, win_h, win_w)
        band_descs = [
            src.descriptions[i] if src.descriptions[i] else f"bio_{i+1}"
            for i in range(src.count)
        ]

        # Indices relatifs à la fenêtre
        r_local = r_arr - row_min
        c_local = c_arr - col_min

        result = pd.DataFrame({
            "Pres":   1,
            "x":      xs,
            "y":      ys,
            "cells":  df_idx["cellnr"].values,
        })
        for b_idx, bname in enumerate(band_descs):
            result[bname] = data[b_idx, r_local, c_local]

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# B1 — Sélection de variables  (R l.570-634)
# ---------------------------------------------------------------------------

def select_variables_for_species(
    species: str,
    layer_env_current: Path,
    config: dict,
    logger: logging.Logger | None = None,
) -> list[str]:
    """Sélectionne les variables bioclimatiques pour une espèce par analyse de corrélation.

    Reproduit R l.574-634 :
    1. gridRecords : thinning des présences à la résolution du raster (R l.578)
    2. Matrice de corrélation de Pearson sur les colonnes environnementales (R l.581)
    3. Paires corrélées > seuil (corrélation positive uniquement, R l.585 — pas abs())
    4. Groupes de variables corrélées (union-find, R l.589-608)
    5. Sélection par groupe :
       - bio_1 ET bio_12 dans le groupe → config["variable_selection"]["prefer_bio1_over_bio12"]
         (remplace readline() de R l.614 — paramètre automatisé)
       - bio_1 seul → sélection automatique bio_1 (R l.616)
       - bio_12 seul → sélection automatique bio_12 (R l.619)
       - Sinon → selon ranking (R l.623-625)

    Note de fidélité : les noms de bandes du raster sont 'bio_1', 'bio_2', ...
    (avec tiret bas) mais le ranking dans config utilise 'bio5', 'bio6', ...
    (sans tiret bas) — reproduisant l'état du script R où match() retourne NA
    pour les groupes hors bio_1/bio_12, et le premier élément du groupe est choisi.

    Sortie : outputs/<species>/selected_variables.csv  (colonne 'x', une variable/ligne)
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    occ_file    = species_dir / "final_occ_data.csv"
    out_csv     = species_dir / "selected_variables.csv"

    if not occ_file.exists():
        logger.error(f"[VarSel] {occ_file} introuvable — sélection ignorée.")
        return []

    occurrences = read_csv_safe(occ_file)
    if occurrences.empty:
        logger.warning(f"[VarSel] Aucune occurrence dans {occ_file}.")
        return []

    # --- gridRecords (R l.578) ---
    with timer(f"[VarSel] gridRecords {species}", logger):
        dat = _grid_records(layer_env_current, occurrences)

    if dat.empty:
        logger.warning(f"[VarSel] gridRecords vide pour '{species}'.")
        return []

    logger.info(
        f"[VarSel] '{species}' : {len(occurrences)} occurrences brutes → "
        f"{len(dat)} cellules uniques après thinning."
    )

    # Colonnes environnementales (R l.581 : dat[-c(1:4)] exclut x, y, cellnr, Pres)
    env_cols = [c for c in dat.columns if c not in ("Pres", "x", "y", "cells")]
    env_data = dat[env_cols].dropna()

    # --- Matrice de corrélation (R l.581 : cor(..., method="pearson")) ---
    corr_matrix = env_data.corr(method="pearson")

    # --- Paires corrélées (R l.585 : corr_matrix > threshold & corr_matrix < 1) ---
    threshold = config["variable_selection"]["correlation_threshold"]
    mask = (corr_matrix > threshold) & (corr_matrix < 1.0)
    pairs = np.argwhere(mask.values)

    # --- Groupes de variables corrélées (R l.589-608 : union-find) ---
    correlated_groups: list[set[str]] = []
    var_names = list(corr_matrix.columns)

    for row_i, col_i in pairs:
        var1 = var_names[row_i]
        var2 = var_names[col_i]
        found_group = False
        for grp in correlated_groups:
            if var1 in grp or var2 in grp:
                grp.update({var1, var2})
                found_group = True
                break
        if not found_group:
            correlated_groups.append({var1, var2})

    # Fusion des groupes qui se chevauchent (étape que le R ne fait pas explicitement
    # mais qui découle de la logique de la boucle — équivalent union-find complet)
    merged = True
    while merged:
        merged = False
        new_groups: list[set[str]] = []
        for grp in correlated_groups:
            absorbed = False
            for existing in new_groups:
                if grp & existing:
                    existing |= grp
                    absorbed = True
                    merged = True
                    break
            if not absorbed:
                new_groups.append(grp)
        correlated_groups = new_groups

    # --- Sélection par groupe (R l.611-627) ---
    ranking = config["variable_selection"]["ranking"]
    prefer_bio1 = config["variable_selection"].get("prefer_bio1_over_bio12", True)
    selected_vars: list[str] = []

    for group in correlated_groups:
        group_list = list(group)

        has_bio1  = "bio_1" in group
        has_bio12 = "bio_12" in group

        if has_bio1 and has_bio12:
            # R l.613-615 : readline() → remplacé par config
            choice = "bio_1" if prefer_bio1 else "bio_12"
            selected_vars.append(choice)
            logger.info(
                f"[VarSel] '{species}' : bio_1 et bio_12 corrélés "
                f"(groupe : {sorted(group_list)}) → '{choice}' choisi automatiquement "
                f"(config prefer_bio1_over_bio12={prefer_bio1})."
            )

        elif has_bio1:
            # R l.616-618
            selected_vars.append("bio_1")
            logger.info(f"[VarSel] '{species}' : 'bio_1' sélectionné automatiquement.")

        elif has_bio12:
            # R l.619-621
            selected_vars.append("bio_12")
            logger.info(f"[VarSel] '{species}' : 'bio_12' sélectionné automatiquement.")

        else:
            # R l.623-626 : ranking-based selection
            # Note : les noms de bandes ('bio_1') ne correspondent pas au ranking
            # ('bio5') → match retourne NaN → ordre arbitraire (premier élément).
            # Ce comportement est reproduit fidèlement depuis le script R.
            ranked = sorted(
                group_list,
                key=lambda v: ranking.index(v) if v in ranking else len(ranking),
            )
            selected_vars.append(ranked[0])
            logger.info(
                f"[VarSel] '{species}' : '{ranked[0]}' sélectionné depuis le groupe "
                f"{sorted(group_list)}."
            )

    # --- Variables non corrélées (R l.631-632) ---
    all_correlated = set().union(*correlated_groups) if correlated_groups else set()
    non_correlated = [v for v in var_names if v not in all_correlated]
    vars_sel = non_correlated + [v for v in selected_vars if v not in non_correlated]

    logger.info(
        f"[VarSel] '{species}' : {len(vars_sel)} variable(s) sélectionnée(s) : "
        f"{vars_sel}"
    )

    # Sauvegarde (R l.634 : write.csv(vars_sel, ...) → colonne 'x', une var/ligne)
    df_out = pd.DataFrame({"x": vars_sel})
    write_csv_output(df_out, out_csv)

    return vars_sel


# ---------------------------------------------------------------------------
# B2 — Résumé de la sélection (R l.637-668)
# ---------------------------------------------------------------------------

def compute_variable_selection_summary(
    config: dict,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Calcule le min/max de variables sélectionnées sur toutes les espèces.

    Reproduit R l.637-668 :
    - Lit selected_variables.csv de chaque espèce
    - Retourne un DataFrame avec colonnes : species, n_vars_selected
    - Logue les espèces aux extrêmes (min/max)
    """
    if logger is None:
        logger = logging.getLogger("environment")

    from src.utils import get_species_list
    species_list = get_species_list(config)

    out_dir = Path(config["paths"]["output_dir"])
    records = []

    for sp in species_list:
        csv_path = out_dir / sp / "selected_variables.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            n = len(df)
        else:
            n = 0
            logger.warning(f"[VarSel-Summary] selected_variables.csv absent pour '{sp}'.")
        records.append({"species": sp, "n_vars_selected": n})

    summary = pd.DataFrame(records)

    if not summary.empty and summary["n_vars_selected"].max() > 0:
        min_sp = summary.loc[summary["n_vars_selected"].idxmin(), "species"]
        max_sp = summary.loc[summary["n_vars_selected"].idxmax(), "species"]
        logger.info(
            f"[VarSel-Summary] Entre {summary['n_vars_selected'].min()} et "
            f"{summary['n_vars_selected'].max()} variables sélectionnées.\n"
            f"  Minimum : '{min_sp}' ({summary['n_vars_selected'].min()})\n"
            f"  Maximum : '{max_sp}' ({summary['n_vars_selected'].max()})"
        )

    return summary
