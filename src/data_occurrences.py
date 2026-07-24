"""
data_occurrences.py
-------------------
Adaptation Python du script R "SDMs_endemic_species.R" (section 1, lignes 30-425)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]
"""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.merge import merge as rasterio_merge
from rasterio.mask import mask as rasterio_mask
from shapely.geometry import box
from pygbif import occurrences as gbif_occ
from pygbif import species as gbif_species
import pyinaturalist

from src.utils import (
    get_species_dir,
    load_study_area,
    read_csv_safe,
    setup_logger,
    timer,
    write_csv_output,
)

# ---------------------------------------------------------------------------
# Coordonnées erronées identifiées par consultation d'experts botaniques
# (R l.275-290 — commenté dans le script original, expertise Botanist J.-M. Lewin)
# Clés = noms d'espèces, valeurs = liste de tuples (lon, lat) à supprimer.
# ---------------------------------------------------------------------------
_ERRONEOUS_COORDINATES: dict[str, list[tuple[float, float]]] = {
    "Allium pyrenaicum":          [(1.249, 42.613)],
    "Antirrhinum molle":          [(-0.711923, 42.824776), (-1.30085, 42.633327)],
    "Cerastium pyrenaicum":       [(0.905994, 42.780056), (0.26235, 42.75663)],
    "Dianthus benearnensis":      [(0.180832, 42.282247)],
    "Endressia pyrenaica":        [(0.136877, 43.04603)],
    "Erodium lucidum":            [(1.4621370766, 42.7780995474)],
    "Medicago hybrida":           [(-0.056, 42.9801)],
    "Ramonda myconi":             [(-1.852566, 43.00483)],
    "Ranunculus pyrenaeus":       [(0.150673, 42.412258)],
    "Hormathophylla pyrenaica":   [(0.0588245, 42.6889062), (-0.0811784, 42.6889047)],
    "Petrocoptis pseudoviscosa":  [(-0.55, 42.51)],
    "Scrophularia pyrenaica":     [(1.81617, 42.62276), (1.16, 42.07),
                                   (1.2736260868, 42.1638510265)],
    "Thymelaea calycina":         [(-0.03364, 42.74621), (3.08864, 42.23223),
                                   (2.10814, 42.58787)],
    "Trisetum baregense":         [(0.01345, 42.93659)],
}

# Élévation 1 km : URL de téléchargement par pays (geodata R package)
_ELEVATION_URL_TEMPLATE = "https://geodata.ucdavis.edu/geodata/elv/{iso3}.tif"
_ELEVATION_COUNTRIES = ["FRA", "ESP", "AND"]


# ---------------------------------------------------------------------------
# Helper : GBIF search avec retry exponentiel + jitter sur HTTP 429
# ---------------------------------------------------------------------------

_GBIF_MAX_RETRIES  = 5
_GBIF_BACKOFF_BASE = 2   # secondes

def _gbif_search_with_retry(logger: logging.Logger, **kwargs) -> dict:
    """Appel gbif_occ.search avec retry exponentiel + jitter sur HTTP 429."""
    for attempt in range(_GBIF_MAX_RETRIES):
        try:
            return gbif_occ.search(**kwargs)
        except Exception as exc:
            if "429" in str(exc) and attempt < _GBIF_MAX_RETRIES - 1:
                wait = _GBIF_BACKOFF_BASE ** attempt + random.uniform(0, 1)
                logger.warning(
                    f"[GBIF] 429 rate-limit — tentative {attempt + 1}/{_GBIF_MAX_RETRIES}, "
                    f"attente {wait:.1f}s"
                )
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# 1. Téléchargement GBIF  (R l.36-65)
# ---------------------------------------------------------------------------

def download_gbif_occurrences(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> pd.DataFrame | None:
    """Télécharge et nettoie les occurrences GBIF pour une espèce.

    Reproduit R l.43-65 :
    - geodata::sp_occurrence  →  pygbif occurrences.search (avec pagination)
    - cleanCoords : coordinateUncertaintyInMeters < 1000, year >= 1970,
      occurrenceStatus == "PRESENT", suppression des NA sur année et incertitude
    - Sorties : GBIF_occ_raw_cleaned.csv, coord_only.csv

    Parameters
    ----------
    species : nom scientifique complet (ex. "Ramonda myconi")
    config  : dict chargé depuis config.yaml
    logger  : logger de l'espèce (utils.setup_logger)
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    out_cleaned  = species_dir / "GBIF_occ_raw_cleaned.csv"
    out_coords   = species_dir / "coord_only.csv"

    logger.info(f"[GBIF] Téléchargement pour : {species}")

    try:
        with timer(f"[GBIF] name_backbone({species})", logger):
            backbone = gbif_species.name_backbone(scientificName=species, taxonRank="species")
        # acceptedUsageKey d'abord : résout les synonymes (évite taxon keys trop larges)
        taxon_key = (backbone.get("acceptedUsageKey")
                     or backbone.get("usageKey")
                     or backbone.get("usage", {}).get("key"))
        if taxon_key is None:
            logger.warning(f"[GBIF] Clé taxonomique introuvable pour '{species}' — ignoré.")
            return None

        # Bounding box pour pré-filtrage (on filtre précisément sur la zone ensuite)
        bounds = config["study_area"]["bounds_inat"]  # [sw_lat, sw_lng, ne_lat, ne_lng]
        wkt_bbox = (
            f"POLYGON(("
            f"{bounds[1]} {bounds[0]},"
            f"{bounds[3]} {bounds[0]},"
            f"{bounds[3]} {bounds[2]},"
            f"{bounds[1]} {bounds[2]},"
            f"{bounds[1]} {bounds[0]}"
            f"))"
        )

        # Pagination : GBIF API limite à 300 enregistrements par requête
        all_records: list[dict] = []
        page_limit = 300
        offset = 0
        max_offset = config["occurrences"].get("gbif_max_offset", 99_000)
        with timer(f"[GBIF] téléchargement occurrences", logger):
            while True:
                resp = _gbif_search_with_retry(
                    logger,
                    taxonKey=taxon_key,
                    hasCoordinate=True,
                    occurrenceStatus="PRESENT",
                    geometry=wkt_bbox,
                    limit=page_limit,
                    offset=offset,
                )
                batch = resp.get("results", [])
                all_records.extend(batch)
                if resp.get("endOfRecords", True):
                    break
                if offset >= max_offset:
                    logger.warning(
                        f"[GBIF] '{species}' : plafond max_offset={max_offset} atteint "
                        f"— {len(all_records)} enregistrements conservés (résultats partiels)."
                    )
                    break
                offset += page_limit

        logger.info(f"[GBIF] {len(all_records)} enregistrements bruts récupérés.")

        if not all_records:
            logger.warning(f"[GBIF] Aucune occurrence trouvée pour '{species}'.")
            return None

        df = pd.DataFrame(all_records)

        # --- cleanCoords (R l.59) ---
        # coordinateUncertaintyInMeters < 1000, non-NA
        uncert_col = "coordinateUncertaintyInMeters"
        year_min   = config["occurrences"]["gbif_year_min"]
        uncert_max = config["occurrences"]["gbif_uncertainty_max_m"]

        if uncert_col in df.columns:
            df[uncert_col] = pd.to_numeric(df[uncert_col], errors="coerce")
            df = df[df[uncert_col].notna() & (df[uncert_col] < uncert_max)]

        # year >= year_min, non-NA (year.na.pass = FALSE dans R)
        if "year" in df.columns:
            df["year"] = pd.to_numeric(df["year"], errors="coerce")
            df = df[df["year"].notna() & (df["year"] >= year_min)]

        # occurrenceStatus PRESENT (abs.col dans cleanCoords)
        if "occurrenceStatus" in df.columns:
            df = df[df["occurrenceStatus"].str.upper() == "PRESENT"]

        # Renommer decimalLongitude/Latitude → lon/lat (convention R)
        rename_map = {}
        if "decimalLongitude" in df.columns:
            rename_map["decimalLongitude"] = "lon"
        if "decimalLatitude" in df.columns:
            rename_map["decimalLatitude"] = "lat"
        df = df.rename(columns=rename_map)

        df = df.dropna(subset=["lon", "lat"])
        logger.info(f"[GBIF] {len(df)} occurrences après nettoyage.")

        write_csv_output(df, out_cleaned)
        write_csv_output(df[["lon", "lat"]], out_coords)
        logger.info(f"[GBIF] Sorties : {out_cleaned.name}, {out_coords.name}")

        return df

    except Exception as exc:
        logger.error(f"[GBIF] Échec pour '{species}' : {exc}")
        return None


# ---------------------------------------------------------------------------
# 2. Téléchargement iNaturalist  (R l.67-103)
# ---------------------------------------------------------------------------

def download_inaturalist_occurrences(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> pd.DataFrame | None:
    """Télécharge et nettoie les occurrences iNaturalist pour une espèce.

    Reproduit R l.70-103 :
    - get_inat_obs(quality="research", geo=TRUE, bounds=bounds)  →  pyinaturalist
    - Filtre : positional_accuracy <= 1000, non-NA
    - Pause : config["occurrences"]["inat_request_delay_s"] secondes (Sys.sleep)
    - Sorties : inaturalist_occ_raw_cleaned.csv, supplemental_data_inaturalist.csv
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    out_raw   = species_dir / "inaturalist_occ_raw_cleaned.csv"
    out_suppl = species_dir / "supplemental_data_inaturalist.csv"

    logger.info(f"[iNat] Téléchargement pour : {species}")

    try:
        bounds = config["study_area"]["bounds_inat"]  # [sw_lat, sw_lng, ne_lat, ne_lng]
        quality = config["occurrences"]["inat_quality"]
        acc_max = config["occurrences"]["inat_positional_accuracy_max_m"]
        delay   = config["occurrences"]["inat_request_delay_s"]

        # pyinaturalist pagine automatiquement avec get_observations
        all_obs = pyinaturalist.get_observations(
            taxon_name=species,
            quality_grade=quality,
            geo=True,
            swlat=bounds[0],
            swlng=bounds[1],
            nelat=bounds[2],
            nelng=bounds[3],
            per_page=200,
        )

        results = all_obs.get("results", [])
        logger.info(f"[iNat] {len(results)} enregistrements bruts récupérés.")

        if not results:
            logger.warning(f"[iNat] Aucune observation trouvée pour '{species}'.")
            return None

        records = []
        for obs in results:
            loc = obs.get("location")
            if not loc:
                continue
            if isinstance(loc, str):
                lat_str, lon_str = loc.split(",")
                lat, lon = float(lat_str), float(lon_str)
            else:
                lat, lon = float(loc[0]), float(loc[1])
            records.append({
                "id":                  obs.get("id"),
                "observed_on":         obs.get("observed_on"),
                "taxon_name":          obs.get("taxon", {}).get("name"),
                "quality_grade":       obs.get("quality_grade"),
                "positional_accuracy": obs.get("positional_accuracy"),
                "latitude":            lat,
                "longitude":           lon,
                "uri":                 obs.get("uri"),
                "place_guess":         obs.get("place_guess"),
            })

        df = pd.DataFrame(records)

        # Filtre positional_accuracy <= acc_max, non-NA (R l.86-91)
        if "positional_accuracy" in df.columns:
            df["positional_accuracy"] = pd.to_numeric(
                df["positional_accuracy"], errors="coerce"
            )
            df = df[df["positional_accuracy"].notna() & (df["positional_accuracy"] <= acc_max)]

        logger.info(f"[iNat] {len(df)} observations après filtrage.")

        write_csv_output(df, out_raw)

        # supplemental_data_inaturalist.csv : lon/lat uniquement, colonnes renommées (R l.95-97)
        df_coords = df[["longitude", "latitude"]].copy()
        df_coords.columns = ["lon", "lat"]
        write_csv_output(df_coords, out_suppl)

        logger.info(f"[iNat] Sorties : {out_raw.name}, {out_suppl.name}")

        # Pause entre espèces (R l.99 : Sys.sleep(5))
        time.sleep(delay)

        return df

    except Exception as exc:
        logger.error(f"[iNat] Aucune donnée trouvée pour '{species}' : {exc}")
        return None


# ---------------------------------------------------------------------------
# 3. Suppression des coordonnées erronées  (R l.181-315)
# ---------------------------------------------------------------------------

def remove_erroneous_coordinates(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> pd.DataFrame | None:
    """Supprime les coordonnées identifiées comme erronées après inspection visuelle.

    Reproduit R l.274-315 (section commentée dans le script original).
    La liste des coordonnées erronées (_ERRONEOUS_COORDINATES) provient de la
    consultation d'experts botaniques (dont J.-M. Lewin) et est encodée dans
    ce module (équivalent du dict R `unwanted_coordinates_list`).

    Lit final_occ_data.csv, filtre les lignes correspondant aux couples (lon, lat)
    listés pour l'espèce, réécrit final_occ_data.csv (même comportement que R).
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    final_file  = species_dir / "final_occ_data.csv"

    if not final_file.exists():
        logger.warning(f"[ErrCoords] {final_file} introuvable — étape ignorée.")
        return None

    unwanted = _ERRONEOUS_COORDINATES.get(species, [])
    if not unwanted:
        logger.info(f"[ErrCoords] Aucune coordonnée erronée enregistrée pour '{species}'.")
        df = read_csv_safe(final_file)
        return df

    df = read_csv_safe(final_file)
    n_before = len(df)

    # Filtre : supprime les lignes où (lon, lat) correspond à un couple erroné
    # (R l.295-299 : filter(!((lon %in% ...) & (lat %in% ...))))
    mask_keep = pd.Series([True] * len(df), index=df.index)
    for lon_bad, lat_bad in unwanted:
        mask_keep &= ~((df["lon"] == lon_bad) & (df["lat"] == lat_bad))

    df_clean = df[mask_keep].copy()
    n_removed = n_before - len(df_clean)

    write_csv_output(df_clean, final_file)
    logger.info(
        f"[ErrCoords] '{species}' : {n_removed} point(s) supprimé(s) "
        f"({n_before} → {len(df_clean)})."
    )
    return df_clean


# ---------------------------------------------------------------------------
# 4. Fusion des sources  (R l.105-166)
# ---------------------------------------------------------------------------

def merge_occurrence_sources(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> pd.DataFrame | None:
    """Fusionne GBIF + iNaturalist + éventuelles sources supplémentaires.

    Reproduit R l.105-166 :
    - Lit coord_only.csv (GBIF, lon/lat)
    - Cherche tous les fichiers supplemental_data*.csv dans le dossier espèce
    - Vérifie la compatibilité des colonnes (warn si différentes)
    - rbind + na.omit + unique → réécrit coord_only.csv (R l.131)
    - Intersection spatiale avec la zone d'étude (st_intersection)
    - Écrit final_occ_data.csv (colonnes lon, lat uniquement)
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir  = get_species_dir(species, config)
    coord_file   = species_dir / "coord_only.csv"
    final_file   = species_dir / "final_occ_data.csv"

    if not coord_file.exists():
        # GBIF KO après tous les retries → fallback iNat-only
        suppl_files = sorted(species_dir.glob("supplemental_data*.csv"))
        if not suppl_files:
            logger.warning(
                f"[Merge] {coord_file} introuvable et aucune donnée iNat "
                f"pour '{species}' — fusion ignorée."
            )
            return None
        logger.warning(
            f"[Merge] GBIF KO → fallback iNat-only pour '{species}' "
            f"({len(suppl_files)} fichier(s))."
        )
        try:
            frames = []
            for sf in suppl_files:
                try:
                    df_s = pd.read_csv(sf)
                    df_s.columns = df_s.columns.str.strip()
                    frames.append(df_s)
                except Exception as exc:
                    logger.error(f"[Merge] Impossible de lire {sf.name} : {exc}")
            if not frames:
                return None
            df_base = (pd.concat(frames, ignore_index=True)
                         .dropna(subset=["lon", "lat"])
                         .drop_duplicates())
            write_csv_output(df_base[["lon", "lat"]], coord_file)
            study_area = load_study_area(config)
            pts = gpd.GeoDataFrame(
                df_base,
                geometry=gpd.points_from_xy(df_base["lon"], df_base["lat"]),
                crs=study_area.crs,
            )
            pts_in = gpd.sjoin(pts, study_area, how="inner", predicate="within")
            final_data = (pts_in[["lon", "lat"]]
                          .dropna().drop_duplicates().reset_index(drop=True))
            write_csv_output(final_data, final_file)
            logger.info(
                f"[Merge] '{species}' : {len(final_data)} occurrence(s) iNat-only "
                f"dans la zone d'étude → {final_file.name}"
            )
            return final_data
        except Exception as exc:
            logger.error(f"[Merge] Erreur fallback iNat pour '{species}' : {exc}")
            return None

    try:
        df_gbif = read_csv_safe(coord_file)

        # Liste des fichiers supplemental_data*.csv (R l.111)
        suppl_files = sorted(species_dir.glob("supplemental_data*.csv"))

        if suppl_files:
            for sf in suppl_files:
                try:
                    df_suppl = pd.read_csv(sf)
                    df_suppl.columns = df_suppl.columns.str.strip()  # trimws (R l.120)

                    # Vérification des colonnes (R l.122-124)
                    if sorted(df_gbif.columns.tolist()) != sorted(df_suppl.columns.tolist()):
                        logger.warning(
                            f"[Merge] Colonnes incompatibles pour '{species}' — "
                            f"GBIF : {list(df_gbif.columns)} vs {sf.name} : {list(df_suppl.columns)}"
                        )
                    else:
                        df_gbif = pd.concat([df_gbif, df_suppl], ignore_index=True)
                except Exception as exc:
                    logger.error(f"[Merge] Impossible de lire {sf.name} : {exc}")

            df_gbif = df_gbif.dropna().drop_duplicates()
            write_csv_output(df_gbif, coord_file)  # R l.131 : réécrit coord_only.csv
        else:
            logger.info(f"[Merge] Aucun fichier supplemental_data trouvé pour '{species}'.")

        # --- Intersection spatiale avec la zone d'étude (R l.138-166) ---
        study_area = load_study_area(config)

        points_gdf = gpd.GeoDataFrame(
            df_gbif,
            geometry=gpd.points_from_xy(df_gbif["lon"], df_gbif["lat"]),
            crs=study_area.crs,
        )

        # st_intersection (R l.153) — conserve uniquement les points dans la zone
        points_in = gpd.sjoin(points_gdf, study_area, how="inner", predicate="within")

        final_data = (
            points_in[["lon", "lat"]]
            .dropna()
            .drop_duplicates()
            .reset_index(drop=True)
        )

        write_csv_output(final_data, final_file)
        logger.info(
            f"[Merge] '{species}' : {len(final_data)} occurrence(s) dans la zone d'étude → "
            f"{final_file.name}"
        )
        return final_data

    except Exception as exc:
        logger.error(f"[Merge] Erreur pour '{species}' : {exc}")
        return None


# ---------------------------------------------------------------------------
# 5. Datasets de citation  (R l.319-424)
# ---------------------------------------------------------------------------

def build_citation_datasets(config: dict, logger: logging.Logger | None = None) -> None:
    """Construit les datasets de citation pour partage et DOI.

    Reproduit R l.360-424 :
    - iNaturalist_complete_dataset_citation.csv : concatène tous les
      inaturalist_occ_raw_cleaned.csv avec une colonne scientific_name
    - GBIF_complete_dataset_citation.csv : idem pour GBIF_occ_raw_cleaned.csv
    - GBIF_citation.txt :
      TODO — nécessite des identifiants GBIF (GBIF_USER / GBIF_PWD / GBIF_EMAIL)
      via pygbif.occurrences.download() et pygbif.occurrences.download_citation().
      Configurer les variables d'environnement GBIF_USER, GBIF_PWD, GBIF_EMAIL
      puis décommenter le bloc correspondant dans cette fonction.
    """
    if logger is None:
        logger = logging.getLogger("citation")

    out_dir = Path(config["paths"]["output_dir"])

    from src.utils import get_species_list
    species_list = get_species_list(config)

    # --- iNaturalist dataset (R l.367-394) ---
    inat_frames = []
    for sp in species_list:
        f = out_dir / sp / "inaturalist_occ_raw_cleaned.csv"
        if f.exists():
            df = pd.read_csv(f)
            df.insert(0, "scientific_name", sp)
            df = df.astype(str)
            inat_frames.append(df)

    if inat_frames:
        combined_inat = pd.concat(inat_frames, ignore_index=True)
        write_csv_output(combined_inat, out_dir / "iNaturalist_complete_dataset_citation.csv")
        logger.info("[Citation] iNaturalist_complete_dataset_citation.csv créé.")

    # --- GBIF dataset (R l.396-424) ---
    gbif_frames = []
    for sp in species_list:
        f = out_dir / sp / "GBIF_occ_raw_cleaned.csv"
        if f.exists():
            df = pd.read_csv(f)
            df.insert(0, "scientific_name", sp)
            df = df.astype(str)
            gbif_frames.append(df)

    if gbif_frames:
        combined_gbif = pd.concat(gbif_frames, ignore_index=True)
        write_csv_output(combined_gbif, out_dir / "GBIF_complete_dataset_citation.csv")
        logger.info("[Citation] GBIF_complete_dataset_citation.csv créé.")

    # TODO: GBIF_citation.txt via pygbif.occurrences.download()
    # Nécessite : GBIF_USER, GBIF_PWD, GBIF_EMAIL dans les variables d'environnement.
    # Voir R l.319-358 (occ_download + gbif_citation).


# ---------------------------------------------------------------------------
# Helpers élévation  (R l.186-203)
# ---------------------------------------------------------------------------

def _get_elevation_raster(config: dict, logger: logging.Logger) -> Path | None:
    """Retourne le chemin du raster d'élévation 1km, en le téléchargeant si nécessaire.

    Reproduit R l.188-203 (geodata::elevation_30s pour FRA, ESP, AND).
    Ordre de priorité :
    1. outputs/pyrenees_elevation_1km.tif déjà présent (issu du R ou d'un run précédent)
    2. Téléchargement des TIF pays depuis geodata.ucdavis.edu, fusion, crop, sauvegarde
    3. Retourne None si indisponible (la carte sera tracée sans fond d'élévation)
    """
    out_dir  = Path(config["paths"]["output_dir"])
    tif_path = out_dir / "pyrenees_elevation_1km.tif"

    if tif_path.exists():
        logger.info(f"[Elev] Raster existant utilisé : {tif_path}")
        return tif_path

    # Téléchargement des rasters pays (R l.194-196)
    elev_dir = out_dir / "elevation_1km"
    elev_dir.mkdir(parents=True, exist_ok=True)

    country_paths = []
    for iso3 in _ELEVATION_COUNTRIES:
        dest = elev_dir / f"{iso3}.tif"
        if not dest.exists():
            url = _ELEVATION_URL_TEMPLATE.format(iso3=iso3)
            logger.info(f"[Elev] Téléchargement {url}")
            try:
                resp = requests.get(url, timeout=120)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            except Exception as exc:
                logger.warning(f"[Elev] Échec téléchargement {iso3} : {exc}")
                continue
        country_paths.append(dest)

    if not country_paths:
        logger.warning("[Elev] Aucun raster d'élévation disponible.")
        return None

    # Fusion + crop (R l.197-200)
    bounds = config["study_area"]["bounds_inat"]  # [sw_lat, sw_lng, ne_lat, ne_lng]
    crop_box = box(bounds[1], bounds[0], bounds[3], bounds[2])

    try:
        datasets = [rasterio.open(p) for p in country_paths]
        merged, merged_transform = rasterio_merge(datasets)
        for ds in datasets:
            ds.close()

        meta = datasets[0].meta.copy()
        meta.update({
            "driver": "GTiff",
            "height": merged.shape[1],
            "width": merged.shape[2],
            "transform": merged_transform,
            "count": 1,
        })

        # Écriture temporaire puis re-lecture pour le crop
        tmp = elev_dir / "merged_tmp.tif"
        with rasterio.open(tmp, "w", **meta) as dst:
            dst.write(merged)

        with rasterio.open(tmp) as src:
            out_image, out_transform = rasterio_mask(
                src,
                [crop_box.__geo_interface__],
                crop=True,
            )
            out_meta = src.meta.copy()
            out_meta.update({
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
            })

        with rasterio.open(tif_path, "w", **out_meta) as dst:
            dst.write(out_image)

        tmp.unlink(missing_ok=True)
        logger.info(f"[Elev] Raster sauvegardé : {tif_path}")
        return tif_path

    except Exception as exc:
        logger.warning(f"[Elev] Impossible de construire le raster d'élévation : {exc}")
        return None


# ---------------------------------------------------------------------------
# 6. Carte des occurrences  (R l.186-267)
# ---------------------------------------------------------------------------

def plot_occurrence_map(
    species: str,
    config: dict,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Trace la carte des occurrences sur fond d'élévation 1km et la sauvegarde.

    Reproduit R l.220-267 (ggplot2 + geom_tile élévation + geom_point occurrences).
    - Lit final_occ_data.csv
    - Fond : raster d'élévation 1km (pyrenees_elevation_1km.tif)
    - Points : occurrences en rouge (pch=20, cex=0.1 → s=1 en matplotlib)
    - Sorties :
        outputs/<species>/<species>_occurrences_map_1km.png  (R l.258-259)
        outputs/raw_occurrences_map/<species>_raw_occurrences_map_1km.png  (R l.260-261)
    """
    if logger is None:
        logger = setup_logger(species, config)

    species_dir = get_species_dir(species, config)
    final_file  = species_dir / "final_occ_data.csv"

    if not final_file.exists():
        logger.warning(f"[Map] {final_file} introuvable — carte ignorée.")
        return None

    occurrences = read_csv_safe(final_file)
    bounds = config["study_area"]["bounds_inat"]  # [sw_lat, sw_lng, ne_lat, ne_lng]
    xlim = (bounds[1], bounds[3])
    ylim = (bounds[0], bounds[2])

    study_area = load_study_area(config)

    elev_path = _get_elevation_raster(config, logger)

    # --- Figure (R l.227-261) ---
    fig, ax = plt.subplots(figsize=(6, 3), dpi=150)

    if elev_path is not None:
        with rasterio.open(elev_path) as src:
            data = src.read(1).astype(float)
            data[data == src.nodata] = np.nan
            extent = [
                src.bounds.left, src.bounds.right,
                src.bounds.bottom, src.bounds.top,
            ]
        elev_min = np.nanmin(data)
        elev_max = np.nanmax(data)
        im = ax.imshow(
            data,
            extent=extent,
            origin="upper",
            cmap="terrain",
            vmin=elev_min,
            vmax=elev_max,
            aspect="auto",
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label(f"Number of presence: {len(occurrences)}", fontsize=5)
        cbar.ax.tick_params(labelsize=5)

    # Contour zone d'étude (R l.232 : geom_sf fill=NA)
    study_area.boundary.plot(ax=ax, color="black", linewidth=0.5)

    # Points occurrences en rouge (R l.233 : pch=20, cex=0.1, colour="red")
    ax.scatter(
        occurrences["lon"],
        occurrences["lat"],
        color="red",
        s=1,
        zorder=5,
        linewidths=0,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Longitude", fontsize=5)
    ax.set_ylabel("Latitude", fontsize=5)
    ax.tick_params(labelsize=5)
    ax.set_title(
        f"Land surveys of {species}",
        fontsize=5,
        fontweight="bold",
        fontstyle="italic",
    )

    plt.tight_layout()

    # Sauvegarde dans le dossier espèce (R l.258-259)
    out_species = species_dir / f"{species}_occurrences_map_1km.png"
    fig.savefig(out_species, dpi=150, bbox_inches="tight", facecolor="white")

    # Sauvegarde dans le dossier global (R l.260-261)
    raw_map_dir = Path(config["paths"]["output_dir"]) / "raw_occurrences_map"
    raw_map_dir.mkdir(parents=True, exist_ok=True)
    out_raw = raw_map_dir / f"{species}_raw_occurrences_map_1km.png"
    fig.savefig(out_raw, dpi=150, bbox_inches="tight", facecolor="white")

    plt.close(fig)
    logger.info(f"[Map] Cartes sauvegardées : {out_species.name}, {out_raw.name}")
    return out_species
