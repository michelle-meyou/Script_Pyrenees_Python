#!/usr/bin/env python3
"""Exécution séquentielle complète (étapes 1-4) pour UNE espèce.

Usage :
    python3 run_species.py "Ramonda myconi"
    python3 run_species.py "Delphinium montanum" --config config/config.yaml

C'est l'unité de travail indivisible : occurrences -> modélisation -> ensemble -> post-traitement.
Chaque espèce est indépendante, ce qui permet la parallélisation par espèce.
"""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

# Contrôle des threads pour éviter la sur-souscription en parallèle
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils import load_config, setup_logger, timer
from src.data_occurrences import (
    download_gbif_occurrences,
    download_inaturalist_occurrences,
    merge_occurrence_sources,
    remove_erroneous_coordinates,
    plot_occurrence_map,
)
from src.data_environment import select_variables_for_species
from src.sdm_modeling import run_sdm_for_species
from src import ensemble, projections
from src.postprocessing import run_postprocessing

_INTERRUPTED = False

def _handle_sigterm(signum, frame):
    global _INTERRUPTED
    _INTERRUPTED = True

signal.signal(signal.SIGTERM, _handle_sigterm)


def run_one_species(species: str, config_path: str = "config/config.yaml") -> dict:
    config = load_config(config_path)
    logger = setup_logger(species, config)
    t0 = time.perf_counter()

    logger.info("=" * 60)
    logger.info(f"  PIPELINE COMPLET : {species}")
    logger.info("=" * 60)

    # -- Étape 1 : Occurrences + sélection de variables ----------
    occ_source = "unknown"
    with timer(f"[Étape 1] Occurrences -- {species}", logger):
        _gbif_df = download_gbif_occurrences(species, config, logger)
        occ_source = "GBIF+iNat" if _gbif_df is not None else "iNat-only"
        download_inaturalist_occurrences(species, config, logger)
        merge_occurrence_sources(species, config, logger)
        remove_erroneous_coordinates(species, config, logger)

        n_occ_min = config["modeling"].get("n_occ_min", 10)
        if n_occ_min > 0:
            from src.utils import get_species_dir, read_csv_safe
            _final = get_species_dir(species, config) / "final_occ_data.csv"
            if _final.exists():
                _n = len(read_csv_safe(_final))
                if _n < n_occ_min:
                    logger.warning(
                        f"[OccMin] '{species}' : {_n} occurrence(s) < n_occ_min={n_occ_min} "
                        f"après nettoyage — modélisation ignorée (SKIPPED)."
                    )
                    return {
                        "species": species,
                        "status": "SKIPPED",
                        "reason": f"n_occ={_n} < n_occ_min={n_occ_min}",
                        "elapsed_s": time.perf_counter() - t0,
                        "occ_source": occ_source,
                    }

        plot_occurrence_map(species, config, logger)

        raster = Path(config["paths"]["output_dir"]) / "layers_cut_current_1km.tif"
        vars_sel = select_variables_for_species(species, raster, config, logger)

    if not vars_sel:
        logger.error(f"Aucune variable sélectionnée pour '{species}' -- abandon.")
        return {"species": species, "status": "FAILED", "reason": "no variables", "occ_source": occ_source}

    if _INTERRUPTED:
        logger.warning(f"SIGTERM reçu après étape 1 -- arrêt propre.")
        return {"species": species, "status": "INTERRUPTED", "elapsed_s": time.perf_counter() - t0, "occ_source": occ_source}

    # -- Étape 2 : Modélisation SDM (n_loops itérations) ---------
    with timer(f"[Étape 2] Modélisation -- {species}", logger):
        run_sdm_for_species(species, config, logger=logger)

    if _INTERRUPTED:
        logger.warning(f"SIGTERM reçu après étape 2 -- arrêt propre.")
        return {"species": species, "status": "INTERRUPTED", "elapsed_s": time.perf_counter() - t0, "occ_source": occ_source}

    # -- Étape 3 : Ensemble + projections futures ----------------
    with timer(f"[Étape 3] Ensemble + projections -- {species}", logger):
        retained = ensemble.filter_models_by_boyce(species, config, logger)
        if not retained:
            logger.warning(f"Aucun modèle retenu pour '{species}' -- étapes 3-4 partielles.")

        ensemble.compute_median_ensemble(species, config, logger)
        ensemble.summarize_filtered_evaluation(species, config, logger)
        projections.compute_mess(species, config, logger)
        projections.project_to_future(species, config, logger)

    # -- Étape 4 : Post-traitement ------------------------------
    with timer(f"[Étape 4] Post-traitement -- {species}", logger):
        summary = run_postprocessing(species, config, logger)

    elapsed = time.perf_counter() - t0
    logger.info("=" * 60)
    logger.info(f"  TERMINÉ : {species} -- {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    logger.info("=" * 60)

    return {"species": species, "status": "OK", "elapsed_s": elapsed, "summary": summary, "occ_source": occ_source}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline SDM pour une espèce")
    parser.add_argument("species", help="Nom scientifique de l'espèce")
    parser.add_argument("--config", default="config/config.yaml", help="Chemin config.yaml")
    args = parser.parse_args()

    result = run_one_species(args.species, args.config)
    print(f"\nRésultat : {result['species']} -> {result['status']} ({result.get('elapsed_s', 0):.0f}s)")
    sys.exit(0 if result["status"] == "OK" else 1)
