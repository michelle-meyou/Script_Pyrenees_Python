"""Filtrage des espèces avec des folds de CV spatiale vides.

Portage Python de Filter_species_empty_folds.R :
pour chaque espèce × 3 itérations, construit la table de modélisation
(pseudo-absences env_const), assigne les blocs spatiaux (k=4 folds),
et vérifie que chaque fold contient au moins une présence.

Les espèces avec au moins un fold vide sur l'une des 3 itérations
sont marquées included=False dans config/species_list.csv.

Prérequis : l'étape 1 (occurrences) doit avoir été exécutée pour toutes
les espèces (final_occ_data.csv + selected_variables.csv présents).

Usage :
    python filter_species_empty_folds.py [--n-jobs 8] [--n-loops 3]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.utils import (
    load_config,
    get_species_list,
    get_species_dir,
    setup_logger,
    get_default_n_jobs,
)
from src.sdm_modeling import build_modeling_table, make_spatial_blocks


def check_species_folds(
    species: str,
    config: dict,
    layer_env_current: Path,
    n_loops: int = 3,
) -> dict:
    """Vérifie si une espèce a des folds vides sur n_loops itérations."""
    logger = setup_logger(species, config)
    sp_dir = get_species_dir(species, config)

    occ_file = sp_dir / "final_occ_data.csv"
    vars_file = sp_dir / "selected_variables.csv"

    if not occ_file.exists():
        logger.warning(f"[Filter] {species} : final_occ_data.csv absent — ignorée.")
        return {"species": species, "status": "MISSING_DATA", "empty_folds": []}

    if not vars_file.exists():
        logger.warning(f"[Filter] {species} : selected_variables.csv absent — ignorée.")
        return {"species": species, "status": "MISSING_VARS", "empty_folds": []}

    empty_folds_info = []

    for i in range(1, n_loops + 1):
        try:
            table = build_modeling_table(species, layer_env_current, config, i, logger)
            if table is None:
                empty_folds_info.append({"loop": i, "dataset": "build_failed"})
                continue

            dat_env_const = table["dat_env_const"]

            folds = make_spatial_blocks(dat_env_const, config,
                                        seed=config["modeling"]["seed"],
                                        logger=logger)

            k = config["modeling"]["cv_k"]
            for f in range(1, k + 1):
                mask = folds == f
                n_pres_in_fold = int((dat_env_const.loc[mask, "presence"] == 1).sum())
                if n_pres_in_fold == 0:
                    empty_folds_info.append({
                        "loop": i, "dataset": "env_const", "fold": f,
                    })
                    logger.warning(
                        f"[Filter] {species} loop {i} : fold {f} (env_const) "
                        f"sans présence !"
                    )

        except Exception as exc:
            logger.error(f"[Filter] {species} loop {i} : erreur — {exc}")
            empty_folds_info.append({"loop": i, "dataset": "error", "error": str(exc)})

    status = "EMPTY_FOLDS" if empty_folds_info else "OK"
    logger.info(f"[Filter] {species} : {status} ({len(empty_folds_info)} problème(s))")
    return {"species": species, "status": status, "empty_folds": empty_folds_info}


def main():
    parser = argparse.ArgumentParser(
        description="Filtrage des espèces avec folds vides en CV spatiale")
    parser.add_argument("--n-jobs", type=int, default=None,
                        help="Workers parallèles (défaut : adaptatif selon la "
                             "plateforme -- 8 sur Apple Silicon, nb CPUs - 1 sinon)")
    parser.add_argument("--n-loops", type=int, default=3,
                        help="Nombre d'itérations de test (défaut : 3, comme le R)")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    config["run"]["mode"] = "full"
    species_list = get_species_list(config)

    layer_env_current = Path(config["paths"]["output_dir"]) / "layers_cut_current_1km.tif"
    if not layer_env_current.exists():
        print(f"ERREUR : raster courant introuvable : {layer_env_current}")
        sys.exit(1)

    n_jobs = args.n_jobs or get_default_n_jobs()
    print(f"Filtrage de {len(species_list)} espèces ({args.n_loops} loops, "
          f"n_jobs={n_jobs})")

    if n_jobs == 1:
        results = [
            check_species_folds(sp, config, layer_env_current, args.n_loops)
            for sp in species_list
        ]
    else:
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(check_species_folds)(sp, config, layer_env_current, args.n_loops)
            for sp in species_list
        )

    # --- Rapport ---
    ok = [r for r in results if r["status"] == "OK"]
    excluded = [r for r in results if r["status"] == "EMPTY_FOLDS"]
    missing = [r for r in results if r["status"].startswith("MISSING")]

    print(f"\n{'='*60}")
    print(f"RÉSULTATS DU FILTRAGE")
    print(f"  Espèces OK (toutes les folds peuplées) : {len(ok)}")
    print(f"  Espèces EXCLUES (folds vides) :          {len(excluded)}")
    if missing:
        print(f"  Espèces ignorées (données manquantes) :  {len(missing)}")
    print(f"{'='*60}")

    if excluded:
        print("\nEspèces exclues :")
        for r in excluded:
            folds_str = ", ".join(
                f"loop{e['loop']}/fold{e.get('fold','?')}"
                for e in r["empty_folds"]
            )
            print(f"  - {r['species']} : {folds_str}")

    if missing:
        print("\nEspèces ignorées (données manquantes) :")
        for r in missing:
            print(f"  - {r['species']} ({r['status']})")

    # --- Mise à jour de species_list.csv ---
    csv_path = Path(config["paths"].get("species_list_csv", "config/species_list.csv"))
    df = pd.read_csv(csv_path)
    excluded_names = {r["species"] for r in excluded}
    missing_names = {r["species"] for r in missing}
    df["included"] = df["species"].apply(
        lambda s: s not in excluded_names and s not in missing_names
    )

    df.to_csv(csv_path, index=False)
    n_included = df["included"].sum()
    print(f"\n→ species_list.csv mis à jour : {n_included} espèces included=True")
    print(f"  ({len(df) - n_included} exclues)")

    # Sauvegarder aussi le rapport détaillé
    report_path = Path(config["paths"]["log_dir"]) / "filter_empty_folds_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "species": r["species"],
            "status": r["status"],
            "n_problems": len(r["empty_folds"]),
            "details": str(r["empty_folds"]) if r["empty_folds"] else "",
        })
    pd.DataFrame(rows).to_csv(report_path, index=False)
    print(f"  Rapport détaillé : {report_path}")


if __name__ == "__main__":
    main()
