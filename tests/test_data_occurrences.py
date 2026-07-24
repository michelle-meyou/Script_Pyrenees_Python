"""
test_data_occurrences.py
------------------------
Test de bout en bout des 4 premières fonctions de data_occurrences.py
pour l'espèce de test "Ramonda myconi".

Exécution (depuis Script_Pyrenees_Python/) :
    python -m tests.test_data_occurrences

Note : ce script effectue des appels réseau réels (GBIF, iNaturalist).
Ne le lancer qu'après confirmation explicite.
"""

import sys
from pathlib import Path

# Permet d'importer src.* depuis la racine du projet
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, setup_logger
from src.data_occurrences import (
    download_gbif_occurrences,
    download_inaturalist_occurrences,
    merge_occurrence_sources,
    remove_erroneous_coordinates,
    plot_occurrence_map,
)


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)

    species = config["run"]["test_species"][0]  # "Ramonda myconi"
    logger  = setup_logger(species, config)

    logger.info(f"=== Test data_occurrences pour : {species} ===")

    # 1. GBIF
    logger.info("--- Étape 1 : download_gbif_occurrences ---")
    df_gbif = download_gbif_occurrences(species, config, logger)
    if df_gbif is not None:
        print(f"\n[GBIF] {len(df_gbif)} lignes dans GBIF_occ_raw_cleaned.csv")
        print(df_gbif[["lon", "lat"]].head())

    # 2. iNaturalist
    logger.info("--- Étape 2 : download_inaturalist_occurrences ---")
    df_inat = download_inaturalist_occurrences(species, config, logger)
    if df_inat is not None:
        print(f"\n[iNat] {len(df_inat)} lignes dans inaturalist_occ_raw_cleaned.csv")
        print(df_inat[["longitude", "latitude"]].head())

    # 3. Fusion
    logger.info("--- Étape 3 : merge_occurrence_sources ---")
    df_final = merge_occurrence_sources(species, config, logger)
    if df_final is not None:
        print(f"\n[Merge] {len(df_final)} lignes dans final_occ_data.csv")
        print(df_final.head())

    # 4. Suppression coordonnées erronées
    logger.info("--- Étape 4 : remove_erroneous_coordinates ---")
    df_clean = remove_erroneous_coordinates(species, config, logger)
    if df_clean is not None:
        print(f"\n[ErrCoords] {len(df_clean)} lignes après nettoyage")
        print(df_clean.head())

    # 5. Carte (optionnel — peut prendre du temps si téléchargement élévation)
    logger.info("--- Étape 5 : plot_occurrence_map ---")
    out_png = plot_occurrence_map(species, config, logger)
    if out_png:
        print(f"\n[Map] Carte sauvegardée : {out_png}")

    # Résumé final
    out_dir = Path(config["paths"]["output_dir"]) / species
    final_csv = out_dir / "final_occ_data.csv"
    if final_csv.exists():
        import pandas as pd
        df = pd.read_csv(final_csv)
        print(f"\n{'='*50}")
        print(f"RÉSUMÉ final_occ_data.csv — {species}")
        print(f"  Nombre de lignes : {len(df)}")
        print(f"  Colonnes        : {list(df.columns)}")
        print(f"  Premières lignes :")
        print(df.head(10).to_string(index=False))
    else:
        print(f"\n[AVERTISSEMENT] {final_csv} non trouvé.")


if __name__ == "__main__":
    main()
