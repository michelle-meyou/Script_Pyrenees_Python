"""
figures.py
----------
Adaptation Python du script R "SDMs_endemic_species.R" (section 4 Post-processing,
lignes 2510-3813)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]

⚠️ MODULE NON IMPLÉMENTÉ (squelette).
Ces figures agrègent les sorties de TOUTES les espèces (CSV produits par
ensemble.py / projections.py). Elles ne sont testables qu'une fois plusieurs
espèces traitées — l'implémentation complète est prévue en fin de stage avec
des données réelles multi-espèces.

Chaque fonction ci-dessous documente :
- les lignes R correspondantes,
- les fichiers d'ENTRÉE lus (par espèce et/ou agrégés),
- les fichiers de SORTIE produits (mêmes noms que le script R),
- les étapes principales à implémenter.
"""

from __future__ import annotations

import logging
from pathlib import Path

# Les imports lourds (matplotlib, seaborn, geopandas, rasterio…) seront ajoutés
# au moment de l'implémentation de chaque figure.


# ===========================================================================
# Figure 4A & 4B — Performances des modèles  (R l.2548-2834)
# ===========================================================================

def figure_4ab_model_performance(config: dict, logger: logging.Logger | None = None) -> None:
    """Figures 4A & 4B : performances des modèles SDM pour toutes les espèces.

    Lignes R : 2548-2834.

    ENTRÉES (par espèce) :
        outputs/<species>/Figure_4AB_data_filtered_mean_evaluation.csv
            (moyennes par algo×métrique des modèles retenus — produit par
             ensemble.summarize_filtered_evaluation)
        outputs/<species>/final_occ_data.csv  (nb de présences, pour Figure 4Bbis)

    SORTIES (agrégées, dans outputs/) :
        Figure_4AB_data_shape_mean_evaluation_all_species.csv   (R l.2577)
        Figure_4A_Endemic Pyrenean plant species model performances.png  (R l.2731)
        Figure_4B_data_shape_averaging_evaluation_all_species.csv  (R l.2746)
        Figure_4Bbis_number of species presence.csv  (R l.2790)
        Figure_4B_Endemic Pyrenean plant species model performances.png  (R l.2832)

    ÉTAPES À IMPLÉMENTER :
        4A (l.2548-2731) :
          1. Concaténer les Figure_4AB_data_filtered_mean_evaluation.csv de toutes
             les espèces en un tableau "long" (espèce × algo × métrique).
          2. Tracer un graphe par métrique (Sensitivity, Boyce_Index, AUC_PR),
             une boîte/point par algorithme, toutes espèces confondues.
        4B (l.2733-2832) :
          1. Moyenner les métriques par algorithme sur l'ensemble des espèces.
          2. Croiser avec le nombre de présences par espèce (Figure_4Bbis).
          3. Tracer la performance moyenne par algorithme.
    """
    raise NotImplementedError(
        "figure_4ab_model_performance : à implémenter en fin de stage (multi-espèces)."
    )


# ===========================================================================
# Figure 5 — Changements d'étendue de suitabilité  (R l.2835-3112)
# ===========================================================================

def figure_5_extent_changes(config: dict, logger: logging.Logger | None = None) -> None:
    """Figure 5 : changements prédits d'étendue de niche bioclimatique sous SSP.

    Lignes R : 2835-3112.

    ENTRÉES (agrégées, dans outputs/) :
        Figure_5_data_1km_Predicted_extent_changes.csv  (R l.2861)
            dérivé de all_species_result_matrix (surfaces favorables km²,
            produit par projections.calculate_suitable_area pour current + 16
            combinaisons SSP×période — voir suitable area matrix R l.2455-2508).

    SORTIES (dans outputs/) :
        Figure_5_Predicted extent changes in bioclimatic suitability for endemic
            Pyrenean plant species under SSP for the 2021-2100 period.png  (R l.2971)

    ÉTAPES À IMPLÉMENTER :
        1. Charger la matrice des surfaces favorables (km²) par espèce × SSP × période.
        2. Calculer le pourcentage de variation par rapport à l'étendue actuelle
           (current) pour chaque SSP et période.
        3. Tracer, par espèce, l'évolution de l'étendue (gain/perte) — panel
           vertical (une ligne par espèce, colonnes = SSP).
    """
    raise NotImplementedError(
        "figure_5_extent_changes : à implémenter en fin de stage (multi-espèces)."
    )


# ===========================================================================
# Figure 6A — Hotspots de biodiversité bioclimatique  (R l.3113-3199)
# ===========================================================================

def figure_6a_hotspots(config: dict, logger: logging.Logger | None = None) -> None:
    """Figure 6A : changements de distribution / hotspots bioclimatiques.

    Lignes R : 3113-3199.

    ENTRÉES (par espèce) :
        outputs/<species>/pred_maps/Median_current_projection.tif  (ensemble médian actuel)
        outputs/<species>/binarised_maps/*_binarised.tif           (cartes binaires seuil maxSSS)
        outputs/<species>/pred_maps_futur_<period>/<ssp>_<period>_median.tif (projections)

    SORTIES (dans outputs/) :
        Figure_6A_*.png (carte de richesse/hotspots — empilement des cartes binaires
            de toutes les espèces ; nom exact à confirmer dans le R l.3113-3199).

    ÉTAPES À IMPLÉMENTER :
        1. Empiler les cartes binaires (présence bioclimatique) de toutes les espèces
           pour l'actuel et pour chaque SSP×période → carte de richesse spécifique.
        2. Identifier les hotspots (cellules de plus forte richesse cumulée).
        3. Cartographier l'actuel et le futur, et le delta de richesse.
    """
    raise NotImplementedError(
        "figure_6a_hotspots : à implémenter en fin de stage (multi-espèces)."
    )


# ===========================================================================
# Figure 6C — Recouvrement spatial actuel/futur  (R l.3200-3354)
# ===========================================================================

def figure_6c_spatial_overlap(config: dict, logger: logging.Logger | None = None) -> None:
    """Figure 6C : recouvrement spatial (%) entre distributions actuelle et future.

    Lignes R : 3200-3354.

    ENTRÉES (par espèce) :
        outputs/<species>/binarised_maps/pred_cond_median_binarised.tif (actuel)
        outputs/<species>/binarised_maps/<ssp>_<period>_median_binarised.tif (futur 2081-2100)

    SORTIES (dans outputs/) :
        Figure_6C_Projected_spatial_overlap_between_current_and_future_distributions_
            of_bioclimatically_suitable_areas.png  (R l.3304)

    ÉTAPES À IMPLÉMENTER :
        1. Pour chaque espèce et chaque SSP (période 2090/2081-2100) : croiser la
           carte binaire actuelle et future.
        2. Calculer le % de recouvrement = aire(actuel ∩ futur) / aire(actuel).
        3. Tracer la distribution du recouvrement par SSP (boxplot/points par espèce).
    """
    raise NotImplementedError(
        "figure_6c_spatial_overlap : à implémenter en fin de stage (multi-espèces)."
    )


# ===========================================================================
# Figure 6B — Déplacements altitudinal & latitudinal  (R l.3355-3787)
# ===========================================================================

def figure_6b_elevation_latitudinal_shift(
    config: dict, logger: logging.Logger | None = None
) -> None:
    """Figure 6B : déplacements altitudinaux et latitudinaux de la niche.

    Lignes R : 3355-3787 (préparation élévation l.3355-3532, préparation latitude
    l.3582-3665, figure finale l.3667-3769).

    ENTRÉES :
        outputs/<species>/pred_maps/Median_current_projection.tif
        outputs/<species>/pred_maps_futur_<period>/<ssp>_<period>_median.tif
        outputs/pyrenees_elevation_1km.tif  (raster d'élévation, pour l'altitude)

    SORTIES (dans outputs/) :
        Figure_6B_preparation_Predicted_changes_in_mean_elevation_of_threatened_
            endemic_Pyrenean_plant_species_under_climate_change_scenarios_by_2090.png  (R l.3532)
        Figure_Latitudinal_shift_by_2090_filtered_species.png  (R l.3665)
        Figure_6B_Projected_latitudinal_and_elevational_shifts_in_bioclimatic_suitability.png (R l.3769)

    ÉTAPES À IMPLÉMENTER :
        Élévation (l.3355-3532) :
          1. Pour chaque carte (actuelle/future) seuillée, extraire l'élévation
             moyenne des cellules favorables (croisement avec le raster d'élévation).
          2. Calculer le déplacement altitudinal moyen actuel → futur par SSP.
        Latitude (l.3582-3665) :
          1. Calculer le centroïde latitudinal des cellules favorables (actuel/futur).
          2. En déduire le déplacement latitudinal moyen par SSP.
        Figure combinée (l.3667-3769) :
          Tracer altitude vs latitude (flèches de déplacement) par espèce/SSP.
    """
    raise NotImplementedError(
        "figure_6b_elevation_latitudinal_shift : à implémenter en fin de stage (multi-espèces)."
    )


# ===========================================================================
# Appendix D — Cartes combinées des 59 espèces  (R l.3788-3813)
# ===========================================================================

def appendix_d_combined_maps(config: dict, logger: logging.Logger | None = None) -> None:
    """Annexe D : cartes de suitabilité actuelle et future pour les 59 espèces.

    Lignes R : 3788-3813.

    ENTRÉES (par espèce) :
        outputs/<species>/Appendix_D_Median_current_projection.pdf
        outputs/<species>/Appendix_D_Median_future_projection.pdf
        outputs/<species>/Appendix_D_Median_future_projection_with_MESS.pdf

    SORTIES (dans outputs/) :
        Appendix D combiné (PDF multi-pages regroupant les cartes de toutes les
        espèces — nom exact à confirmer dans le R l.3788-3813).

    ÉTAPES À IMPLÉMENTER :
        1. Parcourir les espèces incluses (species_list.csv).
        2. Assembler leurs PDF/cartes individuelles (actuel + futur + MESS) en un
           document unique paginé, une espèce par page.
    """
    raise NotImplementedError(
        "appendix_d_combined_maps : à implémenter en fin de stage (multi-espèces)."
    )


# ===========================================================================
# Orchestrateur  (appelé par run_pipeline.figures.generate_all)
# ===========================================================================

def generate_all(config: dict, logger: logging.Logger | None = None) -> None:
    """Génère toutes les figures du manuscrit après traitement de toutes les espèces.

    Appelle successivement les fonctions de figures (4A/4B, 5, 6A, 6C, 6B, Annexe D).
    Chaque figure est protégée par try/except : une figure non implémentée ou en
    échec ne bloque pas les autres (log d'avertissement).

    Note : ce module n'est pleinement opérationnel qu'avec plusieurs espèces
    traitées (mode run.mode = "subset" ou "full").
    """
    if logger is None:
        logger = logging.getLogger("figures")

    steps = [
        ("Figure 4A/4B", figure_4ab_model_performance),
        ("Figure 5",     figure_5_extent_changes),
        ("Figure 6A",    figure_6a_hotspots),
        ("Figure 6C",    figure_6c_spatial_overlap),
        ("Figure 6B",    figure_6b_elevation_latitudinal_shift),
        ("Annexe D",     appendix_d_combined_maps),
    ]
    for name, fn in steps:
        try:
            fn(config, logger)
            logger.info(f"[Figures] {name} générée.")
        except NotImplementedError as exc:
            logger.warning(f"[Figures] {name} non implémentée : {exc}")
        except Exception as exc:
            logger.error(f"[Figures] {name} en échec : {exc}")
