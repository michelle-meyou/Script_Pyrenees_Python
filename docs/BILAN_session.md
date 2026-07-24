# BILAN SESSION — Pipeline SDM Python ANTICI'PYR
**Date** : 2026-06-26  
**Auteur** : Michelle Meyou  
**Projet** : Traduction Python du pipeline R de N. Collette (SDMs espèces endémiques pyrénéennes)

---

## 1. Localisation du projet

| Élément | Chemin |
|---|---|
| Sources Python | `~/Script_Pyrenees_Python/` |
| Config active | `~/Script_Pyrenees_Python/config/config.yaml` |
| Logs par espèce | `~/Script_Pyrenees_Python/logs/<Espece>.log` |
| Outputs / modèles | `~/SDM_data/outputs/<Espece>/` |
| Log parallèle global | `~/Script_Pyrenees_Python/parallel_run.log` |
| Résultats agrégés | `~/SDM_data/outputs/pipeline_results.csv` |

---

## 2. Configuration active

```yaml
n_loops   : 10          # répétitions par espèce
n_jobs    : 1           # config.yaml (ignoré par run_parallel.py si --n_jobs passé)
algorithmes : GBM, MXT, RF, GAM, GLM   # → 5 × 10 = 50 items max par espèce
boyce_threshold_ensemble : 0.5
block_size : 79785 m    # blockCV spatial
cv_k      : 4
seed      : 123
```

Le run diagnostiqué a été lancé avec `python3 run_parallel.py --n_jobs 8` (8 workers `multiprocessing.Pool`).  
OMP/OPENBLAS/MKL/NUMEXPR tous fixés à `1` dans `run_parallel.py` (lignes 24-27).  
Backend joblib : **non utilisé** — le parallélisme inter-espèces est géré par `multiprocessing.Pool`.

---

## 3. Résultats du run (2026-06-25)

### 3.1 Statut global

- **55 espèces OK** / 59 traitées  
- **4 espèces FAILED** (pipeline interrompu à l'Étape 1)

### 3.2 Définition d'un "item"

> **1 item = 1 fichier `.tif` dans `pred_maps/`** référencé dans `filtered_model_used_for_ensemble&projections.csv`.  
> Maximum théorique : **50 items** (5 algos × 10 loops).  
> Après filtre **Boyce ≥ 0.5** : variable selon l'espèce.

### 3.3 Tableau complet par espèce

| Espèce | Statut | Items retenus | Loops bruts | Note |
|---|---|---|---|---|
| Achillea chamaemelifolia | FAILED | N/A | — | GBIF 429 parallèle |
| Allium pyrenaicum | FAILED | N/A | — | GBIF 429 parallèle |
| Androsace ciliata | OK | 50 | 10 | 50/50 — excellent |
| Androsace laggeri | FAILED | N/A | — | GBIF 429 parallèle (84 iNat perdues) |
| Androsace pyrenaica | OK | 49 | 10 | |
| Antirrhinum molle | OK | 44 | 10 | |
| Antirrhinum sempervirens | OK | 38 | 10 | |
| Arenaria oscensis | OK | 27 | 10 | Signal faible (cas A légitime) |
| Armeria bubanii | OK | 47 | 10 | |
| Campanula jaubertiana | OK | 29 | 10 | |
| Campanula precatoria | OK | 27 | 10 | |
| Centaurea costae | OK | 18 | 10 | |
| Centaurea emigrantis | OK | 27 | 10 | |
| Cerastium pyrenaicum | OK | 43 | **9** | Loop 1 crash PIRLS (Bug B3) |
| Cirsium glabrum | OK | 46 | 10 | |
| Delphinium montanum | OK | 30 | 10 | |
| Dianthus benearnensis | OK | 27 | 10 | |
| Draba subnivalis | OK | 46 | 10 | |
| Endressia pyrenaica | OK | 40 | 10 | |
| Erodium lucidum | OK* | **0** | 10 | 1 seule occ. après thinning → Boyce=NaN (Bug B4) |
| Festuca altopyrenaica | OK | 21 | 10 | Signal faible |
| Festuca borderei | OK | 47 | 10 | |
| Festuca pyrenaica | OK | 46 | 10 | |
| Galeopsis pyrenaica | OK | 47 | 10 | |
| Galium cespitosum | OK | 47 | 10 | |
| Iberis bernardiana | OK | 32 | 10 | |
| Iberis spathulata | OK | 49 | 10 | |
| Knautia lebrunii | OK | 40 | 10 | |
| Leucanthemum graminifolium | OK | 23 | 10 | |
| Linaria bubanii | OK | 38 | 10 | |
| Medicago hybrida | OK | 17 | 10 | Signal très faible |
| Minuartia cerastiifolia | OK | 42 | 10 | |
| Narcissus bicolor | OK | 39 | 10 | |
| Onobrychis pyrenaica | OK | 19 | 10 | |
| Petrocoptis crassifolia | OK | 18 | **7** | Loops 2,4,6 crash PIRLS (Bug B3) |
| Petrocoptis hispanica | OK | 23 | 10 | |
| Petrocoptis montsicciana | OK | 32 | 10 | |
| Pinguicula longifolia | OK | 13 | 10 | Signal très faible |
| Ramonda myconi | OK | 49 | 10 | |
| Ranunculus pyrenaeus | OK | 47 | 10 | |
| Ranunculus ruscinonensis | OK | 24 | 10 | |
| Rhaponticum centauroides | FAILED | N/A | — | GBIF 400 (offset=99900, taxon key trop large) |
| Salix pyrenaica | OK | 40 | 10 | |
| Santolina benthamiana | OK | 17 | 10 | |
| Saponaria caespitosa | OK | 39 | 10 | |
| Saxifraga aquatica | OK | 49 | 10 | |
| Saxifraga aretioides | OK | 38 | 10 | |
| Saxifraga geranioides | OK | 39 | 10 | |
| Saxifraga hariotii | OK | 30 | **9** | 1 loop crash PIRLS (Bug B3) |
| Saxifraga intricata | OK | 42 | **9** | 1 loop crash PIRLS (Bug B3) |
| Saxifraga media | OK | 50 | 10 | 50/50 — excellent |
| Saxifraga umbrosa | OK | 47 | 10 | |
| Scrophularia pyrenaica | OK | 16 | 10 | Signal faible |
| Silene borderei | OK | 47 | 10 | |
| Thalictrum macrocarpum | OK | 45 | 10 | |
| Thymelaea calycina | OK | 28 | 10 | |
| Trisetum baregense | OK | 28 | 10 | |
| Viola diversifolia | OK | 47 | 10 | |
| Xatartia scabra | OK | 28 | 10 | |

*Erodium lucidum apparaît OK dans pipeline_results.csv mais n'a aucun modèle utilisable.

---

## 4. Analyse des écarts (cas A vs cas B)

### Cas A — Légitimes (filtre Boyce)

La variation 0–50 items après filtre est **entièrement normale**. Le critère Boyce ≥ 0.5 élague les modèles dont le score Boyce < 0.5 sur les données de validation. Cela dépend de :
- La qualité du signal bioclimatique de l'espèce
- La configuration spatiale des blocs (blockCV) de chaque loop
- La composition aléatoire des pseudo-absences

Les écarts 32/34 items (ex. Iberis bernardiana, Petrocoptis montsicciana) sont des cas A légitimes.

### Cas B — Vrais bugs identifiés

#### Bug B1 — GBIF 429 en exécution parallèle ★ CRITIQUE

**Espèces touchées** : Achillea chamaemelifolia, Allium pyrenaicum, Androsace laggeri  
**Mécanisme** : 8 workers démarrent simultanément à 13:17:02. Chacun fait sa 1ère page GBIF (offset=0) en ~4s, puis toutes les 2es pages (offset=300-600) arrivent groupées → rate-limit GBIF 429.  
**Conséquence** : `download_gbif_occurrences()` capture l'exception et retourne `None` → pas de `coord_only.csv` → `merge_occurrence_sources()` ignore silencieusement toutes les données iNaturalist → `final_occ_data.csv` jamais créé → pipeline aborte "Aucune variable sélectionnée".  
**Perte** : 84 observations iNat pour Androsace laggeri définitivement perdues pour ce run.  
**En séquentiel** : ne se produit pas (délais naturels de plusieurs minutes entre espèces).  
**Fichier** : `src/data_occurrences.py` — `download_gbif_occurrences()` manque de retry/backoff.  
**À corriger** : (1) retry avec backoff exponentiel sur 429, (2) fallback iNat-only si GBIF échoue.

#### Bug B2 — GBIF 400 (Rhaponticum centauroides)

**Mécanisme** : Le `taxon_key=3065` est trop générique (synonyme taxonomique très large). La pagination a parcouru 333 pages × 300 = 99 900 résultats en **3h30** avant d'atteindre la limite dure de l'API GBIF (offset max = 100 000).  
**Non lié au parallélisme** : se produirait aussi en séquentiel.  
**À corriger** : vérifier le backbone GBIF (`acceptedUsageKey`) et imposer un plafond `max_offset=99_000`.

#### Bug B3 — PIRLS divergence (LogisticGAM) tue toute la loop ★ CRITIQUE

**Espèces touchées** : Petrocoptis crassifolia (loops 2,4,6), Cerastium pyrenaicum (loop 1), Saxifraga hariotii, Saxifraga intricata.  
**Mécanisme** : Dans `run_sdm_for_species()` (sdm_modeling.py:1062-1068), les 5 algos sont évalués dans **un seul dict literal** :
```python
results = {
    "GBM": fit_and_evaluate_gbm(...),  # OK — résultat calculé
    "MXT": fit_and_evaluate_maxent(...),  # OK
    "RF":  fit_and_evaluate_rf(...),   # OK
    "GAM": fit_and_evaluate_gam(...),  # lève OptimizationError ici
    "GLM": fit_and_evaluate_glm(...),  # jamais atteint
}
```
Python évalue les valeurs en ordre. Si GAM diverge, l'exception remonte au `except` de la ligne 1117 → `continue` → **les résultats GBM/MXT/RF déjà calculés sont silencieusement abandonnés** (jamais sauvegardés en .pkl ni en .tif).  
**Non lié au parallélisme** : se produit identiquement en séquentiel.  
**À corriger** : envelopper chaque algo dans son propre try/except avant la construction du dict.

#### Bug B4 — Absence de garde-fou n_occ_min (Erodium lucidum)

**Mécanisme** : 1 seule occurrence après thinning → 1 présence + 1 PA → 2 blocs spatiaux → blockCV à 4 folds impossible → "zero-size array to reduction operation maximum" → Boyce=NaN sur tous les modèles → 0 items retenus malgré status=OK dans pipeline_results.csv.  
**Analogie R** : le script R avait `Filter_species_empty_folds.R` pour exclure ces cas avant modélisation.  
**À corriger** : ajouter un seuil `n_occ_min` (suggéré : 10 occurrences après thinning) avant d'entrer en Étape 2.

#### Bug B5 — GLM "not in index" (Petrocoptis crassifolia, loops 5 & 10)

**Mécanisme** : stepAIC sélectionne des termes d'interaction (`bio_2:bio_3:bio_15:...`) que le code de prédiction raster (`_predict_payload_to_raster`) cherche comme colonnes individuelles → `KeyError`. Le .pkl est sauvegardé mais le .tif ne peut pas être créé.  
**Impact** : ces 2 modèles GLM existent en .pkl mais sont exclus du filtre (pas de .tif référençable).

---

## 5. Fix appliqué en session — Couche grise MESS

### Problème

`Appendix_D_Median_future_projection_with_MESS.pdf` affichait les 16 cartes futures **sans couche grise** sur les zones non-analogues, alors que la légende mentionnait "Non-analogous bioclimatic conditions (MESS < 0)".

### Diagnostic

Fichier : `src/postprocessing.py`, fonction `plot_future_projection_pdfs()`, ligne ~309.

**3 bugs dans l'ancien code :**
```python
# ANCIEN CODE (buggy)
mask = np.where(np.isfinite(mess), 1.0, np.nan)   # Bug 1 : teste isfinite, pas mess<0
ax.imshow(mask, extent=extent, origin="upper",
          cmap="gray_r", alpha=0.55, vmin=0, vmax=1) # Bug 2 : gray_r(1.0)=noir, pas gris
                                                       # Bug 3 : NaN dans ndarray = comportement imshow instable
```

### Correctif appliqué

```python
# NOUVEAU CODE (corrigé)
if msrc.nodata is not None:
    mess[mess == msrc.nodata] = np.nan
mask_nonanalog = np.isfinite(mess) & (mess < 0)   # condition correcte
grey = np.ma.masked_where(~mask_nonanalog, np.ones_like(arr))  # masked array = transparent là où pas non-analogue
ax.imshow(grey,
          cmap=ListedColormap(["#9e9e9e"]),   # gris R-fidèle, opaque
          vmin=0, vmax=1, alpha=1.0,
          extent=extent, origin="upper")
```

Légende remplacée par un `Patch` matplotlib avec `facecolor="#9e9e9e"`.

### Validation

Testé sur **Delphinium montanum SSP 585 2090** : large zone grise visible au centre-est des Pyrénées, cohérente avec la référence R. SSP 126 2030 : zone grise minimale (peu de non-analogie), attendu.

**Propriétés vérifiées :**
- Grids MESS et suitabilité identiques (même extent, même transform, même shape 189×639)
- Tous les pixels MESS valides ont MESS < 0 pour ce run (toutes espèces testées)
- Le masque NaN (océan / hors-emprise) reste distinct du masque MESS
- L'ordre de tracé suitabilité → overlay gris est conservé

---

## 6. État des fichiers modifiés

| Fichier | Modification | Statut |
|---|---|---|
| `src/postprocessing.py` | Fix overlay MESS (3 bugs corrigés) + import `ListedColormap` + légende `Patch` | ✅ Appliqué |

---

## 7. À faire — Prochaines étapes

### Priorité haute (bugs)

- [ ] **Bug B1** — Ajouter retry/backoff exponentiel sur GBIF 429 dans `data_occurrences.py:download_gbif_occurrences()`. Puis fallback iNat-only si GBIF reste KO après N tentatives. Relancer Achillea, Allium, Androsace laggeri.
- [ ] **Bug B3** — Isoler chaque algo dans un `try/except` individuel dans `sdm_modeling.py:run_sdm_for_species()` (ligne ~1062). Permet de sauvegarder GBM/MXT/RF même si GAM diverge.
- [ ] **Bug B4** — Ajouter garde-fou `n_occ_min = 10` après thinning (avant Étape 2). Logger WARNING et skip si insuffisant. Impacte Erodium lucidum.
- [ ] **Bug B2** — Rhaponticum centauroides : vérifier `acceptedUsageKey` dans GBIF backbone. Ajouter plafond `max_offset = 99_000` avec warning.

### Priorité normale

- [ ] **Bug B5** — GLM interaction terms : corriger le nom des features dans `_predict_payload_to_raster()` pour gérer les termes d'interaction stepAIC (Petrocoptis crassifolia loops 5 & 10).
- [ ] **MESS coverage** — Investiguer pourquoi le MESS ne couvre que ~10% des pixels (11 434/120 771) vs ~53% pour la suitabilité. Probablement un masque trop restrictif dans `sdm_metrics.py` ou `projections.py` lors du calcul MESS.
- [ ] **Regenerer les PDFs** `Appendix_D_Median_future_projection_with_MESS.pdf` pour toutes les 55 espèces OK avec le nouveau code.

### Vérification visuelle restante

- [ ] Comparer PDF Appendix_D actuel avec référence R pour 2-3 espèces représentatives
- [ ] Vérifier que la couche grise MESS apparaît correctement sur espèces avec signal fort (Androsace ciliata, Ramonda myconi) et faible (Pinguicula longifolia)

---

## 8. Notes techniques

### Graines RNG
- `seed=123` passé à `make_spatial_blocks()` et aux algos. Non dérivé par (espèce, loop) → la variabilité entre loops vient uniquement du tirage des PA.

### Threads
- `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=1` (run_parallel.py lignes 24-27). Pas de sur-souscription.

### Reprise (resume)
- `run_parallel.py --resume` lit `pipeline_results.csv` et saute les espèces `status=OK`.
- Idempotence intra-espèce : si les 5 .pkl d'une loop existent, la loop est sautée (`continue` ligne 1047).

### Fichiers de sortie par espèce (Étape 2-4)
```
outputs/<Espece>/
  raw_data_modeling/dat_{env_const,random}_loop_<i>.csv
  pred_models_current/{glm,rf,gbm,gam,mxt}_mod<i>.pkl
  pred_maps/{glm,rf,gbm,gam}_fav<i>.tif, mxt_pred<i>.tif
  pred_maps/Median_current_projection.tif
  pred_maps_futur_{2030,2050,2070,2090}/{ssp}_{period}_median.tif
  MESS_layers/mess_{ssp}_{period}.tif
  filtered_model_used_for_ensemble&projections.csv  (items retenus, 1 ligne = 1 .tif)
  raw_evaluation_all_loop.csv          (1 ligne = 1 loop, 15 colonnes métriques)
  dat_evaluation_ensemble_modeling.csv
  parameters_best_model_all_loop.csv
  Appendix_D_Median_future_projection.pdf
  Appendix_D_Median_future_projection_with_MESS.pdf  ← FIX appliqué
  Appendix_D_Median_current_projection.pdf
```
