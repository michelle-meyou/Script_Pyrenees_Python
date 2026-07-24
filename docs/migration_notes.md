# Notes de migration R → Python — SDM Pyrénées

Ce document recense les choix de portage, les écarts méthodologiques connus
et les points de vigilance à relire en fin de migration.

---

## Choix de bibliothèques

### MaxEnt
- **Cible privilégiée** : `elapid` (interface proche de scikit-learn, plus complète).
- **Repli** : `maxnet` si `elapid` échoue à l'installation.
- **Statut** : ✅ **`elapid` 1.0.4 installé et fonctionnel** (`pip install elapid`).
  Retenu car l'installation a réussi du premier coup et son API
  `MaxentModel` (fit/predict façon scikit-learn) s'intègre proprement avec le
  reste du pipeline sklearn. `maxnet` n'a pas eu à être testé.

---

## Points de vigilance méthodologiques (à mentionner dans le rapport de stage)

### 1. AUC-PR : `sklearn.average_precision_score` ≠ `PRROC::pr.curve`
Le script R calcule l'AUC-PR avec `PRROC::pr.curve(..., $auc.integral)`, qui réalise
une **intégration trapézoïdale continue** de la courbe précision-rappel.
La migration Python utilise `sklearn.metrics.average_precision_score`, qui calcule la
**moyenne pondérée des précisions** (somme de `(R_n − R_{n-1}) · P_n`), sans interpolation.

➡️ **Limite méthodologique** : les deux estimateurs convergent sur de grands échantillons
mais peuvent diverger légèrement sur de petits jeux de données (cas fréquent ici, espèces
à faible nombre d'occurrences). À signaler comme écart attendu lors de la comparaison
des CSV R vs Python.

### 2. Découpage spatial maison ≠ `blockCV::cv_spatial`
`blockCV::cv_spatial` propose plusieurs stratégies de répartition des blocs entre folds
(`random`, `systematic`, `checkerboard`) ainsi qu'une optimisation de l'équilibre du nombre
de points par fold via `iteration = 1000` (le script R utilise `selection = "random"`).

La migration Python implémente une version simplifiée : **grille de blocs carrés**
(côté = `block_size / 1.5` en unités de la carte) + **assignation aléatoire** des blocs
aux k=4 folds (seed fixé).

➡️ **Écart à documenter** : la répartition exacte des points entre folds différera entre R
et Python (le R ré-échantillonne 1000 fois pour équilibrer les folds, pas la version Python).
Comparer la distribution du nombre de présences/absences par fold (R vs Python) et la
reporter comme source de variabilité dans les métriques d'évaluation.

---

## Autres écarts de portage (détail)

| Élément R | Équivalent Python | Note |
|---|---|---|
| `fuzzySim::Fav` | implémentation maison | Favorabilité de Real et al. (2006) |
| `modEvA::Boyce` | implémentation maison | Binning + corrélation de Spearman |
| `modEvA::threshMeasures(maxSSS)` | implémentation maison | Seuil max(Sens+Spec) |
| `prevalence(model)` | n_pres / (n_pres + n_abs) | Prévalence d'échantillon |
| `mgcv::gam s(var, sp=…)` | `pyGAM` `s()` avec `lam` | `sp` ↔ `lam` : mapping approximatif, non strictement équivalent |
| `stepAIC(direction="both")` | stepwise AIC maison (statsmodels) | Pas d'équivalent direct |
| `predicts::varImportance` | permutation importance (méthode unifiée) | voir note ci-dessous |
| `gbm` (R) | `sklearn.GradientBoostingClassifier` | n.trees→n_estimators, interaction.depth→max_depth, shrinkage→learning_rate, n.minobsinnode→min_samples_leaf, bag.fraction→subsample |
| `randomForest` (R) | `sklearn.RandomForestClassifier` | ntree→n_estimators, mtry→max_features, nodesize→min_samples_leaf |
| `maxnet` classes (l,q,h,p,t) | `elapid` feature_types (linear,quadratic,hinge,product,threshold) | regmult→beta_multiplier |

### Importance des variables : méthode de permutation unifiée
Le script R utilise **deux** méthodes : `randomForest::importance` (MeanDecreaseAccuracy)
pour RF, et `predicts::varImportance` (permutation) pour GLM/GAM/GBM/MXT.
La migration applique **une seule méthode** à tous les algorithmes : permutation de
chaque variable + baisse moyenne de l'AUC (ROC) sur n_repeats=5.
➡️ Les valeurs d'importance ne sont donc pas directement comparables, en niveau, à
celles du R (surtout pour RF). Le *classement relatif* des variables reste l'information
exploitable. À documenter comme écart méthodologique.
| `.rds` (saveRDS) | `.pkl` (joblib) | Sérialisation modèles (contrat de payload documenté en tête de section 3 de projections.py) |

### Projection future : médiane sur les modèles retenus
Dans `project_to_future` (R l.2265-2300), le script R réutilise des variables globales
`mxt_future_fav`/`glm_future_fav`/… via `assign()`/`get()` et les **écrase** s'il y a
plusieurs loops retenus pour un même algorithme — seule la dernière carte par algo est
conservée avant la médiane. La version Python **empile toutes les cartes retenues** avant
`np.nanmedian`. ➡️ Identique pour `n_loops=1` (phase de test) ; pour `n_loops>1`, la version
Python est plus correcte (et plus stable pour la parallélisation). À documenter.
