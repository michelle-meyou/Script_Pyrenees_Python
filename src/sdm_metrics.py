"""
sdm_metrics.py
--------------
Adaptation Python du script R "SDMs_endemic_species.R" (métriques d'évaluation SDM)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]

Réimplémentations maison des métriques R sans équivalent Python direct :
- favourability (fuzzySim::Fav)      → favourability()
- prévalence (fuzzySim::prevalence)  → sample_prevalence()
- Boyce Index (modEvA::Boyce)        → boyce_index()
- seuil maxSSS + Sensitivity         → max_sss_threshold(), sensitivity_maxsss()
- AUC-PR (PRROC::pr.curve)           → auc_pr()  (voir migration_notes.md, limite connue)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


# ---------------------------------------------------------------------------
# Prévalence & favorabilité
# ---------------------------------------------------------------------------

def sample_prevalence(presence: np.ndarray) -> float:
    """Prévalence d'échantillon = n_présences / n_total.

    Équivalent de fuzzySim::prevalence(model) appliqué au vecteur de réponse.
    """
    presence = np.asarray(presence)
    n_total = len(presence)
    if n_total == 0:
        return np.nan
    return float(np.sum(presence == 1) / n_total)


def favourability(pred: np.ndarray, sample_preval: float) -> np.ndarray:
    """Favorabilité indépendante de la prévalence (Real et al. 2006).

    Reproduit fuzzySim::Fav(pred, sample.preval).

    Formule (Real, Barbosa & Vargas 2006) :
        F = (P / (1 - P)) / ( n1/n0  +  P / (1 - P) )
    où :
        P     = probabilité prédite par le modèle
        n1/n0 = ratio prévalence/(1-prévalence) de l'échantillon
              = sample_preval / (1 - sample_preval)

    La favorabilité retire l'effet de la prévalence de l'échantillon, rendant
    les prédictions de modèles à prévalences différentes directement comparables.
    """
    pred = np.asarray(pred, dtype=float)
    # Ratio n1/n0 de l'échantillon
    if sample_preval <= 0 or sample_preval >= 1:
        return pred.copy()
    n1_n0 = sample_preval / (1.0 - sample_preval)

    # Éviter division par zéro quand pred == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = pred / (1.0 - pred)
        fav = odds / (n1_n0 + odds)
    # pred == 1 → favorabilité 1 ; pred == 0 → favorabilité 0
    fav = np.where(pred >= 1.0, 1.0, fav)
    fav = np.where(pred <= 0.0, 0.0, fav)
    return fav


# ---------------------------------------------------------------------------
# Seuil maxSSS & Sensitivity
# ---------------------------------------------------------------------------

def max_sss_threshold(obs: np.ndarray, pred: np.ndarray) -> float:
    """Seuil maximisant la somme Sensibilité + Spécificité (maxSSS).

    Reproduit le seuil "maxSSS" utilisé par modEvA::threshMeasures.
    Parcourt les seuils candidats (valeurs prédites uniques) et retient celui
    qui maximise Sensibilité + Spécificité (critère de Liu et al. 2013).
    """
    obs = np.asarray(obs)
    pred = np.asarray(pred, dtype=float)

    mask = ~np.isnan(pred)
    obs, pred = obs[mask], pred[mask]
    if len(pred) == 0:
        return np.nan

    thresholds = np.unique(pred)
    n_pos = np.sum(obs == 1)
    n_neg = np.sum(obs == 0)
    if n_pos == 0 or n_neg == 0:
        return np.nan

    best_thr, best_sss = thresholds[0], -np.inf
    for thr in thresholds:
        pred_pos = pred >= thr
        tp = np.sum(pred_pos & (obs == 1))
        tn = np.sum(~pred_pos & (obs == 0))
        sens = tp / n_pos
        spec = tn / n_neg
        sss = sens + spec
        if sss > best_sss:
            best_sss, best_thr = sss, thr
    return float(best_thr)


def sensitivity_maxsss(obs: np.ndarray, pred: np.ndarray) -> float:
    """Sensibilité calculée au seuil maxSSS.

    Reproduit threshMeasures(obs, pred, thresh="maxSSS", measures="Sensitivity").
    Sensibilité = TP / (TP + FN) = proportion de présences correctement prédites.
    """
    obs = np.asarray(obs)
    pred = np.asarray(pred, dtype=float)
    thr = max_sss_threshold(obs, pred)
    if np.isnan(thr):
        return np.nan
    pred_pos = pred >= thr
    tp = np.sum(pred_pos & (obs == 1))
    n_pos = np.sum(obs == 1)
    if n_pos == 0:
        return np.nan
    return float(tp / n_pos)


# ---------------------------------------------------------------------------
# Boyce Index
# ---------------------------------------------------------------------------

def boyce_index(
    obs: np.ndarray,
    pred: np.ndarray,
    n_windows: int = 101,
    window_width: float | None = None,
) -> float:
    """Indice de continuité de Boyce (Boyce et al. 2002 ; Hirzel et al. 2006).

    Reproduit modEvA::Boyce (méthode par défaut : fenêtres mobiles, sortie $Boyce).

    Méthode moving-window (identique au défaut de modEvA::Boyce) :
    - Les centres des fenêtres sont répartis uniformément sur [min(pred), max(pred)].
    - La largeur de chaque fenêtre est window_width (défaut : 1/10 de la gamme,
      comme nclass=10 de modEvA).
    - Pour chaque fenêtre centrée sur c :
          P = proportion de présences dont la prédiction tombe dans la fenêtre
          E = proportion de tous les points dont la prédiction tombe dans la fenêtre
          F = P / E   (predicted-to-expected ratio)
    - L'indice de Boyce est la corrélation de Spearman entre F et c.
    """
    obs = np.asarray(obs)
    pred = np.asarray(pred, dtype=float)

    mask = ~np.isnan(pred)
    obs, pred = obs[mask], pred[mask]
    if len(pred) == 0:
        return np.nan

    pred_pres = pred[obs == 1]
    if len(pred_pres) == 0:
        return np.nan

    pmin, pmax = np.min(pred), np.max(pred)
    if pmin == pmax:
        return np.nan

    if window_width is None:
        window_width = (pmax - pmin) / 10.0

    half_w = window_width / 2.0
    centers_arr = np.linspace(pmin, pmax, n_windows)
    centers, f_ratios = [], []

    n_pres_total = len(pred_pres)
    n_all_total = len(pred)

    for c in centers_arr:
        low, high = c - half_w, c + half_w
        in_pres = (pred_pres >= low) & (pred_pres <= high)
        in_all = (pred >= low) & (pred <= high)

        P = np.sum(in_pres) / n_pres_total
        E = np.sum(in_all) / n_all_total

        if E > 0:
            centers.append(c)
            f_ratios.append(P / E)

    if len(f_ratios) < 2:
        return np.nan

    rho, _ = spearmanr(centers, f_ratios)
    if np.isnan(rho):
        return np.nan
    return float(rho)


# ---------------------------------------------------------------------------
# AUC-PR
# ---------------------------------------------------------------------------

def auc_pr(obs: np.ndarray, pred: np.ndarray) -> float:
    """Aire sous la courbe précision-rappel.

    Approxime PRROC::pr.curve(...)$auc.integral via
    sklearn.metrics.average_precision_score.

    ⚠️ LIMITE MÉTHODOLOGIQUE (voir migration_notes.md §1) :
    average_precision_score = somme pondérée des précisions (pas d'interpolation),
    alors que PRROC réalise une intégration trapézoïdale continue. Les deux
    estimateurs peuvent diverger sur de petits échantillons.
    """
    obs = np.asarray(obs)
    pred = np.asarray(pred, dtype=float)

    mask = ~np.isnan(pred)
    obs, pred = obs[mask], pred[mask]
    if len(pred) == 0 or np.sum(obs == 1) == 0:
        return np.nan
    return float(average_precision_score(obs, pred))


# ---------------------------------------------------------------------------
# Score de performance combiné (R l.1315)
# ---------------------------------------------------------------------------

def performance_score(sensitivity: float, boyce: float, auc_pr_val: float) -> float:
    """Score combiné : 0.5·Boyce + 0.25·Sensitivity + 0.25·AUC_PR (R l.1315).

    Les NA sont traités comme 0 (comportement R l.1609-1611 pour GAM ;
    appliqué uniformément ici pour robustesse).
    """
    s = 0.0 if (sensitivity is None or np.isnan(sensitivity)) else sensitivity
    b = 0.0 if (boyce is None or np.isnan(boyce)) else boyce
    a = 0.0 if (auc_pr_val is None or np.isnan(auc_pr_val)) else auc_pr_val
    return 0.5 * b + 0.25 * s + 0.25 * a
