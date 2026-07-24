"""
utils.py
--------
Adaptation Python du script R "SDMs_endemic_species.R" (fonctions transverses)
Script R original : "Projecting spatiotemporal bioclimatic niche dynamics of
endemic Pyrenean plant species under climate change: how many will we lose?"
Auteurs du script R original : N. Collette, S. Pinel, V. Delorme-Hinoux, J.A.M. Bertrand
Adaptation Python réalisée par : [TON PRÉNOM NOM], stage [année/structure]
"""

from __future__ import annotations

import logging
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    """Charge et retourne le contenu de config.yaml sous forme de dict.

    Les chemins relatifs de la section ``paths`` sont résolus par rapport à
    la racine du projet (dossier parent de config/), et non au cwd courant,
    pour que le pipeline se comporte de la même façon quel que soit
    l'endroit depuis lequel il est lancé.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    _validate_config(cfg)
    project_root = path.resolve().parent.parent
    _resolve_paths(cfg, project_root)
    return cfg


def _resolve_paths(cfg: dict, project_root: Path) -> None:
    """Convertit les chemins relatifs de cfg["paths"] en chemins absolus."""
    for key, value in cfg["paths"].items():
        p = Path(value)
        if not p.is_absolute():
            cfg["paths"][key] = str((project_root / p).resolve())


def _validate_config(cfg: dict) -> None:
    required_keys = ["run", "paths", "study_area", "occurrences", "environment",
                     "variable_selection", "modeling", "logging"]
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise ValueError(f"Clés manquantes dans config.yaml : {missing}")
    valid_modes = {"test", "subset", "full"}
    if cfg["run"]["mode"] not in valid_modes:
        raise ValueError(f"run.mode doit être l'un de {valid_modes}")


# ---------------------------------------------------------------------------
# Species list
# ---------------------------------------------------------------------------

def get_species_list(config: dict, mode: str | None = None) -> list[str]:
    """Retourne la liste d'espèces selon run.mode.

    - "test"   → config["run"]["test_species"]
    - "subset" → espèces avec included==True dans species_list.csv (premières n)
    - "full"   → toutes les espèces avec included==True dans species_list.csv
    """
    if mode is None:
        mode = config["run"]["mode"]

    if mode == "test":
        return list(config["run"]["test_species"])

    csv_path = Path(config["paths"].get("species_list_csv",
                                        "config/species_list.csv"))
    if not csv_path.exists():
        raise FileNotFoundError(f"species_list.csv introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    included = df[df["included"].astype(bool)]["species"].tolist()

    if mode == "subset":
        n = config["run"].get("subset_n", 5)
        return included[:n]

    return included  # "full"


# ---------------------------------------------------------------------------
# Parallélisme
# ---------------------------------------------------------------------------

def get_default_n_jobs() -> int:
    """Nombre de workers par défaut, adapté à la plateforme.

    macOS + Apple Silicon (arm64) : 8 — nombre de cœurs performance typique,
    au-delà les cœurs efficacité ralentissent les calculs lourds (SDM).
    Sinon (Linux, autres macOS/Windows) : nb CPUs - 1, pour laisser un cœur
    à l'OS / à l'orchestrateur (SLURM, etc.).
    """
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return 8
    return max(1, (os.cpu_count() or 2) - 1)


# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------

def get_species_dir(species: str, config: dict) -> Path:
    """Crée (si nécessaire) et retourne outputs/<species>/."""
    out = Path(config["paths"]["output_dir"]) / species
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(species: str, config: dict) -> logging.Logger:
    """Configure et retourne un logger par espèce (fichier + console).

    Équivalent des cat()/message() du script R.
    """
    level_str = config["logging"].get("level", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)

    logger_name = species.replace(" ", "_")
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    # Évite les handlers dupliqués si appelé plusieurs fois
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console — forcer UTF-8 pour éviter les UnicodeEncodeError sur Windows (cp1252)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Fichier par espèce
    if config["logging"].get("per_species_file", True):
        log_dir = Path(config["paths"]["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{logger_name}.log"
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------

@contextmanager
def timer(label: str = "", logger: logging.Logger | None = None):
    """Context manager pour chronométrer une étape.

    Équivalent de Sys.time() / difftime() du script R.
    Usage :
        with timer("téléchargement GBIF", logger):
            ...
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        msg = f"{label} — {elapsed:.2f}s"
        if logger:
            logger.info(msg)
        else:
            print(msg)


# ---------------------------------------------------------------------------
# Study area
# ---------------------------------------------------------------------------

def load_study_area(config: dict) -> gpd.GeoDataFrame:
    """Charge le shapefile de la zone d'étude via geopandas.

    Équivalent de vect("polygon_PYRENEES.shp") du script R (terra).
    """
    shp_path = Path(config["paths"]["study_area_shp"])
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile zone d'étude introuvable : {shp_path}")
    return gpd.read_file(shp_path)


# ---------------------------------------------------------------------------
# I/O génériques
# ---------------------------------------------------------------------------

def read_csv_safe(path: str | Path, **kwargs) -> pd.DataFrame:
    """Lit un CSV ; lève FileNotFoundError avec message clair si absent."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV introuvable : {path}")
    return pd.read_csv(path, **kwargs)


def write_csv_output(df: pd.DataFrame, path: str | Path, **kwargs) -> None:
    """Écrit un DataFrame en CSV en créant le dossier parent si nécessaire.

    index=False par défaut (cohérent avec write.csv(..., row.names=FALSE) du R).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("index", False)
    df.to_csv(path, **kwargs)
