#!/usr/bin/env python3
"""Exécution parallèle du pipeline SDM sur plusieurs espèces.

Usage :
    python3 run_parallel.py                        # toutes les espèces (config mode)
    python3 run_parallel.py --n_jobs 8             # 8 espèces en parallèle
    python3 run_parallel.py --n_jobs 4 --subset 10 # 4 en parallèle, 10 premières
    python3 run_parallel.py --species "Esp1,Esp2"  # espèces ciblées (virgule)
    python3 run_parallel.py --dry-run              # afficher sans lancer
    python3 run_parallel.py --resume               # reprendre (skip espèces status=OK)
    python3 run_parallel.py --n_jobs 8 --lpt --force --species "Esp1,Esp2" --report rapport.md

Chaque espèce est traitée indépendamment via run_species.run_one_species.
Les résultats sont sauvegardés dans outputs/pipeline_results.csv au fur et à mesure.
"""
import argparse
import csv
import datetime
import multiprocessing
import os
import sys
import time
from pathlib import Path

# Contrôle des threads AVANT tout import numpy/sklearn
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils import load_config, get_species_list, get_default_n_jobs

# Mapping espèce → bug connu (utilisé par --report pour la colonne "Bug corrigé")
_BUG_MAP = {
    "Achillea chamaemelifolia": "B1 — GBIF 429",
    "Allium pyrenaicum":         "B1 — GBIF 429",
    "Androsace laggeri":         "B1 — GBIF 429",
    "Rhaponticum centauroides":  "B2 — GBIF 400",
    "Petrocoptis crassifolia":   "B3 — PIRLS diverge",
    "Cerastium pyrenaicum":      "B3 — PIRLS diverge",
    "Saxifraga hariotii":        "B3 — PIRLS diverge",
    "Saxifraga intricata":       "B3 — PIRLS diverge",
    "Erodium lucidum":           "B4 — n_occ_min",
}


def _worker(args_tuple):
    """Worker isolé : chaque espèce tourne dans son propre processus."""
    species, config_path = args_tuple
    from run_species import run_one_species
    try:
        return run_one_species(species, config_path)
    except Exception as exc:
        return {"species": species, "status": "CRASHED", "reason": str(exc), "elapsed_s": 0}


def _read_results_csv(output_dir: Path) -> dict:
    """Retourne dict species → dernière row (dict) depuis pipeline_results.csv."""
    csv_path = output_dir / "pipeline_results.csv"
    result = {}
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                sp = row.get("species", "")
                if sp:
                    result[sp] = dict(row)
    return result


def _already_done(output_dir: Path, force_species: set | None = None) -> set:
    """Lit pipeline_results.csv et retourne les espèces déjà terminées (status=OK).

    force_species : ces espèces ne sont PAS considérées « done » même si status=OK.
    """
    done = set()
    for sp, row in _read_results_csv(output_dir).items():
        if row.get("status") == "OK":
            if force_species is None or sp not in force_species:
                done.add(sp)
    return done


def _count_items(output_dir: Path, species: str) -> int:
    """Nombre de modèles retenus (filtered_model CSV, ou .tif en pred_maps en fallback)."""
    sp_dir = output_dir / species
    filtered_csv = sp_dir / "filtered_model_used_for_ensemble&projections.csv"
    if filtered_csv.exists():
        try:
            with open(filtered_csv) as f:
                return max(0, sum(1 for _ in f) - 1)
        except Exception:
            pass
    pred_dir = sp_dir / "pred_maps"
    if pred_dir.exists():
        return len(list(pred_dir.glob("*.tif")))
    return 0


def _species_cost(output_dir: Path, species: str) -> int:
    """Proxy du coût LPT : nombre de lignes dans final_occ_data.csv."""
    occ_file = output_dir / species / "final_occ_data.csv"
    if occ_file.exists():
        try:
            return max(0, sum(1 for _ in open(occ_file)) - 1)
        except Exception:
            return 0
    return 0


def _append_result(output_dir: Path, result: dict):
    """Ajoute un résultat au CSV (thread-safe via append)."""
    csv_path = output_dir / "pipeline_results.csv"
    write_header = not csv_path.exists()
    fields = ["species", "status", "elapsed_s", "reason", "occ_source"]
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: result.get(k, "") for k in fields})


def _generate_report(
    output_dir: Path,
    targeted: list,
    before_rows: dict,
    before_items: dict,
    lpt_order: list | None,
    report_path: Path,
) -> None:
    """Génère et écrit le rapport Markdown avant/après."""
    after_rows  = _read_results_csv(output_dir)
    after_items = {sp: _count_items(output_dir, sp) for sp in targeted}

    lines = []
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines.append("# Rapport de correction — ANTICI'PYR SDM\n")
    lines.append(f"Généré le {now}\n")

    if lpt_order:
        lines.append("## Ordonnancement LPT (Longest Processing Time first)\n")
        for rank, (sp, n) in enumerate(lpt_order, 1):
            lines.append(f"  {rank}. {sp} ({n} occ. estimées)")
        lines.append("")

    lines.append("## Résultats espèces ciblées\n")
    lines.append("| Espèce | Statut avant | Statut après | Items avant | Items après | Bug corrigé | occ_source |")
    lines.append("|---|---|---|---|---|---|---|")
    for sp in targeted:
        s_before = before_rows.get(sp, {}).get("status", "—")
        s_after  = after_rows.get(sp, {}).get("status", "—")
        i_before = before_items.get(sp, 0)
        i_after  = after_items.get(sp, 0)
        bug      = _BUG_MAP.get(sp, "?")
        occ_src  = after_rows.get(sp, {}).get("occ_source", "—")
        lines.append(
            f"| {sp} | {s_before} | {s_after} | {i_before} | {i_after} | {bug} | {occ_src} |"
        )

    lines.append("")
    lines.append("## Bilan global\n")
    counts: dict = {}
    for row in after_rows.values():
        st = row.get("status", "?")
        counts[st] = counts.get(st, 0) + 1
    total = sum(counts.values())
    n_ok = counts.get("OK", 0)

    lines.append("| Statut | N |")
    lines.append("|---|---|")
    for st, n in sorted(counts.items()):
        lines.append(f"| {st} | {n} |")
    lines.append("")
    lines.append(f"**Total : {n_ok} / {total} espèces OK**")

    report_text = "\n".join(lines)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\n{'=' * 60}")
    print(report_text)
    print(f"{'=' * 60}")
    print(f"Rapport écrit : {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Pipeline SDM parallèle multi-espèces")
    parser.add_argument("--config", default="config/config.yaml", help="Chemin config.yaml")
    parser.add_argument("--n_jobs", type=int, default=None,
                        help="Workers parallèles (défaut : adaptatif selon la "
                             "plateforme -- 8 sur Apple Silicon, nb CPUs - 1 sinon)")
    parser.add_argument("--subset", type=int, default=None,
                        help="Limiter aux N premières espèces")
    parser.add_argument("--species", type=str, default=None,
                        help='Espèces ciblées, séparées par virgules (ex: "Esp1,Esp2")')
    parser.add_argument("--force", action="store_true",
                        help="Recalculer les espèces ciblées (--species) même si status=OK")
    parser.add_argument("--lpt", action="store_true",
                        help="Log de l'ordonnancement LPT (Longest Processing Time first)")
    parser.add_argument("--report", default=None, metavar="FILE",
                        help="Générer un rapport Markdown avant/après dans FILE")
    parser.add_argument("--dry-run", action="store_true",
                        help="Afficher la liste sans lancer")
    parser.add_argument("--resume", action="store_true",
                        help="Reprendre : ignorer les espèces déjà traitées (status=OK)")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Liste des espèces
    if args.species:
        species_list = [s.strip() for s in args.species.split(",") if s.strip()]
    else:
        species_list = get_species_list(config, mode="full")
        if args.subset:
            species_list = species_list[:args.subset]

    # force_species : espèces toujours recalculées même si status=OK
    force_species = set(species_list) if args.force else set()

    # Reprise : exclure les espèces déjà terminées (hors force_species)
    if args.resume:
        done = _already_done(output_dir, force_species=force_species)
        before = len(species_list)
        species_list = [sp for sp in species_list if sp not in done]
        print(f"Reprise : {before - len(species_list)} espèce(s) déjà traitée(s), "
              f"{len(species_list)} restante(s)")

    # Ordonnancement LPT (Longest Processing Time first)
    costs = {sp: _species_cost(output_dir, sp) for sp in species_list}
    species_list = sorted(species_list, key=lambda sp: costs[sp], reverse=True)

    lpt_order = None
    if args.lpt:
        lpt_order = [(sp, costs[sp]) for sp in species_list]
        print("\n--- Ordonnancement LPT ---")
        for rank, (sp, n) in enumerate(lpt_order, 1):
            print(f"  {rank}. {sp} ({n} occ. estimées)")
        print()

    n_jobs = args.n_jobs or get_default_n_jobs()
    n_jobs = min(n_jobs, len(species_list)) if species_list else 1

    print("Pipeline SDM parallèle")
    print(f"  Espèces    : {len(species_list)}")
    print(f"  Workers    : {n_jobs}")
    print(f"  n_loops    : {config['modeling']['n_loops']}")
    print(f"  GBM combos : {len(config['modeling']['gbm_grid'].get('n_trees', []))**5 if config['modeling']['gbm_grid'] else '?'}")
    print(f"  Résultats  : {output_dir / 'pipeline_results.csv'}")
    if args.force:
        print(f"  Force      : {len(force_species)} espèce(s) recalculée(s) même si OK")
    print()

    if args.dry_run:
        for i, sp in enumerate(species_list, 1):
            print(f"  {i:4d}. {sp}")
        return

    if not species_list:
        print("Rien à faire.")
        return

    # Snapshot avant (pour rapport --report)
    targeted_for_report = (
        [s.strip() for s in args.species.split(",") if s.strip()]
        if args.species else list(species_list)
    )
    before_rows  = _read_results_csv(output_dir)
    before_items = {sp: _count_items(output_dir, sp) for sp in targeted_for_report}

    t0 = time.perf_counter()
    work_items = [(sp, args.config) for sp in species_list]

    if n_jobs == 1:
        results = []
        for i, (sp, cfg) in enumerate(work_items, 1):
            print(f"\n[{i}/{len(work_items)}] {sp}")
            r = _worker((sp, cfg))
            results.append(r)
            _append_result(output_dir, r)
            print(f"  -> {r['status']} ({r.get('elapsed_s', 0):.0f}s)")
    else:
        results = []
        # Contexte "spawn" explicite (défaut macOS/Windows) plutôt que le
        # "fork" implicite de Linux : comportement identique sur les deux
        # plateformes, et évite les soucis de fork() avec les threads
        # numpy/BLAS déjà initialisés dans le processus parent.
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for r in pool.imap_unordered(_worker, work_items):
                results.append(r)
                _append_result(output_dir, r)
                n_done = len(results)
                print(f"[{n_done}/{len(work_items)}] {r['species']} -> {r['status']} ({r.get('elapsed_s', 0):.0f}s)")

    elapsed_total = time.perf_counter() - t0

    # Résumé console
    ok      = [r for r in results if r.get("status") == "OK"]
    skipped = [r for r in results if r.get("status") == "SKIPPED"]
    failed  = [r for r in results if r.get("status") not in ("OK", "SKIPPED")]

    print(f"\n{'=' * 60}")
    print(f"PIPELINE TERMINÉ -- {elapsed_total:.0f}s ({elapsed_total / 3600:.1f}h)")
    print(f"  OK      : {len(ok)}/{len(results)}")
    if skipped:
        print(f"  SKIPPED : {len(skipped)} ({', '.join(r['species'] for r in skipped)})")
    if failed:
        print(f"  Échecs  : {len(failed)}")
        for r in failed:
            print(f"    - {r['species']} : {r.get('reason', '?')}")
    if ok:
        times = [r["elapsed_s"] for r in ok]
        print(f"  Temps moyen/espèce : {sum(times)/len(times):.0f}s")
        print(f"  Temps min/max : {min(times):.0f}s / {max(times):.0f}s")
    print(f"{'=' * 60}")

    # Rapport Markdown
    if args.report:
        _generate_report(
            output_dir=output_dir,
            targeted=targeted_for_report,
            before_rows=before_rows,
            before_items=before_items,
            lpt_order=lpt_order,
            report_path=Path(args.report),
        )


if __name__ == "__main__":
    main()
