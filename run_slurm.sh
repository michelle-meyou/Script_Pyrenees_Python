#!/bin/bash
#===============================================================================
# run_slurm.sh -- Lancement du pipeline SDM sur un cluster HPC (SLURM)
#
# Usage :
#   sbatch --array=1-76 run_slurm.sh                    # 76 especes
#   sbatch --array=1-76%16 run_slurm.sh                 # 76 especes, max 16 simultanees
#   sbatch --array=1-10 run_slurm.sh                    # 10 premieres
#   sbatch --array=53 run_slurm.sh                      # 1 seule espece
#   sbatch --array=1-2682 run_slurm.sh species_all.csv  # flore complete (CSV en argument)
#
# Chaque tache du job array traite UNE espece independamment.
# La liste des especes est lue depuis le CSV passe en argument ($1)
# ou par defaut depuis config/species_list.csv.
#===============================================================================

#SBATCH --job-name=sdm_pyr
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --partition=normal
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=CHANGE_ME@example.com

# -- Configuration (adapter a votre environnement) ---------------------------
PROJECT_DIR="${PROJECT_DIR:?Definir PROJECT_DIR (chemin vers le repo cloné)}"
CONDA_ENV="${CONDA_ENV:-ml_gpu_noemie_ecological_mod_env}"
SPECIES_CSV="${1:-config/species_list.csv}"
CONFIG="${CONFIG:-config/config.yaml}"
# -----------------------------------------------------------------------------

set -euo pipefail

cd "$PROJECT_DIR" || exit 1
mkdir -p logs

# Controle des threads (1 thread par tache SLURM)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Activer conda
if [ -f "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
else
    echo "ERREUR : impossible de trouver conda"
    exit 1
fi

# Extraire le nom de l'espece (ligne 1 = header, TASK_ID=1 -> ligne 2)
SPECIES=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SPECIES_CSV" | cut -d',' -f1)

if [ -z "$SPECIES" ]; then
    echo "ERREUR : espece introuvable pour TASK_ID=$SLURM_ARRAY_TASK_ID dans $SPECIES_CSV"
    exit 1
fi

echo "============================================"
echo "Job array ID : $SLURM_ARRAY_JOB_ID"
echo "Task ID      : $SLURM_ARRAY_TASK_ID"
echo "Espece       : $SPECIES"
echo "Config       : $CONFIG"
echo "Node         : $(hostname)"
echo "CPUs         : $SLURM_CPUS_PER_TASK"
echo "Mem          : $SLURM_MEM_PER_NODE MB"
echo "Debut        : $(date)"
echo "============================================"

python3 run_species.py "$SPECIES" --config "$CONFIG"
EXIT_CODE=$?

echo "============================================"
echo "Fin          : $(date)"
echo "Exit code    : $EXIT_CODE"
echo "============================================"

exit $EXIT_CODE
