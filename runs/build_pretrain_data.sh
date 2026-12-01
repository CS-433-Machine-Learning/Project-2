#!/bin/bash
# Construit les sources de pré-entraînement de configs/data/1_newbaseline.json sur Jed (CPU), dans le dossier d'équipe.
# (2_custom.json déclare les mêmes sources de pré-entraînement : elles servent aux deux configs.)
#   sbatch runs/build_pretrain_data.sh
# Suivre le job : squeue -u $USER, puis tail -f build-pretrain_<numéro du job>.out
#SBATCH --job-name=build-pretrain
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out

set -e
export NANOCHAT_BASE_DIR=/work/cs-433/pestel-hkristia-tifische/nanochat
export PYTHONUNBUFFERED=1  # affiche la progression dans le .out au fur et à mesure
mkdir -p "$NANOCHAT_BASE_DIR"
cd "$HOME/project-2"
source .venv/bin/activate

echo "début : $(date) sur $(hostname), $SLURM_CPUS_PER_TASK cœurs, données dans $NANOCHAT_BASE_DIR"
# fineweb en premier : le tokenizer en a besoin
python -m scripts.prepare_data --config configs/data/1_newbaseline.json --only fineweb,web_propre,finemath,codeparrot \
    --num-workers "$SLURM_CPUS_PER_TASK"
echo "fin : $(date)"
