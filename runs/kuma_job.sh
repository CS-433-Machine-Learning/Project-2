#!/bin/bash
# Runs one experiment runner (runs/*.sh) on 4 L40S GPUs of Kuma.
#   sbatch runs/kuma_job.sh runs/1_newbaseline.sh
# Usually submitted by runs/schedule_runs.sh. Data, tokenizer and checkpoints are in NANOCHAT_BASE_DIR
# (default: /scratch on Kuma, no quota but purged after 30 days); scores go to results/ in the repo.
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out

set -e
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export NPROC=4
export PYTHONUNBUFFERED=1  # show progress in the .out file as it happens
cd "$HOME/project-2"

echo "start: $(date) on $(hostname), runner $1, data in $NANOCHAT_BASE_DIR, SKIP_PRETRAIN=${SKIP_PRETRAIN:-no}"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash "$1"
echo "end: $(date)"
