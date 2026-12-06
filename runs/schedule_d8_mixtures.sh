#!/bin/bash
# Queues the d8 pretraining mixture sweep (runs/4_d8_mixture.sh) on Kuma, one job per mixture:
#   4a  1_newbaseline.json   50/30/20  reference (the NewBaseline mixture)
#   4b  4b_more_code.json    40/20/40
#   4c  4c_more_math.json    40/40/20
#   4d  4d_less_web.json     30/35/35  (web_propre / finemath / codeparrot)
# The QOS allows 4 GPUs per person, so the jobs run one after the other.
# Run it on a Kuma login node, from the repo root:  bash runs/schedule_d8_mixtures.sh
# Data and tokenizer must already be in /scratch/$USER/nanochat (copied by runs/schedule_runs.sh).
set -e
cd "$HOME/project-2"

for mixture in 1_newbaseline 4b_more_code 4c_more_math 4d_less_web; do
    sbatch --job-name=d8_$mixture --export=ALL,MIXTURE=configs/mixtures/$mixture.json \
        runs/kuma_job.sh runs/4_d8_mixture.sh
done
squeue -u $USER
