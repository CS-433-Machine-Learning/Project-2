#!/bin/bash
# Queues the three d12 runs on Kuma, one after the other (the QOS allows 4 GPUs per person):
#   1. d12_baseline     runs/baseline.sh      official baseline
#   2. d12_newbaseline  runs/1_newbaseline.sh our pretraining data + the baseline's SFT
#   3. d12_custom       runs/2_custom.sh      same pretraining as 2 (reused, SKIP_PRETRAIN=1) + filtered SFT
# Run it on a Kuma login node, from the repo root:  bash runs/schedule_runs.sh
# Follow the jobs with: squeue -u $USER, then tail -f d12_<name>_<job id>.out
set -e
cd "$HOME/project-2"

TEAM_DIR=/work/cs-433/pestel-hkristia-tifische/nanochat
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat

# Copy the built data and the tokenizer from the team folder to /scratch (raw downloads are fetched again by the runners)
mkdir -p "$NANOCHAT_BASE_DIR"
echo "copying data and tokenizer to $NANOCHAT_BASE_DIR ..."
rsync -a "$TEAM_DIR/data" "$TEAM_DIR/tokenizer" "$NANOCHAT_BASE_DIR/"
du -sh "$NANOCHAT_BASE_DIR"

# 2 starts when 1 ends (even if 1 failed); 3 starts only if 2 succeeded, since it needs 2's pretrained model
j1=$(sbatch --parsable --job-name=d12_baseline runs/kuma_job.sh runs/baseline.sh)
j2=$(sbatch --parsable --job-name=d12_newbaseline --dependency=afterany:$j1 runs/kuma_job.sh runs/1_newbaseline.sh)
j3=$(sbatch --parsable --job-name=d12_custom --dependency=afterok:$j2 \
    --export=ALL,SKIP_PRETRAIN=1,TAG=d12_newbaseline,SFT_TAG=d12_custom runs/kuma_job.sh runs/2_custom.sh)
echo "queued: d12_baseline=$j1, d12_newbaseline=$j2 (after $j1), d12_custom=$j3 (after $j2 succeeds)"
