#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: run 6, RL on top of our best SFT model.
#
#   SFT model $SFT_TAG (from 5c or 5d)  ->  RL on math and code problems  ->  greedy decoding
#
# SFT_TAG chooses the model to start from. On Kuma, pick one of these:
#   sbatch --job-name=d12_6_rl --export=ALL,SFT_TAG=d12_5c_light_sft runs/kuma_job.sh runs/6_rl.sh
#   sbatch --job-name=d12_6_rl --export=ALL,SFT_TAG=d12_semi_light_sft runs/kuma_job.sh runs/6_rl.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
SFT_TAG="${SFT_TAG:?set SFT_TAG to the SFT model to start from, e.g. d12_5c_light_sft}"
RL_TAG="${RL_TAG:-${SFT_TAG}_rl}"      # tag of the RL checkpoints

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# The RL problems: GSM8K (math), TinyGSM and MBPP (code). They are the same for every team.
python -m scripts.prepare_data --rl

# -----------------------------------------------------------------------------
# RL on 60M tokens, about 2.1% of the budget. It fits on top of both models (scripts.plan_budget):
#   5c + RL = 98.1% of the budget, 5d + RL = 99.7%
# Math: 15M tokens are about one pass over GSM8K.
# Code: three times more, since the model solves about half of python_math but less than 10% of GSM8K, and RL only
# learns from problems that are solved some of the time. Not more than that: half of the code problems are the same
# 420 from MBPP, so 45M tokens already repeat each of them about 18 times.
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=1.5e7 --code-tokens=4.5e7 \
    --save-every=200 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate every saved checkpoint, to see how much RL helps: results/<RL_TAG>_step000200.json, ...
for checkpoint in "$NANOCHAT_BASE_DIR"/chatrl_checkpoints/$RL_TAG/model_*.pt; do
    step=${checkpoint##*model_}   # .../model_000200.pt -> 000200.pt
    step=${step%.pt}              # 000200.pt -> 000200
    $LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG:$step --output results/${RL_TAG}_step$step.json
done
