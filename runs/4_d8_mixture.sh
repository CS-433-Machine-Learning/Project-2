#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: run 4, pretraining mixture sweep on a small d8 model.
#
#   tokenizer (FineWeb)  ->  pretrain d8 on the mixture $MIXTURE (web_propre / finemath / codeparrot)
#   ->  the SFT of runs/2_custom.sh (same data, same weights)  ->  greedy decoding
#
# Only the pretraining mixture changes between the runs of the sweep, so score differences come from it.
# d8 (0.5B tokens, ~5.5% of the budget, numbers from scripts.plan_budget) keeps each run short; compare
# d8 runs with each other only, not with the d12 runs. Experiment runs, so no submission is packaged.
#
#   MIXTURE=configs/mixtures/4b_more_code.json bash runs/4_d8_mixture.sh            # 1 GPU
#   MIXTURE=configs/mixtures/4b_more_code.json NPROC=4 bash runs/4_d8_mixture.sh    # 4 GPUs on one node
# The four runs of the sweep are queued on Kuma by runs/schedule_d8_mixtures.sh.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
MIXTURE="${MIXTURE:?set MIXTURE to a file of configs/mixtures/}"   # pretraining mixture of this run
TAG="${TAG:-d8_$(basename "$MIXTURE" .json)}"                         # tag of the base and SFT checkpoints
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Data: the pretraining sources and the SFT sources of runs/2_custom.sh (already built ones are skipped)
python -m scripts.prepare_data --config configs/data/2_custom.json \
    --only fineweb,web_propre,finemath,codeparrot,gsm8k_filtered,mbpp_filtered,tinygsm_filtered,smoltalk_code

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d8, context 1024, 1920 steps x 256 sequences x 1024 tokens = 0.5B tokens (12 tokens/param)
$LAUNCH scripts.base_train $SEP \
    --depth=8 --max-seq-len=1024 --window-pattern=L \
    --mixture=$MIXTURE \
    --num-iterations=1920 --batch-size=256 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# SFT: exactly the one of runs/2_custom.sh
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="gsm8k_filtered:4,mbpp_filtered:8,tinygsm_filtered:1,smoltalk_code:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/${TAG}.json
