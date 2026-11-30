#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: NEWBASELINE, our first experiment.
#
#   tokenizer (FineWeb)  ->  pretrain d12 on our mixture: filtered FineWeb + FineMath + CodeParrot (50/30/20)
#   ->  SFT on GSM8K + MBPP + TinyGSM + a bit of SmolTalk (the baseline's SFT, unchanged)  ->  greedy decoding
#
# Only the pretraining data differs from runs/baseline.sh: same model, same number of steps (35% of the
# 3e18 FLOP budget), same SFT. Comparing the two scores shows what our pretraining mixture is worth.
# The base checkpoint of this run can then be reused for SFT experiments (SKIP_PRETRAIN=1 TAG=d12_newbaseline).
#
#   bash runs/1_newbaseline.sh                          # 1 GPU
#   NPROC=4 bash runs/1_newbaseline.sh                  # 4 GPUs on one node
#   WANDB_RUN=newbaseline bash runs/1_newbaseline.sh    # with wandb logging (run `wandb login` first)
#
# Test it first on a laptop with runs/1_newbaseline_smoke_cpu.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_newbaseline}"         # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT checkpoint
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG (data, tokenizer, pretraining skipped)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests), see configs/data/1_newbaseline.json:
# pretraining: web_propre (FineWeb pages with language_score >= 0.9 and >= 200 tokens), FineMath and CodeParrot,
# mixed 50/30/20 by configs/mixtures/1_newbaseline.json (packing simulated as M3 in analysis/packing_simulation_levier.json).
# The plain fineweb shards are only used to train the tokenizer.
# SFT: GSM8K-train, MBPP (non-test splits), 21K TinyGSM problems, 46K SmolTalk conversations (as in the baseline).
python -m scripts.prepare_data --config configs/data/1_newbaseline.json

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, nanochat's compute-optimal 12 tokens/param
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/1_newbaseline.json \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT: math (GSM8K train, with calculator tool calls), code (MBPP train, ~20K TinyGSM Python solutions),
# and a bit of general chat
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Package it like a submission (then fill in submission/data_card.json)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/1_newbaseline.sh --out submission_newbaseline
