#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: 5e, repetition ablation. Same as 5d (180 SFT steps) but GSM8K/MBPP
# get 4x more copies (44/88/12/12), so each of their examples is seen ~4x more often.
#   only the SFT, on 5a's base model (Kuma):
#   sbatch --job-name=d12_5e_repeat --time=00:45:00 --export=ALL,SKIP_PRETRAIN=1,TAG=d12_scaled_up,SFT_TAG=d12_5e_repeat runs/kuma_job.sh runs/5e_repeat_ablation.sh
#
#   tokenizer (FineWeb)  ->  pretrain d12 on our mixture: filtered FineWeb + FineMath + CodeParrot (50/30/20)
#   ->  SFT on our filtered GSM8K + MBPP + TinyGSM + Python questions from SmolTalk  ->  greedy decoding
#
# Pretraining is the same as in runs/1_newbaseline.sh, only the SFT data differs. To compare the two SFTs
# on the same base model, reuse the NewBaseline checkpoint instead of pretraining again (last example below).
#
#   bash runs/2_custom.sh                       # 1 GPU
#   NPROC=4 bash runs/2_custom.sh               # 4 GPUs on one node
#   WANDB_RUN=custom bash runs/2_custom.sh      # with wandb logging (run `wandb login` first)
#   SKIP_PRETRAIN=1 TAG=d12_newbaseline SFT_TAG=d12_custom bash runs/2_custom.sh   # only SFT, on the NewBaseline model
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_5e_repeat}"            # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-d12_5e_repeat}"    # tag of the SFT checkpoint
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG (tokenizer and pretraining skipped, only the SFT data is built)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests), see configs/data/2_custom.json:
# pretraining: the same sources as runs/1_newbaseline.sh.
# SFT: our filtered sources (filters.py). They have their own names (e.g. gsm8k_filtered), so they do not
# overwrite the baseline's SFT data when both runs share $NANOCHAT_BASE_DIR.
python -m scripts.prepare_data --config configs/data/2_custom.json

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, nanochat's compute-optimal 12 tokens/param
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/1_newbaseline.json \
    --num-iterations=7034 \
    --batch-size=512 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

else
# Reusing the base checkpoint $TAG: build only the SFT data of this config
python -m scripts.prepare_data --config configs/data/2_custom.json \
    --only gsm8k_filtered,mbpp_filtered,tinygsm_filtered,metamathqa,smoltalk_code

fi

# -----------------------------------------------------------------------------
# SFT: math (filtered GSM8K train, with calculator tool calls), code (filtered MBPP train and TinyGSM
# Python solutions), and Python questions from SmolTalk
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k_filtered:44,mbpp_filtered:88,tinygsm_filtered:12,smoltalk_code:12" \
    --num-iterations=180 \
    --batch-size=512 \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json --save-outputs results/${SFT_TAG}_outputs.jsonl

# Package it like a submission (then fill in submission/data_card.json)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/5e_repeat_ablation.sh --out submission_5e
