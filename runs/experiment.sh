#!/bin/bash
# =============================================================================
# runs/experiment.sh: rebuilds our submitted model from scratch, then packages it.
#
#   data -> tokenizer -> pretraining d12, 7034 steps (run 5a, 95.1% of B) -> SFT, 180 steps (run 5d, 2.4%)
#   -> RL, 1.5e7 math + 4.5e7 code tokens (run 6, 2.6%) -> evaluation -> submission/
#   Total: 100.1% of B (inside the +5% tolerance). The same commands as runs 5a, 5d and 6, chained.
#
#   NPROC=4 bash runs/experiment.sh                                   # 4 GPUs on one node
#   sbatch --job-name=d12_final runs/kuma_job.sh runs/experiment.sh   # on Kuma (4 L40S)
#
# Small-scale test of the whole chain (a few minutes; own tag and output folder, the real checkpoints are not touched):
#   TAG=smoke DEPTH=4 PRETRAIN_STEPS=10 SFT_STEPS=5 RL_MATH_TOKENS=2e4 RL_CODE_TOKENS=2e4 OUT=submission_smoke \
#       NPROC=1 bash runs/experiment.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_final}"                        # tag of the base, SFT and RL checkpoints
# The submitted recipe: change these only for a small-scale test
DEPTH="${DEPTH:-12}"
PRETRAIN_STEPS="${PRETRAIN_STEPS:-7034}"
SFT_STEPS="${SFT_STEPS:-180}"
RL_MATH_TOKENS="${RL_MATH_TOKENS:-1.5e7}"
RL_CODE_TOKENS="${RL_CODE_TOKENS:-4.5e7}"
OUT="${OUT:-submission}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Step 1: data, with the standard pipeline (dedup + decontamination + manifests), see configs/data/2_custom.json.
# Pretraining: fineweb (for the tokenizer), web_propre, finemath, codeparrot. SFT: our filtered sources (filters.py).
# RL: the fixed problems.
python -m scripts.prepare_data --config configs/data/2_custom.json
python -m scripts.prepare_data --rl

# Step 2: tokenizer (fixed, CPU)
python -m scripts.tok_train

# Step 3: pretraining (run 5a): d12, context 1024, web_propre/finemath/codeparrot 50/30/20
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/1_newbaseline.json \
    --num-iterations=$PRETRAIN_STEPS \
    --batch-size=512 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

# Step 4: SFT (run 5d): filtered GSM8K, MBPP, TinyGSM and SmolTalk Python questions (copies 11/22/12/12)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="gsm8k_filtered:11,mbpp_filtered:22,tinygsm_filtered:12,smoltalk_code:12" \
    --num-iterations=$SFT_STEPS \
    --batch-size=512 \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# Step 5: RL (run 6), from the SFT model
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$TAG --output-tag=$TAG \
    --math-tokens=$RL_MATH_TOKENS --code-tokens=$RL_CODE_TOKENS \
    --save-every=200 \
    --run=$WANDB_RUN

# Step 6: evaluation on the validation suite (greedy decoding) + budget report
$LAUNCH scripts.evaluate $SEP --model rl:$TAG --output results/${TAG}.json

# Step 7: packaging of the last RL checkpoint (then fill in the notes of $OUT/data_card.json)
python -m scripts.make_submission --model rl:$TAG --runner runs/experiment.sh --out $OUT
