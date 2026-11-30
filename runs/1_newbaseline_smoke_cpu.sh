#!/bin/bash
# =============================================================================
# Smoke test of runs/1_newbaseline.sh on CPU / Apple Silicon (no GPU needed).
# Same steps with a tiny model and tiny data (configs/data/1_newbaseline_smoke.json):
# our pretraining sources and mixture, then the baseline's SFT, evaluation and packaging.
# The scores will be ~0: the point is to check that our data and mixture run end to end.
# The first run downloads 1 shard each of FineWeb, FineMath and CodeParrot (a few GB).
#
#   bash runs/1_newbaseline_smoke_cpu.sh
# =============================================================================
set -e
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat_newbaseline_smoke}"
mkdir -p "$NANOCHAT_BASE_DIR"
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
# the CPU build of PyTorch on a laptop; on a GPU machine keep the CUDA build (the cpu and gpu extras replace each other)
if command -v nvidia-smi &> /dev/null; then uv sync --extra gpu; else uv sync --extra cpu; fi
source .venv/bin/activate

# tiny data: our three pretraining sources (1 shard each) and the four SFT sources of the baseline
python -m scripts.prepare_data --config configs/data/1_newbaseline_smoke.json --num-workers 4
MIX="configs/mixtures/1_newbaseline.json"   # the real NewBaseline pretraining mixture
python -m scripts.tok_train --smoke-test --mixture "$MIX" --max-chars=50000000 --vocab-size=8192

# check the FLOP estimates of the architecture in nanochat/gpt.py
python -m scripts.check_flops --depth 4 --max-seq-len 256

python -m scripts.base_train --depth=4 --head-dim=64 --max-seq-len=256 --window-pattern=L \
    --mixture="$MIX" --device-batch-size=8 --batch-size=16 \
    --num-iterations=100 --eval-every=50 --eval-tokens=32768 --sample-every=-1 --model-tag=smoke
python -m scripts.chat_sft --model-tag=smoke --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" --max-seq-len=256 \
    --device-batch-size=8 --batch-size=16 --num-iterations=40 \
    --eval-every=20 --eval-tokens=16384 --val-every=-1
python -m scripts.evaluate --model sft:smoke --max-problems 40
python -m scripts.make_submission --model sft:smoke --runner runs/1_newbaseline.sh --out "$NANOCHAT_BASE_DIR/submission_smoke"
python -m scripts.evaluate --submission "$NANOCHAT_BASE_DIR/submission_smoke" --max-problems 20
