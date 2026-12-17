# A Small Language Model for Math and Python Under a Fixed Compute Budget

CS-433 Machine Learning (EPFL), Project 2, Option A. Team: Timo Fischer, Alexandre Pestel,
Herman Kristiansen.

We train a language model from scratch to solve simple math and Python problems with at most
B = 3e18 FLOPs. We keep the model of the course baseline (12 layers, 110M parameters) and change
the training data and the split of the budget between pretraining, supervised fine-tuning (SFT)
and reinforcement learning (RL).

Accuracy in % on the validation set (638 problems):

| | arithmetic | gsm8k_easy | python_math | mbpp_easy | **Score** | Compute |
|---|---|---|---|---|---|---|
| Course baseline (our run) | 1.5 | 4.8 | 22.0 | 0.0 | **7.1** | 35.2% of B |
| Submitted model | 42.5 | 29.3 | 57.5 | 2.2 | **32.9** | 100.1% of B |

The total is inside the +5% tolerance of the course. This README covers our work. The README of
the course, with the rules and every option of the code, is in the git history
(`git show 562c85a:README.md`).

## Quick start

**Requirements.** Python 3.10 or newer, [uv](https://docs.astral.sh/uv/) and a CUDA GPU. The
scripts install the Python packages themselves. The model file needs [Git LFS](https://git-lfs.com).

**Data.** Nothing to download by hand. The scripts fetch the datasets from Hugging Face, filter
them and remove overlaps with the evaluation. Data, tokenizer and checkpoints go to
`$NANOCHAT_BASE_DIR`, by default `~/.cache/nanochat`. Use a large disk.

```bash
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
```

**Evaluate the submitted model** (a few minutes on one GPU). The model is on the branch
`submission-model`.

```bash
git switch submission-model && git lfs pull
uv sync --extra gpu && source .venv/bin/activate
python -m scripts.evaluate --submission submission/
```

**Rebuild the submitted model from scratch.** On Kuma, the job script expects the repository in
`~/project-2`.

```bash
NPROC=4 bash runs/experiment.sh                                   # 4 GPUs on one node
sbatch --job-name=d12_final runs/kuma_job.sh runs/experiment.sh   # on the Kuma cluster (4 L40S)
```

This writes the scores to `results/d12_final.json` and the package to `submission/`. Set
`OUT=submission_rerun` to keep the submitted package.

- **Time:** the course estimates about 5 hours of training on one A100 for the full budget.
  `runs/kuma_job.sh` reserves 12 hours on 4 L40S GPUs, which also covers the data and the evaluation.
  Our re-run took 6 h 17 min on 4 L40S, from data preparation to evaluation.
- **Disk:** 62 GB in our re-run. 17 GB are downloads for pretraining, the rest is the
  filtered data and the checkpoints.
- **Randomness:** GPU training is not identical from run to run. Our own re-run of this script
  scored 30.4 instead of 32.9.

**Test the whole chain first** with a tiny model on one GPU. The scores will be about 0.

```bash
TAG=smoke DEPTH=4 PRETRAIN_STEPS=10 SFT_STEPS=5 RL_MATH_TOKENS=2e4 RL_CODE_TOKENS=2e4 \
    OUT=submission_smoke NPROC=1 bash runs/experiment.sh
```

## How `runs/experiment.sh` works

1. **Data.** Builds the sources of `configs/data/2_custom.json` with our filters, and the fixed
   RL problems of the course.
2. **Tokenizer.** The fixed one of the course, trained on FineWeb.
3. **Pretraining** (95.1% of B). 7,034 steps on 50% filtered web pages, 30% math pages and 20%
   Python files (`configs/mixtures/1_newbaseline.json`).
4. **SFT** (2.4% of B). 180 steps on short problems in the format of the test, from GSM8K, MBPP,
   TinyGSM and SmolTalk with weights 11, 22, 12 and 12.
5. **RL** (2.6% of B). 15M tokens of math and 45M tokens of code problems.
6. **Evaluation** on the validation set, then packaging of the last RL checkpoint.

## Our changes to the course code

| File | Content |
|---|---|
| `filters.py` | The rules that select our training data |
| `nanochat/dataloader.py` | Keeps the rest of a document that is cut at the end of a row, instead of dropping it. `NANOCHAT_KEEP_TAILS=0` turns this off |
| `configs/data/` | Which sources each run builds, and with which filter |
| `configs/mixtures/` | Shares of web, math and code in pretraining |
| `configs/plans/` | Budget plans for `scripts/plan_budget.py` |
| `runs/` | One script per experiment, and `kuma_job.sh` to submit them |
| `results/` | Scores and compute of every run, and the answers of the RL checkpoints of run 6 (`*_outputs.jsonl`) |
| `analysis/` | Exploration of FineWeb, token counts and simulation of the data loader. `plot_rl.py` draws Figure 1 of the report and `check_overlap.py` searches for reworded validation problems (Appendix B) |
| `submission/` | The submitted model, its data card and its runner (branch `submission-model`) |

`nanochat/`, `scripts/`, `tasks/` and `solvers/` are otherwise the code of the course, which is
based on [nanochat](https://github.com/karpathy/nanochat) (MIT license).

| Filter in `filters.py` | Keeps |
|---|---|
| `web_propre` | FineWeb pages with an English score of at least 0.9 and at least 200 tokens |
| `gsm8kfilter` | GSM8K questions of at most 150 characters |
| `mbppfilter` | MBPP tasks with a short description (80 characters) and a short solution (7 lines) |
| `tinygsmfilter` | TinyGSM prompts of at most 400 characters with functions of at most 5 lines |
| `smoltalk_code` | SmolTalk requests for a Python function, answered with code |
| `metamath_dedup` | One rewrite of each GSM8K problem in MetaMathQA (run 3c only) |

## Experiments

The run numbers are those of the report. Every score is on the validation set.

| Run | Script in `runs/` | Change | Result in `results/` | Score |
|---|---|---|---|---|
| Base | `baseline.sh` | Course baseline | `d12_baseline.json` | 7.1 |
| 1 | `1_newbaseline.sh` | Base with our pretraining data | `d12_newbaseline.json` | 8.7 |
| 2 | `2_custom.sh` | 1 with our short SFT data | `d12_custom.json` | 23.4 |
| 3a | `3a_full_gsm8k.sh` | 2 with all of GSM8K | `d12_full_gsm8k.json` | 18.8 |
| 3b | `3b_full_mbpp.sh` | 2 with all of MBPP | `d12_full_mbpp.json` | 22.8 |
| 3c | `3c_metamath.sh` | 2 with MetaMathQA | `d12_metamath.json` | 21.1 |
| 4a | `4_d8_mixture.sh` | Small model, 50/30/20 web/math/code | `d8_1_newbaseline.json` | 19.7 |
| 4b | `4_d8_mixture.sh` | Small model, 40/20/40 | `d8_4b_more_code.json` | 16.5 |
| 4c | `4_d8_mixture.sh` | Small model, 40/40/20 | `d8_4c_more_math.json` | 15.9 |
| 4d | `4_d8_mixture.sh` | Small model, 30/35/35 | `d8_4d_less_web.json` | 17.5 |
| 5a | `5a_scaled_up.sh` | Long pretraining, 360 SFT steps | `d12_scaled_up.json` | 22.3 |
| 5c | `5c_light_sft.sh` | 5a with 67 SFT steps | `d12_5c_light_sft.json` | 22.2 |
| 5d | `5d_semi_light_sft.sh` | 5e with a quarter of the GSM8K and MBPP weights | `d12_semi_light_sft.json` | 30.4 |
| 5e | `5e_repeat_ablation.sh` | 5a with 180 SFT steps | `d12_5e_repeat.json` | 25.0 |
| **6** | `6_rl.sh` | 5d with RL, **submitted** | `d12_semi_light_sft_rl_step001489.json` | **32.9** |
| 6, again | `experiment.sh` | The whole recipe from scratch | `d12_final.json` | 30.4 |

`5b_more_sft.sh` was cancelled before it ran, so it has no result.

**Reusing a pretrained model.** Runs 2 and 3 only redo the SFT on the model of run 1, and runs 5c
to 5e on the model of run 5a. Set `SKIP_PRETRAIN=1`, the tag to start from and a new tag.

```bash
# run 2, after run 1
SKIP_PRETRAIN=1 TAG=d12_newbaseline SFT_TAG=d12_custom NPROC=4 bash runs/2_custom.sh
# run 5d, after run 5a
SKIP_PRETRAIN=1 TAG=d12_scaled_up SFT_TAG=d12_semi_light_sft NPROC=4 bash runs/5d_semi_light_sft.sh
# run 6, after run 5d
NPROC=4 bash runs/6_rl.sh
# run 4b, needs no other run
MIXTURE=configs/mixtures/4b_more_code.json NPROC=4 bash runs/4_d8_mixture.sh
```
