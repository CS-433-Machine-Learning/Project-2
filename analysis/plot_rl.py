"""Draw Figure 1 of the report: validation accuracy of each subset during RL (run 6).

It reads the results of the SFT model (run 5d, step 0) and of every saved RL checkpoint in results/.

Run from the repo root: uv run --no-project --with matplotlib python analysis/plot_rl.py
Output: analysis/fig_rl.pdf
"""
import json

import matplotlib

matplotlib.use("Agg")  # no window, just the file
import matplotlib.pyplot as plt

RL_STEPS = [200, 400, 600, 800, 1000, 1200, 1400, 1489]
INK, AXIS, GRID = "#1a1a1a", "#4d4d4d", "#e6e6e6"
# (subset, colour, marker, height of its label). Okabe-Ito colours, safe for colour-blind readers
LINES = [
    ("code/python_math", "#009E73", "^", 57.5),
    ("math/arithmetic", "#0072B2", "o", 43.0),
    ("math/gsm8k_easy", "#D55E00", "s", 28.0),
    ("code/mbpp_easy", "#CC79A7", "D", 2.2),
]
FINAL_SCORE_HEIGHT = 34.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,  # embed TrueType fonts
})


def load_summary(name):
    with open(f"results/{name}.json", encoding="utf-8") as f:
        return json.load(f)["summary"]


steps = [0] + RL_STEPS
summaries = [load_summary("d12_semi_light_sft")]
summaries += [load_summary(f"d12_semi_light_sft_rl_step{step:06d}") for step in RL_STEPS]

fig, ax = plt.subplots(figsize=(3.375, 1.75), layout="constrained")  # the width of one column


def write_label(text, height, font=None):
    """Name at the end of a line, so that colour is not the only cue."""
    ax.annotate(text, (steps[-1], height), xytext=(6, 0), textcoords="offset points", va="center",
                color=INK, fontfamily=font)


for subset, color, marker, height in LINES:
    accuracy = [100 * s["subsets"][subset]["accuracy"] for s in summaries]
    ax.plot(steps, accuracy, color=color, linewidth=1.2, marker=marker, markersize=3.6,
            markeredgecolor="white", markeredgewidth=0.5, clip_on=False)
    write_label(subset.split("/")[1], height, font="cmtt10")
ax.plot(steps, [100 * s["final_score"] for s in summaries], color=INK, linewidth=1.3, linestyle=(0, (4, 2)))
write_label("Final score", FINAL_SCORE_HEIGHT)

ax.grid(axis="y")
ax.set_xlim(-30, 1520)
ax.set_ylim(0, 65)
ax.set_xticks([0, 400, 800, 1200])
ax.set_yticks([0, 20, 40, 60])
ax.set_xlabel("RL step")
ax.set_ylabel("Accuracy (%)")
fig.savefig("analysis/fig_rl.pdf")
