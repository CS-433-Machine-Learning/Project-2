import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator


TESTSETS = {
	"mbpp_easy": 0.099,
	"python_math": 0.570,
	"arithmetic": 0.405,
	"gsm8k_easy": 0.143,
}
ACCURACY_KEYS = (
	"accuracy", "acc", "accnorm", "exactmatch", "em", "passat1", "score"
)


def normalized(value):
	return re.sub(r"[^a-z0-9]", "", str(value).lower())


def metric_value(value):
	"""Find an accuracy-like metric in a testset's result object."""
	if isinstance(value, (int, float)) and not isinstance(value, bool):
		return float(value)
	if isinstance(value, dict):
		for key, item in value.items():
			key_name = normalized(key)
			if any(key_name == candidate or key_name.startswith(candidate)
				   for candidate in ACCURACY_KEYS):
				result = metric_value(item)
				if result is not None:
					return result
		for item in value.values():
			result = metric_value(item)
			if result is not None:
				return result
	elif isinstance(value, list):
		if value and all(isinstance(item, (bool, int, float)) for item in value):
			return sum(float(item) for item in value) / len(value)
		for item in value:
			result = metric_value(item)
			if result is not None:
				return result
	return None


def find_testset_result(data, testset):
	target = normalized(testset)

	def search(node):
		if isinstance(node, dict):
			for key, value in node.items():
				if normalized(str(key).rsplit("/", 1)[-1]) == target:
					result = metric_value(value)
					if result is not None:
						return result
			# Also support row-oriented results, e.g. {"task": "mbpp_easy", ...}.
			for name_key in ("task", "dataset", "testset", "name"):
				if normalized(node.get(name_key, "")) == target:
					result = metric_value(node)
					if result is not None:
						return result
			for value in node.values():
				result = search(value)
				if result is not None:
					return result
		elif isinstance(node, list):
			for value in node:
				result = search(value)
				if result is not None:
					return result
		return None

	return search(data)


def main():
	project_dir = Path(__file__).resolve().parent.parent
	results_dir = project_dir / "results"
	files = list(results_dir.glob("d12_semi_light_sft_rl_step*.json"))
	files.sort(key=lambda path: int(re.search(r"step(\d+)", path.stem).group(1)))
	if not files:
		raise FileNotFoundError(f"No matching result files in {results_dir}")

	points = {testset: [(0, baseline * 100)]
			  for testset, baseline in TESTSETS.items()}
	for path in files:
		match = re.search(r"step(\d+)", path.stem)
		step = int(match.group(1))
		with path.open(encoding="utf-8") as result_file:
			data = json.load(result_file)
		for testset in TESTSETS:
			accuracy = find_testset_result(data, testset)
			if accuracy is None:
				print(f"Warning: {testset} accuracy not found in {path.name}")
				continue
			# Treat values in [0, 1] as fractions; larger values are already percent.
			percentage = accuracy * 100 if 0 <= accuracy <= 1 else accuracy
			points[testset].append((step, percentage))

	fig, ax = plt.subplots(figsize=(6, 6))
	markers = ("o", "s", "^", "D")
	line_styles = ("-", "--", "-.", ":")
	for (testset, values), marker, line_style in zip(
			points.items(), markers, line_styles):
		values.sort(key=lambda point: point[0])
		steps, accuracies = zip(*values)
		ax.plot(steps, accuracies, color="black", linestyle=line_style,
				marker=marker, linewidth=2.2, markersize=7, label=testset)
	ax.set_xlabel("RL iterations", fontsize=12)
	ax.set_ylabel("Test set accuracy", fontsize=12)
	ax.tick_params(axis="both", labelsize=11)
	ax.set_yscale("log")
	ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
	ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
	ax.set_box_aspect(1)
	ax.grid(axis="y", which="both", color="0.85", linestyle="--", linewidth=0.8)
	ax.set_axisbelow(True)
	ax.legend(fontsize=11)

	fig.tight_layout()
	output_path = Path(__file__).resolve().parent / "rl_evolvement.png"
	fig.savefig(output_path, dpi=200, bbox_inches="tight")
	print(f"Saved plots to {output_path}")
	plt.show()


if __name__ == "__main__":
	main()
