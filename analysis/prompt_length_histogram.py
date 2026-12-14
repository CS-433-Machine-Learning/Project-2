"""Print a histogram of GSM8K question lengths from data/val/math_val."""

import json
import math
from pathlib import Path


DATA_PATH = Path("data/val/math_val")


def load_records(path):
	"""Load a Hugging Face dataset directory or JSON/JSONL data."""
	try:
		from datasets import load_from_disk

		dataset = load_from_disk(str(path))
		if hasattr(dataset, "values"):  # DatasetDict
			for split in dataset.values():
				yield from split
		else:
			yield from dataset
		return
	except (ImportError, FileNotFoundError, ValueError, OSError):
		pass

	files = [path] if path.is_file() else sorted(path.rglob("*.json*"))
	for file in files:
		if file.suffix == ".jsonl":
			with file.open(encoding="utf-8") as source:
				for line in source:
					if line.strip():
						yield json.loads(line)
		elif file.suffix == ".json":
			with file.open(encoding="utf-8") as source:
				data = json.load(source)
			if isinstance(data, list):
				yield from data
			elif isinstance(data, dict):
				rows = data.get("data", data.get("examples", [data]))
				yield from rows if isinstance(rows, list) else [rows]


def find_questions(record):
	"""Find string-valued question fields, including nested records."""
	if isinstance(record, dict):
		for key, value in record.items():
			if key == "question" and isinstance(value, str):
				yield value
			elif isinstance(value, (dict, list)):
				yield from find_questions(value)
	elif isinstance(record, list):
		for value in record:
			yield from find_questions(value)


def print_histogram(lengths):
	if not lengths:
		raise SystemExit("No question fields found in the dataset.")

	bin_count = min(10, max(1, math.ceil(math.sqrt(len(lengths)))))
	low, high = min(lengths), max(lengths)
	bin_width = max(1, math.ceil((high - low + 1) / bin_count))
	counts = [0] * bin_count
	for length in lengths:
		counts[min((length - low) // bin_width, bin_count - 1)] += 1

	print(f"Question lengths (words): n={len(lengths)}, min={low}, "
		  f"mean={sum(lengths) / len(lengths):.1f}, max={high}")
	largest_bin = max(counts)
	for index, count in enumerate(counts):
		start = low + index * bin_width
		end = min(start + bin_width - 1, high)
		bar = "#" * round(40 * count / largest_bin)
		print(f"{start:>4}-{end:<4} | {bar} {count}")


def main():
	if not DATA_PATH.exists():
		raise SystemExit(f"Dataset path not found: {DATA_PATH}")
	lengths = [len(question.split())
			   for record in load_records(DATA_PATH)
			   for question in find_questions(record)]
	print_histogram(lengths)


if __name__ == "__main__":
	main()
