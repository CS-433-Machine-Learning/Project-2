"""Look for validation problems that our training data contains in other words.

The course pipeline removes every training conversation that shares a run of 13 words (8 for short problems)
with a validation problem. A problem that is reworded can pass that check. This script looks for such pairs:
a training problem with exactly the same numbers as a validation word problem and mostly the same words, or
an MBPP training task with the same function name or mostly the same description as an mbpp_easy task.
The pairs it finds are candidates, to be read by hand.

It gives the candidates of Appendix B of the report. It needs the SFT and RL data in NANOCHAT_BASE_DIR
(python -m scripts.prepare_data with --config configs/data/2_custom.json, then with --rl), but no GPU.

Run from the repo root: python -m analysis.check_overlap
Output: analysis/overlap_check.json and a summary on screen.
"""

import json
import os
import re

from nanochat.common import get_base_dir

NUMBER = re.compile(r"\d+(?:\.\d+)?")
WORD = re.compile(r"[a-z]+")
MIN_SIMILARITY = 0.5  # share of common words (Jaccard) above which a word problem pair is a candidate
MIN_SIMILARITY_MBPP = 0.75  # MBPP descriptions share many template words ("Write a function to find the"), so higher

# Built sources whose problems we compare with the validation set: (kind, name)
SOURCES = [("sft", "gsm8k_filtered"), ("sft", "tinygsm_filtered"), ("sft", "mbpp_filtered"), ("sft", "smoltalk_code"),
           ("rl", "gsm8k"), ("rl", "tinygsm"), ("rl", "mbpp")]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def problem_part(text):
    """The problem itself, without the fixed instruction of python_math and the test of MBPP."""
    text = text.split("numerical answer to this problem.")[-1]
    return text.split("Your code should pass")[0]


def words(text):
    return set(WORD.findall(problem_part(text).lower()))


def numbers(text):
    return tuple(sorted(NUMBER.findall(problem_part(text))))


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def candidate(source, item, question, score):
    return {"source": source, "eval": item["id"], "similarity": round(score, 2),
            "eval_text": problem_part(item["question"]).strip()[:300], "train_text": problem_part(question).strip()[:300]}


def training_questions(data_dir, kind, name):
    """The first user message of every training conversation (or RL problem) of a built source."""
    path = os.path.join(data_dir, kind, name, "train.jsonl")
    questions = []
    for row in read_jsonl(path):
        messages = row.get("messages") or row.get("conversation", {}).get("messages") or []
        user = [m["content"] for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
        if user:
            questions.append(user[0])
        elif isinstance(row.get("prompt"), str):
            questions.append(row["prompt"])
    return questions


def main(data_dir, val_dir):
    val = read_jsonl(os.path.join(val_dir, "math_val.jsonl")) + read_jsonl(os.path.join(val_dir, "code_val.jsonl"))
    word_problems = [q for q in val if q["subset"] in ("gsm8k_easy", "python_math") and len(numbers(q["question"])) >= 2]
    mbpp_tasks = [q for q in val if q["subset"] == "mbpp_easy"]

    report = {"min_similarity": MIN_SIMILARITY, "min_similarity_mbpp": MIN_SIMILARITY_MBPP, "pipeline": {}, "candidates": []}
    mbpp_pool = {}  # MBPP training task -> the sources (SFT, RL) that contain it
    for kind, name in SOURCES:
        with open(os.path.join(data_dir, kind, name, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        report["pipeline"][f"{kind}/{name}"] = {"counts": manifest["counts"],
                                                "examples": manifest["decontamination"].get("examples", [])}
        questions = training_questions(data_dir, kind, name)
        if "mbpp" in name:
            for question in questions:
                mbpp_pool.setdefault(question, set()).add(f"{kind}/{name}")

        # Word problems: the most similar training problem with exactly the same numbers
        by_numbers = {}
        for question in questions:
            by_numbers.setdefault(numbers(question), []).append(question)
        for item in word_problems:
            target = words(item["question"])
            matches = [(similarity(target, words(q)), q) for q in by_numbers.get(numbers(item["question"]), [])]
            if matches and max(matches)[0] >= MIN_SIMILARITY:
                score, question = max(matches)
                report["candidates"].append(candidate(f"{kind}/{name}", item, question, score))

    # MBPP tasks: the training task with the most similar description, and tasks with the same function name
    for item in mbpp_tasks:
        target = words(item["question"])
        score, question = max((similarity(target, words(q)), q) for q in mbpp_pool)
        same_name = [q for q in mbpp_pool if f"{item['entry_point']}(" in q]
        if score >= MIN_SIMILARITY_MBPP:
            report["candidates"].append(candidate(" + ".join(sorted(mbpp_pool[question])), item, question, score))
        for question in same_name:
            sources = " + ".join(sorted(mbpp_pool[question]))
            report["candidates"].append(candidate(f"{sources}, same function name", item, question,
                                                  similarity(target, words(question))))

    with open("analysis/overlap_check.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    print("Pipeline counts (contaminated = removed for overlap with the validation set or the RL exclusion list):")
    for source, entry in report["pipeline"].items():
        print(f"  {source:24s} {entry['counts']}")
    print(f"\nCandidate pairs (word problems: same numbers and similarity >= {MIN_SIMILARITY}; "
          f"MBPP: similarity >= {MIN_SIMILARITY_MBPP} or same function name): {len(report['candidates'])}")
    for c in report["candidates"]:
        print(f"  {c['source']:26s} {c['eval']:16s} {c['similarity']:.2f}\n      eval:  {c['eval_text'][:110]}\n      train: {c['train_text'][:110]}")


if __name__ == "__main__":
    main(os.path.join(get_base_dir(), "data"), "data/val")
