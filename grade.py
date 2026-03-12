#!/usr/bin/env python3
"""
TianzeEval: Grade-only script for already-generated responses.

Usage:
    # Grade a single results file
    python grade.py --benchmark math500 --results results/MyModel/math500_results_seed1.jsonl

    # Grade all benchmarks for a model
    python grade.py --results_dir results/MyModel/

    # Grade with a specific benchmark
    python grade.py --benchmark gpqa --results results/MyModel/gpqa_results_seed1.jsonl
"""
import argparse
import json
import os
import re
import random
import sys


# prm800k grader for MATH-500
_grader_path = os.path.join(os.path.dirname(__file__), "..", "prm800k", "prm800k")
if os.path.exists(_grader_path):
    sys.path.insert(0, _grader_path)


# ============================================================
# Answer extraction (same as eval.py)
# ============================================================
def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    return string[idx:right_brace_idx + 1]


def remove_boxed(s):
    left = "\\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left):-1]
    return s


def extract_math_answer(response):
    boxed = last_boxed_only_string(response)
    if boxed is not None:
        return remove_boxed(boxed)
    return None


def extract_gpqa_answer(text):
    match = re.search(r'(?i)answer:\s*\(?([A-D])\)?', text)
    if match:
        return match.group(1).upper()
    match = re.search(r'(?i)the\s+(?:correct\s+)?answer\s+is\s*\(?([A-D])\)?', text)
    if match:
        return match.group(1).upper()
    match = re.search(r'\b([A-D])\b(?!.*\b[A-D]\b)', text, re.DOTALL)
    if match:
        return match.group(0).upper()
    return None


def extract_mmlupro_answer(text):
    match = re.search(r'(?i)answer:\s*\(?([A-J])\)?', text)
    if match:
        return match.group(1)
    pattern = r"answer is \(?([A-J])\)?"
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    match = re.search(r'.*[aA]nswer:\s*([A-J])', text)
    if match:
        return match.group(1)
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0)
    return None


# ============================================================
# Grading functions
# ============================================================
def grade_math500(results_path):
    from grading.grader import grade_answer

    results = []
    with open(results_path) as f:
        for line in f:
            results.append(json.loads(line))

    correct = 0
    fail_extract = 0
    regraded = []
    for r in results:
        response = r["response"]
        pred = extract_math_answer(response)
        gold = r["gold"]
        if pred is None:
            fail_extract += 1
            is_correct = False
        else:
            is_correct = grade_answer(pred, gold)
        if is_correct:
            correct += 1
        regraded.append({**r, "pred": pred, "is_correct": is_correct})

    total = len(results)
    acc = correct / total * 100
    print(f"[MATH-500] {results_path}")
    print(f"  Accuracy: {correct}/{total} = {acc:.2f}% | Failed extract: {fail_extract}")
    return acc, regraded


def grade_gpqa(results_path):
    results = []
    with open(results_path) as f:
        for line in f:
            results.append(json.loads(line))

    correct = 0
    fail_extract = 0
    regraded = []
    for r in results:
        response = r["response"]
        pred = extract_gpqa_answer(response)
        gold = r["gold"]
        if pred is None:
            fail_extract += 1
            is_correct = False
        else:
            is_correct = (pred == gold)
        if is_correct:
            correct += 1
        regraded.append({**r, "pred": pred, "is_correct": is_correct})

    total = len(results)
    acc = correct / total * 100
    print(f"[GPQA] {results_path}")
    print(f"  Accuracy: {correct}/{total} = {acc:.2f}% | Failed extract: {fail_extract}")
    return acc, regraded


def grade_mmlupro(results_path):
    results = []
    with open(results_path) as f:
        for line in f:
            results.append(json.loads(line))

    correct = 0
    wrong = 0
    regraded = []
    random.seed(12345)
    for r in results:
        response = r["response"]
        pred = extract_mmlupro_answer(response)
        gold = r["answer"]
        if not pred:
            # random guess fallback (same as eval.py)
            wrong += 1
            is_correct = False
        elif pred == gold:
            correct += 1
            is_correct = True
        else:
            wrong += 1
            is_correct = False
        regraded.append({**r, "pred": pred, "is_correct": is_correct})

    total = correct + wrong
    acc = correct / total * 100 if total > 0 else 0
    print(f"[MMLU-Pro] {results_path}")
    print(f"  Accuracy: {correct}/{total} = {acc:.2f}%")
    return acc, regraded


GRADE_MAP = {
    "math500": grade_math500,
    "gpqa": grade_gpqa,
    "mmlupro": grade_mmlupro,
}


def detect_benchmark(filename):
    """Detect benchmark type from filename."""
    fname = os.path.basename(filename).lower()
    if "math500" in fname:
        return "math500"
    elif "gpqa" in fname:
        return "gpqa"
    elif "mmlupro" in fname:
        return "mmlupro"
    return None


def main():
    parser = argparse.ArgumentParser(description="TianzeEval: Grade existing responses")
    parser.add_argument("--results", type=str, default=None,
                        help="Path to a single results .jsonl file")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Path to a results directory (will grade all *_results*.jsonl files)")
    parser.add_argument("--benchmark", type=str, default=None,
                        choices=["math500", "gpqa", "mmlupro"],
                        help="Benchmark type (auto-detected from filename if not specified)")
    parser.add_argument("--save", action="store_true",
                        help="Overwrite results files with regraded versions")
    args = parser.parse_args()

    if not args.results and not args.results_dir:
        parser.error("Provide either --results or --results_dir")

    files_to_grade = []

    if args.results:
        bench = args.benchmark or detect_benchmark(args.results)
        if not bench:
            parser.error(f"Cannot detect benchmark from filename '{args.results}'. Use --benchmark.")
        files_to_grade.append((args.results, bench))

    if args.results_dir:
        for fname in sorted(os.listdir(args.results_dir)):
            if "_results" in fname and fname.endswith(".jsonl"):
                bench = detect_benchmark(fname)
                if bench:
                    files_to_grade.append((os.path.join(args.results_dir, fname), bench))

    if not files_to_grade:
        print("No results files found to grade.")
        return

    print(f"Grading {len(files_to_grade)} file(s)...\n")
    summary = {}
    for fpath, bench in files_to_grade:
        grade_fn = GRADE_MAP[bench]
        acc, regraded = grade_fn(fpath)
        summary[os.path.basename(fpath)] = {"benchmark": bench, "accuracy": acc}
        if args.save:
            with open(fpath, "w") as f:
                for r in regraded:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  -> Saved regraded results to {fpath}")

    print(f"\n{'='*50}")
    print("Summary:")
    print(f"{'='*50}")
    for fname, info in summary.items():
        print(f"  {fname}: {info['accuracy']:.2f}%")


if __name__ == "__main__":
    main()
