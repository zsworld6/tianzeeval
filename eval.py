#!/usr/bin/env python3
"""
TianzeEval: Unified evaluation pipeline for MATH-500, GPQA, MMLU-Pro.

Usage:
    python eval.py --model /data2/ckpts/Qwen2.5-7B-Instruct
    python eval.py --model /data2/ckpts/Qwen2.5-7B-Instruct --gpu 0 --benchmarks math500 gpqa mmlupro
    python eval.py --model /data2/ckpts/Qwen3-4B-Instruct-2507 --no_think --seeds 1 2 3 4 5
"""
import argparse
import json
import os
import re
import random
import sys
import time

# ============================================================
# Parse --gpu early so CUDA_VISIBLE_DEVICES is set before CUDA
# ============================================================
_gpu = None
for i, arg in enumerate(sys.argv):
    if arg == "--gpu" and i + 1 < len(sys.argv):
        _gpu = sys.argv[i + 1]
if _gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

# ============================================================
# prm800k grader (for MATH-500)
# ============================================================
_grader_path = os.path.join(os.path.dirname(__file__), "..", "prm800k", "prm800k")
if os.path.exists(_grader_path):
    sys.path.insert(0, _grader_path)


# ============================================================
# MATH-500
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


def eval_math500(llm, tokenizer, sampling_params, args, seed_suffix=""):
    from grading.grader import grade_answer

    data_path = os.path.join(os.path.dirname(__file__), "..", "prm800k", "prm800k", "math_splits", "test.jsonl")
    problems = []
    with open(data_path) as f:
        for line in f:
            problems.append(json.loads(line))
    print(f"[MATH-500] Loaded {len(problems)} problems")

    prompt_template = "Question: {problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    prompts = [prompt_template.format(problem=p["problem"]) for p in problems]
    chat_prompts = apply_chat_template(tokenizer, prompts, args)

    print("[MATH-500] Generating responses...")
    outputs = llm.generate(chat_prompts, sampling_params)

    correct = 0
    total = len(problems)
    fail_extract = 0
    results = []
    for i, (problem, output) in enumerate(zip(problems, outputs)):
        response = output.outputs[0].text
        pred = extract_math_answer(response)
        gold = problem["answer"]
        if pred is None:
            fail_extract += 1
            is_correct = False
        else:
            is_correct = grade_answer(pred, gold)
        if is_correct:
            correct += 1
        results.append({
            "problem": problem["problem"], "gold": gold, "pred": pred,
            "response": response, "is_correct": is_correct,
        })

    acc = correct / total * 100
    print(f"[MATH-500] Accuracy: {correct}/{total} = {acc:.2f}% | Failed extract: {fail_extract}")

    out_dir = os.path.join(args.output_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"math500_results{seed_suffix}.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"math500_summary{seed_suffix}.json"), "w") as f:
        json.dump({"model": args.name, "accuracy": acc, "correct": correct,
                    "total": total, "fail_extract": fail_extract}, f, indent=2)
    return acc


# ============================================================
# GPQA
# ============================================================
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


def eval_gpqa(llm, tokenizer, sampling_params, args, seed_suffix=""):
    from datasets import load_dataset
    dataset = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
    print(f"[GPQA] Loaded {len(dataset)} problems")

    random.seed(12345)
    problems = []
    for row in dataset:
        choices_list = [row["Correct Answer"], row["Incorrect Answer 1"],
                        row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        random.shuffle(choices_list)
        correct_index = choices_list.index(row["Correct Answer"])
        problems.append({
            "question": row["Question"], "choices": choices_list,
            "correct_index": correct_index,
            "correct_letter": chr(65 + correct_index),
            "domain": row.get("High-level domain", ""),
        })

    letters = ["A", "B", "C", "D"]
    prompts = []
    for p in problems:
        prompt = f"Question: {p['question']}\n"
        for i, choice in enumerate(p["choices"]):
            prompt += f"{letters[i]}. {choice}\n"
        prompt += "Answer the multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of choices. Think step by step before answering."
        prompts.append(prompt)

    chat_prompts = apply_chat_template(tokenizer, prompts, args)

    print("[GPQA] Generating responses...")
    outputs = llm.generate(chat_prompts, sampling_params)

    correct = 0
    total = len(problems)
    fail_extract = 0
    results = []
    for i, (problem, output) in enumerate(zip(problems, outputs)):
        response = output.outputs[0].text
        pred = extract_gpqa_answer(response)
        gold = problem["correct_letter"]
        if pred is None:
            fail_extract += 1
            is_correct = False
        else:
            is_correct = (pred == gold)
        if is_correct:
            correct += 1
        results.append({
            "question": problem["question"][:200], "gold": gold, "pred": pred,
            "response": response, "is_correct": is_correct, "domain": problem["domain"],
        })

    acc = correct / total * 100
    print(f"[GPQA] Accuracy: {correct}/{total} = {acc:.2f}% | Failed extract: {fail_extract}")

    out_dir = os.path.join(args.output_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"gpqa_results{seed_suffix}.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"gpqa_summary{seed_suffix}.json"), "w") as f:
        json.dump({"model": args.name, "accuracy": acc, "correct": correct,
                    "total": total, "fail_extract": fail_extract}, f, indent=2)
    return acc


# ============================================================
# MMLU-Pro
# ============================================================
MMLU_CHOICES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"]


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


def eval_mmlupro(llm, tokenizer, sampling_params, args, seed_suffix=""):
    from datasets import load_dataset

    dataset = load_dataset("TIGER-Lab/MMLU-Pro")
    test_df = list(dataset["test"])
    # Remove N/A options
    for each in test_df:
        each["options"] = [opt for opt in each["options"] if opt != "N/A"]

    print(f"[MMLU-Pro] Loaded {len(test_df)} problems")

    # Build prompts
    prompts = []
    for curr in test_df:
        prompt = f"Question: {curr['question']}\n"
        for i, opt in enumerate(curr["options"]):
            prompt += f"{MMLU_CHOICES[i]}. {opt}\n"
        prompt += "Answer the multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of choices. Think step by step before answering."
        prompts.append(prompt)

    chat_prompts = apply_chat_template(tokenizer, prompts, args)

    print("[MMLU-Pro] Generating responses...")
    # Use stop token for MMLU-Pro
    from vllm import SamplingParams as SP
    mmlupro_params = SP(
        temperature=sampling_params.temperature,
        max_tokens=sampling_params.max_tokens,
        seed=sampling_params.seed,
        stop=["Question:"],
    )
    outputs = llm.generate(chat_prompts, mmlupro_params)

    correct = 0
    wrong = 0
    results = []
    for j, (curr, output) in enumerate(zip(test_df, outputs)):
        response = output.outputs[0].text
        pred = extract_mmlupro_answer(response)
        if not pred:
            x = random.randint(0, len(curr["options"]) - 1)
            if x == curr["answer_index"]:
                correct += 1
            else:
                wrong += 1
        elif pred == curr["answer"]:
            correct += 1
        else:
            wrong += 1
        results.append({
            "question": curr["question"][:200], "answer": curr["answer"],
            "pred": pred, "response": response,
            "category": curr["category"],
        })

    total = correct + wrong
    acc = correct / total * 100 if total > 0 else 0
    print(f"[MMLU-Pro] Accuracy: {correct}/{total} = {acc:.2f}%")

    # Per-category stats
    cat_stats = {}
    for r, curr in zip(results, test_df):
        cat = curr["category"]
        if cat not in cat_stats:
            cat_stats[cat] = {"corr": 0, "total": 0}
        cat_stats[cat]["total"] += 1
        if r["pred"] and r["pred"] == curr["answer"]:
            cat_stats[cat]["corr"] += 1

    out_dir = os.path.join(args.output_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"mmlupro_results{seed_suffix}.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"mmlupro_summary{seed_suffix}.json"), "w") as f:
        json.dump({"model": args.name, "accuracy": acc, "correct": correct,
                    "total": total, "category_stats": {k: {**v, "acc": v["corr"]/v["total"]*100 if v["total"] else 0} for k,v in cat_stats.items()}}, f, indent=2)
    return acc


# ============================================================
# Shared utilities
# ============================================================
def apply_chat_template(tokenizer, prompts, args):
    chat_prompts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if args.no_think:
            kwargs["enable_thinking"] = False
        text = tokenizer.apply_chat_template(messages, **kwargs)
        chat_prompts.append(text)
    return chat_prompts


BENCH_MAP = {
    "math500": eval_math500,
    "gpqa": eval_gpqa,
    "mmlupro": eval_mmlupro,
}


def main():
    parser = argparse.ArgumentParser(description="TianzeEval: Unified evaluation pipeline")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--name", type=str, default=None, help="Model display name")
    parser.add_argument("--gpu", type=str, default="0", help="GPU id")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_util", type=float, default=0.85)
    parser.add_argument("--no_think", action="store_true", help="Disable thinking (e.g. for Qwen3)")
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "gpqa", "mmlupro"],
                        choices=["math500", "gpqa", "mmlupro"], help="Benchmarks to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=[None],
                        help="Sampling seeds (e.g. --seeds 1 2 3 4 5). Default: single run without seed.")
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    args = parser.parse_args()

    if args.name is None:
        args.name = os.path.basename(args.model)

    # Load model once
    from vllm import LLM, SamplingParams
    print(f"Loading model: {args.model}")
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
        dtype="auto",
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()

    all_results = {}

    for seed in args.seeds:
        seed_suffix = f"_seed{seed}" if seed is not None else ""
        seed_label = f"seed={seed}" if seed is not None else "no_seed"
        print(f"\n{'='*60}")
        print(f"Round: {seed_label}")
        print(f"{'='*60}")

        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=seed,
        )

        round_results = {}
        for bench_name in args.benchmarks:
            bench_fn = BENCH_MAP[bench_name]
            acc = bench_fn(llm, tokenizer, sampling_params, args, seed_suffix)
            round_results[bench_name] = acc

        all_results[seed_label] = round_results

    # Print summary
    print(f"\n{'='*60}")
    print(f"SUMMARY: {args.name}")
    print(f"{'='*60}")
    header = f"{'Seed':<12}" + "".join(f"{b:<14}" for b in args.benchmarks)
    print(header)
    print("-" * len(header))

    avgs = {b: [] for b in args.benchmarks}
    for seed_label, round_results in all_results.items():
        row = f"{seed_label:<12}"
        for b in args.benchmarks:
            v = round_results.get(b, None)
            row += f"{v:<14.2f}" if v is not None else f"{'N/A':<14}"
            if v is not None:
                avgs[b].append(v)
        print(row)

    if len(args.seeds) > 1:
        print("-" * len(header))
        row = f"{'Average':<12}"
        for b in args.benchmarks:
            avg = sum(avgs[b]) / len(avgs[b]) if avgs[b] else 0
            row += f"{avg:<14.2f}"
        print(row)

    # Save overall summary
    out_dir = os.path.join(args.output_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    summary = {"model": args.name, "results": all_results}
    if len(args.seeds) > 1:
        summary["averages"] = {b: sum(avgs[b])/len(avgs[b]) for b in args.benchmarks if avgs[b]}
    with open(os.path.join(out_dir, "overall_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
