# tianzeeval

Unified evaluation pipeline for **MATH-500**, **GPQA** (main, 448 questions), and **MMLU-Pro**.

## Features

- Single model load, all benchmarks evaluated in one run
- vLLM backend for fast inference
- Chat template applied automatically
- Multi-seed support for reproducible averaging
- Paper-aligned prompts (0-shot CoT, temperature=0.6, max_tokens=4096)

## Usage

```bash
# Basic: evaluate on all 3 benchmarks
python eval.py --model /data2/ckpts/Qwen2.5-7B-Instruct --gpu 0

# Specify benchmarks
python eval.py --model /data2/ckpts/Qwen2.5-7B-Instruct --gpu 0 --benchmarks math500 gpqa

# Multiple seeds (5 runs, then average)
python eval.py --model /data2/ckpts/Qwen2.5-7B-Instruct --gpu 0 --seeds 1 2 3 4 5

# Qwen3 with thinking disabled
python eval.py --model /data2/ckpts/Qwen3-4B-Instruct-2507 --gpu 0 --no_think --seeds 1 2 3 4 5
```

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | (required) | Path to HuggingFace model |
| `--name` | basename of model | Display name for results |
| `--gpu` | `0` | GPU id |
| `--temperature` | `0.6` | Sampling temperature |
| `--max_tokens` | `4096` | Max output tokens |
| `--max_model_len` | `8192` | Max model context length (input+output) |
| `--gpu_util` | `0.85` | GPU memory utilization |
| `--no_think` | `False` | Disable thinking mode (for Qwen3) |
| `--benchmarks` | `math500 gpqa mmlupro` | Benchmarks to evaluate |
| `--seeds` | `None` | Sampling seeds for multi-run averaging |
| `--output_dir` | `results/` | Output directory |

## Dependencies

```
vllm
transformers
datasets
sympy
pylatexenc
```

Also requires [prm800k](https://github.com/openai/prm800k) for MATH-500 grading (should be placed at `../prm800k/`).
