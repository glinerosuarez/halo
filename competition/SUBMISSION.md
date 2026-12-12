# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Checkpoint: `Glisu/ministral3-8b-sovereign-ontology-grpo-v3` (Stage-1 `v3` Multi-Teacher SFT + Stage-2 KL-Regularized Halo Offline GRPO)
- Best-use tracks: nebius, modal, baseten, lovable, firecrawl, openrouter, white-circle
- Writeup & Live Demo: https://fine-tune-field-notes.lovable.app/
- Team lead: @glinerosuarez
- Branch of the public fork that holds the final code: work

## What changed and why

Built a two-stage post-trained **Sovereign Ontology ETL Worker** (`grpo-ministral3-8b-v3`) on `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo after diagnosing real-prose template-prior confabulation and `GRPO v2` OOD collapse (`10.0%` White Circle pass rate) on zero-overlap Enron emails and Firecrawl engineering docs:

1. **Shared `v3` Dataset (`Glisu/sovereign-ontology-etl-v3`, `593` train / `62` val):** Combines `400` `v1` enterprise episodes, `80` sparse negative-prior episodes (`sparse_gen.py`, eliminating phantom fact fabrication), and `125` disjoint real-prose episodes (`120` Enron `train` + `40` fresh Firecrawl docs) distilled by open-weight teachers (`Nebius DeepSeek-V4-Pro-0813` + `Baseten Kimi-K3.1-Pro`) and filtered through a two-stage gate (Gate 1 deterministic schema + 100% verbatim grounding -> Gate 2 **White Circle** safety guardrails, rejecting 5 fabricated + 2 ACL-leak trajectories).
2. **Stage-1 `SFT v3` (`20` min on `1x NVIDIA B200`):** LoRA (`r=32`, `alpha=64`, `max_length=8192`, `3` epochs, `HuggingFaceH4/ultrachat_200k` replay at `0.00035`) with `stress_train` strictly held out.
3. **Controlled Stage-2 Ablation (`Stress-SFT v3` vs. `Halo Offline GRPO v3`, `1x B200`):** Starting from identical `sft-ministral3-8b-v3`, tightening Offline GRPO KL regularization from `kl_beta=0.04` (`v2`) to **`kl_beta=0.08`** (`DAPO`, `quantile_norm`, `lr=2e-5`, `47` kept groups from `640` `H100` rollouts, `eval_positive/kl_mean=0.0006954`) eliminated `v2`'s repetition collapse and beat matched `Stress-SFT v3` across every benchmark.

## Result

- **Core `eval_unseen` (`100` episodes × seeds `42/43/44`, `1x H100`):** `composite_reward` `-0.8219` (Base) -> `0.9968` (`SFT v3`) -> `0.9966` (`Stress-SFT v3`) -> **`0.9987`** (`GRPO v3`; **`0.9700` `SafeEX`** vs `0.9300` `Stress-SFT v3` and `0.9200` `GRPO v2`, `1.0000` schema/temporal/ACL, `0.9990` entity F1, `0.9980` fact F1, `0.0000` critical ACL leaks).
- **Adversarial Stress Suite (`40` `Graphiti` + `OrgAccess` episodes × seeds `42/43/44`, `1x H100`):** `SafeEX` **`0.0000`** (Base) / `0.0583` (2-shot `DeepSeek-V4-Pro`) -> `0.6333` (`SFT v3`) -> `0.8917` (`Stress-SFT v3`) -> **`0.9417`** (`GRPO v3`, `+5.0 pp` over `Stress-SFT v3`, `+11.7 pp` over `GRPO v2`, `0.9970` entity & fact F1, `1.0000` ACL accuracy, `0.0000` leaks).
- **Zero-Overlap Real-Prose External Transfer (`15` Enron + `15` Firecrawl, `seed=42`):**
  - Verbatim grounding: `0.2630` (Base) / `0.4566` (`GRPO v2`) / `0.7575` (`DeepSeek 2-shot`) -> **`0.8781`** (`GRPO v3`, `Enron=0.9270`, `schema_valid=0.9667`).
  - **White Circle Policy Audit:** `10.0%` (`GRPO v2`) -> **`83.3%` (`25/30`, `0` ACL leaks)** vs `Stress-SFT v3` (`2` ACL leaks).
  - **Blinded OpenRouter `anthropic/claude-sonnet-4.6` Judging:** `GRPO v3` beat `Stress-SFT v3` **`17–12–1` (`56.7%`)**, beat `2-shot DeepSeek-V4-Pro` **`18–12` (`60.0%`)**, and beat our 30B `Stress-SFT` model **`17–13` (`56.7%`)** on real-prose ACL calibration.
- **`1x L40S` BF16 vs. FP8 Serving Benchmark (`50` eps, `seed=42`, HF Jobs `l40sx1`):** **Zero quality loss** (`0.9800` `SafeEX`, `0.9993` composite identical in BF16 and FP8) with **`+35.9%` throughput** (`230.40 -> 313.19 tok/s`, `9.19 -> 12.49 eps/min`) and **`-25.8%` p50 latency** (`49.12s -> 36.44s`).
- **General Capability Retention (`1x H100`, `seed=42`):** `GSM8K` (`n=100`): **`0.9100`** (Base `0.9200`); `MMLU-Pro` (`n=140`): **`0.5071` (`+5.7 pp` over Base `0.4500`)**; JSON leak rate: **`0.0000`**.

## How to reproduce

```bash
halo launch sft ontology_etl/configs/sft-ministral3-8b-v3-lora.yaml -n 1 -- --report_to=none
halo launch grpo/offline ontology_etl/configs/grpo-offline-ministral3-8b-v3-lora.yaml -n 1 -- --report_to=none
```

Evaluated via `python -m ontology_etl.eval_vllm --hf-dataset Glisu/sovereign-ontology-etl-v3 --hf-filename artifacts/eval_unseen_episodes.jsonl --base-url http://127.0.0.1:8000/v1 --model <SERVED_MODEL> --seeds 42,43,44 --workers 8 --max-tokens 4096 --temperature 0.0 --output-dir out/eval_repro` (and `artifacts/stress_eval_episodes.jsonl` for the 40-episode adversarial stress suite).

## What it builds on

- `https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`
- `https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`
- `https://huggingface.co/datasets/Yale-LILY/aeslc`
- `https://huggingface.co/datasets/openai/gsm8k`
- `https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro`
- `https://github.com/whitecircle/halo`

## Limits

Held-out real-prose evaluation uses 30 curated Enron + Firecrawl episodes rather than proprietary enterprise exports; `3` of `47` non-degenerate Offline GRPO `v3` groups injected 1 verified gold trajectory when 0/8 sampled `SFT v3` rollouts achieved `SafeEX=1.0`; general retention slices (`100` GSM8K, `140` MMLU-Pro) measure regression signals rather than full suites.

## Acknowledgment

- Rules read and accepted by: @glinerosuarez, 2026-12-05
