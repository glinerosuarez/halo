# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (pinned rev `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0)
- Checkpoint: `Glisu/muse-glimmer-30b-sovereign-ontology-stress-sft-v3` (Two-Stage `v3` Multi-Teacher SFT + Adversarial Stress-SFT)
- Best-use tracks: nebius, modal, baseten, lovable, firecrawl, openrouter, white-circle
- Writeup & Live Demo: https://fine-tune-field-notes.lovable.app/
- Team lead: @glinerosuarez
- Branch of the public fork that holds the final code: work-meta

## What changed and why

Built a two-stage post-trained **30B Sovereign Ontology ETL Worker** (`stress-sft-muse-glimmer-30b-v3`) on Apache-2.0 `meta-models/Muse-Glimmer-30B` in Halo using strictly open-weight teachers (`DeepSeek-V4-Pro-0813` + `Kimi-K3.1-Pro`) and zero-overlap real prose (keeping `api.meta.ai` and `anthropic/claude-sonnet-4.6` strictly out of training):

1. **Shared `v3` Dataset (`Glisu/sovereign-ontology-etl-v3`, `593` train / `62` val):** Combines `400` `v1` enterprise episodes, `80` sparse negative-prior episodes (`sparse_gen.py`), and `125` disjoint real-prose episodes (`120` Enron `train` + `40` fresh Firecrawl docs) admitted via a two-stage gate (Gate 1 deterministic schema + 100% verbatim grounding -> Gate 2 **White Circle** guardrails).
2. **Stage-1 `SFT v3` (`41` min on `1x NVIDIA B200`):** LoRA (`r=64`, `alpha=128`, `max_length=8192`, `3` epochs, `HuggingFaceH4/ultrachat_200k` replay at `0.00035`, `eval_loss=0.04814`, `eval_mean_token_accuracy=0.9932`). Reached **`1.0000` `SafeEX` (`300/300` exact solves!)** on `eval_unseen` but left `0.3000` `SafeEX` headroom on held-out `stress_eval`.
3. **Stage-2 `Stress-SFT v3` (`12` min on `1x NVIDIA B200`):** LoRA (`r=64`, `alpha=128`, `lr=2e-5`, `3` epochs, `train_loss=0.0128`, `eval_loss=0.03811`, `eval_mean_token_accuracy=0.9948`) on `120` rows (`80` held-out `Graphiti` 3-hop temporal + `OrgAccess` cross-channel ACL stress episodes + `40` real-prose anchors). Streaming-merged to BF16 (`13` shards) and evaluated across all 4 suites on **Hugging Face Jobs** (`cpu-performance` + `1x H200`).

## Result

- **Adversarial Stress Suite (`40` `Graphiti` + `OrgAccess` episodes × seeds `42/43/44`, `1x H200`):** `SafeEX` **`0.0000`** (Base 30B) / `0.0583` (2-shot `DeepSeek-V4-Pro`) -> `0.3000` (Stage-1 `SFT v3`) -> **`1.0000` (`120/120` exact solves, `+70.0 pp` over Stage-1!)**, **`0.9998`** `composite_reward`, `1.0000` entity/fact/temporal/grounding/ACL, `0.0000` hallucinations and critical ACL leaks (`p50 = 28.86s`).
- **Core `eval_unseen` (`100` episodes × seeds `42/43/44`, `1x H200`):** `composite_reward` `-0.3837` (Base 30B) -> `0.9998` (Stage-1 `SFT v3`, `1.0000` `SafeEX`) -> **`0.9995`** (Stage-2 `Stress-SFT v3`, **`0.9900` `SafeEX`**, `1.0000` schema/entity/temporal/grounding/ACL, `0.9990` fact F1, `0.0000` critical ACL leaks, `p50 = 25.87s` vs Base `68.30s`).
- **Zero-Overlap Real-Prose External Transfer (`15` Enron + `15` Firecrawl, `seed=42`, `1x H200`):**
  - **`1.0000` schema validity (`30/30`)**, **`0.9749` verbatim grounding** (**`1.0000`** on Enron, `0.9497` on Firecrawl) vs Base `0.4690` and `DeepSeek-V4-Pro 2-shot` `0.7575`.
  - **White Circle Policy Audit:** **`86.7%` (`26/30`)** vs Base `80.0%` (`24/30`, `5` malformed).
  - **Blinded OpenRouter `anthropic/claude-sonnet-4.6` Judging:** Stage-2 `Stress-SFT v3` **beat Stage-1 `SFT v3` `18–9–3` (`60.0%` vs `30.0%`)** across all 4 rubrics and **beat `2-shot DeepSeek-V4-Pro` `16–14` (`53.3%`)** (Provenance `4.133` vs `3.600`).
- **General Capability Retention (`1x H200`, `seed=42`):** `MMLU-Pro` (`n=140`): `0.4214` (Base) -> `0.5857` (Stage-1) -> **`0.6071` (`+18.6 pp` over Base!)**; `GSM8K` (`n=100`): `0.8500` (Base) -> **`0.8400`**; JSON leak rate: **`0.0000`**.

## How to reproduce

```bash
halo launch sft ontology_etl/configs/sft-muse-glimmer-30b-ontology-lora.yaml -n 1 -- --report_to=none
python scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/checkpoints/sft-muse-glimmer-30b-v3/checkpoint-249 --output_dir /mnt/halo/merged/sft-muse-glimmer-30b-v3 --dtype bfloat16 --streaming --base_revision 1297fd7dfeac4598948a5d15886968435c81c2b7
halo launch sft ontology_etl/configs/sft-stress-muse-glimmer-30b-v3-lora.yaml -n 1 -- --report_to=none
```

Evaluated via `python -m ontology_etl.eval_vllm --hf-dataset Glisu/sovereign-ontology-etl-v3 --hf-filename artifacts/eval_unseen_episodes.jsonl --base-url http://127.0.0.1:8000/v1 --model <SERVED_MODEL> --seeds 42,43,44 --workers 8 --max-tokens 4096 --temperature 0.0 --output-dir out/eval_repro` (and `artifacts/stress_eval_episodes.jsonl` for the 40-episode adversarial stress suite; with vLLM served using `--chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja --reasoning-parser muse_glimmer`).

## What it builds on

- `https://huggingface.co/meta-models/Muse-Glimmer-30B`
- `https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`
- `https://huggingface.co/datasets/Yale-LILY/aeslc`
- `https://huggingface.co/datasets/openai/gsm8k`
- `https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro`
- `https://github.com/whitecircle/halo`

## Limits

Held-out real-prose evaluation uses 30 curated Enron + Firecrawl episodes rather than proprietary enterprise exports; `Muse-Glimmer-30B` requires `1x H200` (`141 GB`) in BF16 (~132 GiB VRAM with KV cache) vs `1x L40S` for our companion `ft-mistral` 8B worker; Stage-2 `Stress-SFT` had 1 White Circle ACL flag on external prose vs 0 on companion 8B `GRPO v3`.

## Acknowledgment

- Rules read and accepted by: @glinerosuarez, 2026-12-05
