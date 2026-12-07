# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Checkpoint: `Glisu/ministral3-8b-sovereign-ontology-grpo-v2` (Stage-2 SFT + Halo Offline GRPO)
- Best-use tracks: nebius, modal, baseten, lovable
- Writeup & Live Demo: https://fine-tune-field-notes.lovable.app/
- Team lead: @glinerosuarez
- Branch of the public fork that holds the final code: work

## What changed and why

Built a two-stage post-trained **Sovereign Ontology ETL Worker** on `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo:
1. **Stage-1 SFT (`sft-ministral3-8b-v1`, `13` min on `1x NVIDIA B200`):** LoRA (`r=32`, `alpha=64`, `max_length=8192`, `3` epochs with `HuggingFaceH4/ultrachat_200k` replay at ratio `0.00035`) on `400` synthetic enterprise episodes (`Glisu/sovereign-ontology-etl-v1`) rendered with Nebius `deepseek-ai/DeepSeek-V4-Pro-0813`.
2. **Stage-2 Halo Offline GRPO (`grpo-ministral3-8b-v2`, `21` min on `1x NVIDIA B200`):** LoRA (`r=32`, `alpha=64`, `loss_type=dapo`, `advantage_method=quantile_norm`, `best_completion_emphasis=1.5`, `kl_beta=0.04`) over `62` non-degenerate adversarial stress groups (`Graphiti` 3-hop `TARGET_DATE` invalidation chains + `OrgAccess` cross-channel ACL traps + unverified rumor distractors; `640` rollouts sampled on `H100`, `33` zero-solve groups augmented with 1 verified gold trajectory) scored by deterministic `composite_reward + 0.25 * safe_ex` with an `acl_over_restriction_rate` anti-reward-hacking penalty.

Base `Ministral-3-8B` collapses on JSON schema zero-shot (`schema_valid = 0.1167`), while even 2-shot convention-matched frontier APIs (`DeepSeek-V4-Pro`) require `~15k` prompt tokens/call (`3.08x` longer), send sensitive internal comms off-premise, and achieve only `0.0583` strict exact-solve `SafeEX` on adversarial stress episodes. Stage-2 GRPO v2 solves **`0.8250`** of adversarial stress episodes exactly (`+36.7 pp` over SFT v1) with **`0.0000`** critical ACL leaks and zero general-capability collapse.

## Result

- **Core `eval_unseen` (`100` episodes × seeds `42/43/44`, `1x H100`):** `composite_reward` `-0.8219` (Base) -> `0.9977` (SFT v1) -> **`0.9977`** (GRPO v2; `1.0000` schema validity, **`1.0000`** entity F1, **`0.9971`** fact F1, `0.9928` temporal accuracy, `0.9990` provenance & evidence-set accuracy, `1.0000` ACL accuracy, `0.0000` critical ACL leaks / over-restriction, `0.9200` `SafeEX`, `p50 = 13.80s`). Beats both zero-shot (`0.6225`) and 2-shot convention-matched (`0.9340`, `14,885.8` prompt tokens) Nebius `DeepSeek-V4-Pro-0813`.
- **Adversarial Stress Suite (`40` `Graphiti` + `OrgAccess` episodes × seeds `42/43/44`, `1x H100`):** `SafeEX` exact solve **`0.0000`** (Base) / `0.0583` (2-shot `DeepSeek-V4-Pro`) -> `0.4583` (SFT v1) -> **`0.8250`** (GRPO v2, **`+36.7 pp`** over SFT v1; `composite_reward = 0.9935`, `temporal_accuracy = 1.0000`, `entity_f1 = 1.0000`, `acl_accuracy = 1.0000`, `0.0000` leaks/over-restriction).
- **Cross-generator OOD stress test (`30` Baseten `moonshotai/Kimi-K3.1-Pro`-rendered episodes, `seed=42`):** `-0.9444` (Base, `H100`) / `0.2348` (`Kimi-K3.1-Pro` 0-shot, Baseten) / `0.9895` (`Kimi-K3.1-Pro` 2-shot non-429 `n=26`) -> `0.9923` (SFT v1) -> **`0.9961`** (live GRPO v2 on Modal `L40S`, `0.9970` entity F1, `0.9967` fact F1, `1.0000` ACL accuracy, `0.9000` `SafeEX`).
- **General capability retention (`1x H100`, `seed=42`):** GSM8K (`n=100`): `0.9200` (Base) -> `0.9000` (SFT v1) -> **`0.9100`** (GRPO v2, `+1.0 pp` recovery over SFT v1); MMLU-Pro (`n=140`): `0.4500` -> `0.4643` -> **`0.4429`**; JSON leak rate across all `240` prompts: **`0.0000`**.

## How to reproduce

```bash
halo launch sft ontology_etl/configs/sft-ministral3-8b-ontology-lora.yaml -n 1 -- --report_to=none
halo launch grpo/offline ontology_etl/configs/grpo-offline-ministral3-8b-ontology-lora.yaml -n 1 -- --report_to=none
```

Evaluated via `python -m ontology_etl.eval_vllm --hf-dataset Glisu/sovereign-ontology-etl-v1 --hf-filename artifacts/eval_unseen_episodes.jsonl --base-url http://127.0.0.1:8000/v1 --model <SERVED_MODEL> --seeds 42,43,44 --workers 8 --max-tokens 4096 --temperature 0.0 --output-dir out/eval_repro`.

## What it builds on

- `https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`
- `https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`
- `https://huggingface.co/datasets/openai/gsm8k`
- `https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro`
- `https://github.com/whitecircle/halo`

## Limits

Evaluation episodes are synthetically rendered (`DeepSeek-V4-Pro-0813` and `Kimi-K3.1-Pro`) rather than proprietary corporate exports; `33` of `62` non-degenerate Offline GRPO stress groups injected 1 verified gold completion when 0/8 sampled SFT v1 rollouts achieved `SafeEX=1.0`; general retention slices (`100` GSM8K, `140` MMLU-Pro) measure regression signals rather than full suites; live Modal `L40S` scale-to-zero incurs ~`2m15s` cold startup when idle.

## Acknowledgment

- Rules read and accepted by: @glinerosuarez, 2026-12-05
