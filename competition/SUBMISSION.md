# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: nebius, modal, baseten, lovable
- Writeup & Live Demo: https://fine-tune-field-notes.lovable.app/
- Team lead: @glinerosuarez
- Branch of the public fork that holds the final code: work

## What changed and why

Built an end-to-end **Sovereign Ontology ETL Worker** by LoRA fine-tuning `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo (`r=32`, `alpha=64`, `max_length=8192`, 3 epochs with `HuggingFaceH4/ultrachat_200k` replay at ratio `0.00035`) on `400` synthetic enterprise episodes (`Glisu/sovereign-ontology-etl-v1`) rendered with Nebius `deepseek-ai/DeepSeek-V4-Pro-0813`. Base `Ministral-3-8B` suffers severe schema collapse zero-shot (`schema_valid = 0.1167`), while hosted frontier APIs require sending sensitive internal comms off-premise and still underperform on governance and temporal resolution. After fine-tuning and merging (`8.92B` params), our local 8B worker achieves near-ceiling accuracy across schema validation, canonical entity resolution, `ACTIVE`/`SUPERSEDED` temporal lineage, verbatim `supporting_evidence` provenance, and ACL enforcement—without catastrophic forgetting or JSON-mode collapse.

## Result

- **Headline (`composite_reward` on 100 `eval_unseen` episodes, seeds `42/43/44`, `temperature=0.0`, `max_tokens=4096`):** `-0.8219` (Base, `1x H100`) -> **`0.9977`** (SFT v1, Modal `gpu="H100"` provisioned on `H200`; `1.0000` schema validity, `0.9990` entity F1, `0.9918` fact F1, `1.0000` temporal/provenance/ACL accuracy, `0.0000` critical ACL leaks, `p50 = 10.50s`).
- **Frontier baseline (Nebius `DeepSeek-V4-Pro-0813`, 100 `eval_unseen` × 3 seeds):** `0.6225` `composite_reward` (`0.7600` ACL accuracy, `0.8933` temporal accuracy, `0.6650` evidence set accuracy, `p50 = 16.47s`).
- **Cross-generator OOD stress test (`30` Baseten `moonshotai/Kimi-K3.1-Pro`-rendered episodes, seed `42`):** `-0.9444` (Base, `H100`) / `0.2348` (`Kimi-K3.1-Pro` zero-shot, Baseten API) -> **`0.9923`** (live SFT v1 on Modal `L40S`).
- **General capability retention (`1x H100`, seed `42`):** GSM8K (`n=100`): `0.9200 -> 0.9000` (`-2.0 pp`); MMLU-Pro (`n=140`): `0.4500 -> 0.4643` (`+1.43 pp`); JSON leak rate across all `240` prompts: `0.0000`.

## How to reproduce

```bash
halo launch sft ontology_etl/configs/sft-ministral3-8b-ontology-lora.yaml -n 1 -- --report_to=none
```

Trained on `1x NVIDIA B200` (`13` minutes, `177` steps, `3` epochs); evaluated via `python -m ontology_etl.eval_vllm --hf-dataset Glisu/sovereign-ontology-etl-v1 --hf-filename artifacts/eval_unseen_episodes.jsonl --base-url http://127.0.0.1:8000/v1 --model <SERVED_MODEL> --seeds 42,43,44 --workers 8 --max-tokens 4096 --temperature 0.0 --output-dir out/eval_repro`.

## What it builds on

- `https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`
- `https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`
- `https://huggingface.co/datasets/openai/gsm8k`
- `https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro`
- `https://github.com/whitecircle/halo`

## Limits

Evaluation episodes are synthetically rendered (`DeepSeek-V4-Pro-0813` and `Kimi-K3.1-Pro`) rather than proprietary corporate exports; strict canonical ID matching penalizes unprompted slug drift in zero-shot baselines; general retention was checked on `100` GSM8K and `140` MMLU-Pro items (GSM8K dropped `-2.0 pp`); live Modal `L40S` scale-to-zero incurs ~`2m15s` cold startup when idle.

## Acknowledgment

- Rules read and accepted by: @glinerosuarez, 2026-12-05
