# Baseten Model APIs Integration (`moonshotai/Kimi-K3.1-Pro`)

Baseten Model APIs (`https://inference.baseten.co/v1`) power two independent validation and live comparison workflows for Sovereign Ontology ETL:

1. **Cross-Generator OOD Stress Corpus (`data/ood_kimi_baseten/`):**
   Generates 30 held-out unseen-company episodes rendered by a completely distinct frontier family (`moonshotai/Kimi-K3.1-Pro`) rather than `DeepSeek-V4-Pro-0813`, testing whether `sft-ministral3-8b-v1` generalizes beyond the Nebius DeepSeek teacher's prose style:
   ```bash
   cd /Users/gabriel.linero/repos/discord/halo-ontology-etl
   .venv/bin/python -m ontology_etl.build_dataset \
     --splits eval_unseen:30 \
     --seed-offset 200000 \
     --workers 6 \
     --api-url https://inference.baseten.co/v1/chat/completions \
     --api-key-env BASETEN_API_KEY \
     --model moonshotai/Kimi-K3.1-Pro \
     --reasoning-effort none \
     --output-dir data/ood_kimi_baseten
   ```

2. **Frontier Baseline & Live Side-by-Side Comparison (`Lovable` Workbench):**
   Scores `moonshotai/Kimi-K3.1-Pro` on the same 30 OOD episodes and backs the `"baseten"` and `"compare"` modes of the Lovable Cloud Edge Function (`extract-ontology`) side-by-side against our fine-tuned 8B model hosted live on Modal `L40S`:
   ```bash
   .venv/bin/python -m ontology_etl.eval_vllm \
     --episodes data/ood_kimi_baseten/eval_unseen_episodes.jsonl \
     --base-url https://inference.baseten.co/v1 \
     --api-key-env BASETEN_API_KEY \
     --model moonshotai/Kimi-K3.1-Pro \
     --reasoning-effort none \
     --seeds 42 \
     --workers 6 \
     --max-tokens 4096 \
     --temperature 0.0 \
     --output-dir out/eval_ood_kimi_baseten-kimi-k3-1-pro
   ```

*(Note: Baseten competition credits apply to Model APIs & Sandboxes rather than custom Truss model hosting; custom serving of `Glisu/ministral3-8b-sovereign-ontology-sft-v1` therefore runs on Modal `L40S` via [`ontology_etl/modal_serve.py`](../ontology_etl/modal_serve.py).)*
