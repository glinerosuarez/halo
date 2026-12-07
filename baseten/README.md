# Baseten L40S Serving Package (`ministral3-8b-sovereign-ontology-sft-v1`)

This Truss package serves the merged fine-tuned checkpoint `Glisu/ministral3-8b-sovereign-ontology-sft-v1` (kept private on Hugging Face until final competition submission) via `vllm/vllm-openai:v0.32.0` on a **Baseten `L40S` (48 GB)** GPU.

## 1. Set Baseten Workspace Secret (`hf_access_token`)

Never hardcode your Hugging Face token in `config.yaml`. Add it once in Baseten Workspace Secrets:
- Open `https://app.baseten.co/settings/secrets`
- Create a secret named **`hf_access_token`** containing your Hugging Face read token (with access to `Glisu/ministral3-8b-sovereign-ontology-sft-v1`).

## 2. Authenticate & Deploy via Truss

```bash
cd /Users/gabriel.linero/repos/discord/halo-ontology-etl
.venv/bin/truss login
.venv/bin/truss push baseten --publish
```

After pushing:
1. Open the deployment in the Baseten UI and verify **Scale to zero** is enabled to preserve GPU credits while idle.
2. Note the published sync OpenAI-compatible URL:
   `https://model-<MODEL_ID>.api.baseten.co/environments/production/sync/v1`

## 3. Smoke Check & Benchmark Against `eval_unseen`

Add `BASETEN_API_KEY=<your-baseten-api-key>` to `.env` (gitignored), then score 5 unseen episodes:

```bash
cd /Users/gabriel.linero/repos/discord/halo-ontology-etl
.venv/bin/python -m ontology_etl.eval_vllm \
  --episodes data/v1_corpus/eval_unseen_episodes.jsonl \
  --base-url https://model-<MODEL_ID>.api.baseten.co/environments/production/sync/v1 \
  --api-key-env BASETEN_API_KEY \
  --model ministral3-8b-sovereign-ontology-sft-v1 \
  --seeds 42 \
  --workers 4 \
  --limit 5 \
  --output-dir out/eval_baseten_smoke
```
