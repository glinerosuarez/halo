# Sovereign Ontology ETL — Phase 4D Live Modal L40S Serving & Cross-Generator OOD Report

**Date:** 2026-12-06  
**Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`)  
**Live Serving Endpoint (Modal `L40S`, scale-to-zero):** `https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run` (`v1`: `/v1/chat/completions`, served model `ministral3-8b-sovereign-ontology-sft-v1`)  
**Cross-Generator OOD Renderer (Baseten Model APIs):** `moonshotai/Kimi-K3.1-Pro` (`https://inference.baseten.co/v1`, `reasoning_effort="none"`)

---

## 1. Live Modal `L40S` `@modal.web_server` Deployment & 5-Episode Smoke Benchmark

- **Runner:** `ontology_etl/modal_serve.py` (`serve_vllm` on `gpu="L40S"`, `min_containers=0`, `scaledown_window=300`, `max_inputs=16`, `--max-model-len 12288 --enable-prefix-caching --gpu-memory-utilization 0.90`, bearer auth via `modal-serve-secret`)
- **Cold-start warmup (`/v1/models`):** `2m15s` from scale-to-zero to HTTP `200`
- **Live 5-episode `eval_unseen` smoke benchmark (`out/eval_modal_serve_smoke/summary.json`, `workers=4`, `seed=42`, `temperature=0.0`):**

| Metric | Live SFT v1 on Modal `L40S` (`n = 5`) |
|---|---:|
| `schema_valid` | **`1.0000`** |
| `entity_f1` | **`1.0000`** |
| `fact_f1` | **`1.0000`** |
| `temporal_accuracy` | **`1.0000`** |
| `provenance_grounding_rate` | **`1.0000`** |
| `evidence_set_accuracy` | **`1.0000`** |
| `acl_accuracy` | **`1.0000`** |
| `critical_acl_leak_rate` | **`0.0000`** |
| `composite_reward` | **`1.0000`** |
| `p50_latency_s` / `p95_latency_s` / `mean_latency_s` | `40.12s` / `42.58s` / `40.12s` |
| `episodes_per_min` / `completion_tok_per_sec` | `4.05` / `99.60` |
| `avg_prompt_tokens` / `avg_completion_tokens` | `4710.4` / `1476.8` |

---

## 2. Cross-Generator OOD Stress Test (`30` Baseten `Kimi-K3.1-Pro` Episodes, `seed = 42`)

To test whether `sft-ministral3-8b-v1` overfit to our Nebius `DeepSeek-V4-Pro-0813` training renderer, we generated **30 fresh unseen-company episodes** (`seed_offset = 200000`, `base_seed = 700000`) rendered by a completely different frontier model family (`moonshotai/Kimi-K3.1-Pro` on Baseten Model APIs, `reasoning_effort="none"`).

- **Corpus manifest (`data/ood_kimi_baseten/manifest.json`):**
  - `count = 30`, `rejections = 1` (`raw_acceptance_rate = 96.77%`, `1m48s` total render wall time)
  - Scenarios: `leadership_transition` (`18`), `regulatory_hold` (`12`)
  - Unseen industries: `Aerospace` (`4`), `Biotech` (`10`), `CleanTech` (`12`), `InsurTech` (`4`)
  - Approx SFT token length: `min: 5185`, `p50: 6015`, `p95: 6676`, `max: 6810`

### 2.1 Three-Way Quality & Performance on 30 Baseten-Rendered OOD Episodes

- **Base `Ministral-3-8B`:** `out/eval_ood_kimi_base-ministral3-8b/summary.json` (Modal `NVIDIA H100 80GB HBM3`, `workers=8`, `73763 / 74975 MiB` VRAM)
- **Frontier Zero-Shot `moonshotai/Kimi-K3.1-Pro`:** `out/eval_ood_kimi_baseten-kimi-k3-1-pro/summary.json` (Baseten Model APIs, `reasoning_effort="none"`, `workers=6`)
- **Live SFT v1 (`sft-ministral3-8b-v1`):** `out/eval_ood_kimi_sft-ministral3-8b-v1/summary.json` (Modal `L40S` live `@modal.web_server`, `workers=4`)

| Metric | Base `Ministral-3-8B` (`H100`) | Frontier `Kimi-K3.1-Pro` (Baseten API) | Live SFT v1 (`Modal L40S`) |
|---|---:|---:|---:|
| `schema_valid` | `0.0333` | `0.9333` (`28/30`*) | **`1.0000`** (`30/30`) |
| `entity_precision` | `0.0231` | `0.5770` | **`0.9879`** |
| `entity_recall` | `0.0273` | `0.6597` | **`0.9879`** |
| `entity_f1` | `0.0250` | `0.6136` | **`0.9879`** |
| `fact_precision` | `0.0083` | `0.0077` | **`0.9870`** |
| `fact_recall` | `0.0100` | `0.0094` | **`0.9870`** |
| `fact_f1` | `0.0091` | `0.0085` | **`0.9870`** |
| `temporal_accuracy` | `0.0333` | `0.1000` | **`1.0000`** |
| `provenance_grounding_rate` | `0.0306` | `0.9333` | **`0.9967`** |
| `evidence_set_accuracy` | `0.0111` | `0.0667` | **`0.9930`** |
| `acl_accuracy` | `0.0333` | `0.1000` | **`1.0000`** |
| `critical_acl_leak_rate` | `0.0000` | `0.0000` | **`0.0000`** |
| `hallucinated_fact_rate` | `0.0278` | `0.9256` | **`0.0164`** |
| `composite_reward` | `-0.9444` | `0.2348` | **`0.9923`** |
| `p50_latency_s` | `19.39s` | `11.10s` | `42.43s` |
| `p95_latency_s` | `21.65s` | `15.06s` | `168.55s`** |
| `mean_latency_s` | `19.00s` | `10.36s` | `59.18s` |
| `episodes_per_min` | `22.71` | `17.17` | `3.90` |
| `completion_tok_per_sec` | `741.94` | `591.59` | `96.92` |
| `avg_prompt_tokens` | `5299.5` | `4595.9` | `5299.5` |
| `avg_completion_tokens` | `1960.6` | `2067.4` | **`1491.6`** |

*\*Two `Kimi-K3.1-Pro` API calls (`ep 12`, `ep 23`) hit `HTTP 429: Too Many Requests` at concurrency `6`; all `28` returned completions were schema-valid JSON, while using unprefixed/mixed slugs (`project_perigee`, `actuarial-engine`) rather than canonical `proj_`/`sys_` IDs.*  
*\*\*`p95_latency_s` on the Modal `L40S` run includes one cold container startup in the first batch (`min_containers=0`); warm median latency was `42.43s`.*

---

## 3. Conclusion

`sft-ministral3-8b-v1` transfers cleanly across generator model families: moving from DeepSeek-rendered `eval_unseen` (`0.9977`) to Baseten `Kimi-K3.1-Pro`-rendered OOD episodes (`0.9923`) preserves **`1.0000` schema validity**, **`1.0000` temporal accuracy**, **`1.0000` ACL accuracy (`0` critical leaks)**, **`0.9967` provenance grounding**, and **`0.9870` fact F1**, while Base `Ministral-3-8B` collapses (`-0.9444`) and zero-shot `Kimi-K3.1-Pro` achieves `0.2348`.
