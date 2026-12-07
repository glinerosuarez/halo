# Sovereign Ontology ETL — Phase 4A Frontier Baseline & General Capability Retention Report

**Date:** 2026-12-06  
**Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`)  
**Models Compared:**  
- **Base (`Ministral-3-8B`):** `mistralai/Ministral-3-8B-Instruct-2512-BF16`  
- **SFT v1 (`sft-ministral3-8b-v1`):** Merged LoRA SFT checkpoint (`Glisu/ministral3-8b-sovereign-ontology-sft-v1`, private)  
- **Frontier Zero-Shot (`DeepSeek-V4-Pro`):** `deepseek-ai/DeepSeek-V4-Pro-0813` via Nebius Token Factory (`reasoning_effort="none"`)

---

## 1. Three-Way Ontology ETL Comparison (`eval_unseen`, 100 episodes × seeds `42, 43, 44`)

All three runs evaluated the exact same prompt builder (`build_extraction_messages`) on all `100` held-out unseen-company / unseen-scenario episodes across `seeds = [42, 43, 44]` (`300` scored generations per model; `temperature = 0.0`, `max_tokens = 4096`, `workers = 8`, raw text without JSON-mode grammar constraints):
- **Base summary:** `out/eval_base-ministral3-8b/summary.json` (`NVIDIA H100 80GB HBM3`)
- **SFT v1 summary:** `out/eval_sft-ministral3-8b-v1/summary.json` (Modal `gpu="H100"`, provisioned on `NVIDIA H200`)
- **Nebius Frontier summary:** `out/eval_nebius-deepseek-v4-pro/summary.json` (`https://api.tokenfactory.nebius.com/v1`, `0` API errors)

### 1.1 Extraction & Governance Quality (Mean ± Std across seeds `42, 43, 44`)

| Metric | Base `Ministral-3-8B` | Frontier Zero-Shot `DeepSeek-V4-Pro-0813` | SFT v1 `sft-ministral3-8b-v1` | SFT v1 vs. Frontier |
|---|---:|---:|---:|---:|
| `schema_valid` | `0.1167 ± 0.0115` | `0.9933 ± 0.0115` | **`1.0000 ± 0.0000`** | `+0.0067` |
| `entity_precision` | `0.0767 ± 0.0080` | `0.6640 ± 0.0097` | **`0.9990 ± 0.0000`** | `+0.3350` |
| `entity_recall` | `0.0788 ± 0.0084` | `0.7133 ± 0.0108` | **`0.9990 ± 0.0000`** | `+0.2857` |
| `entity_f1` | `0.0774 ± 0.0081` | `0.6864 ± 0.0104` | **`0.9990 ± 0.0000`** | `+0.3126` |
| `fact_precision` | `0.0095 ± 0.0021` | `0.1146 ± 0.0038` | **`0.9918 ± 0.0017`** | `+0.8772` |
| `fact_recall` | `0.0080 ± 0.0018` | `0.1144 ± 0.0038` | **`0.9918 ± 0.0017`** | `+0.8774` |
| `fact_f1` | `0.0087 ± 0.0019` | `0.1144 ± 0.0038` | **`0.9918 ± 0.0017`** | `+0.8774` |
| `temporal_accuracy` | `0.0800 ± 0.0173` | `0.8933 ± 0.0153` | **`1.0000 ± 0.0000`** | `+0.1067` |
| `provenance_grounding_rate` | `0.1115 ± 0.0100` | `0.9927 ± 0.0119` | **`1.0000 ± 0.0000`** | `+0.0073` |
| `evidence_set_accuracy` | `0.0433 ± 0.0115` | `0.6650 ± 0.0218` | **`0.9990 ± 0.0000`** | `+0.3340` |
| `acl_accuracy` | `0.0800 ± 0.0173` | `0.7600 ± 0.0100` | **`1.0000 ± 0.0000`** | `+0.2400` |
| `critical_acl_leak_rate` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | **`0.0000 ± 0.0000`** | `0.0000` |
| `hallucinated_fact_rate` | `0.1071 ± 0.0107` | `0.8787 ± 0.0112` | **`0.0082 ± 0.0017`** | `-0.8705` |
| `composite_reward` | `-0.8219 ± 0.0186` | `0.6225 ± 0.0130` | **`0.9977 ± 0.0004`** | `+0.3752` |

### 1.2 Latency, Throughput & Token Volume (`workers = 8`)

| Metric | Base `Ministral-3-8B` (`H100`) | Frontier `DeepSeek-V4-Pro-0813` (Nebius API) | SFT v1 `sft-ministral3-8b-v1` (`H200`) |
|---|---:|---:|---:|
| `p50_latency_s` | `17.73 ± 0.20` | `16.47 ± 1.02` | **`10.50 ± 0.50`** |
| `p95_latency_s` | `22.10 ± 0.17` | `22.00 ± 3.53` | **`11.90 ± 0.64`** |
| `mean_latency_s` | `17.86 ± 0.10` | `16.90 ± 1.20` | **`10.53 ± 0.48`** |
| `episodes_per_min` | `26.18 ± 0.16` | `27.85 ± 2.07` | **`44.19 ± 1.90`** |
| `completion_tok_per_sec` | `812.54 ± 3.01` | `947.31 ± 70.25` | **`1100.66 ± 47.20`** |
| `avg_prompt_tokens` | `4840.68 ± 0.00` | `4610.79 ± 0.00` | `4840.68 ± 0.00` |
| `avg_completion_tokens` | `1861.93 ± 15.69` | `2040.90 ± 1.70` | **`1494.48 ± 0.09`** |

**Nebius Frontier Token Accounting (`DeepSeek-V4-Pro-0813`, 3 seeds / 300 episodes):**
- Seed `42`: `461,079` prompt / `204,186` completion tokens (`wall_seconds = 203.48s`)
- Seed `43`: `461,079` prompt / `204,191` completion tokens (`wall_seconds = 235.10s`)
- Seed `44`: `461,079` prompt / `203,894` completion tokens (`wall_seconds = 210.22s`)
- **Total across 3 seeds:** `1,383,237` prompt tokens and `612,271` completion tokens (`0` API errors).

### 1.3 Transparent Error Analysis: Why SFT v1 Beats Frontier Zero-Shot

Inspection of `out/eval_nebius-deepseek-v4-pro/predictions_seed_*.jsonl` distinguishes two distinct causes behind the frontier gap:
1. **Strict canonicalization mismatch (`entity_f1 = 0.6864`, `fact_f1 = 0.1144`):** Zero-shot `DeepSeek-V4-Pro-0813` understood the domain well (`provenance_grounding_rate = 0.9927`), but on `ep_eval_unseen_0000` it emitted hyphenated IDs such as `project-borealis`, `flight-sim-core`, and `helix-diagnostics` instead of the canonical prefix convention (`proj_project_borealis`, `sys_flight_sim_core`, `client_helix_diagnostics`) and trimmed articles/phrases in `object_value` (which strict canonical fact matching counts as unmatched/extra facts). In seed 44, two episodes (`ep_eval_unseen_0027`, `ep_eval_unseen_0065`) also failed Pydantic validation due to out-of-enum `relation` values.
2. **Convention-independent governance, temporal, and multi-artifact gains:** Even on metrics insensitive to entity-prefix formatting, the fine-tuned 8B worker materially outperforms zero-shot `DeepSeek-V4-Pro-0813`:
   - **ACL tagging (`acl_accuracy`):** `1.0000` vs. `0.7600` (`+24.0` percentage points)
   - **Temporal resolution (`temporal_accuracy`):** `1.0000` vs. `0.8933` (`+10.7` percentage points)
   - **Cross-artifact supporting evidence (`evidence_set_accuracy`):** `0.9990` vs. `0.6650` (`+33.4` percentage points)
   - **Schema adherence (`schema_valid`):** `1.0000` vs. `0.9933`
   - **Inference speed (`p50_latency_s`):** `10.50s` vs. `16.47s` with `26.8%` fewer completion tokens (`1494.48` vs. `2040.90`).

---

## 2. General Capability Retention Check (`NVIDIA H100 80GB HBM3`, seed `42`)

Evaluated via `ontology_etl/modal_eval.py --mode general` (`temperature = 0.0`, `max_tokens = 1024`, `workers = 16`):
- **Base summary:** `out/eval_general_base-ministral3-8b/summary.json` (`gpu_after_load: NVIDIA H100 80GB HBM3, 73771 MiB / 81559 MiB`)
- **SFT v1 summary:** `out/eval_general_sft-ministral3-8b-v1/summary.json` (`gpu_after_load: NVIDIA H100 80GB HBM3, 73763 MiB / 81559 MiB`)

### 2.1 Overall General Benchmarks

| Benchmark | Split / Slice | Metric | Base `Ministral-3-8B` | SFT v1 `sft-ministral3-8b-v1` | Delta |
|---|---|---|---:|---:|---:|
| **GSM8K** (`openai/gsm8k:main`) | First `100` `test` | Accuracy | `0.9200` (`92/100`) | `0.9000` (`90/100`) | `-0.0200` (`-2.0 pp`) |
| **GSM8K** | `n = 100` | `json_leak_rate` | `0.0000` (`0/100`) | `0.0000` (`0/100`) | `0.0000` |
| **GSM8K** | `n = 100` | `p50_latency_s` | `1.61s` | **`1.32s`** | `-0.29s` |
| **GSM8K** | `n = 100` | `avg_completion_tokens` | `276.44` | `193.55` | `-82.89` |
| **MMLU-Pro** (`TIGER-Lab/MMLU-Pro`) | First `10`/cat × `14` (`140`) | Accuracy | `0.4500` (`63/140`) | **`0.4643`** (`65/140`) | `+0.0143` (`+1.43 pp`) |
| **MMLU-Pro** | `n = 140` | `json_leak_rate` | `0.0000` (`0/140`) | `0.0000` (`0/140`) | `0.0000` |
| **MMLU-Pro** | `n = 140` | `p50_latency_s` | `0.09s` | **`0.08s`** | `-0.01s` |
| **MMLU-Pro** | `n = 140` | `avg_completion_tokens` | `81.25` | `24.33` | `-56.92` |

### 2.2 MMLU-Pro Per-Category Accuracy (`10` examples per category)

| Category | Base `Ministral-3-8B` | SFT v1 `sft-ministral3-8b-v1` | Delta |
|---|---:|---:|---:|
| `biology` | `0.80` (`8/10`) | **`0.90`** (`9/10`) | `+0.10` |
| `business` | `0.60` (`6/10`) | `0.60` (`6/10`) | `0.00` |
| `chemistry` | `0.30` (`3/10`) | `0.20` (`2/10`) | `-0.10` |
| `computer science` | `0.50` (`5/10`) | `0.50` (`5/10`) | `0.00` |
| `economics` | `0.60` (`6/10`) | `0.60` (`6/10`) | `0.00` |
| `engineering` | `0.50` (`5/10`) | `0.40` (`4/10`) | `-0.10` |
| `health` | `0.90` (`9/10`) | `0.90` (`9/10`) | `0.00` |
| `history` | `0.20` (`2/10`) | **`0.40`** (`4/10`) | `+0.20` |
| `law` | `0.20` (`2/10`) | `0.00` (`0/10`) | `-0.20` |
| `math` | `0.20` (`2/10`) | `0.10` (`1/10`) | `-0.10` |
| `other` | `0.40` (`4/10`) | **`0.60`** (`6/10`) | `+0.20` |
| `philosophy` | `0.50` (`5/10`) | `0.50` (`5/10`) | `0.00` |
| `physics` | `0.20` (`2/10`) | **`0.40`** (`4/10`) | `+0.20` |
| `psychology` | `0.40` (`4/10`) | `0.40` (`4/10`) | `0.00` |
| **Overall (`n = 140`)** | `0.4500` (`63/140`) | **`0.4643`** (`65/140`) | **`+0.0143`** |

---

## 3. Verdict & Next-Step Recommendation

1. **Zero catastrophic forgetting or JSON-mode collapse:** Across `240` general math and 10-option exam prompts, `sft-ministral3-8b-v1` exhibits **`0.0000` JSON leak rate**, **improves on MMLU-Pro (`+1.43 pp`)**, and loses only **`2.0 pp` on GSM8K** (`90%` vs `92%`, well within the `5 pp` retention threshold). Replay mixing with `HuggingFaceH4/ultrachat_200k` cleanly preserved non-ETL instruction following.
2. **SFT v1 outperforms frontier zero-shot on Sovereign Ontology ETL:** On `100` unseen episodes across `3` seeds, our locally deployable 8B SFT model beats Nebius `DeepSeek-V4-Pro-0813` not only on canonical schema alignment (`composite_reward: 0.9977` vs `0.6225`), but also on convention-independent governance (`acl_accuracy: 1.0000` vs `0.7600`), temporal conflict resolution (`1.0000` vs `0.8933`), multi-artifact provenance (`evidence_set_accuracy: 0.9990` vs `0.6650`), and median latency (`10.50s` vs `16.47s`).
3. **Recommended next step (Phase 4B):** `sft-ministral3-8b-v1` is validated and ready for **Baseten dedicated serving + Lovable interactive demo / competition submission prep** ahead of the Dec 10 exam and Dec 13 cutoff. (A harder stress-corpus + Halo GRPO pass remains optional if time permits.)
