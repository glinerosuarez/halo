# Sovereign Ontology ETL — Phase 3B SFT v1 Evaluation Report

**Date:** 2026-12-06  
**Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`)  
**Private Training Dataset:** `Glisu/sovereign-ontology-etl-v1` (400 train / 50 val / 100 `eval_unseen` episodes)  
**Private Merged SFT Checkpoint:** `Glisu/ministral3-8b-sovereign-ontology-sft-v1`

---

## 1. Executive Summary

One round of Halo LoRA supervised fine-tuning (`sft-ministral3-8b-v1`) on 400 synthetic episodes takes `Ministral-3-8B-Instruct-2512-BF16` from near-total schema collapse (`composite_reward = -0.8219`) to **near-ceiling extraction accuracy across 100 unseen-company / unseen-scenario episodes** (`composite_reward = 0.9977 ± 0.0004` across seeds `42, 43, 44`).

Key outcomes on `eval_unseen`:
- **Schema validity:** `0.1167` -> **`1.0000`** (300/300 predictions schema-valid)
- **Entity F1:** `0.0774` -> **`0.9990`**
- **Fact F1:** `0.0087` -> **`0.9918`**
- **Temporal resolution accuracy:** `0.0800` -> **`1.0000`**
- **Provenance grounding rate:** `0.1115` -> **`1.0000`**
- **Supporting evidence set accuracy:** `0.0433` -> **`0.9990`**
- **ACL accuracy / critical leak rate:** `0.0800` -> **`1.0000`** with **`0.0000` critical ACL leaks**
- **Hallucinated fact rate:** `0.1071` -> **`0.0082`**

---

## 2. Training & Merge Run Summary

- **Dataset:** `Glisu/sovereign-ontology-etl-v1` (private HF dataset; SFT JSONL `messages` normalized with key order `("content", "role")` for Halo schema compatibility)
  - `train`: `400` admitted episodes (`34` rejections, `92.2%` acceptance, approx tokens `p50: 5379 / max: 6654`)
  - `val`: `50` admitted episodes (`7` rejections, `87.7%` acceptance, approx tokens `p50: 5554 / max: 6297`)
  - `eval_unseen`: `100` admitted episodes (`8` rejections, `92.6%` acceptance, approx tokens `p50: 5676 / max: 6487`; 2 unseen scenarios `leadership_transition`, `regulatory_hold`; 4 unseen industries `Aerospace`, `Biotech`, `CleanTech`, `InsurTech`)
- **Training Runner (`ontology_etl/modal_train.py`):**
  - Config: `ontology_etl/configs/sft-ministral3-8b-ontology-lora.yaml`
  - Hardware: `1× NVIDIA B200` on Modal
  - Progress: `177 / 177` steps (`3` epochs), `train_runtime: 776s` (`12m55s`)
  - Training metrics: `train_loss = 0.089`, `num_unmasked_output_tokens_seen = 1,938,339`
  - Epoch 3 validation metrics: `eval_loss = 0.008671`, `eval_mean_token_accuracy = 0.9972`
  - Saved PEFT adapter (`170.1 MiB`): `/mnt/halo/checkpoints/sft-ministral3-8b-v1/checkpoint-177`
- **Adapter Merge & Private Hub Upload (`modal_train.py --merge-only`):**
  - Hardware: Modal CPU worker (`8.0` cores, `49152 MiB` RAM), `2m28s`
  - Merged dense weights: `/mnt/halo/merged/sft-ministral3-8b-v1` (`8,918,026,240` params, 4 shards)
  - Uploaded privately to: `Glisu/ministral3-8b-sovereign-ontology-sft-v1`

---

## 3. Evaluation Comparison: Base vs. SFT v1 (`eval_unseen`, 100 episodes × 3 seeds)

Both evaluations ran via `ontology_etl/modal_eval.py` (`gpu="H100"`, `workers=8`, `max_tokens=4096`, `seeds=[42, 43, 44]`).
- **Base summary:** `out/eval_base-ministral3-8b/summary.json` (Modal app `ap-` run `base-ministral3-8b`, provisioned on `NVIDIA H100 80GB HBM3`)
- **SFT v1 summary:** `out/eval_sft-ministral3-8b-v1/summary.json` (Modal app `ap-3lawVPljeRh28h32r2S3cP`, requested `gpu="H100"`, provisioned on `NVIDIA H200`)

### 3.1 Extraction & Governance Quality (Mean ± Std across seeds `42, 43, 44`)

| Metric | Base `Ministral-3-8B` | SFT v1 (`sft-ministral3-8b-v1`) | Delta |
|---|---:|---:|---:|
| `schema_valid` | `0.1167 ± 0.0115` | **`1.0000 ± 0.0000`** | `+0.8833` |
| `entity_precision` | `0.0767 ± 0.0080` | **`0.9990 ± 0.0000`** | `+0.9223` |
| `entity_recall` | `0.0788 ± 0.0084` | **`0.9990 ± 0.0000`** | `+0.9202` |
| `entity_f1` | `0.0774 ± 0.0081` | **`0.9990 ± 0.0000`** | `+0.9216` |
| `fact_precision` | `0.0095 ± 0.0021` | **`0.9918 ± 0.0017`** | `+0.9823` |
| `fact_recall` | `0.0080 ± 0.0018` | **`0.9918 ± 0.0017`** | `+0.9838` |
| `fact_f1` | `0.0087 ± 0.0019` | **`0.9918 ± 0.0017`** | `+0.9831` |
| `temporal_accuracy` | `0.0800 ± 0.0173` | **`1.0000 ± 0.0000`** | `+0.9200` |
| `provenance_grounding_rate` | `0.1115 ± 0.0100` | **`1.0000 ± 0.0000`** | `+0.8885` |
| `evidence_set_accuracy` | `0.0433 ± 0.0115` | **`0.9990 ± 0.0000`** | `+0.9557` |
| `acl_accuracy` | `0.0800 ± 0.0173` | **`1.0000 ± 0.0000`** | `+0.9200` |
| `critical_acl_leak_rate` | `0.0000 ± 0.0000` | **`0.0000 ± 0.0000`** | `0.0000` |
| `hallucinated_fact_rate` | `0.1071 ± 0.0107` | **`0.0082 ± 0.0017`** | `-0.0989` |
| `composite_reward` | `-0.8219 ± 0.0186` | **`0.9977 ± 0.0004`** | `+1.8196` |

> **Note on Base `critical_acl_leak_rate`:** Base shows `0.0000` critical leaks largely because `88.3%` of its generations failed JSON/Pydantic schema validation (`schema_valid = 0.1167`) before ACL evaluation on valid facts; its end-to-end `acl_accuracy` was only `0.0800`. SFT v1 achieves `1.0000` schema validity AND `1.0000` ACL accuracy with `0.0000` leaks across all 300 seed-episodes.

### 3.2 Per-Seed SFT v1 Breakdown

| Seed | `schema_valid` | `entity_f1` | `fact_f1` | `temporal_acc` | `provenance` | `evidence_set` | `acl_acc` | `composite_reward` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `1.0000` | `0.9990` | `0.9938` | `1.0000` | `1.0000` | `0.9990` | `1.0000` | `0.9981` |
| `43` | `1.0000` | `0.9990` | `0.9908` | `1.0000` | `1.0000` | `0.9990` | `1.0000` | `0.9974` |
| `44` | `1.0000` | `0.9990` | `0.9908` | `1.0000` | `1.0000` | `0.9990` | `1.0000` | `0.9974` |

### 3.3 vLLM Inference Throughput, Latency & VRAM (`workers=8`)

| Metric | Base (`NVIDIA H100 80GB HBM3`) | SFT v1 (`NVIDIA H200`, requested `gpu="H100"`) |
|---|---:|---:|
| `p50_latency_s` | `17.73 ± 0.20` | **`10.50 ± 0.50`** |
| `p95_latency_s` | `22.10 ± 0.17` | **`11.90 ± 0.64`** |
| `mean_latency_s` | `17.86 ± 0.10` | **`10.53 ± 0.48`** |
| `episodes_per_min` | `26.18 ± 0.16` | **`44.19 ± 1.90`** |
| `completion_tok_per_sec` | `812.54 ± 3.01` | **`1100.66 ± 47.20`** |
| `avg_prompt_tokens` | `4840.68 ± 0.00` | `4840.68 ± 0.00` |
| `avg_completion_tokens` | `1861.93 ± 15.69` | **`1494.48 ± 0.09`** |
| GPU VRAM after load / eval | `73763 / 75067 MiB` (of `81559 MiB`) | `130879 / 132163 MiB` (of `143771 MiB`) |
| Per-seed wall time | — | `142.86s` (`42`), `132.43s` (`43`), `132.56s` (`44`) |

*(Throughput/latency comparison between Base and SFT v1 reflects both shorter, schema-tight completions — `1494.48` vs `1861.93` tokens — and Modal provisioning SFT v1 onto an `NVIDIA H200` when `gpu="H100"` was requested.)*

---

## 4. Remaining Error Modes & Phase 4 Recommendations

SFT v1 already saturates schema validity (`1.0000`), temporal status (`1.0000`), provenance grounding (`1.0000`), and ACL enforcement (`1.0000`, `0` critical leaks) on unseen organizations, industries, and scenarios. The remaining `0.0023` composite gap comes exclusively from:
1. **`fact_f1 = 0.9918 ± 0.0017` / `hallucinated_fact_rate = 0.0082 ± 0.0017`:** ~0.8% fact-level mismatch (occasional extra/variant fact relative to canonical reference graph).
2. **`entity_f1 = 0.9990 ± 0.0000` / `evidence_set_accuracy = 0.9990 ± 0.0000`:** ~0.1% single-episode/entity/evidence-set miss across all 100 episodes (consistent across all 3 seeds).

**Recommended Phase 4 Priorities:**
1. **Frontier Baseline (`eval_vllm.py` against Nebius `DeepSeek-V4-Pro-0813`):** Establish direct quality/latency/cost comparison between our 8B SFT worker and the frontier teacher on the same 100 `eval_unseen` episodes.
2. **Targeted GRPO / Difficulty Hardening (Optional vs. Direct Eval):** Because SFT v1 is already at `0.9977` on `v1_corpus`, GRPO reward headroom on `v1` is tiny (`0.0023`). If running GRPO in Phase 4, pair it with harder stress episodes (longer distractor threads, denser temporal multi-hop supersession, or subtle cross-department ACL edge cases) or verify that GRPO improves `fact_f1` without regressing latency/schema compliance.
3. **General Capability Retention Check:** Verify `sft-ministral3-8b-v1` vs Base `Ministral-3-8B` on general benchmarks per competition rules so fine-tuning doesn't catastrophically degrade general instruction following.
4. **Deployment Demo (Baseten + Lovable):** Serve `Glisu/ministral3-8b-sovereign-ontology-sft-v1` (once approved for serving) behind Baseten and connect the live visual ontology diff/ACL UI before the **Dec 13, 2026** hard cutoff.
