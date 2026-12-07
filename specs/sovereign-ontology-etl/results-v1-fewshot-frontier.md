# Sovereign Ontology ETL — Phase 5B Few-Shot Convention-Matched Frontier Baselines & HF Enterprise Audit

**Date:** 2026-12-07  
**Prompting Methodology:** Zero-shot extraction vs. **2-shot ontology-guided extraction** (`--few-shot-file data/v1_corpus/train_episodes.jsonl --few-shot-count 2 --explicit-conventions`), supplying explicit ID prefixes (`emp_XXX`, `proj_<snake>`, `client_<snake>`, `sys_<snake>`) and two complete `train`-split demonstrations selected exclusively from `split == "train"`.

---

## 1. Nebius `DeepSeek-V4-Pro-0813` on `eval_unseen` (`100` episodes × seeds `42, 43, 44`)

- **Base `Ministral-3-8B` (0-shot, `H100`):** `out/eval_base-ministral3-8b/summary.json`
- **Frontier Zero-Shot `DeepSeek-V4-Pro-0813` (Nebius API):** `out/eval_nebius-deepseek-v4-pro/summary.json` (`0` API errors)
- **Frontier 2-Shot + Conventions `DeepSeek-V4-Pro-0813` (Nebius API):** `out/eval_nebius-deepseek-v4-pro-2shot/summary.json` (`0` API errors across `300` calls; `5` JSON syntax parse failures across seeds `42`/`43`)
- **Fine-Tuned SFT v1 (0-shot, Modal `gpu="H100"` provisioned on `H200`):** `out/eval_sft-ministral3-8b-v1/summary.json`

| Metric | Base `Ministral-3-8B` (0-shot) | Frontier `DeepSeek-V4-Pro` (0-shot) | Frontier `DeepSeek-V4-Pro` (2-shot + Conv.) | SFT v1 `8B` (0-shot) | SFT v1 (0-shot) vs. 2-Shot Frontier |
|---|---:|---:|---:|---:|---:|
| `schema_valid` | `0.1167 ± 0.0115` | `0.9933 ± 0.0115` | `0.9833 ± 0.0153` | **`1.0000 ± 0.0000`** | **`+0.0167`** |
| `entity_f1` | `0.0774 ± 0.0081` | `0.6864 ± 0.0104` | `0.9787 ± 0.0147` | **`0.9990 ± 0.0000`** | **`+0.0203`** |
| `fact_f1` | `0.0087 ± 0.0019` | `0.1144 ± 0.0038` | `0.9398 ± 0.0055` | **`0.9918 ± 0.0017`** | **`+0.0520`** |
| `temporal_accuracy` | `0.0800 ± 0.0173` | `0.8933 ± 0.0153` | `0.9633 ± 0.0058` | **`1.0000 ± 0.0000`** | **`+0.0367`** |
| `provenance_grounding_rate` | `0.1115 ± 0.0100` | `0.9927 ± 0.0119` | `0.9633 ± 0.0058` | **`1.0000 ± 0.0000`** | **`+0.0367`** |
| `evidence_set_accuracy` | `0.0433 ± 0.0115` | `0.6650 ± 0.0218` | `0.9151 ± 0.0062` | **`0.9990 ± 0.0000`** | **`+0.0839`** |
| `acl_accuracy` | `0.0800 ± 0.0173` | `0.7600 ± 0.0100` | `0.9633 ± 0.0058` | **`1.0000 ± 0.0000`** | **`+0.0367`** |
| `critical_acl_leak_rate` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | **`0.0000 ± 0.0000`** | `0.0000` |
| `hallucinated_fact_rate` | `0.1071 ± 0.0107` | `0.8787 ± 0.0112` | `0.0109 ± 0.0006` | **`0.0082 ± 0.0017`** | **`-0.0027`** |
| `composite_reward` | `-0.8219 ± 0.0186` | `0.6225 ± 0.0130` | `0.9340 ± 0.0202` | **`0.9977 ± 0.0004`** | **`+0.0637`** |
| `avg_prompt_tokens` | `4,840.7` | `4,610.8` | `14,885.8` (`3.08×`) | **`4,840.7`** | **`-10,045.1` (`3.08×` smaller)** |
| `avg_completion_tokens` | `1,861.9` | `2,040.9` | `1,371.6` | `1,494.5` | `+122.9` |
| `p50` / `p95` latency (`workers=8`) | `17.73s` / `22.10s` | `16.47s` / `22.00s` | `11.85s` / `54.92s` | **`10.50s` / `11.90s`** | **`-1.35s` / `-43.02s`** |

**Key finding:** Providing 2 demonstrations + explicit conventions eliminates `DeepSeek-V4-Pro`'s zero-shot slug mismatch (`fact_f1`: `0.1144 -> 0.9398`, `composite_reward`: `0.6225 -> 0.9340`), **yet zero-shot 8B SFT v1 still outperforms 2-shot Frontier across every quality metric** (`0.9977` vs. `0.9340`, `+8.39 pp` on multi-artifact `evidence_set_accuracy`, `+5.20 pp` on `fact_f1`, `+3.67 pp` on `acl_accuracy` & `temporal_accuracy`, `1.0000` vs. `0.9833` JSON validity) while using **`3.08×` fewer prompt tokens** (`4,840.7` vs. `14,885.8`).

---

## 2. Baseten `Kimi-K3.1-Pro` on Cross-Generator OOD (`30` `Kimi-K3.1-Pro`-rendered episodes, `seed = 42`)

- **Base `Ministral-3-8B` (`H100`):** `out/eval_ood_kimi_base-ministral3-8b/summary.json`
- **Frontier 0-Shot `Kimi-K3.1-Pro` (Baseten API, `workers=6`):** `out/eval_ood_kimi_baseten-kimi-k3-1-pro/summary.json` (`2` HTTP 429s)
- **Frontier 2-Shot + Conventions `Kimi-K3.1-Pro` (Baseten API, `workers=2`):** `out/eval_ood_kimi_baseten-kimi-k3-1-pro-2shot/summary.json` (`4` HTTP 429 rate-limit errors due to ~15k tokens/req; both overall `n=30` and non-rate-limited `n=26` subset reported below)
- **Live SFT v1 `8B` (0-shot, Modal `L40S`):** `out/eval_ood_kimi_sft-ministral3-8b-v1/summary.json` (`0` errors)

| Metric | Base `8B` (0-shot) | `Kimi-K3.1-Pro` (0-shot, `n=30`) | `Kimi-K3.1-Pro` (2-shot, all `n=30`) | `Kimi-K3.1-Pro` (2-shot, non-429 `n=26`) | Live SFT v1 `8B` (0-shot, `Modal L40S`) |
|---|---:|---:|---:|---:|---:|
| `schema_valid` | `0.0333` | `0.9333` | `0.8667` | `1.0000` | **`1.0000`** |
| `entity_f1` | `0.0250` | `0.6136` | `0.8635` | **`0.9963`** | `0.9879` |
| `fact_f1` | `0.0091` | `0.0085` | `0.8355` | `0.9640` | **`0.9870`** |
| `temporal_accuracy` | `0.0333` | `0.1000` | `0.8667` | `1.0000` | **`1.0000`** |
| `provenance_grounding_rate` | `0.0306` | `0.9333` | `0.8667` | `1.0000` | `0.9967` |
| `evidence_set_accuracy` | `0.0111` | `0.0667` | `0.8600` | `0.9923` | **`0.9930`** |
| `acl_accuracy` | `0.0333` | `0.1000` | `0.8667` | `1.0000` | **`1.0000`** |
| `critical_acl_leak_rate` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** |
| `composite_reward` | `-0.9444` | `0.2348` | `0.7242` | `0.9895` | **`0.9923`** |
| `avg_prompt_tokens` | `5,299.5` | `4,595.9` | `12,912.7` | `14,899.3` (`2.81×`) | **`5,299.5`** |

Even after filtering out all `HTTP 429` rate-limited calls (`n=26`), zero-shot 8B SFT (`0.9923`, `fact_f1 = 0.9870`) beats 2-shot `Kimi-K3.1-Pro` (`0.9895`, `fact_f1 = 0.9640`) using `2.81×` fewer prompt tokens (`5,299.5` vs. `14,899.3`).

---

## 3. Third-Party Hugging Face Enterprise Corpus Audit (`Karmane` & Ungated Peers)

| Dataset | Access / License | Schema & Structure | Usability for Sovereign Ontology ETL Eval |
|---|---|---|---|
| `Karmane/enterprise-rag-internal-knowledge-search-benchmark` | `gated=manual` (**paid license purchase required**, CC-BY-4.0 metadata) | `query_text`, `gold_answer`, `evidence_doc_ids`, `stale_document_flag`, `source_document_bundle_json` | **Blocked without purchasing a paid license** (`GatedRepoError 403` on `data/data.parquet`). Also QA/RAG-centric rather than entity/ACL graphs. |
| `onyx-dot-app/EnterpriseRAG-Bench` | Ungated, **MIT** | `data/documents/test.parquet` (500K+ docs), `data/questions/test.parquet` (500 QA rows) | Public enterprise retrieval RAG corpus; lacks multi-turn Slack/email org charts or RBAC rules. |
| `sinabis-group/sinabis-10m-synthetic-emails` | Ungated, **CC-BY-4.0** | `Sinabis_10M_emails_part_01..08.zip` (~11 GB/part, `.eml` threads + MIME attachments + `manifest.jsonl`) + `Sinabis_10M_ics.zip` (1.42M `.ics` meetings) | **Best public external prose transfer option** (Gemma 4 + Qwen 3.6 generated, zero generator/blueprint overlap with our pipeline); requires fetching one archive slice or sampling `.eml` + `.ics` threads with a thin adapter. |
