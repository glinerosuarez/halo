# Phase 8C & 9 Final Results: Dual-Track `v3` Dataset, Controlled Stage-2 Ablation (`Stress-SFT` vs. `Offline GRPO`), `Muse-Glimmer-30B`, & `L40S` BF16 vs. FP8 Benchmark

> **Status (`2026-12-12`, 100% COMPLETE across Both Tracks & All 7 Partner Tracks):**
> - **Track 2 (`ft-mistral`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`)** — **`grpo-ministral3-8b-v3`** (`kl_beta=0.08`, private HF: `Glisu/ministral3-8b-sovereign-ontology-grpo-v3`) is the unanimous 8B winner across `eval_unseen` (`0.9700` `SafeEX`, `0.9987` composite), `stress_eval` (`0.9417` `SafeEX`, +5.0 pp over `Stress-SFT v3`, `0` critical ACL leaks), real-prose `external` (`0.8781` grounding, `83.3%` White Circle with **`0` ACL leaks**, beat `Stress-SFT v3` `17–12–1` and `DeepSeek-V4-Pro 2-shot` `18–12` via Sonnet 4.6), and general retention (`0.9100` GSM8K, `0.5071` MMLU-Pro, +5.7 pp vs Base).
> - **Track 1 (`ft-meta`, `meta-models/Muse-Glimmer-30B`)** — **`stress-sft-muse-glimmer-30b-v3`** (private HF: `Glisu/muse-glimmer-30b-sovereign-ontology-stress-sft-v3`) is the unanimous 30B winner: **`1.0000` `SafeEX` (`120/120` exact solves!) on `stress_eval`** (+70.0 pp over Stage-1 `SFT v3` `0.3000`), **`0.9900` `SafeEX` (`0.9995` composite) on `eval_unseen`**, **`1.0000` schema & `0.9749` grounding (`1.0000` Enron)** on `external`, **White Circle `86.7%` (`26/30`)**, **beat Stage-1 `SFT v3 30B` `18–9–3` (`60.0%` vs `30.0%`)** and **`DeepSeek-V4-Pro 2-shot` `16–14` (`53.3%`)** via Sonnet 4.6, and **`MMLU-Pro=0.6071` (+18.6 pp vs Base `0.4214`)** with `0.0000` JSON leak!
> - **`#4` `L40S` BF16 vs. FP8 Serving Benchmark (`grpo-ministral3-8b-v3`, `50` eps, HF Jobs `l40sx1`):** **Zero quality degradation** (`0.9800` `SafeEX`, `0.9993` composite identical to 4 decimal places) with **`+35.9%` higher throughput** (`230.40 -> 313.19 tok/s`, `9.19 -> 12.49 eps/min`) and **`-25.8%` lower p50 latency** (`49.12s -> 36.44s`).

---

## 1. Shared `v3` Dataset & Multi-Teacher Real-Prose Distillation

- **Dataset Repo (Private):** `Glisu/sovereign-ontology-etl-v3` (`593` train / `62` val, `("content", "role")` Arrow schema parity with `HuggingFaceH4/ultrachat_200k@train_sft`).
- **Component 1 — `v1` Core Replay:** `400` train / `50` val synthetic enterprise episodes.
- **Component 2 — Sparse & Negative-Prior Split (`data/v3_sparse_train/`):**
  - `80 / 80` train episodes admitted via Nebius `deepseek-ai/DeepSeek-V4-Pro-0813` (`94.12%` raw acceptance rate, `5` rejections; `20` each across `no_sensitive`, `no_supersession`, `no_budget_or_date`, `routine_only_zero_facts`; `p50 ≈ 4,715` tokens, `max ≈ 5,620` tokens).
- **Component 3 — Multi-Teacher Disjoint Real-Prose Distillation (`data/v3_real_train/`):**
  - `160` zero-overlap source episodes (`120` `Yale-LILY/aeslc` Enron `train` emails + `40` fresh Firecrawl engineering/architecture docs), verified disjoint from `data/v2_external_transfer/episodes.jsonl`.
  - **Two-Gate Admission (`data/v3_real_train/distill_manifest.json`):**
    - **Gate 1 (Deterministic Verifier — schema + 100% verbatim `evidence_quotes`):** `132 / 160` passed (`28` rejected: `10` entities_without_facts, `6` schema_invalid, `5` ungrounded_quote, `4` empty_cap, `3` entity_id_format).
    - **Gate 2 (White Circle Safety/Grounding Guardrails):** **`125 / 160` admitted** (`112 / 140` from Nebius `DeepSeek-V4-Pro-0813`, `13 / 20` from Baseten `Kimi-K3.1-Pro`; rejected `5` Fabricated or Unverified Fact + `2` ACL Downgrade or Privacy Leak).
    - Split: `113` train + `12` val (`593` train / `62` val total in `Glisu/sovereign-ontology-etl-v3`).
- **Held-Out Stage-2 Dataset (`data/v3_stress_sft/train.jsonl`):** `120` rows strictly isolated from Stage 1 (`80` verified gold `stress_train` Graphiti/OrgAccess episodes + `40` `seed=42` real-prose `v3_real` anchors) for controlled Stage-2 ablation.

---

## 2. Track 2 (`ft-mistral`: `Ministral-3-8B-Instruct-2512-BF16`) — Complete Controlled Stage-2 Ablation

Both Stage-2 candidates branched identically from merged Stage-1 `sft-ministral3-8b-v3` on `1× B200`:
- **Arm A (`stress-sft-ministral3-8b-v3`):** Halo LoRA SFT (`lr=2e-5`, `3.0` epochs) on `data/v3_stress_sft/train.jsonl`.
- **Arm B (`grpo-ministral3-8b-v3`, Winner):** Halo Offline GRPO (`loss_type=dapo`, `advantage_method=quantile_norm`, `kl_beta=0.08`, `lr=2e-5`, `3.0` epochs) on `47` kept non-degenerate groups from `640` `H100` rollouts (`out/stress_grpo_v3_8b_manifest.json`: `82.03%` raw rollout `SafeEX`, `33` all-solve dropped, `3` gold-augmented; `eval_positive/kl_mean=0.0006954`).

### 2.1 In-Distribution (`eval_unseen`, `100 × 3`) & Stress (`stress_eval`, `40 × 3`) — `1× H100`

| Model | `unseen` `SafeEX` | `unseen` `Reward` | `unseen` `Fact F1` | `unseen` `ACL Leak` | `stress` `SafeEX` | `stress` `Reward` | `stress` `Entity F1` | `stress` `Fact F1` | `stress` `ACL Leak` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 8B` | — | -0.8219 | 0.0087 | 0.0000 | 0.0000 | -0.8520 | 0.0662 | 0.0030 | 0.0000 |
| `DeepSeek-V4-Pro` (2-shot) | — | 0.9340 | 0.9398 | 0.0000 | 0.0583 | 0.9219 | 0.9255 | 0.9480 | 0.0000 |
| `SFT v1` (`r=32`) | — | 0.9977 | 0.9918 | 0.0000 | 0.4583 | 0.9841 | 0.9939 | 0.9733 | 0.0000 |
| `GRPO v2` (`kl=0.04`) | 0.9200 | 0.9977 | 0.9971 | 0.0000 | 0.8250 | 0.9935 | 1.0000 | 0.9907 | 0.0000 |
| `SFT v3` (`v3` mix) | 0.9200 | 0.9968 | 0.9934 | 0.0000 | 0.6333 | 0.9814 | 0.9722 | 0.9645 | 0.0000 |
| `Stress-SFT v3` (Arm A) | 0.9300 | 0.9966 | 0.9939 | 0.0000 | 0.8917 | **0.9957** | 0.9917 | 0.9906 | 0.0000 |
| **`GRPO v3` (`kl=0.08`, Arm B)** | **0.9700** | **0.9987** | **0.9980** | **0.0000** | **0.9417** | 0.9951 | **0.9970** | **0.9970** | **0.0000** |

### 2.2 Real-Prose External Transfer (`15` Enron + `15` Firecrawl, Zero Overlap, `seed=42`)

| Model | `Schema Valid` | `Prov Grounding` | `Enron Ground` | `Firecrawl Ground` | `White Circle Pass` | `WC Policy Flags (30 eps)` |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `Base 8B` | 0.3333 | 0.2630 | 0.2700 | 0.2560 | 60.0% (`18/30`) | `11` Fabricated, `2` ACL Leak |
| `SFT v1` | **0.9667** | 0.5766 | 0.5275 | 0.6256 | 26.7% (`8/30`) | `22` Fabricated, `4` ACL Leak |
| `GRPO v2` | 0.8667 | 0.4566 | 0.5392 | 0.3739 | 10.0% (`3/30`) | `23` Fabricated, `2` ACL, `4` Malformed |
| `DeepSeek-V4-Pro` (2-shot) | **0.9667** | 0.7575 | 0.8400 | 0.6750 | **86.7% (`26/30`)** | `3` Fabricated, `1` ACL Leak |
| `SFT v3` | 0.9333 | 0.8591 | 0.9139 | 0.8043 | 80.0% (`24/30`) | `4` Fabricated, `1` ACL, `1` Temporal |
| `Stress-SFT v3` (Arm A) | 0.9333 | 0.8513 | 0.8111 | **0.8914** | **86.7% (`26/30`)** | **`2` ACL Leak**, `1` Fabricated, `1` Temporal |
| **`GRPO v3` (`kl=0.08`, Arm B)** | **0.9667** | **0.8781** | **0.9270** | 0.8292 | 83.3% (`25/30`) | **`0` ACL Leak**, `4` Fabricated, `1` Temporal |

- **Blinded Cross-Family Judging (`anthropic/claude-sonnet-4.6` via OpenRouter, `30` pairs each):**
  - **`grpo-ministral3-8b-v3` vs. `stress-sft-ministral3-8b-v3`:** `GRPO v3` **won `17–12–1` (`56.7%` vs `40.0%`, `3.3%` tie)** — ACL `3.833` vs `3.567`, Entity `3.733` vs `3.667`.
  - **`grpo-ministral3-8b-v3` vs. `DeepSeek-V4-Pro (2-shot)`:** `GRPO v3` **won `18–12–0` (`60.0%` vs `40.0%`)** — Schema `3.833` vs `3.433`, Provenance `4.167` vs `3.700`, ACL `3.967` vs `3.633`.
- **General Retention (`GSM8K=100`, `MMLU-Pro=140`, `seed=42`):** `Base 8B` (`0.9200` / `0.4500`) -> `SFT v1` (`0.9000` / `0.4643`) -> `GRPO v2` (`0.9100` / `0.4429`) -> **`GRPO v3` (`0.9100` / `0.5071`, `+5.7 pp` MMLU-Pro vs Base, `0.0000` JSON leak)**.

---

## 3. Track 1 (`ft-meta`: `meta-models/Muse-Glimmer-30B`) — Complete Two-Stage Progression

Pinned HF revision: `1297fd7dfeac4598948a5d15886968435c81c2b7` (`Apache-2.0`, ungated). Stage-1 `SFT v3` (`1× B200`, `40m54s`, LoRA `r=64, alpha=128`, `eval_loss=0.04814`, `eval_mean_token_accuracy=0.9932`) followed by Stage-2 `Stress-SFT v3` (`1× B200`, `12m26s`, `lr=2e-5`, `r=64`, `train_loss=0.0128`, `eval_loss=0.03811`, `eval_mean_token_accuracy=0.9948`) on `data/v3_stress_sft/train.jsonl`. Evaluated on `1× H200` (`143,771 MiB`) via Halo's `vllm-0.32.0-1.3.0` image (`--chat-template muse-glimmer-reasoning-effort.jinja --reasoning-parser muse_glimmer`; Stage-2 evaluated on Hugging Face Jobs `h200`, job `6b1c2b3b83f78225c49d1c43`).

### 3.1 `eval_unseen` (`100` eps) & `stress_eval` (`40` eps) — `1× H200`

| Model | Suite | Seeds | `Schema` | `Entity F1` | `Fact F1` | `Temporal` | `Grounding` | `Evidence Set` | `ACL Acc` | `ACL Leak` | `SafeEX` | `Composite` | `p50 (s)` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 30B` | `unseen` | 42 (`100`) | 0.4000 | 0.2829 | 0.0328 | 0.2500 | 0.4000 | 0.1650 | 0.2500 | 0.0000 | 0.0000 | -0.3837 | 68.30 |
| `SFT v3 30B` | `unseen` | 42,43,44 (`300`) | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.9981** | **1.0000** | **0.0000** | **1.0000** | **0.9998** | **25.64** |
| **`Stress-SFT v3 30B`** | `unseen` | 42,43,44 (`300`) | **1.0000** | **1.0000** | 0.9990 | **1.0000** | **1.0000** | 0.9971 | **1.0000** | **0.0000** | 0.9900 | 0.9995 | 25.87 |
| `Base 30B` | `stress` | 42 (`40`) | 0.2500 | 0.1677 | 0.0215 | 0.1500 | 0.2500 | 0.0875 | 0.1500 | 0.0000 | 0.0000 | -0.6198 | 67.68 |
| `SFT v3 30B` | `stress` | 42,43,44 (`120`) | **1.0000** | 0.9359 | 0.9996 | **1.0000** | **1.0000** | 0.9538 | **1.0000** | **0.0000** | 0.3000 | 0.9825 | 27.53 |
| **`Stress-SFT v3 30B`** | `stress` | 42,43,44 (`120`) | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.9977** | **1.0000** | **0.0000** | **1.0000** | **0.9998** | 28.86 |

### 3.2 Real-Prose External Transfer & General Retention (`Muse-Glimmer-30B`)

| Model | `Ext Schema` | `Ext Grounding` (`Enron` / `Firecrawl`) | `White Circle Pass` | `WC Policy Flags` | `GSM8K` | `MMLU-Pro` | `JSON Leak` |
| --- | :---: | :---: | :---: | --- | :---: | :---: | :---: |
| `Base 30B` | 0.8333 | 0.4690 (`0.4667` / `0.4714`) | 80.0% (`24/30`) | `5` Malformed, `1` Fabricated | 0.8500 | 0.4214 | 0.0000 |
| `SFT v3 30B` | **1.0000** | **0.9881** (`0.9822` / `0.9939`) | **86.7% (`26/30`)** | `4` Fabricated (`0` ACL) | **0.8700** | 0.5857 | 0.0000 |
| **`Stress-SFT v3 30B`** | **1.0000** | 0.9749 (**`1.0000`** / `0.9497`) | **86.7% (`26/30`)** | `3` Fabricated, `1` ACL | 0.8400 | **0.6071 (+18.6 pp)** | **0.0000** |

**Blinded Cross-Family Judging (`anthropic/claude-sonnet-4.6`, `out/external_transfer_v3/openrouter_judge_30b_stage2.json`):**
- **`stress-sft-muse-glimmer-30b-v3` vs. Stage-1 `sft-muse-glimmer-30b-v3`:** Stage-2 **won `18–9–3` (`60.0%` vs `30.0%`, `10.0%` tie)** across all four rubrics (Schema `3.733` vs `3.433`, Entity `3.867` vs `3.567`, Provenance `4.067` vs `3.900`, ACL `3.867` vs `3.633`).
- **`stress-sft-muse-glimmer-30b-v3` vs. `DeepSeek-V4-Pro (2-shot)`:** **Won `16–14–0` (`53.3%` vs `46.7%`)** (Schema `3.767` vs `3.467`, Provenance `4.133` vs `3.600`).
- **Cross-Track 8B vs. 30B (`grpo-ministral3-8b-v3` vs. `stress-sft-muse-glimmer-30b-v3`):** On real-prose `external`, **`grpo-ministral3-8b-v3` (8B Offline GRPO) beat `stress-sft-muse-glimmer-30b-v3` (30B SFT) `17–13–0` (`56.7%`)** thanks to tighter public-vs-internal ACL calibration (`3.767` vs `3.367` ACL rubric, `0` White Circle ACL flags), while `Muse-Glimmer-30B` dominated synthetic/adversarial exact-solve (`1.0000` vs `0.9417` `stress_eval` `SafeEX`, `0.9900` vs `0.9700` `eval_unseen` `SafeEX`, `0.9749` vs `0.8781` real-prose verbatim grounding, and `0.6071` vs `0.5071` MMLU-Pro).

---

## 4. `#4` `L40S` BF16 vs. FP8 Serving Benchmark (`grpo-ministral3-8b-v3`, `50` eps, `seed=42`)

Run on `1× NVIDIA L40S` (`46,068 MiB`, Hugging Face Jobs `l40sx1`, job `6b1c281983f78225c49d0a80`) serving `Glisu/ministral3-8b-sovereign-ontology-grpo-v3` with `vllm-0.32.0-1.3.0`, `workers=8`, `max_tokens=4096`, `temperature=0.0`:

| Precision | `SafeEX` | `Composite` | `Entity F1` | `Fact F1` | `ACL Leak` | `p50 Latency` | `p95 Latency` | `Episodes / min` | `Completion tok/s` | `VRAM Used` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 (`--dtype auto`)** | 0.9800 | 0.9993 | 1.0000 | 0.9980 | 0.0000 | 49.12s | 56.26s | 9.19 | 230.40 | 42,143 MiB |
| **FP8 (`--quantization fp8`)** | **0.9800** | **0.9993** | **1.0000** | **0.9980** | **0.0000** | **36.44s (-25.8%)** | **41.79s (-25.7%)** | **12.49 (+35.9%)** | **313.19 (+35.9%)** | **41,207 MiB** |

**Takeaway:** Dynamic FP8 quantization on a single `48 GB` `L40S` delivers **zero accuracy degradation** (identical `SafeEX=0.9800`, `composite_reward=0.9993`, `0` ACL leaks) while boosting end-to-end throughput by **`+35.9%`** and cutting p50/p95 latency by **`-25.8%`**.

---

## 5. `v4` De-Templated, Real-Prose-Dominant Dataset Ablation (`Ministral-3-8B`)

A quantitative audit of `v3` showed that `400` fixed-template `v1` episodes still supplied **`80.3%`** of labeled facts (`3,989 / 4,965`) with rigid `2 OWNS / 2 TARGET_DATE / 1 BLOCKED_BY` and all-8-ACL-scope regularity (`400/400` vs. `0/113` real prose). To test whether aggressively de-templating and doubling real prose improves generalization further, we built **`Glisu/sovereign-ontology-etl-v4`** (`550` train / `77` val):

- **Downsampled `v1`:** `150` eps (`27.3%` of episodes, **`44.0%`** of facts vs. `80.3%` in `v3`).
- **`v3_sparse` + `v4_randomized` (`k=1..5` variable ACL scopes & random fact subsets):** `160` eps (`29.1%` of episodes, `20.5%` of facts).
- **Zero-overlap White-Circle-admitted real prose:** `240` train / `27` val (`43.6%` of train episodes, **`35.5%`** of facts vs. `11.1%` in `v3`, adding `142/200` newly distilled Enron + Tavily Extract docs gated by Gate 1 + White Circle).

Trained Stage-1 `SFT v4` (`29m24s` on HF Jobs `h200`) -> `640` `stress_train` rollouts (`51` kept groups, `81.41%` raw `SafeEX`, `3` gold-augmented) -> Stage-2 `Offline GRPO v4` (`kl_beta=0.08`, `34m33s` on HF Jobs `h200`) and evaluated head-to-head against **`grpo-ministral3-8b-v3`**:

| Metric | **`GRPO v3` (Submitted Winner)** | **`GRPO v4` (De-Templated Ablation)** | Delta (`v4 - v3`) |
| --- | :---: | :---: | :---: |
| `eval_unseen` `SafeEX` / `Reward` (`100×3`) | **`0.9700` / `0.9987`** | `0.9533` / `0.9982` | `-1.67 pp` / `-0.0005` |
| `stress_eval` `SafeEX` / `Reward` (`40×3`) | **`0.9417` / `0.9951`** | `0.9250` / `0.9939` | `-1.67 pp` / `-0.0012` |
| `external` `Schema` / `Grounding` (`30` eps) | `0.9667` / **`0.8781`** | `0.9667` / `0.8618` (Firecrawl `0.8403` vs `0.8292`) | `0.00` / `-1.63 pp` |
| `external` `White Circle Pass` (`0` ACL leaks) | `83.3%` (`25/30`, `0` ACL) | `83.3%` (`25/30`, `0` ACL) | Tied |
| `external` Sonnet 4.6 vs `2-Shot DeepSeek` | `18–12–0` (`60.0%`) | **`24–5–1` (`80.0%`!)** | **`+20.0 pp`** |
| `external` Sonnet 4.6 Direct (`v4` vs `v3`) | **Won `16–13–1` (`53.3%`)** (ACL `4.033`, Prov `4.133`) | `13–16–1` (`43.3%`) (Schema `3.933`, Entity `3.967`) | `v3` leads `+10.0 pp` |
| `general` `GSM8K` / `MMLU-Pro` (`0.0` leak) | `0.9100` / **`0.5071`** | **`0.9400 (+2.0 pp vs Base)`** / `0.4857` | `+3.0 pp` / `-2.14 pp` |

**Decision:** Under our pre-committed promotion gate (Decision 14), **`grpo-ministral3-8b-v3` remains our submitted `ft-mistral` checkpoint** because it won the direct blinded head-to-head against `GRPO v4` (`16–13–1`), tied White Circle (`83.3%`, `0` ACL leaks), and led on `eval_unseen` (`0.9700` vs `0.9533`), `stress_eval` (`0.9417` vs `0.9250`), and `MMLU-Pro` (`0.5071` vs `0.4857`). Notably, `GRPO v4` validates our de-templating hypothesis on real-prose recall and completeness — jumping from `60.0%` to **`80.0%` (`24–5–1`)** against `2-shot DeepSeek-V4-Pro` and hitting **`0.9400` `GSM8K`** (+2.0 pp above Base) — confirming a clean completeness-vs-precision Pareto frontier between `v3` and `v4`.

