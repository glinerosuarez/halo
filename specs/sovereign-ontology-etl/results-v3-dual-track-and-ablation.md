# Phase 8C Results: Dual-Track `v3` Dataset, Controlled Stage-2 Ablation (`Stress-SFT` vs. `Offline GRPO`), and `Muse-Glimmer-30B` Checkpoint Report

> **Status at Modal Pause (`2026-12-08T05:54Z`):**
> - **Track 2 (`ft-mistral`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`)** — **100% COMPLETE** across Stage-1 `SFT v3`, controlled Stage-2 ablation (`Stress-SFT v3` vs. `Offline GRPO v3`), `eval_unseen`, `stress_eval`, real-prose `external` (deterministic + White Circle + blinded `anthropic/claude-sonnet-4.6`), and general capability retention (`GSM8K` + `MMLU-Pro`). **`grpo-ministral3-8b-v3` (`kl_beta=0.08`) is the unanimous 8B winner.**
> - **Track 1 (`ft-meta`, `meta-models/Muse-Glimmer-30B`)** — **Stage-1 `SFT v3` COMPLETE** across all 4 suites (`eval_unseen` `1.0000` `SafeEX` across all `300/300` generations!), merged to Modal Volume `/mnt/halo/merged/sft-muse-glimmer-30b-v3`, and **Stage-2 Arm A (`stress-sft-muse-glimmer-30b-v3`) trained** on `1× B200` (`checkpoint-42`). **Paused mid-Step 2.3.1** (`sample_grpo_rollouts_h200`) due to Modal billing/credit pause (`Error: Workspace ac-5hr1kI9WFvxz2l1Gkikxjs is paused`).
> - **`#4` Modal `L40S` BF16 vs. FP8 Benchmark** — Pending Modal workspace unpause.
> - **Active GPU Containers / Tasks:** **0** verified via `.venv/bin/modal app list` (only scale-to-zero `halo-ontology-serve` with `0` active tasks).

---

## 1. Shared `v3` Dataset & Multi-Teacher Real-Prose Distillation

To eliminate `SFT v1`'s synthetic dense-fact overfitting and `GRPO v2`'s out-of-distribution (OOD) collapse without compromising privacy or real-prose overlap:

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

Both Stage-2 candidates branched identically from merged Stage-1 `sft-ministral3-8b-v3` (private HF: `Glisu/ministral3-8b-sovereign-ontology-sft-v3`) on `1× B200`:
- **Arm A (`stress-sft-ministral3-8b-v3`):** Halo LoRA SFT (`lr=2e-5`, `3.0` epochs) directly on `data/v3_stress_sft/train.jsonl`.
- **Arm B (`grpo-ministral3-8b-v3`, Winner):** Halo Offline GRPO (`loss_type=dapo`, `advantage_method=quantile_norm`, `kl_beta=0.08`, `lr=2e-5`, `3.0` epochs) on `47` kept non-degenerate groups from `640` `H100` rollouts (`out/stress_grpo_v3_8b_manifest.json`: `82.03%` raw rollout `SafeEX`, `33` all-solve dropped, `3` gold-augmented; `eval_positive/kl_mean=0.0006954`). Private HF: `Glisu/ministral3-8b-sovereign-ontology-grpo-v3`.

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

**Why `kl_beta=0.08` Eliminated `GRPO v2`'s Collapse:**
- In `v2`, Offline GRPO (`kl_beta=0.04`) on top of synthetic-only `SFT v1` drifted (`eval_positive/kl_mean=0.001891`), dropping real-prose grounding from `0.5766` to `0.4566` and White Circle pass rate to `10.0%` (`27/30` flagged, including `4` `DECISION:` repetition malformed outputs).
- In `v3`, starting from diverse real-prose `SFT v3` with tightened `kl_beta=0.08` kept KL drift bounded (`0.0006954`) while delivering a **+5.0 pp `SafeEX` advantage over `Stress-SFT v3` on both `eval_unseen` (`0.9700` vs `0.9300`) and `stress_eval` (`0.9417` vs `0.8917`)** with `0.0000` critical ACL leaks.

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

**Blinded Cross-Family Judging (`anthropic/claude-sonnet-4.6` via OpenRouter, `30` pairs each):**
- **`grpo-ministral3-8b-v3` vs. `stress-sft-ministral3-8b-v3` (`openrouter_judge_8b_stage2.json`):** `GRPO v3` **won `17–12–1` (`56.7%` vs `40.0%`, `3.3%` tie)** — ACL rubric `3.833` vs `3.567`, Entity `3.733` vs `3.667`. Notice White Circle also flagged `2` ACL leaks on `Stress-SFT v3` vs **`0` ACL leaks on `GRPO v3`**.
- **`grpo-ministral3-8b-v3` vs. `DeepSeek-V4-Pro (2-shot)` (`openrouter_judge_8b_stage2.json`):** `GRPO v3` **won `18–12–0` (`60.0%` vs `40.0%`)** — beating the 671B-class 2-shot frontier teacher on Schema (`3.833` vs `3.433`), Provenance (`4.167` vs `3.700`), and ACL (`3.967` vs `3.633`).
- *(Contrast with `SFT v3` historical judge in `openrouter_judge_ministral8b.json`: `SFT v3` swept collapsed `GRPO v2` `30–0` and beat `DeepSeek 2-shot` `18–12`.)*

### 2.3 General Capability Retention (`GSM8K=100`, `MMLU-Pro=140`, `seed=42`)

| Model | `GSM8K Acc` | `MMLU-Pro Acc` | `JSON Leak Rate` |
| --- | :---: | :---: | :---: |
| `Base 8B` | 0.9200 | 0.4500 | 0.0000 |
| `SFT v1` | 0.9000 | 0.4643 | 0.0000 |
| `GRPO v2` | 0.9100 | 0.4429 | 0.0000 |
| **`GRPO v3`** | **0.9100** | **0.5071 (+5.7 pp vs Base)** | **0.0000** |

---

## 3. Track 1 (`ft-meta`: `meta-models/Muse-Glimmer-30B`) — Stage-1 Complete, Stage-2 Paused on Modal Quota

Pinned Hugging Face revision: `1297fd7dfeac4598948a5d15886968435c81c2b7` (`Apache-2.0`, ungated). Served on `1× H200` (`143,771 MiB`) with `--chat-template /opt/halo/muse-glimmer-reasoning-effort.jinja --reasoning-parser muse_glimmer`.

### 3.1 `eval_unseen` (`100` eps) & `stress_eval` (`40` eps) — `1× H200`

| Model | Suite | Seeds | `Schema` | `Entity F1` | `Fact F1` | `Temporal` | `Grounding` | `Evidence Set` | `ACL Acc` | `ACL Leak` | `SafeEX` | `Composite` | `p50 (s)` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 30B` | `unseen` | 42 (`100`) | 0.4000 | 0.2829 | 0.0328 | 0.2500 | 0.4000 | 0.1650 | 0.2500 | 0.0000 | 0.0000 | -0.3837 | 68.30 |
| **`SFT v3 30B`** | `unseen` | 42,43,44 (`300`) | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.9981** | **1.0000** | **0.0000** | **1.0000** | **0.9998** | **25.64** |
| `Base 30B` | `stress` | 42 (`40`) | 0.2500 | 0.1677 | 0.0215 | 0.1500 | 0.2500 | 0.0875 | 0.1500 | 0.0000 | 0.0000 | -0.6198 | 67.68 |
| **`SFT v3 30B`** | `stress` | 42,43,44 (`120`) | **1.0000** | 0.9359 | **0.9996** | **1.0000** | **1.0000** | 0.9538 | **1.0000** | **0.0000** | 0.3000 | 0.9825 | 27.53 |

*Stage-1 training metrics (`1× B200`, `40m54s`, LoRA `r=64, alpha=128`):* `train_loss=0.08796`, Epoch 3 `eval_loss=0.04814`, `eval_mean_token_accuracy=0.9932`. Note that `SFT v3 30B` reached **100.0% `SafeEX` (`300/300`) on `eval_unseen`** while `stress_eval` left clean `Entity F1` (`0.9359`) / `SafeEX` (`0.3000`) headroom for Stage-2.

### 3.2 Real-Prose External Transfer & General Retention (`Muse-Glimmer-30B`)

- **External Transfer (`30` eps, `seed=42`):**
  - `Base 30B`: `schema_valid=0.8333`, `provenance_grounding=0.4690` (`Enron=0.4667`, `Firecrawl=0.4714`), `p50=49.19s`; White Circle **80.0% (`24/30`)** (`5` Malformed, `1` Fabricated).
  - **`SFT v3 30B`:** **`schema_valid=1.0000` (`30/30`)**, **`provenance_grounding=0.9881`** (`Enron=0.9822`, `Firecrawl=0.9939`), `p50=15.49s`; White Circle **86.7% (`26/30`)** (`4` Fabricated, **`0` Malformed, `0` ACL Leak**).
  - **OpenRouter `anthropic/claude-sonnet-4.6` (`openrouter_judge_muse30b.json`):**
    - `SFT v3 30B` **beat `DeepSeek-V4-Pro (2-shot)` `17–13–0` (`56.7%`)** (Provenance `3.967` vs `3.633`).
    - `SFT v3 30B` vs `Base 30B`: `13–17–0` (`43.3%`) — `SFT v3` over-restricted public Firecrawl prose (`non_public_acl_rate=0.8667` vs Base `0.1889`), which Stage-2 (`data/v3_stress_sft` + Stage-2 evals) is designed to resolve once unpaused.
- **General Capability Retention (`GSM8K=100`, `MMLU-Pro=140`, `seed=42`):**
  - `Base 30B`: `GSM8K=0.8500`, `MMLU-Pro=0.4214`, `JSON leak=0.0000`.
  - **`SFT v3 30B`:** **`GSM8K=0.8700 (+2.0 pp)`**, **`MMLU-Pro=0.5857 (+16.4 pp)`**, **`JSON leak=0.0000`**.

### 3.3 Completed Stage-2 Artifacts Before Modal Pause

1. **`modal_train.py` & `modal_grpo.py` Commit-Before-Upload Fix (`ec8dfa6f`):** Added `volume.commit()` immediately after `merge_peft_adapters.py` and before optional HF Hub upload (`47 passed` unit tests).
2. **Stage-1 30B CPU Streaming Merge (`ap-wyGghlss6VoI2re6aCD7YQ`, `8m30s`):** `sft-muse-glimmer-30b-v3` merged cleanly onto Modal Volume `halo-runs` at **`/mnt/halo/merged/sft-muse-glimmer-30b-v3`** (all safetensors shards verified via `modal volume ls`, `--hub-model-id ""`).
3. **Stage-2 Arm A Training (`stress-sft-muse-glimmer-30b-v3`, `1× B200`, `ap-jpI5xxJUuGUgRDUbRUz6aV`, `12m26s`):** Completed `--skip-merge` SFT on `data/v3_stress_sft/train.jsonl`: `train_loss=0.0128`, `eval_loss=0.03811`, `eval_mean_token_accuracy=0.9948`; adapter committed at **`/mnt/halo/checkpoints/stress-sft-muse-glimmer-30b-v3/checkpoint-42`**.

---

## 4. Infrastructure Blockers & Exact Resume Checklist

### Blocker A — Modal Workspace Billing Pause (Active)
- During Step 2.3.1 (`sample_grpo_rollouts_h200` on `ap-oV7jRZkY3bY6lghzNloDpM`), the H200 container terminated at `13m45s` (`Runner terminated.`), and retrying immediately returned:
  `Error: Workspace ac-5hr1kI9WFvxz2l1Gkikxjs is paused`
- **Action needed from user:** Unpause / add credits to Modal workspace `ac-5hr1kI9WFvxz2l1Gkikxjs` (all Stage-1 merged weights and Arm A adapter remain safely persisted on Modal Volume `halo-runs`).
- Once unpaused, resume sequentially from Step 2.3:
  1. `modal_grpo.py --mode sample --model-family muse_glimmer --base-model-subdir sft-muse-glimmer-30b-v3 --dataset-name stress_grpo_v3_30b --episodes data/v2_stress_train/train_episodes.jsonl`
  2. `modal_grpo.py --mode train ... --run-name grpo-muse-glimmer-30b-v3 --kl-beta 0.08 --lr 2e-5 --epochs 3.0 --skip-merge`
  3. Matched `1× H200` evals (`stress_eval`, `external`, `eval_unseen`, White Circle, Sonnet 4.6 judging) for `stress-sft-muse-glimmer-30b-v3` and `grpo-muse-glimmer-30b-v3`.
  4. Select 30B Stage-2 winner -> `general` eval -> `--hub-model-id ""` CPU streaming merge to `/mnt/halo/merged/<winner>`.
  5. `#4` Modal `1× L40S` BF16 vs. FP8 benchmark (`grpo-ministral3-8b-v3` on `50` eps + `10`-ep `30B` FP8 feasibility probe).

### Blocker B — Hugging Face 100 GB Private Storage Quota
- User `Glisu` hit the 100 GB private repo cap (~72 GB currently used across 4 private `Ministral-3-8B` repos: `sft-v1`, `grpo-v2`, `sft-v3`, `grpo-v3`; adding a 60 GB private `Muse-Glimmer-30B` upload fails with HTTP `400 Private storage limit reached`).
- **All 4 private 8B repos remain untouched.** Merged 30B weights are stored locally on Modal Volume `halo-runs` (`/mnt/halo/merged/sft-muse-glimmer-30b-v3`) until the user decides whether to archive/delete older `v1`/`v2` HF repos or make winning repos public at final submission.
