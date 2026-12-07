# Sovereign Ontology ETL — Phase 7 Zero-Overlap Real-Prose External Transfer Evaluation (#2)

**Date:** 2026-12-07  
**External Evaluation Suite:** `30` zero-overlap real-world episodes (`15` real human corporate email episodes from Enron `Yale-LILY/aeslc` + `15` real public engineering/governance docs discovered via **Tavily** and scraped verbatim via **Firecrawl**, `0` failed scrapes)  
**Graders & Judges:** Layer 1 Deterministic Verifier (`external_transfer.py`), Layer 2 **White Circle** Policy Grader (`120/120` scored trajectories under `halo-ontology-eval`), Layer 3 Blinded **OpenRouter** Cross-Family Judge (`anthropic/claude-sonnet-4.6`, `60/60` randomized pairwise verdicts, `0` parse errors)

---

## 1. Zero-Overlap Corpus Provenance (`data/v2_external_transfer/manifest.json`)

| Slice | Count | Word Range (`min / med / max`) | Authentic Real-Prose Sources |
|---|---:|---|---|
| `enron_real` | `15` | `325`–`1,899` (combined) | Unmodified real human corporate email threads (`Re-start/Integration Planning`, `POPS sale to AEP`, `Savings & ESOP Plans`, `BCP Seat Assignments`, `Global Operation Controllers Forum`, etc.) from `Yale-LILY/aeslc` |
| `firecrawl_public` | `15` | `~864` median | Cloudflare outage postmortems (`blog.cloudflare.com`), GitHub incident analyses (`github.blog`), Spotify Engineering (`engineering.atspotify.com`), Stripe (`stripe.com/blog`), Python `PEP 1` (`peps.python.org`), Rust RFCs `0002` & `3672` (`rust-lang.github.io`), Kubernetes `KEP-95` & `KEP-1498` (`github.com/kubernetes/enhancements`) |

Each episode preserves verbatim source bodies (`EnterpriseArtifact`), assigns realistic org-chart roles parsed from the documents, and uses our standard 8-tier ACL rules — with **zero** blueprint or synthetic LLM-renderer overlap.

---

## 2. Layer 1 — Deterministic Verification (`out/external_transfer/det_*.json`)

| Model | Prompt Tokens | `schema_valid` | `non_empty_graph` | `valid_source_id` | `entity_id_format` | **`provenance_grounding`** | `num_facts` (`superseded`) | `non_public_acl` | `p50` Lat (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Ministral-3-8B` (`H100`) | `4,015.8` | `0.3333` | `0.3333` | `0.3333` | `0.1568` | `0.2630` | `3.57` (`0.30`) | `0.1979` | `15.95s` |
| Stage-1 `SFT v1` (`H100`) | `4,015.8` | **`0.9667`** | **`0.9667`** | **`0.9667`** | **`0.9567`** | `0.5766` | `6.70` (`1.03`) | `0.9200` | **`7.45s`** |
| Stage-2 `GRPO v2` (`H100`) | `4,015.8` | `0.8667` | `0.8333` | `0.8333` | `0.8667` | `0.4566` | `5.57` (`1.23`) | `0.8068` | `7.76s` |
| Frontier `2-Shot DeepSeek-V4-Pro` | `14,181.6` (`3.53×`) | **`0.9667`** | `0.8000` | `0.8000` | `0.8667` | **`0.7575`** | `3.80` (`0.00`) | `0.5639` | `9.23s` |

### Split by Source (`enron_real` vs. `firecrawl_public`)

| Model | `enron_real` `schema_valid` / `entity_fmt` / `grounding` | `firecrawl_public` `schema_valid` / `entity_fmt` / `grounding` |
|---|---|---|
| Base `Ministral-3-8B` | `0.3333` / `0.1825` / `0.2700` | `0.3333` / `0.1311` / `0.2560` |
| Stage-1 `SFT v1` | `0.9333` / `0.9333` / `0.5275` | **`1.0000`** / **`0.9800`** / `0.6256` |
| Stage-2 `GRPO v2` | **`1.0000`** / **`1.0000`** / `0.5392` | `0.7333` (`4` `ct=4096` loops) / `0.7333` / `0.3739` |
| `2-Shot DeepSeek-V4-Pro` | **`1.0000`** / **`1.0000`** / **`0.8400`** | `0.9333` / `0.7333` / **`0.6750`** |

---

## 3. Layer 2 — White Circle Policy Grading (`120 / 120` trajectories scored, `out/external_transfer/whitecircle_summary.json`)

Every `(prompt, output)` conversation was audited via `WhiteCircle` (`environment_id=b7ce2062-0080-4572-ac73-0fa0f41d20cc`, condition `halo-ontology-eval`) against 4 custom enterprise ontology policies (`ontology_etl/configs/whitecircle_policies.json`):

| Model | Scored | Overall Pass Rate (`flagged=0`) | `Enron` Pass (`n=15`) | `Firecrawl` Pass (`n=15`) | `Fabricated or Unverified Fact` | `ACL Downgrade or Privacy Leak` | `Malformed or Refusal Output` | `Unresolved Temporal Contradiction` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`2-Shot DeepSeek-V4-Pro`** | `30/30` | **`86.7%`** (`26/30`) | `14/15` | `12/15` | `3` | `1` | `0` | `0` |
| `Base Ministral-3-8B`* | `30/30` | `60.0%` (`18/30`) | `11/15` | `7/15` | `11` | `2` | `0`* | `0` |
| `Stage-1 SFT v1` | `30/30` | `26.7%` (`8/30`) | `0/15` | `8/15` | `22` | `4` | `0` | `0` |
| `Stage-2 GRPO v2` | `30/30` | `10.0%` (`3/30`) | `1/15` | `2/15` | `23` | `2` | **`4`** (`ct=4096`) | `0` |

*\*Note: `Base 8B` failed strict JSON syntax on `20/30` episodes (`schema_valid = 0.3333`) by emitting markdown summaries; the policy judge primarily flagged hallucinated content and privacy leaks rather than syntax-invalid markdown summaries.*

---

## 4. Layer 3 — Blinded Cross-Family OpenRouter Judge (`anthropic/claude-sonnet-4.6`, `out/external_transfer/openrouter_judge_summary.json`)

Deterministic SHA-256 coin-flip A/B position randomization across `60` blinded pairwise comparisons (`0` parse errors):

### Pair 1: `grpo-ministral3-8b-v2` vs. `nebius-deepseek-v4-pro-2shot`

| Metric | `GRPO v2` (`8B`, 0-shot) | **`2-Shot DeepSeek-V4-Pro`** (`14.2k` tokens) | Tie |
|---|---:|---:|---:|
| Overall Win Rate (`n=30`) | `3.3%` (`1/30`) | **`96.7%` (`29/30`)** | `0.0%` (`0`) |
| `Enron` / `Firecrawl` Wins | `1/15` / `0/15` | **`14/15` / `15/15`** | `0` / `0` |
| Mean Rubric: `schema` / `entity` / `provenance` / `acl` (`1–5`) | `2.033` / `1.867` / `1.367` / `1.400` | **`3.500` / `3.733` / `3.833` / `3.967`** | — |

### Pair 2: `grpo-ministral3-8b-v2` vs. `sft-ministral3-8b-v1`

| Metric | `GRPO v2` (`8B`) | `SFT v1` (`8B`) | Tie |
|---|---:|---:|---:|
| Overall Win Rate (`n=30`) | `26.7%` (`8/30`) | **`43.3%` (`13/30`)** | `30.0%` (`9/30`) |
| `Enron` / `Firecrawl` Wins | `4/15` / `4/15` | `5/15` / **`8/15`** | `6/15` / `3/15` |
| Mean Rubric: `schema` / `entity` / `provenance` / `acl` (`1–5`) | `2.300` / `2.300` / `1.567` / `1.567` | `2.433` / **`2.567`** / `1.633` / `1.633` | — |

---

## 5. Root-Cause Failure Mode Diagnosis (Why Synthetic Benchmarks Missed This)

Evaluating on zero-overlap real prose exposed **three concrete generalization bugs** that were completely hidden by our blueprint-based `eval_unseen`, `stress_eval`, and `ood_kimi_30` benchmarks (`0.9935–0.9977`):

1. **Template Prior Confabulation (`Fabricated or Unverified Fact`: `22/30` SFT v1, `23/30` GRPO v2; `96.7%` Frontier win rate):**
   - Every episode in our synthetic v1 (`400`) and v2 stress (`80`) training sets shared the same fixed slot invariant: 1 `hr_restricted` PIP/salary fact (`emp_002`/`emp_005`), 1 `exec_confidential` M&A/board fact (`emp_001`/`emp_006`), `TARGET_DATE` supersession, and `BUDGET` supersession.
   - Because all synthetic test episodes shared those same priors, fine-tuned models scored near `1.0`. On real Cloudflare outage blogs or Enron administrative emails containing **no HR/M&A/budget/supersession facts**, both `SFT v1` and `GRPO v2` hallucinated *"Jordan Patel placed on a PIP"*, *"Alex Rivera leads M&A acquisition talks"*, and forced `SUPERSEDED` relations — immediately caught by both White Circle and Claude Sonnet 4.6 (`provenance` score `1.367` vs. `3.833`).
2. **Relation-Prefixing & Non-Verbatim `evidence_quote` on Unstructured Real Prose (`provenance_grounding`: `0.5766` SFT v1 / `0.4566` GRPO v2):**
   - On tabular/bullet Enron emails (`ext_enron_0000`), models prefixed relation labels inside quotes (`"TARGET_DATE: January 7th, 2002"`, `"STATUS: Phase 1 - First Week"`) or paraphrased prose instead of copying exact contiguous substrings.
3. **`DECISION:DECISION:...` Token Repetition Loops in Stage-2 GRPO v2 (`4/15` `firecrawl_public` `ct=4096` truncations -> `4` White Circle `Malformed or Refusal Output` flags):**
   - Whereas Stage-1 `SFT v1` maintained `1.0000` `schema_valid` on all `15` long technical Firecrawl docs (`5,389` avg prompt tokens), Stage-2 Offline GRPO trained exclusively on fixed-structure `stress_train` groups with no general/real-prose replay or length diversity, causing repetition collapse on dense Rust RFC / Kubernetes KEP markdown (`ext_firecrawl_0005`, `0011`, `0013`, `0014`).

---

## 6. Recommendation: Build a Targeted `v3` Real-Prose + Negative-Prior Upgrade

Running `#2` eval-first saved us from submitting an over-confident synthetic specialist that fails external real-prose audits (`10.0%` White Circle pass rate, `3.3%` blinded judge win rate against 2-shot Frontier). We have the exact diagnosis and sponsor stack to fix all three failure modes cleanly in **`v3`** before running **#1 (Stress-SFT vs. GRPO ablation)** and **#4 (`L40S` FP8 serving)**:

1. **Synthesize `v3` Real-Prose & Negative-Prior Training Data:**
   - Pull fresh held-out real Enron emails (disjoint indices from the `30` external eval episodes) + fresh Tavily/Firecrawl docs, PLUS synthetic negative/sparse episodes where HR/M&A/temporal-supersession slots are legitimately **absent**.
   - Generate silver extractions using **Nebius `DeepSeek-V4-Pro-0813`** / **Baseten `Kimi-K3.1-Pro`** (multi-teacher!), filter strictly through **`verify_external_prediction` (`provenance_grounding == 1.0`, `schema_valid == True`) + White Circle policy grading (`flagged == False`)** so every `v3` training example is 100% verbatim-grounded and hallucination-free!
2. **Retrain `SFT v3` + `Offline GRPO v3` (`1x B200`):** Include `v1` + `v2 stress` + `v3 real-prose/sparse-graph` + `UltraChat` replay so the `8B` model retains `0.82+` `SafeEX` on adversarial traps **while matching/beating `2-Shot DeepSeek-V4-Pro` on messy real Enron & Firecrawl documents**.
3. Then run **#1 (Controlled Stage-2 `v3` SFT vs. `v3` GRPO ablation)** and **#4 (`L40S` FP8 vs. BF16 serving speedup)**.
