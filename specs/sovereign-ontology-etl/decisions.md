# Sovereign Ontology ETL Worker — Approved Architectural Decisions

**Date:** 2026-12-02  
**Participant / Team Lead:** `@glinerosuarez`  
**Competition:** White Circle Halo Competition (`competition` branch, `base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`)

## Recorded Decisions (User-Approved via `/grill-me`)

1. **Core Project Scope (`Option 1: Sovereign Ontology ETL Worker`)**
   - Fine-tune a locally deployable open model to convert noisy internal enterprise communications (Slack threads, emails, meeting notes, org chart, and ACL rules) into a strict, temporally resolved, provenance-grounded, ACL-tagged Knowledge Graph (`entities`, `facts`, `temporal_status`, verbatim `evidence_quote` + `source_id`, and `acl_scope`).
   - Built with a brief pre-JSON reasoning trace (`reasoning` field) to improve multi-hop temporal and governance accuracy.

2. **Team & Timeline**
   - **Mode:** Solo.
   - **Target Freeze:** **Dec 8, 2026** (to protect study time ahead of the participant's Dec 10 final exam).
   - **Hard Competition Cutoff:** **Dec 10, 2026 — 5:59 PM EST (11:59 PM CET / 10:59 PM UTC)**.

3. **Primary Competition Track & Base Model**
   - **Track:** `ft-mistral`
   - **Base Model:** `mistralai/Ministral-3-8B-Instruct-2512` (Apache 2.0, 8.4B dense LM + 0.4B vision encoder, 256K context window, single-GPU enterprise deployment profile).

4. **Compute & Training Platforms**
   - **Primary GPU Runners:** Hugging Face Jobs ($150 secured) and Modal ($200 pending workspace grant).
   - **Optional Backup:** NVIDIA Brev ($100, launches Dec 3, 2026).

5. **Synthetic Data Rendering Provider**
   - **Provider:** Nebius Token Factory ($150 secured).
   - **Governance Rule:** No silent fallback to another LLM provider or model without explicit user approval. The specific Nebius model ID must be confirmed with the user before Phase 2 generation begins.

6. **Training Strategy & Dataset Scale**
   - **Staged Pipeline:** LoRA SFT → GRPO in Halo.
   - **Scale:** ~1,500–2,000 multi-industry training episodes + 15% general-capability replay mix (to protect against general capability regression) + 200 completely unseen-company evaluation episodes (disjoint industries, companies, people, and projects).
   - **Exam-Safe Milestones:**
     - **Dec 5–6:** Verified LoRA SFT checkpoint + vLLM inference benchmarks.
     - **Dec 6–7:** GRPO in Halo optimizing the deterministic verifier (heavy penalty on critical ACL leaks and hallucinated provenance).

7. **Partner Best-Use Tracks & Public Writeup Host (4-Partner Stack)**
   - **Partner Tracks:** `nebius`, `modal`, `baseten`, `lovable`.
   - **Writeup Host:** Lovable (interactive public writeup + Local-vs-Cloud GPU TCO calculator + live knowledge graph viewer).
   - **Compliance Reminder:** Every listed partner must appear in all three places: `partner_tracks`, section 6 (`partner`) of `competition/submission.yaml`, and the `## Platforms used` section of the public writeup.

## Dataset decisions — 2026-12-05

- Routine workplace material belongs in the model's input even when it produces no ontology fact. Examples include service anniversaries, social events, facility notices, and unrelated documentation digests.
- One canonical fact may cite several independent artifacts. The output retains a primary citation and lists other source-and-quote pairs in `supporting_evidence`; repeated messages do not create duplicate facts.
- Dataset quality is a gate before large-scale rendering or training. Pilot episodes should be inspected for realistic variety, correct fact boundaries, evidence integrity, and split leakage.
- Freeform Nebius outputs are draft review packets, not training episodes. Exact-quote and claim audits identify issues, but human review decides whether extra material is background context, a new labeled fact, or an error to remove.
- The current blueprint still repeats one launch/budget/HR storyline across episodes. Before scaling, vary the company situation, event sequence, artifact mix, graph shape, and fact density, then inspect held-out episodes for repeated patterns.
- The next pilot samples growth surge, revenue pressure, supplier failure, and CI migration scenarios, with optional risk facts, budget revisions, and repeat evidence through Jira, calls, or Confluence. Nebius reviews each artifact separately. It removes a flagged sentence only if it contains no labeled quote; otherwise the draft is quarantined. Two clean review passes produce an **auto-clean candidate**, never an automatically training-ready row.
- Company context now includes a business description, products, primary buyers, employee and customer counts, customer unit, ownership, Fortune 500 status, headquarters, founding year, and current operating situation. The listed employees are a sampled episode cast. The profile is supplied to both the artifact renderer and extractor as context, while the ontology labels remain focused on communication-derived project, client, system, people, and decision facts.
- Artifact lengths now have loose, medium-specific targets. Meeting notes and calls carry multiple independently cited facts and an allowed agenda brief; short long-form drafts get a targeted expansion attempt. Length and exact-quote issues remain visible in each draft packet, and problematic pilot outputs stay quarantined.

## Scaling & deadline update — 2026-12-06

- **Competition deadline extended:** White Circle extended the final submission cutoff to **Dec 13, 2026**.
- **Renderer locked:** `deepseek-ai/DeepSeek-V4-Pro-0813` on Nebius Token Factory is locked as the v1 corpus renderer after the v16 3-model comparison and v17 human adjudication (`0 / 41` material unsupported claims across 3 matched episodes; see `dataset-adjudication-v17.md`), with a 1-line prompt guard against unassigned cross-artifact fact repeats.
- **Initial v1 dataset scale:** Render **400 `train` + 50 `val` + 100 `eval_unseen`** (`550` episodes total) gated by deterministic exact-quote, length-floor, and `verify_episode == 1.0` checks, to unblock baseline evaluation and Halo LoRA SFT before optional scaling.

## Serving & demo decisions — 2026-12-06

- **Live SFT v1 Serving (Modal `@modal.web_server` on `L40S`):** Serve `/mnt/halo/merged/sft-ministral3-8b-v1` directly from Modal Volume `halo-runs` via Halo's `vllm-0.32.0-1.3.0` image (`min_containers=0`, `scaledown_window=300`, `--max-model-len 12288 --enable-prefix-caching --gpu-memory-utilization 0.90`), authenticated via `modal-serve-secret` (`VLLM_API_KEY`). Custom Baseten Truss deployment was dropped because Baseten competition credits apply to Model APIs & Sandboxes rather than custom model deployments.
- **Private HF access:** Keep `Glisu/ministral3-8b-sovereign-ontology-sft-v1` and `Glisu/sovereign-ontology-etl-v1` private on Hugging Face until final competition submission.
- **Baseten Model APIs (`https://inference.baseten.co/v1`, `moonshotai/Kimi-K3.1-Pro`):** Used for (1) a 30-episode cross-generator out-of-distribution (OOD) stress test & frontier baseline (neutralizing single-renderer-family concerns) and (2) live side-by-side comparison ("Sovereign 8B SFT on Modal" vs. "Cloud Frontier Kimi-K3.1-Pro on Baseten") inside the Lovable workbench.
- **Lovable demo security & architecture:** Host the public interactive writeup and live dual-provider ETL workbench on Lovable (accessible without sign-in). Route browser extraction requests through a Lovable Cloud Edge Function (`extract-ontology`) using Lovable Cloud Secrets (`MODAL_MODEL_URL`, `MODAL_SERVE_API_KEY`, `BASETEN_API_KEY`) so no API keys reach the browser.

## Phase 7+ Expansion Decisions — 2026-12-07

- **Execution order (#2 -> #1 -> #4):** Run **#2** (Zero-Overlap External Real-Prose Transfer Eval, eval-first on `30` episodes to diagnose any real-prose failure modes before deciding on a v3 dataset upgrade) first, followed by **#1** (Controlled Stage-2 Ablation: matched `Stress-SFT` vs. `Halo Offline GRPO`), and **#4** (Modal `L40S` FP8 vs. BF16 serving benchmark).
- **Zero-overlap external prose sources (`30` episodes):** Combine `15` real human **Enron** corporate email threads (`Yale-LILY/aeslc` on HF) with `15` real public engineering/governance documents (incident postmortems, RFCs, PEPs, governance minutes) discovered via **Tavily Search** and scraped verbatim via **Firecrawl** (`zero` blueprint or LLM-renderer overlap).
- **Independent cross-family blinded judge:** Locked **`anthropic/claude-sonnet-4.6`** via **OpenRouter** (`temperature=0.0`, deterministic A/B position randomization) for blinded pairwise evaluation across `GRPO v2`, `SFT v1`, and `2-Shot DeepSeek-V4-Pro`.
- **Policy trajectory grading:** Use **White Circle** (`us.whitecircle.com`, Halo's `whitecircle` SDK + `create_whitecircle_policies.py` schema) to audit all generated trajectories on privacy leaks (`ACL Downgrade`), fabricated/rumor claims, malformed/refusal outputs, and unresolved temporal contradictions.
- **Official partner tracks expansion:** Approved expanding `competition/submission.yaml` `partner_tracks` from 4 to all **7 official tracks** (`nebius`, `modal`, `baseten`, `lovable`, `firecrawl`, `openrouter`, `white-circle`) once Phase 7 external transfer and White Circle grading are verified.

## Phase 8 v3 Real-Prose & Multi-Teacher Decisions — 2026-12-07

- **Option A Approved (`v3` Real-Prose + Negative-Prior Upgrade):** External evaluation (`results-v2-external-transfer.md`) revealed three real-prose failure modes (`template prior confabulation` of phantom PIP/M&A facts, relation-prefixed `evidence_quote` strings, and Stage-2 GRPO `DECISION:` repetition loops on dense Firecrawl markdown). Build `v3` training data before running the #1 Stage-2 ablation and #4 `L40S` FP8 benchmark.
- **ToS-Clean Open-Weight Multi-Teacher Mix:** Distill silver extractions on disjoint real-prose episodes using **Nebius `deepseek-ai/DeepSeek-V4-Pro-0813`** (`120` Enron `train` + `20` fresh Firecrawl docs) and **Baseten `moonshotai/Kimi-K3.1-Pro`** (`20` fresh Firecrawl docs), alongside `80` sparse negative-prior synthetic episodes (`sparse_gen.py`) rendered with `DeepSeek-V4-Pro-0813`. Admit real-prose training rows strictly via a two-stage gate: Gate 1 (`schema_valid == True`, `provenance_grounding_rate == 1.0`, `valid_source_id_rate == 1.0`) + Gate 2 (**White Circle** policy `flagged == False`).
- **Eval / Judge / ToS Isolation:** Keep OpenRouter `anthropic/claude-sonnet-4.6` 100% held-out as our blinded evaluator (zero judge data in training). Keep Meta Muse (`api.meta.ai`) completely excluded from training/distillation data per Meta Model API Terms of Service; reserve Meta Muse strictly as an optional extra frontier baseline / second judge on the `30` external evaluation episodes after `v3` training finishes.
- **Controlled Stage-2 Holdout:** Keep `stress_train` (`80` Graphiti + OrgAccess episodes) held out from Stage-1 `SFT v3` so Phase 8B runs an unconfounded **#1 Controlled Ablation (`Stress-SFT v3` vs. `Halo Offline GRPO v3`)** starting from the identical `sft-ministral3-8b-v3` checkpoint.

## Decision 9 (2026-12-07): Dual-Track `ft-meta` (`meta-models/Muse-Glimmer-30B`) + `ft-mistral` (`Ministral-3-8B`) on Shared `v3` Dataset

- **Strategic Rationale (Live Competition Activity):** Live Halo competition metrics (`https://whitecircle.com/halo/competition/activity` checked Dec 7) show `ft-meta` (`29` teams, `1,172` commits) is the least crowded post-training track vs. `ft-mistral` (`71` teams, `2,488` commits) and `ft-nemotron` (`32` teams). `ft-nemotron` (`Nemotron-3.5-Lightning-30B-A3B`) was deferred because Halo only validates `ep8` multi-GPU recipes (`nemotron-h.md#status`) while single-GPU FSDP2 is unvalidated and NVIDIA Brev credit issuance is paused.
- **Technical Feasibility (`Muse-Glimmer-30B`):** `meta-models/Muse-Glimmer-30B` (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) is a dense `muse_glimmer` composite under **Apache-2.0** (ungated), natively supported in `halo:blackwell-1.3.0` (`1× B200`, 89.8 GiB LoRA peak in `muse-glimmer.md`) and `halo:vllm-0.32.0-1.3.0` (`1× H200` with `--enable-lora` / `--reasoning-parser muse_glimmer`).
- **Multi-Track Authorization:** Halo Terms §2.3 & `README.md:209` explicitly allow entering multiple tracks via separate submission branches (`work` for `ft-mistral` and `work-meta` for `ft-meta`). Because `Glisu/sovereign-ontology-etl-v3` is model-agnostic, we build `v3` once and run Stage-1 `SFT v3` across both `ft-meta` (`Muse-Glimmer-30B`) and `ft-mistral` (`Ministral-3-8B`), providing an 8B-vs-30B cross-architecture study alongside both track entries.
- **ToS & Licensing Separation:** `meta-models/Muse-Glimmer-30B` open weights are Apache-2.0 and trained exclusively on open-weight teachers (`DeepSeek-V4-Pro` via Nebius + `Kimi-K3.1-Pro` via Baseten) and real Enron/Firecrawl `v3` prose — keeping `api.meta.ai` and OpenRouter `anthropic/claude-sonnet-4.6` strictly out of training.

## Decisions 10–12 (2026-12-11): Budget-Optimized Modal Finalization, HF Quota Cleanup, & Dual-Track Promotion

- **Decision 10 — Stay on Modal (~$3.50–$4.00 of Remaining $10 Budget):** Because all 60 GB merged weights and checkpoints already reside on Modal Volume `halo-runs` and migrating providers would require additional upload/setup overhead, skip 30B Offline GRPO training (`grpo-muse-glimmer-30b-v3`) and instead: (1) evaluate the already-trained Stage-2 Arm A (`stress-sft-muse-glimmer-30b-v3`, `checkpoint-42`) on `1× H200` (`stress_eval`, `external`, `eval_unseen`, plus White Circle + OpenRouter `anthropic/claude-sonnet-4.6` judging), (2) select the 30B winner (`stress-sft-v3` vs. Stage-1 `sft-v3`), run `general` retention if `stress-sft-v3` wins, and upload the winning merged 30B checkpoint to private HF Hub, and (3) run the `1× L40S` BF16 vs. FP8 serving benchmark on `grpo-ministral3-8b-v3` (`50` eps), preserving ~$6 of Modal credits for live scale-to-zero demo/judging traffic.
- **Decision 11 — Hugging Face Private Storage Cleanup:** Delete superseded private 8B repos `Glisu/ministral3-8b-sovereign-ontology-sft-v1` and `Glisu/ministral3-8b-sovereign-ontology-grpo-v2` (~36 GB freed) so the ~60 GB winning `Muse-Glimmer-30B` checkpoint uploads cleanly under Hugging Face's 100 GB private storage limit while keeping all active repos `private=True` until final submission.
- **Decision 12 — Promote `grpo-ministral3-8b-v3` & Dual-Track Submission Branches:** Promote `grpo-ministral3-8b-v3` into `ontology_etl/modal_serve.py` (`min_containers=0`, retaining legacy served-model aliases for zero-downtime Lovable workbench compatibility), expand `partner_tracks` to all 7 official partners (`nebius`, `modal`, `baseten`, `lovable`, `firecrawl`, `openrouter`, `white-circle`), update `competition/submission.yaml` + `competition/SUBMISSION.md` on `work` (`ft-mistral`), and create the dedicated `work-meta` (`ft-meta`) branch on private `origin` (`final_review: false` until final submission).
- **Decision 13 — Migrate Remaining Compute to Hugging Face Jobs (User Approved, 2026-12-11):** Modal paused workspace `ac-5hr1kI9WFvxz2l1Gkikxjs` over an unpaid $10 invoice (`Invoice 1`). Rather than paying Modal's invoice, migrate remaining compute (`sft-muse-glimmer-30b-v3` merge on `cpu-performance`, `stress-sft-muse-glimmer-30b-v3` evals on `h200`, winning 30B HF upload, and `grpo-ministral3-8b-v3` BF16 vs. FP8 benchmark on `l40sx1`) to **Hugging Face Jobs** using private HF Storage Bucket `Glisu/halo-runs`. Pull the two 731 MiB 30B PEFT adapters (`sft-muse-glimmer-30b-v3/checkpoint-249` and `stress-sft-muse-glimmer-30b-v3/checkpoint-42`) from Modal Volume `halo-runs` via read-only `modal volume get` ($0 compute cost). Keep `modal_serve.py` updated to `grpo-ministral3-8b-v3` in git without redeploying to the paused Modal workspace.
- **Decision 14 — Path B `v4` De-Templated, Real-Prose-Dominant Experiment (User Approved, 2026-12-12):** Quantitative audit of `v3` showed `400` fixed-template `v1` episodes still contributed `80.3%` of labeled facts (`3,989 / 4,965`) with rigid `2 OWNS / 2 TARGET_DATE / 1 BLOCKED_BY` and all-8-ACL-scope regularity (`400/400` vs `0/113` real prose). Build `Glisu/sovereign-ontology-etl-v4` (`150` downsampled `v1` + `80` `v3_sparse` + `80` randomized-schema/ACL synthetic + `~280–300` zero-overlap White-Circle-admitted Enron/Firecrawl real-prose episodes), train `Ministral-3-8B` Stage-1 `SFT v4` + Stage-2 `Offline GRPO v4` (`kl_beta=0.08`) on Hugging Face Jobs (`h200`), and promote `v4` onto `work` ONLY if it beats `grpo-ministral3-8b-v3` head-to-head on `external` (White Circle + blinded Claude Sonnet 4.6) while preserving `stress_eval` / `eval_unseen` / `general` quality.
