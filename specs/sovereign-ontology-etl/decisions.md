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
