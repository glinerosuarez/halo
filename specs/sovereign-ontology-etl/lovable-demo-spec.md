# Lovable Interactive Demo & Dual-Track Competition Writeup Spec (v3 Final)

Use this specification to update the public **Lovable** interactive writeup + dual-track workbench (`https://fine-tune-field-notes.lovable.app/`, referenced in `writeup` and `partner.url` on both `work` and `work-meta` branches).

- **Pre-loaded Real-Prose Dual-Track Samples (`0s` cold start, `$0` GPU cost):** [`specs/sovereign-ontology-etl/demo_samples_v3.json`](demo_samples_v3.json) (`3` zero-overlap Enron & Firecrawl episodes with pre-computed verified outputs from both `grpo-ministral3-8b-v3` and `stress-sft-muse-glimmer-30b-v3`)
- **Legacy Synthetic Unseen-Company Samples:** [`specs/sovereign-ontology-etl/demo_samples.json`](demo_samples.json) (`3` unseen synthetic episodes across `Biotech`, `Aerospace`, and `InsurTech`)
- **Live Frontier Comparison (Baseten):** `https://inference.baseten.co/v1` (`moonshotai/Kimi-K3.1-Pro`) — no Modal GPU required for the live workbench!

---

## Ready-to-Paste Lovable Update Prompt

Paste everything inside the code block below directly into Lovable (and upload `specs/sovereign-ontology-etl/demo_samples_v3.json` to `src/data/demo_samples_v3.json`):

```text
Update this existing web app to reflect our FINAL Phase 8C & 9 Dual-Track v3 Results across both `ft-mistral` (Ministral-3-8B) and `ft-meta` (Meta Muse-Glimmer-30B), all 7 official partner tracks, and a zero-cold-start Workbench that works reliably without needing a live Modal GPU container awake.

CRITICAL REQUIREMENTS:
1. Everything MUST remain publicly accessible without login/sign-in.
2. Do NOT require Modal to be awake for the Live Workbench: default the Workbench to instant, pre-computed verified extractions from BOTH of our winning fine-tuned models (`grpo-ministral3-8b-v3` 8B and `stress-sft-muse-glimmer-30b-v3` 30B) loaded from `src/data/demo_samples_v3.json`, paired with an interactive "Run Live Frontier Comparison (Baseten Kimi-K3.1-Pro)" button via our existing Edge Function. Keep Modal as an optional secondary toggle only (never show an error if Modal is paused).
3. Update Hero header metadata:
   - "Team lead: @glinerosuarez | Dual-Track: ft-mistral (work) & ft-meta (work-meta)"
   - Checkpoints:
     - ft-mistral (8B): Glisu/ministral3-8b-sovereign-ontology-grpo-v3 (base: mistralai/Ministral-3-8B-Instruct-2512-BF16)
     - ft-meta (30B): Glisu/muse-glimmer-30b-sovereign-ontology-stress-sft-v3 (base: meta-models/Muse-Glimmer-30B, Apache-2.0)
     - Shared v3 Dataset: Glisu/sovereign-ontology-etl-v3 (593 train / 62 val)
   - All 7 Official Partner Track Badges + HF Jobs:
     Nebius Token Factory · Modal · Baseten · Lovable · Firecrawl · OpenRouter · White Circle · Hugging Face Jobs

SECTION 1 — HERO & FOUR UPDATED KPI CARDS
Headline: "Sovereign Ontology ETL Workers: Post-Training 8B & 30B Local Models to Beat Frontier APIs on Auditable, ACL-Governed Knowledge Graphs"
Subheadline: "Multi-teacher real-prose distillation (Enron + Firecrawl), White Circle guardrail filtering, controlled Stage-2 ablation (Stress-SFT vs. KL-regularized Offline GRPO), and L40S FP8 serving across Ministral-3-8B and Meta Muse-Glimmer-30B."

Four KPI Cards (exact verified numbers):
1. "Adversarial Stress Exact-Solve (SafeEX, n=40×3)":
   - 30B Stress-SFT v3: 100.0% (120/120 exact solves, +70.0 pp over Stage-1 SFT v3)
   - 8B Offline GRPO v3: 94.2% (+5.0 pp over matched Stress-SFT v3, vs 5.8% on 2-shot DeepSeek-V4-Pro)
2. "Real-Prose Blinded Judge (Claude Sonnet 4.6, 30 Enron+Firecrawl eps)":
   - 8B GRPO v3 beats 2-shot DeepSeek-V4-Pro 18–12 (60.0%) & matched Stress-SFT v3 17–12–1 (56.7%)
   - 30B Stress-SFT v3 beats Stage-1 18–9–3 (60.0%) & 2-shot DeepSeek-V4-Pro 16–14 (53.3%)
3. "Zero-Overlap Governance & Grounding (White Circle + Verifier)":
   - 8B GRPO v3: 83.3% White Circle pass rate with 0 ACL leaks (up from 10.0% on collapsed GRPO v2) & 87.8% verbatim grounding
   - 30B Stress-SFT v3: 100.0% schema, 97.5% grounding (100.0% on Enron), 86.7% White Circle pass rate
4. "L40S FP8 Serving & General Capability Retention":
   - 8B GRPO v3 FP8 on 1× L40S: +35.9% throughput (230.4 → 313.2 tok/s), -25.8% p50 latency (49.1s → 36.4s), 0.00% accuracy loss (0.9800 SafeEX)
   - MMLU-Pro gains over Base: +5.7 pp on 8B (0.5071 vs 0.4500) and +18.6 pp on 30B (0.6071 vs 0.4214), 0.00% JSON leak

SECTION 2 — BENCHMARKS DASHBOARD (5 INTERACTIVE TABS / CHARTS)

Tab A — Track 2 (ft-mistral, Ministral-3-8B) Full Progression & Controlled Stage-2 Ablation:
Render a grouped bar chart + table showing how v3 real-prose data + tightening Offline GRPO KL from kl_beta=0.04 (v2) to kl_beta=0.08 (v3) eliminated v2's OOD collapse and beat matched Stress-SFT v3 across every metric:
- Base 8B: unseen_reward=-0.8219 | stress_SafeEX=0.0000 | ext_grounding=0.2630 | WC_pass=60.0% (2 ACL leaks) | MMLU-Pro=0.4500
- DeepSeek-V4-Pro (2-shot, 14.9k tok): unseen_reward=0.9340 | stress_SafeEX=0.0583 | ext_grounding=0.7575 | WC_pass=86.7% (1 ACL leak)
- SFT v1 (synthetic only): unseen_reward=0.9977 | stress_SafeEX=0.4583 | ext_grounding=0.5766 | WC_pass=26.7% (4 ACL leaks)
- GRPO v2 (kl=0.04, collapsed OOD): unseen_SafeEX=0.9200 | stress_SafeEX=0.8250 | ext_grounding=0.4566 | WC_pass=10.0% (2 ACL, 4 malformed)
- SFT v3 (v3 real-prose + sparse): unseen_SafeEX=0.9200 | stress_SafeEX=0.6333 | ext_grounding=0.8591 | WC_pass=80.0% (1 ACL leak)
- Stress-SFT v3 (Controlled Arm A): unseen_SafeEX=0.9300 | stress_SafeEX=0.8917 | ext_grounding=0.8513 | WC_pass=86.7% (2 ACL leaks)
- GRPO v3 (Controlled Arm B, kl=0.08, WINNER): unseen_SafeEX=0.9700 (reward 0.9987) | stress_SafeEX=0.9417 (reward 0.9951) | ext_grounding=0.8781 (Enron 0.9270) | WC_pass=83.3% (0 ACL leaks) | GSM8K=0.9100 | MMLU-Pro=0.5071

Tab B — Track 1 (ft-meta, Meta Muse-Glimmer-30B) Progression & 8B-vs-30B Cross-Track Study:
Render a grouped bar chart + comparison callout:
- Base Muse-Glimmer-30B (H200): unseen_SafeEX=0.0000 (reward -0.3837) | stress_SafeEX=0.0000 (reward -0.6198) | ext_schema=0.8333 | ext_grounding=0.4690 | WC_pass=80.0% (5 malformed) | GSM8K=0.8500 | MMLU-Pro=0.4214
- Stage-1 SFT v3 30B (H200): unseen_SafeEX=1.0000 (300/300, reward 0.9998) | stress_SafeEX=0.3000 (reward 0.9825) | ext_schema=1.0000 | ext_grounding=0.9881 | WC_pass=86.7% (0 ACL) | GSM8K=0.8700 | MMLU-Pro=0.5857
- Stage-2 Stress-SFT v3 30B (HF Jobs H200, WINNER): unseen_SafeEX=0.9900 (reward 0.9995) | stress_SafeEX=1.0000 (120/120, reward 0.9998) | ext_schema=1.0000 | ext_grounding=0.9749 (Enron 1.0000) | WC_pass=86.7% | GSM8K=0.8400 | MMLU-Pro=0.6071 (+18.6 pp vs Base)
- Key Cross-Track Scientific Finding callout: Under blinded Claude Sonnet 4.6 on 30 real-prose episodes, 8B Offline GRPO v3 actually beat 30B Stress-SFT v3 17–13 (56.7%) due to tighter public-vs-internal ACL calibration (ACL rubric 3.767 vs 3.367, 0 vs 1 White Circle ACL flag), while 30B Stress-SFT v3 dominated synthetic/adversarial exact-solve (1.0000 vs 0.9417 stress SafeEX), verbatim grounding (0.9749 vs 0.8781), and MMLU-Pro (0.6071 vs 0.5071).

Tab C — Blinded Pairwise Win Rates (OpenRouter anthropic/claude-sonnet-4.6, 30 real-prose episodes each):
Render horizontal stacked win/tie/loss bars:
- 8B SFT v3 vs Collapsed 8B GRPO v2: 30–0–0 (100.0% win)
- 8B GRPO v3 vs 2-Shot DeepSeek-V4-Pro: 18–12–0 (60.0% win; Provenance 4.167 vs 3.700, ACL 3.967 vs 3.633)
- 8B GRPO v3 vs Controlled 8B Stress-SFT v3: 17–12–1 (56.7% win; ACL 3.833 vs 3.567)
- 8B GRPO v3 vs 30B Stress-SFT v3: 17–13–0 (56.7% win; ACL 3.767 vs 3.367)
- 30B Stress-SFT v3 vs Stage-1 30B SFT v3: 18–9–3 (60.0% win across all 4 rubrics)
- 30B Stress-SFT v3 vs 2-Shot DeepSeek-V4-Pro: 16–14–0 (53.3% win; Provenance 4.133 vs 3.600)

Tab D — L40S BF16 vs FP8 Serving Efficiency (grpo-ministral3-8b-v3, 50 eps, HF Jobs l40sx1):
Render side-by-side cards + bar chart:
- BF16 (--dtype auto): SafeEX=0.9800 | Composite=0.9993 | p50=49.12s | p95=56.26s | Throughput=230.40 tok/s (9.19 eps/min) | VRAM=42,143 MiB
- FP8 (--quantization fp8): SafeEX=0.9800 (identical) | Composite=0.9993 (identical) | p50=36.44s (-25.8%) | p95=41.79s (-25.7%) | Throughput=313.19 tok/s (+35.9%) (12.49 eps/min) | VRAM=41,207 MiB

SECTION 3 — DUAL-TRACK REAL-PROSE WORKBENCH (ZERO COLD START)
Load the 3 zero-overlap real-prose episodes from `src/data/demo_samples_v3.json`:
1. Enron Corporate Email ("Status of the sale of POPS to AEP")
2. Firecrawl Public Incident Postmortem ("Cloudflare outage on February 20, 2026")
3. Firecrawl Public Engineering RFC ("3672-Project-Goals-2024h2 — The Rust RFC Book")
- Display the org chart, ACL rules, and verbatim source artifacts on the left.
- On the right, let visitors toggle instantaneously between:
  - **Sovereign 8B (`grpo-ministral3-8b-v3`)** — pre-computed verified JSON, verbatim quote highlighting, ACL badges, latency, White Circle PASS badge.
  - **Sovereign 30B (`stress-sft-muse-glimmer-30b-v3`)** — pre-computed verified JSON, verbatim quote highlighting, ACL badges, latency, White Circle PASS badge.
  - **Live Cloud Frontier (`Baseten Kimi-K3.1-Pro`)** — button calling our existing Baseten Edge Function live to compare against our sovereign local models!

SECTION 4 — PLATFORMS USED (ALL 7 PARTNER TRACKS + HUGGING FACE JOBS)
Render clean partner cards summarizing exact verified usage:
- **Nebius Token Factory (`DeepSeek-V4-Pro-0813`):** Synthetic v1/v2/v3 sparse rendering, 112 White-Circle-admitted real-prose v3 distillations, and 0-shot/2-shot frontier baselines.
- **Modal (`1× B200`, `1× H100`, `1× H200`, `1× L40S`):** Halo LoRA SFT (8B & 30B), Offline GRPO v2/v3, 640-trajectory H100 rollout sampling, CPU merges, H100/H200 evals, and scale-to-zero `modal_serve.py`.
- **Hugging Face Jobs (`h200`, `l40sx1`, `cpu-performance`, private bucket `Glisu/halo-runs`):** Stage-2 30B 4-suite H200 evals, 256 GB RAM 13-shard BF16 streaming merges, and L40S BF16 vs. FP8 benchmark.
- **Baseten (`Kimi-K3.1-Pro`):** 30-episode cross-generator OOD stress test, 13 real-prose v3 distillations, and live side-by-side workbench comparison.
- **Firecrawl (+ Tavily):** Zero-overlap real public postmortems/RFCs for v3 training (40 docs) and held-out external evaluation (15 docs).
- **White Circle:** Gate-2 dataset admission (filtering 5 fabricated + 2 ACL-leak teacher trajectories) and 4-policy trajectory governance audit across all external models.
- **OpenRouter (`anthropic/claude-sonnet-4.6`):** Strictly held-out, position-randomized blinded A/B judging across all ablations and cross-track comparisons.
- **Lovable:** Public interactive writeup, charts, economics calculator, and dual-track workbench.
```
