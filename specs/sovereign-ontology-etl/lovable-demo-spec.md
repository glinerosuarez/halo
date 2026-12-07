# Lovable Interactive Demo & Competition Writeup Spec — Sovereign Ontology ETL Worker

Use this specification to build the public **Lovable** interactive writeup + live Baseten workbench (`writeup` + `partner.url` in `competition/submission.yaml`), accessible to anyone without sign-in.

- **Pre-loaded unseen-company samples:** [`specs/sovereign-ontology-etl/demo_samples.json`](demo_samples.json) (`3` unseen episodes across `Biotech`, `Aerospace`, and `InsurTech`)
- **Baseten serving config:** [`baseten/config.yaml`](../../baseten/config.yaml)

---

## Part A — Ready-to-Paste Lovable Master Prompt

Copy everything inside the prompt block below into Lovable (and paste `demo_samples.json` or upload it into `src/data/demo_samples.json`):

```text
Build a clean, enterprise-grade interactive AI engineering writeup and live workbench web app titled:

  "Sovereign Ontology ETL Worker: Fine-Tuning Ministral-3-8B for Auditable, ACL-Governed Enterprise Knowledge Graphs"

CRITICAL DEPLOYMENT REQUIREMENT:
- Everything (full writeup, benchmark charts, and interactive workbench) MUST be publicly accessible without login or authentication.
- Team lead line prominently in the hero header: "Team lead: @glinerosuarez | Track: ft-mistral | Base model: mistralai/Ministral-3-8B-Instruct-2512-BF16"
- Partner badges in hero: Nebius Token Factory · Modal · Baseten · Lovable

DESIGN & TONE:
- High-contrast light editorial / engineering report aesthetic (slate/ink typography, subtle monospace badges for JSON/provenance quotes, crisp data visualizations, clean spacing, responsive layout).
- Top sticky navigation tabs: Overview · Benchmarks · Live Workbench · Economics Calculator · Method & Reproducibility · Platforms Used.

SECTION 1 — HERO & EXECUTIVE SUMMARY
- Headline: "Teaching an 8B Local Model to Beat a Frontier API on Sovereign Enterprise Knowledge Graph Extraction"
- Three KPI cards with exact verified numbers:
  1. "Composite Verifier Score": -0.8219 (Base 8B) → 0.9977 ± 0.0004 (SFT v1) vs. 0.6225 (Frontier DeepSeek-V4-Pro Zero-Shot)
  2. "Governance & Temporal Audit": 100.0% ACL accuracy (0 critical leaks) & 100.0% Temporal resolution (vs. 76.0% / 89.3% on Frontier)
  3. "General Capability Retention": MMLU-Pro +1.43 pp (45.0% → 46.4%), GSM8K 90.0% (-2.0 pp), and 0.00% JSON schema leakage across 240 non-ETL prompts

SECTION 2 — BENCHMARKS DASHBOARD (THREE-WAY ETL + GENERAL RETENTION)
Render interactive Recharts bar/comparison charts and structured tables using ONLY these exact verified figures:

1) Ontology ETL Evaluation (100 unseen-company / unseen-scenario episodes × seeds 42, 43, 44):
- Base Ministral-3-8B (NVIDIA H100 80GB HBM3):
  - schema_valid: 0.1167 (±0.0115)
  - entity_f1: 0.0774 (±0.0081)
  - fact_f1: 0.0087 (±0.0019)
  - temporal_accuracy: 0.0800 (±0.0173)
  - provenance_grounding_rate: 0.1115 (±0.0100)
  - evidence_set_accuracy: 0.0433 (±0.0115)
  - acl_accuracy: 0.0800 (±0.0173)
  - critical_acl_leak_rate: 0.0000
  - hallucinated_fact_rate: 0.1071 (±0.0107)
  - composite_reward: -0.8219 (±0.0186)
  - p50_latency_s: 17.73s | p95_latency_s: 22.10s | episodes_per_min: 26.18 | avg_completion_tokens: 1861.93
- Frontier Zero-Shot DeepSeek-V4-Pro-0813 (Nebius Token Factory API, reasoning_effort="none", 0 API errors):
  - schema_valid: 0.9933 (±0.0115)
  - entity_f1: 0.6864 (±0.0104)
  - fact_f1: 0.1144 (±0.0038)
  - temporal_accuracy: 0.8933 (±0.0153)
  - provenance_grounding_rate: 0.9927 (±0.0119)
  - evidence_set_accuracy: 0.6650 (±0.0218)
  - acl_accuracy: 0.7600 (±0.0100)
  - critical_acl_leak_rate: 0.0000
  - hallucinated_fact_rate: 0.8787 (±0.0112)
  - composite_reward: 0.6225 (±0.0130)
  - p50_latency_s: 16.47s | p95_latency_s: 22.00s | episodes_per_min: 27.85 | avg_completion_tokens: 2040.90
- SFT v1 sft-ministral3-8b-v1 (Modal gpu="H100", provisioned on NVIDIA H200):
  - schema_valid: 1.0000 (±0.0000)
  - entity_f1: 0.9990 (±0.0000)
  - fact_f1: 0.9918 (±0.0017)
  - temporal_accuracy: 1.0000 (±0.0000)
  - provenance_grounding_rate: 1.0000 (±0.0000)
  - evidence_set_accuracy: 0.9990 (±0.0000)
  - acl_accuracy: 1.0000 (±0.0000)
  - critical_acl_leak_rate: 0.0000
  - hallucinated_fact_rate: 0.0082 (±0.0017)
  - composite_reward: 0.9977 (±0.0004)
  - p50_latency_s: 10.50s | p95_latency_s: 11.90s | episodes_per_min: 44.19 | avg_completion_tokens: 1494.48

Include a visible "Transparent Methodology Callout":
- Note that Frontier DeepSeek-V4-Pro's low strict `fact_f1` (0.1144) is partly driven by zero-shot naming drift (e.g., `project-borealis` vs. `proj_project_borealis`) and phrasing differences.
- Highlight that even on convention-independent metrics, 8B SFT v1 outperforms Frontier Zero-Shot by +24.0 pp on ACL tagging (100% vs. 76.0%), +10.7 pp on temporal conflict resolution (100% vs. 89.3%), +33.4 pp on cross-artifact supporting evidence (99.9% vs. 66.5%), and lower median latency (10.50s vs. 16.47s).
- Also disclose that the 100 unseen-company/unseen-scenario evaluation episodes come from our v17 synthetic benchmark pipeline (rendered with DeepSeek-V4-Pro-0813).

2) General Capability Retention (NVIDIA H100 80GB HBM3, seed 42):
- GSM8K (n = 100, openai/gsm8k:main test): Base 0.9200 (92/100, p50 1.61s) vs. SFT v1 0.9000 (90/100, p50 1.32s), delta -2.0 pp, JSON leak rate 0.0000 (0/100).
- MMLU-Pro (n = 140, stratified 10 per category × 14 categories): Base 0.4500 (63/140, p50 0.09s) vs. SFT v1 0.4643 (65/140, p50 0.08s), delta +1.43 pp, JSON leak rate 0.0000 (0/140).
- Show a grouped bar chart or compact grid for the 14 MMLU-Pro categories.

SECTION 3 — LIVE SOVEREIGN ONTOLOGY ETL WORKBENCH
Pre-load the 3 unseen-company episodes from `src/data/demo_samples.json`:
1. `ep_eval_unseen_0000` — Veridian Genomics (Biotech · Leadership Transition)
2. `ep_eval_unseen_0002` — Helios Aero (Aerospace · Regulatory Hold)
3. `ep_eval_unseen_0001` — Zephyr Dynamics (InsurTech · Leadership Transition)

Workbench features:
- Left pane:
  - Sample selector tabs + "Edit Raw Prompt JSON / Comms" toggle so reviewers can inspect or tweak the org chart, ACL rules, and chronological Slack/email/meeting/call/Confluence artifacts.
  - Artifacts rendered as medium-specific timeline cards (Slack message, Email, Meeting Note, Call Transcript, Document) sorted chronologically with timestamps, sender, recipients, and source_id badge.
- Controls bar:
  - Primary CTA button: **"Extract Live via Baseten (L40S)"** — sends `{ system_prompt, user_prompt }` to Lovable Cloud Edge Function `extract-ontology`.
  - Secondary CTA / Fallback: **"Load Reference / Offline Preview"** — loads the curated episode graph instantly (if the Baseten L40S endpoint is still warming from scale-to-zero or unavailable, display a non-blocking banner showing status and letting users inspect the verified graph or retry).
  - Display live run telemetry pills when returned by Edge Function: latency (s), prompt tokens, completion tokens, and real-time client-side verifier checks (`schema_valid`, `provenance_grounding_rate` exact verbatim substring check against artifact bodies, `critical_acl_leak_rate`).
- Right pane (Interactive Extracted Knowledge Graph):
  - **ACL Role Switcher** (`Public`, `Engineering`, `Sales`, `Finance`, `Product`, `Ops`, `HR Restricted`, `Exec Confidential`): dynamically filters visible facts by clearance level and displays a prominent counter badge e.g. `"Redacted: X restricted facts hidden for current role"`.
  - **Temporal Audit Toggle**: switch between `"Active State Only (ACTIVE)"` and `"Full Temporal Audit Trail (including SUPERSEDED)"`, visually striking through superseded facts and linking `superseded_by_source_id`.
  - **Interactive Provenance Grounding Inspector**: clicking any extracted fact card highlights both its primary `(source_id, evidence_quote)` AND every entry in `supporting_evidence` directly inside the left-pane source artifact cards with exact substring highlighting!
  - Tabs to switch between **"Auditable Fact Cards + Entity Chips"**, **"Visual Entity-Relation Graph"**, and **"Raw Output JSON + Model Reasoning"**.

SECTION 4 — INTERACTIVE SOVEREIGN VS. FRONTIER ECONOMICS CALCULATOR
- Anchor defaults strictly on observed benchmark telemetry:
  - SFT v1 8B completion tokens/episode: 1,494.5 (avg prompt: 4,840.7) | throughput: 44.19 episodes/min
  - Frontier DeepSeek-V4-Pro completion tokens/episode: 2,040.9 (avg prompt: 4,610.8) | throughput: 27.85 episodes/min
- Let the user adjust sliders cleanly (clearly labeled as user assumptions, NOT hardcoded vendor quotes):
  - Monthly enterprise episodes volume (e.g., 10k – 5M)
  - Self-hosted / dedicated GPU hourly rate ($/GPU-hr slider)
  - Cloud API prompt & output pricing ($/1M input tokens, $/1M output tokens sliders)
- Output: real-time comparison of Monthly Cost, GPU utilization hours needed (`episodes / (44.19 * 60)`), Tokens saved via compact SFT schema (-26.8% output tokens), and Privacy/Sovereignty posture (zero third-party egress vs. external API).

SECTION 5 — METHOD, REPRODUCIBILITY, THIRD-PARTY MATERIALS, LIMITATIONS & PLATFORMS USED
- **Training Pipeline:**
  - Procedural world generator (`world_gen.py`) + Nebius `DeepSeek-V4-Pro-0813` renderer (`v17`, human-adjudicated 0/41 material unsupported claims across 3 matched episodes) producing 400 `train` / 50 `val` / 100 `eval_unseen` episodes (`Glisu/sovereign-ontology-etl-v1`), mixed with `HuggingFaceH4/ultrachat_200k@train_sft` (`dataset_ratio: [1.0, 0.00035]`) for general retention.
  - Halo LoRA SFT on `1× NVIDIA B200` (177 steps / 3 epochs, 776s / 12m55s, train_loss 0.089, Epoch 3 eval_loss 0.008671, eval_mean_token_accuracy 0.9972) merged cleanly into dense `8,918,026,240` parameters (`Glisu/ministral3-8b-sovereign-ontology-sft-v1`).
- **Reproducibility Commands:** copyable code blocks for dataset eval (`eval_vllm.py`), Modal H100 eval (`modal_eval.py`), Modal general retention eval (`modal_eval.py --mode general`), and Baseten Truss deploy (`truss push baseten --publish`).
- **Limitations:** Synthetic v17 renderer distribution vs. messy multi-MB real enterprise exports; schema strictness penalizes unprompted naming drift in zero-shot baselines; general eval slices (`n=100` GSM8K, `n=140` MMLU-Pro) measure regression signals rather than full leaderboard sweeps.
- **Third-Party Materials:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `whitecircle/halo`, `HuggingFaceH4/ultrachat_200k`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`.
- **`## Platforms used` Section (exact coverage required by competition rules):**
  - **Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813`):** Rendered the 550-episode v1 corpus (400 train / 50 val / 100 `eval_unseen`, ~91.8% average acceptance across splits) and served as the 300-run frontier zero-shot baseline (`1,383,237` prompt / `612,271` completion tokens). Chosen for high-speed OpenAI-compatible inference and strong verbatim quote fidelity verified in v17 human adjudication.
  - **Modal (`NVIDIA B200` + `NVIDIA H100` / `H200` + CPU Volume v2):** Ran Halo LoRA SFT (12m55s on 1× B200), dense checkpoint merging (8.92B params on 49 GB CPU RAM), and all vLLM extraction + GSM8K/MMLU-Pro evaluations sequentially against persistent `/mnt/halo` storage (`vllm-0.32.0-1.3.0`).
  - **Baseten (`Truss docker_server` on `L40S` 48 GB):** Packages and serves `ministral3-8b-sovereign-ontology-sft-v1` via `vllm/vllm-openai:v0.32.0` with scale-to-zero and secret injection (`hf_access_token`) for low-cost production OpenAI-compatible inference behind the live workbench.
  - **Lovable (Web App + Lovable Cloud Edge Functions):** Hosts the public interactive competition writeup, benchmark charts, Sovereign vs. Frontier economics calculator, and live Baseten-backed Ontology ETL Workbench with server-side secret isolation (`BASETEN_API_KEY`).
```

---

## Part B — Lovable Cloud Edge Function (`supabase/functions/extract-ontology/index.ts`)

Create an Edge Function named `extract-ontology` in Lovable Cloud so browsers NEVER see `BASETEN_API_KEY`:

```typescript
const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") {
    return new Response(null, { headers: corsHeaders });
  }

  try {
    const basetenApiKey = Deno.env.get("BASETEN_API_KEY");
    const basetenModelUrl = Deno.env.get("BASETEN_MODEL_URL");
    if (!basetenApiKey || !basetenModelUrl) {
      return new Response(
        JSON.stringify({
          error: "Missing BASETEN_API_KEY or BASETEN_MODEL_URL secret in Lovable Cloud.",
        }),
        { status: 500, headers: { ...corsHeaders, "Content-Type": "application/json" } },
      );
    }

    const body = await req.json();
    const systemPrompt = String(body.system_prompt ?? "");
    const userPrompt = String(body.user_prompt ?? "");
    const maxTokens = Math.min(Math.max(Number(body.max_tokens ?? 4096), 256), 4096);

    if (!systemPrompt || !userPrompt) {
      return new Response(
        JSON.stringify({ error: "Both system_prompt and user_prompt are required." }),
        { status: 400, headers: { ...corsHeaders, "Content-Type": "application/json" } },
      );
    }

    const endpoint = `${basetenModelUrl.replace(/\/+$/, "")}/chat/completions`;
    const startedAt = performance.now();

    const upstream = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${basetenApiKey}`,
      },
      body: JSON.stringify({
        model: "ministral3-8b-sovereign-ontology-sft-v1",
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userPrompt },
        ],
        temperature: 0.0,
        max_tokens: maxTokens,
        seed: 42,
      }),
    });

    const latencyMs = Math.round(performance.now() - startedAt);
    const rawJson = await upstream.json();

    if (!upstream.ok) {
      return new Response(
        JSON.stringify({
          error: `Baseten returned HTTP ${upstream.status}`,
          details: rawJson,
          latency_ms: latencyMs,
        }),
        { status: upstream.status, headers: { ...corsHeaders, "Content-Type": "application/json" } },
      );
    }

    const content = rawJson?.choices?.[0]?.message?.content ?? "";
    const usage = rawJson?.usage ?? {};

    return new Response(
      JSON.stringify({
        content,
        usage,
        latency_ms: latencyMs,
        model: rawJson?.model ?? "ministral3-8b-sovereign-ontology-sft-v1",
      }),
      { status: 200, headers: { ...corsHeaders, "Content-Type": "application/json" } },
    );
  } catch (err) {
    return new Response(
      JSON.stringify({ error: err instanceof Error ? err.message : String(err) }),
      { status: 500, headers: { ...corsHeaders, "Content-Type": "application/json" } },
    );
  }
});
```

---

## Part C — Setup & Publishing Checklist

1. **Deploy Baseten L40S model** (see [`baseten/README.md`](../../baseten/README.md)):
   - Add `hf_access_token` in Baseten Workspace Secrets.
   - Run `.venv/bin/truss login` and `.venv/bin/truss push baseten --publish`.
   - Enable **Scale to zero** on the deployment and copy its OpenAI-compatible `/v1` base URL:
     `https://model-<MODEL_ID>.api.baseten.co/environments/production/sync/v1`
2. **Create Lovable project & add secrets:**
   - Enable Lovable Cloud, paste **Part A** as your prompt, and attach/copy `specs/sovereign-ontology-etl/demo_samples.json` to `src/data/demo_samples.json`.
   - Add the `extract-ontology` Edge Function from **Part B**.
   - Store two secrets in Lovable Cloud Secrets:
     - `BASETEN_API_KEY`: `<your Baseten API key>`
     - `BASETEN_MODEL_URL`: `https://model-<MODEL_ID>.api.baseten.co/environments/production/sync/v1`
3. **Verify & publish:**
   - Test **"Extract Live via Baseten (L40S)"** across all 3 unseen-company episodes (`ep_eval_unseen_0000`, `ep_eval_unseen_0002`, `ep_eval_unseen_0001`).
   - Publish the Lovable app **publicly without sign-in**, then record the published URL in `competition/submission.yaml` (`writeup` and `partner.url`).
