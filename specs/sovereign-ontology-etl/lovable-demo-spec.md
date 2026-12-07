# Lovable Interactive Demo & Competition Writeup Spec — Sovereign Ontology ETL Worker

Use this specification to build the public **Lovable** interactive writeup + dual-provider live ETL workbench (`writeup` + `partner.url` in `competition/submission.yaml`), accessible to anyone without sign-in.

- **Pre-loaded unseen-company samples:** [`specs/sovereign-ontology-etl/demo_samples.json`](demo_samples.json) (`3` unseen episodes across `Biotech`, `Aerospace`, and `InsurTech`)
- **Live SFT v1 Modal Server:** [`ontology_etl/modal_serve.py`](../../ontology_etl/modal_serve.py) (`https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run/v1`)
- **Baseten Frontier API Integration:** [`baseten/README.md`](../../baseten/README.md) (`https://inference.baseten.co/v1`, `moonshotai/Kimi-K3.1-Pro`)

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

2) Cross-Generator OOD Stress Test (30 episodes rendered by Baseten Kimi-K3.1-Pro, seed 42):
- Base Ministral-3-8B (Modal H100): composite_reward -0.9444 | schema_valid 0.0333 | fact_f1 0.0091 | acl_accuracy 0.0333
- Frontier Kimi-K3.1-Pro (Baseten Model APIs, reasoning_effort="none"): composite_reward 0.2348 | schema_valid 0.9333 (28/30, 2 HTTP 429s) | entity_f1 0.6136 | fact_f1 0.0085 | temporal_accuracy 0.1000 | acl_accuracy 0.1000 | provenance_grounding_rate 0.9333 | p50 11.10s
- Live SFT v1 sft-ministral3-8b-v1 (Modal L40S @modal.web_server): composite_reward 0.9923 | schema_valid 1.0000 (30/30) | entity_f1 0.9879 | fact_f1 0.9870 | temporal_accuracy 1.0000 | acl_accuracy 1.0000 (0 leaks) | provenance_grounding_rate 0.9967 | evidence_set_accuracy 0.9930 | avg_completion_tokens 1491.6 | p50 42.43s (p95 168.55s includes one cold start)
- Key takeaway: Even when evaluated on communications rendered by a completely distinct model family (Kimi-K3.1-Pro instead of DeepSeek-V4-Pro-0813), 8B SFT v1 keeps 0.9923 composite reward with 100% ACL and temporal accuracy, ruling out single-renderer overfitting.

3) General Capability Retention (NVIDIA H100 80GB HBM3, seed 42):
- GSM8K (n = 100, openai/gsm8k:main test): Base 0.9200 (92/100, p50 1.61s) vs. SFT v1 0.9000 (90/100, p50 1.32s), delta -2.0 pp, JSON leak rate 0.0000 (0/100).
- MMLU-Pro (n = 140, stratified 10 per category × 14 categories): Base 0.4500 (63/140, p50 0.09s) vs. SFT v1 0.4643 (65/140, p50 0.08s), delta +1.43 pp, JSON leak rate 0.0000 (0/140).
- Show a grouped bar chart or compact grid for the 14 MMLU-Pro categories.

SECTION 3 — DUAL-PROVIDER LIVE SOVEREIGN ONTOLOGY ETL WORKBENCH
Pre-load the 3 unseen-company episodes from `src/data/demo_samples.json`:
1. `ep_eval_unseen_0000` — Veridian Genomics (Biotech · Leadership Transition)
2. `ep_eval_unseen_0002` — Helios Aero (Aerospace · Regulatory Hold)
3. `ep_eval_unseen_0001` — Zephyr Dynamics (InsurTech · Leadership Transition)

Workbench features:
- Left pane:
  - Sample selector tabs + "Edit Raw Prompt JSON / Comms" toggle so reviewers can inspect or tweak the org chart, ACL rules, and chronological Slack/email/meeting/call/Confluence artifacts.
  - Artifacts rendered as medium-specific timeline cards (Slack message, Email, Meeting Note, Call Transcript, Document) sorted chronologically with timestamps, sender, recipients, and source_id badge.
- Controls bar (Dual-Provider Live Mode via `extract-ontology` Edge Function):
  - Provider mode segmented control:
    1. **"Extract Live: Sovereign 8B SFT (Modal L40S)"** (`mode: "modal"`)
    2. **"Compare Side-by-Side: Modal 8B SFT vs. Baseten Kimi-K3.1-Pro"** (`mode: "compare"`)
    3. **"Extract Live: Cloud Frontier Kimi-K3.1-Pro (Baseten)"** (`mode: "baseten"`)
  - Secondary CTA / Fallback: **"Load Reference / Offline Preview"** — loads the curated episode graph instantly (if Modal's scale-to-zero L40S container takes ~2 min to cold boot on the first request after idle, show a friendly warmup notice with elapsed seconds and allow switching to Offline Preview or retrying cleanly).
  - Display live telemetry pills for whichever provider(s) ran: latency (s), prompt tokens, completion tokens, and real-time client-side deterministic verifier badges (`schema_valid`, `provenance_grounding_rate` exact verbatim substring match against artifact bodies, `critical_acl_leak_rate`). In `"compare"` mode, show both Modal 8B SFT and Baseten Kimi-K3.1-Pro side-by-side so judges can immediately inspect Sovereign 8B canonicalization/ACL precision vs. Frontier zero-shot output!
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
- **Reproducibility Commands:** copyable code blocks for Nebius/Baseten dataset build (`build_dataset.py`), endpoint eval (`eval_vllm.py`), Modal H100 eval (`modal_eval.py`), Modal general retention eval (`modal_eval.py --mode general`), and live Modal `L40S` serving (`modal deploy ontology_etl/modal_serve.py`).
- **Limitations:** Synthetic v17 (`DeepSeek-V4-Pro`) & OOD (`Kimi-K3.1-Pro`) distributions vs. messy multi-MB real enterprise exports; schema strictness penalizes unprompted naming drift in zero-shot baselines; general eval slices (`n=100` GSM8K, `n=140` MMLU-Pro) measure regression signals rather than full leaderboard sweeps; scale-to-zero cold start on Modal `L40S` takes ~2m15s when idle.
- **Third-Party Materials:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `whitecircle/halo`, `HuggingFaceH4/ultrachat_200k`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`.
- **`## Platforms used` Section (exact coverage required by competition rules):**
  - **Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813`):** Rendered the 550-episode v1 corpus (400 train / 50 val / 100 `eval_unseen`, ~91.8% acceptance) and served as the 300-run frontier zero-shot baseline (`1,383,237` prompt / `612,271` completion tokens). Chosen for high-speed OpenAI-compatible inference and strong verbatim quote fidelity verified in v17 human adjudication.
  - **Modal (`NVIDIA B200` + `NVIDIA H100` / `H200` + live `L40S` `@modal.web_server`):** Ran Halo LoRA SFT (12m55s on 1× B200), dense checkpoint merging (8.92B params on 49 GB CPU RAM), batch vLLM + GSM8K/MMLU-Pro evaluations against `/mnt/halo` (`vllm-0.32.0-1.3.0`), and live scale-to-zero OpenAI-compatible serving of `ministral3-8b-sovereign-ontology-sft-v1` on `L40S` (`1.0000` composite reward on 5-ep live smoke; `0.9923` on 30-ep OOD).
  - **Baseten Model APIs (`moonshotai/Kimi-K3.1-Pro`, `https://inference.baseten.co/v1`):** Generated our 30-episode cross-generator OOD stress corpus (`96.8%` acceptance, 1 rejection, `seed_offset=200000`) to rule out DeepSeek renderer overfitting, ran the 30-episode frontier OOD baseline (`0.2348` composite reward), and powers the live side-by-side cloud frontier comparison in our Lovable workbench.
  - **Lovable (Web App + Lovable Cloud Edge Functions):** Hosts the public interactive competition writeup, benchmark charts, Sovereign vs. Frontier economics calculator, and dual-provider live Workbench with server-side secret isolation (`MODAL_MODEL_URL`, `MODAL_SERVE_API_KEY`, `BASETEN_API_KEY`).
```

---

## Part B — Dual-Provider Lovable Cloud Edge Function (`supabase/functions/extract-ontology/index.ts`)

Create an Edge Function named `extract-ontology` in Lovable Cloud supporting `mode: "modal" | "baseten" | "compare"` so browsers NEVER see `MODAL_SERVE_API_KEY` or `BASETEN_API_KEY`:

```typescript
const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

interface ProviderResult {
  provider: "modal" | "baseten";
  model: string;
  ok: boolean;
  status: number;
  content: string;
  usage: Record<string, unknown>;
  latency_ms: number;
  error?: string;
}

async function callProvider(
  provider: "modal" | "baseten",
  systemPrompt: string,
  userPrompt: string,
  maxTokens: number,
): Promise<ProviderResult> {
  const isModal = provider === "modal";
  const baseUrl = isModal
    ? (Deno.env.get("MODAL_MODEL_URL") ?? "")
    : "https://inference.baseten.co/v1";
  const apiKey = isModal
    ? (Deno.env.get("MODAL_SERVE_API_KEY") ?? "")
    : (Deno.env.get("BASETEN_API_KEY") ?? "");
  const model = isModal
    ? "ministral3-8b-sovereign-ontology-sft-v1"
    : "moonshotai/Kimi-K3.1-Pro";

  if (!baseUrl || !apiKey) {
    return {
      provider,
      model,
      ok: false,
      status: 500,
      content: "",
      usage: {},
      latency_ms: 0,
      error: isModal
        ? "Missing MODAL_MODEL_URL or MODAL_SERVE_API_KEY secret in Lovable Cloud."
        : "Missing BASETEN_API_KEY secret in Lovable Cloud.",
    };
  }

  const endpoint = `${baseUrl.replace(/\/+$/, "")}/chat/completions`;
  const payload: Record<string, unknown> = {
    model,
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    temperature: 0.0,
    max_tokens: maxTokens,
    seed: 42,
  };
  if (!isModal) {
    // Critical for Kimi-K3.1-Pro so output tokens aren't spent on hidden reasoning.
    payload.reasoning_effort = "none";
  }

  const startedAt = performance.now();
  const upstream = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify(payload),
  });
  const latencyMs = Math.round(performance.now() - startedAt);
  const rawJson = await upstream.json();

  if (!upstream.ok) {
    return {
      provider,
      model,
      ok: false,
      status: upstream.status,
      content: "",
      usage: {},
      latency_ms: latencyMs,
      error: `${provider} returned HTTP ${upstream.status}`,
    };
  }

  return {
    provider,
    model: String(rawJson?.model ?? model),
    ok: true,
    status: 200,
    content: String(rawJson?.choices?.[0]?.message?.content ?? ""),
    usage: (rawJson?.usage ?? {}) as Record<string, unknown>,
    latency_ms: latencyMs,
  };
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") {
    return new Response(null, { headers: corsHeaders });
  }

  try {
    const body = await req.json();
    const systemPrompt = String(body.system_prompt ?? "");
    const userPrompt = String(body.user_prompt ?? "");
    const mode = String(body.mode ?? "modal") as "modal" | "baseten" | "compare";
    const maxTokens = Math.min(Math.max(Number(body.max_tokens ?? 4096), 256), 4096);

    if (!systemPrompt || !userPrompt) {
      return new Response(
        JSON.stringify({ error: "Both system_prompt and user_prompt are required." }),
        { status: 400, headers: { ...corsHeaders, "Content-Type": "application/json" } },
      );
    }

    if (mode === "compare") {
      const [modalRes, basetenRes] = await Promise.all([
        callProvider("modal", systemPrompt, userPrompt, maxTokens),
        callProvider("baseten", systemPrompt, userPrompt, maxTokens),
      ]);
      return new Response(
        JSON.stringify({ mode: "compare", modal: modalRes, baseten: basetenRes }),
        { status: 200, headers: { ...corsHeaders, "Content-Type": "application/json" } },
      );
    }

    const single = await callProvider(
      mode === "baseten" ? "baseten" : "modal",
      systemPrompt,
      userPrompt,
      maxTokens,
    );
    return new Response(JSON.stringify({ mode, ...single }), {
      status: single.ok ? 200 : single.status,
      headers: { ...corsHeaders, "Content-Type": "application/json" },
    });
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

1. **Modal `L40S` live server (already deployed & verified `5/5`):**
   - OpenAI-compatible base URL: `https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run/v1`
   - Scale-to-zero active (`min_containers=0`, `scaledown_window=300`); first cold call takes ~`2m15s`, warm calls complete in ~`40s`.
2. **Create Lovable project & add 3 secrets in Lovable Cloud Secrets:**
   - Enable Lovable Cloud, paste **Part A** as your prompt, and copy `specs/sovereign-ontology-etl/demo_samples.json` to `src/data/demo_samples.json`.
   - Add the dual-provider `extract-ontology` Edge Function from **Part B**.
   - Store these 3 secrets in **Lovable Cloud Secrets** (values stored locally in gitignored `.env`):
     - `MODAL_MODEL_URL`: `https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run/v1`
     - `MODAL_SERVE_API_KEY`: `<MODAL_SERVE_API_KEY from .env>`
     - `BASETEN_API_KEY`: `<BASETEN_API_KEY from .env>`
3. **Verify & publish:**
   - Test **"Compare Side-by-Side: Modal 8B SFT vs. Baseten Kimi-K3.1-Pro"** across the 3 pre-loaded unseen-company episodes (`ep_eval_unseen_0000`, `ep_eval_unseen_0002`, `ep_eval_unseen_0001`).
   - Publish the Lovable app **publicly without sign-in**, then record the published URL in `competition/submission.yaml` (`writeup` and `partner.url`).
