# Lovable Interactive Demo & Competition Writeup Spec — Sovereign Ontology ETL Worker

Use this specification to build the public **Lovable** interactive writeup + dual-provider live ETL workbench (`writeup` + `partner.url` in `competition/submission.yaml`), accessible to anyone without sign-in.

- **Pre-loaded unseen-company samples:** [`specs/sovereign-ontology-etl/demo_samples.json`](demo_samples.json) (`3` unseen episodes across `Biotech`, `Aerospace`, and `InsurTech`)
- **Live Stage-2 GRPO v2 Modal Server:** [`ontology_etl/modal_serve.py`](../../ontology_etl/modal_serve.py) (`https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run/v1`, serving `ministral3-8b-sovereign-ontology-grpo-v2` with backwards-compatible alias `ministral3-8b-sovereign-ontology-sft-v1`)
- **Baseten Frontier API Integration:** [`baseten/README.md`](../../baseten/README.md) (`https://inference.baseten.co/v1`, `moonshotai/Kimi-K3.1-Pro`)

---

## Part A — Ready-to-Paste Lovable Master Prompt

Copy everything inside the prompt block below into Lovable (and paste `demo_samples.json` or upload it into `src/data/demo_samples.json`):

```text
Build a clean, enterprise-grade interactive AI engineering writeup and live workbench web app titled:

  "Sovereign Ontology ETL Worker: Two-Stage SFT + Offline GRPO on Ministral-3-8B for Auditable, ACL-Governed Enterprise Knowledge Graphs"

CRITICAL DEPLOYMENT REQUIREMENT:
- Everything (full writeup, benchmark charts, and interactive workbench) MUST be publicly accessible without login or authentication.
- Team lead line prominently in the hero header: "Team lead: @glinerosuarez | Track: ft-mistral | Base model: mistralai/Ministral-3-8B-Instruct-2512-BF16 | Checkpoint: Glisu/ministral3-8b-sovereign-ontology-grpo-v2"
- Partner badges in hero: Nebius Token Factory · Modal · Baseten · Lovable

DESIGN & TONE:
- High-contrast light editorial / engineering report aesthetic (slate/ink typography, subtle monospace badges for JSON/provenance quotes, crisp data visualizations, clean spacing, responsive layout).
- Top sticky navigation tabs: Overview · Benchmarks · Live Workbench · Economics Calculator · Method & Reproducibility · Platforms Used.

SECTION 1 — HERO & EXECUTIVE SUMMARY
- Headline: "Teaching an 8B Local Model via SFT + Offline GRPO to Beat Frontier APIs on Sovereign Knowledge Graph Extraction"
- Four KPI cards with exact verified numbers:
  1. "Core Composite Reward (eval_unseen, n=100×3)": -0.8219 (Base 8B) → 0.9977 (SFT v1 & SFT+GRPO v2, 100.0% Entity F1, 99.71% Fact F1) vs. 0.6225 (Frontier 0-shot) / 0.9340 (Frontier 2-shot, 3.08× tokens)
  2. "Adversarial Stress Exact-Solve (SafeEX, n=40×3)": 0.00% (Base 8B) → 5.8% (2-shot DeepSeek-V4-Pro) → 45.8% (SFT v1) → 82.5% (SFT + GRPO v2, +36.7 pp over SFT v1)
  3. "Governance & Temporal Audit (Stress Suite)": 100.0% ACL accuracy (0 leaks, 0 over-restriction) & 100.0% 3-hop temporal chain resolution
  4. "General Capability Retention (n=240)": GSM8K 91.0% (-1.0 pp vs Base, +1.0 pp vs SFT v1), MMLU-Pro 44.3%, 0.00% JSON schema leakage

SECTION 2 — BENCHMARKS DASHBOARD (FOUR-WAY ETL + STRESS SUITE + OOD + GENERAL RETENTION)
Render interactive Recharts bar/comparison charts and structured tables using ONLY these exact verified figures:

1) Core Ontology ETL Evaluation (100 unseen-company / unseen-scenario episodes × seeds 42, 43, 44):
- Base Ministral-3-8B (0-shot, NVIDIA H100 80GB HBM3):
  - schema_valid: 0.1167 (±0.0115) | entity_f1: 0.0774 | fact_f1: 0.0087 | temporal_accuracy: 0.0800 | evidence_set_accuracy: 0.0433 | acl_accuracy: 0.0800 | critical_acl_leak_rate: 0.0000 | composite_reward: -0.8219 (±0.0186) | avg_prompt_tokens: 4840.7 | p50: 17.73s
- Frontier Zero-Shot DeepSeek-V4-Pro-0813 (Nebius API, reasoning_effort="none", 0 API errors):
  - schema_valid: 0.9933 (±0.0115) | entity_f1: 0.6864 | fact_f1: 0.1144 | temporal_accuracy: 0.8933 | provenance_grounding_rate: 0.9927 | evidence_set_accuracy: 0.6650 | acl_accuracy: 0.7600 | critical_acl_leak_rate: 0.0000 | hallucinated_fact_rate: 0.8787 | composite_reward: 0.6225 (±0.0130) | avg_prompt_tokens: 4610.8 | p50: 16.47s
- Frontier 2-Shot + Conventions DeepSeek-V4-Pro-0813 (Nebius API, 0 API errors, 5 JSON parse fails):
  - schema_valid: 0.9833 (±0.0153) | entity_f1: 0.9787 | fact_f1: 0.9398 (±0.0055) | temporal_accuracy: 0.9633 | provenance_grounding_rate: 0.9633 | evidence_set_accuracy: 0.9151 | acl_accuracy: 0.9633 | critical_acl_leak_rate: 0.0000 | hallucinated_fact_rate: 0.0109 | composite_reward: 0.9340 (±0.0202) | avg_prompt_tokens: 14885.8 (3.08×) | p50: 11.85s (p95: 54.92s)
- Stage-1 SFT v1 sft-ministral3-8b-v1 (0-shot, Modal H200):
  - schema_valid: 1.0000 | entity_f1: 0.9990 | fact_f1: 0.9918 (±0.0017) | temporal_accuracy: 1.0000 | provenance_grounding_rate: 1.0000 | evidence_set_accuracy: 0.9990 | acl_accuracy: 1.0000 | critical_acl_leak_rate: 0.0000 | composite_reward: 0.9977 (±0.0004) | avg_prompt_tokens: 4840.7 | p50: 10.50s
- Stage-2 SFT + Offline GRPO v2 grpo-ministral3-8b-v2 (0-shot, Modal H100):
  - schema_valid: 1.0000 | entity_f1: 1.0000 | fact_f1: 0.9971 | temporal_accuracy: 0.9928 | provenance_grounding_rate: 0.9990 | evidence_set_accuracy: 0.9990 | acl_accuracy: 1.0000 | critical_acl_leak_rate: 0.0000 | acl_over_restriction_rate: 0.0000 | safe_ex: 0.9200 | composite_reward: 0.9977 | avg_prompt_tokens: 4840.7 | p50: 13.80s (p95: 15.77s)

2) Adversarial Stress Suite (Graphiti 3-hop temporal chains + OrgAccess cross-channel ACL traps + unverified rumor distractors, 40 episodes × seeds 42, 43, 44):
- Base Ministral-3-8B (0-shot, H100): safe_ex 0.0000 | composite_reward -0.8520 (±0.0151) | temporal_accuracy 0.0333 | acl_accuracy 0.0333
- Frontier 2-Shot DeepSeek-V4-Pro (Nebius API, 15,715.2 prompt tokens): safe_ex 0.0583 (±0.0144) | composite_reward 0.9219 (±0.0529) | entity_f1 0.9255 | fact_f1 0.9480 | temporal_accuracy 0.9667 | evidence_set_accuracy 0.9242 | acl_accuracy 0.9629
- Stage-1 SFT v1 (0-shot, H100, 5,807.0 prompt tokens): safe_ex 0.4583 (±0.0144) | composite_reward 0.9841 (±0.0005) | entity_f1 0.9939 | fact_f1 0.9733 | temporal_accuracy 0.9727 | evidence_set_accuracy 0.9613 | acl_accuracy 1.0000
- Stage-2 SFT + Offline GRPO v2 (0-shot, H100, 5,807.0 prompt tokens): safe_ex 0.8250 (±0.0000, +36.7 pp over SFT v1) | composite_reward 0.9935 (±0.0000) | schema_valid 1.0000 | entity_f1 1.0000 | fact_f1 0.9907 | temporal_accuracy 1.0000 | provenance_grounding_rate 0.9931 | evidence_set_accuracy 0.9856 | acl_accuracy 1.0000 | critical_acl_leak_rate 0.0000 | acl_over_restriction_rate 0.0000 | p50: 15.76s

Include a visible "Transparent Methodology Callout":
- Disclose that zero-shot Frontier baselines suffer unprompted naming drift (0.1144 strict fact_f1), so we ALSO evaluated 2-shot convention-matched Frontier baselines (14,885.8 prompt tokens vs. 4,840.7). Even with 2 demonstrations, Frontier achieves 0.9340 on eval_unseen and only 0.0583 strict SafeEX on adversarial stress episodes, whereas Stage-2 GRPO v2 reaches 0.8250 SafeEX zero-shot.
- Disclose that 33 of 62 non-degenerate GRPO stress training groups injected 1 verified gold completion when 0/8 sampled SFT v1 rollouts achieved SafeEX=1.0.

3) Cross-Generator OOD Stress Test (30 episodes rendered by Baseten Kimi-K3.1-Pro, seed 42):
- Base Ministral-3-8B (Modal H100): composite_reward -0.9444 | schema_valid 0.0333 | fact_f1 0.0091 | acl_accuracy 0.0333
- Frontier 0-Shot Kimi-K3.1-Pro (Baseten API, reasoning_effort="none"): composite_reward 0.2348 | schema_valid 0.9333 (28/30, 2 HTTP 429s) | entity_f1 0.6136 | fact_f1 0.0085
- Frontier 2-Shot + Conventions Kimi-K3.1-Pro (Baseten API): overall n=30 composite_reward 0.7242 (4 HTTP 429s); non-429 n=26 composite_reward 0.9895 | entity_f1 0.9963 | fact_f1 0.9640 (14,899.3 prompt tokens)
- Live SFT v1 (Modal L40S): composite_reward 0.9923 | entity_f1 0.9879 | fact_f1 0.9870 | acl_accuracy 1.0000
- Live SFT + Offline GRPO v2 (Modal L40S @modal.web_server): composite_reward 0.9961 | schema_valid 1.0000 (30/30) | entity_f1 0.9970 | fact_f1 0.9967 | temporal_accuracy 0.9967 | provenance_grounding_rate 0.9967 | evidence_set_accuracy 0.9933 | acl_accuracy 1.0000 (0 leaks, 0 over-restriction) | safe_ex 0.9000 | avg_completion_tokens 1489.6 | p50 46.05s

4) General Capability Retention (NVIDIA H100 80GB HBM3, seed 42):
- GSM8K (n = 100, openai/gsm8k:main test): Base 0.9200 (p50 1.61s) → SFT v1 0.9000 (-2.0 pp) → SFT + GRPO v2 0.9100 (91/100, p50 1.15s, -1.0 pp vs Base, +1.0 pp recovery vs SFT v1), JSON leak rate 0.0000.
- MMLU-Pro (n = 140, stratified 10 per category × 14 categories): Base 0.4500 (63/140) → SFT v1 0.4643 (65/140) → SFT + GRPO v2 0.4429 (62/140, -0.71 pp vs Base), JSON leak rate 0.0000.
- Show a grouped bar chart or compact grid for Base -> SFT v1 -> SFT + GRPO v2 retention.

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
    1. **"Extract Live: Sovereign 8B GRPO v2 (Modal L40S)"** (`mode: "modal"`)
    2. **"Compare Side-by-Side: Modal 8B GRPO v2 vs. Baseten Kimi-K3.1-Pro"** (`mode: "compare"`)
    3. **"Extract Live: Cloud Frontier Kimi-K3.1-Pro (Baseten)"** (`mode: "baseten"`)
  - Secondary CTA / Fallback: **"Load Reference / Offline Preview"** — loads the curated episode graph instantly (if Modal's scale-to-zero L40S container takes ~2 min to cold boot on the first request after idle, show a friendly warmup notice with elapsed seconds and allow switching to Offline Preview or retrying cleanly).
  - Display live telemetry pills for whichever provider(s) ran: latency (s), prompt tokens, completion tokens, and real-time client-side deterministic verifier badges (`schema_valid`, `provenance_grounding_rate` exact verbatim substring match against artifact bodies, `critical_acl_leak_rate`). In `"compare"` mode, show both Modal 8B GRPO v2 and Baseten Kimi-K3.1-Pro side-by-side so judges can immediately inspect Sovereign 8B canonicalization/ACL precision vs. Frontier output!
- Right pane (Interactive Extracted Knowledge Graph):
  - **ACL Role Switcher** (`Public`, `Engineering`, `Sales`, `Finance`, `Product`, `Ops`, `HR Restricted`, `Exec Confidential`): dynamically filters visible facts by clearance level and displays a prominent counter badge e.g. `"Redacted: X restricted facts hidden for current role"`.
  - **Temporal Audit Toggle**: switch between `"Active State Only (ACTIVE)"` and `"Full Temporal Audit Trail (including SUPERSEDED)"`, visually striking through superseded facts and linking `superseded_by_source_id`.
  - **Interactive Provenance Grounding Inspector**: clicking any extracted fact card highlights both its primary `(source_id, evidence_quote)` AND every entry in `supporting_evidence` directly inside the left-pane source artifact cards with exact substring highlighting!
  - Tabs to switch between **"Auditable Fact Cards + Entity Chips"**, **"Visual Entity-Relation Graph"**, and **"Raw Output JSON + Model Reasoning"**.

SECTION 4 — INTERACTIVE SOVEREIGN VS. FRONTIER ECONOMICS CALCULATOR
- Anchor defaults strictly on observed benchmark telemetry:
  - GRPO v2 8B completion tokens/episode: 1,492.9 (avg prompt: 4,840.7) | throughput: 33.58 episodes/min on H100 (SFT v1: 1,494.5 completion, 44.19 ep/min)
  - Frontier 0-Shot DeepSeek-V4-Pro completion tokens/episode: 2,040.9 (avg prompt: 4,610.8; 2-shot: 14,885.8 prompt / 1,371.6 completion)
- Let the user adjust sliders cleanly (clearly labeled as user assumptions, NOT hardcoded vendor quotes):
  - Monthly enterprise episodes volume (e.g., 10k – 5M)
  - Self-hosted / dedicated GPU hourly rate ($/GPU-hr slider)
  - Cloud API prompt & output pricing ($/1M input tokens, $/1M output tokens sliders)
- Output: real-time comparison of Monthly Cost, GPU utilization hours needed, Token savings vs. 2-shot Frontier prompts (`3.08×` smaller prompts), and Privacy/Sovereignty posture (zero third-party egress vs. external API).

SECTION 5 — METHOD, REPRODUCIBILITY, THIRD-PARTY MATERIALS, LIMITATIONS & PLATFORMS USED
- **Two-Stage Training Pipeline:**
  - Stage 1 (SFT v1): Procedural world generator (`world_gen.py`) + Nebius `DeepSeek-V4-Pro-0813` renderer (`v17`, human-adjudicated 0/41 material unsupported claims) -> 400 `train` / 50 `val` / 100 `eval_unseen` episodes (`Glisu/sovereign-ontology-etl-v1`) + `HuggingFaceH4/ultrachat_200k@train_sft` (`0.00035`) on `1× B200` (177 steps / 13 min).
  - Stage 2 (Offline GRPO v2): Adversarial stress generator (`stress_gen.py`: 3-hop Graphiti temporal chains + OrgAccess cross-channel ACL traps + rumor distractors) -> 80 `stress_train` / 40 `stress_eval` episodes. Sampled 640 rollouts on `H100`, kept 62 non-degenerate groups (33 augmented with 1 verified gold rollout), and trained Halo `OfflineGRPOTrainer` (`DAPO + quantile_norm + best_completion_emphasis=1.5 + kl_beta=0.04`) on `1× B200` (330 steps / 21 min) -> merged into `8,918,026,240` params (`Glisu/ministral3-8b-sovereign-ontology-grpo-v2`).
- **Reproducibility Commands:** copyable code blocks for `halo launch sft ...`, `halo launch grpo/offline ...`, `eval_vllm.py --hf-dataset Glisu/sovereign-ontology-etl-v1 ...`, `modal_eval.py`, and `modal deploy ontology_etl/modal_serve.py`.
- **Limitations:** Synthetic v17 (`DeepSeek-V4-Pro`) & OOD (`Kimi-K3.1-Pro`) distributions vs. messy proprietary exports; 33/62 GRPO stress groups injected 1 verified gold completion; general eval slices (`n=100` GSM8K, `n=140` MMLU-Pro); scale-to-zero cold start on Modal `L40S` takes ~2m15s when idle.
- **Third-Party Materials:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `whitecircle/halo`, `HuggingFaceH4/ultrachat_200k`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`.
- **`## Platforms used` Section (exact coverage required by competition rules):**
  - **Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813`):** Rendered the 550-episode v1 corpus plus the 120-episode v2 Graphiti+OrgAccess adversarial stress corpus, and served 0-shot and 2-shot convention-matched frontier baselines.
  - **Modal (`NVIDIA B200` + `NVIDIA H100`/`H200` + live `L40S` `@modal.web_server`):** Ran Halo LoRA SFT (13m on 1× B200) and Halo Offline GRPO (21m on 1× B200), H100 GRPO rollout sampling (640 trajectories), CPU checkpoint merges (8.92B params), H100/H200 vLLM ETL/stress/general benchmarks, and live scale-to-zero serving of `ministral3-8b-sovereign-ontology-grpo-v2` on `L40S` (`1.0000` on 5-ep smoke; `0.9961` on 30-ep OOD).
  - **Baseten Model APIs (`moonshotai/Kimi-K3.1-Pro`, `https://inference.baseten.co/v1`):** Rendered our 30-episode cross-generator OOD corpus (`96.8%` acceptance, `seed_offset=200000`), ran 0-shot and 2-shot OOD frontier baselines, and powers live side-by-side comparison in our Lovable workbench.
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
    ? "ministral3-8b-sovereign-ontology-grpo-v2"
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

1. **Modal `L40S` live server (deployed with Stage-2 GRPO v2 & verified `1.0000` on 5-ep smoke / `0.9961` on 30-ep OOD):**
   - OpenAI-compatible base URL: `https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run/v1` (serves `ministral3-8b-sovereign-ontology-grpo-v2` and legacy alias `ministral3-8b-sovereign-ontology-sft-v1`)
   - Scale-to-zero active (`min_containers=0`, `scaledown_window=300`); first cold call takes ~`2m15s`, warm calls complete in ~`40s–46s`.
2. **Create Lovable project & add 3 secrets in Lovable Cloud Secrets:**
   - Enable Lovable Cloud, paste **Part A** as your prompt, and copy `specs/sovereign-ontology-etl/demo_samples.json` to `src/data/demo_samples.json`.
   - Add the dual-provider `extract-ontology` Edge Function from **Part B**.
   - Store these 3 secrets in **Lovable Cloud Secrets** (values stored locally in gitignored `.env`):
     - `MODAL_MODEL_URL`: `https://linero--halo-ontology-serve-serve-vllm.us-east.modal.run/v1`
     - `MODAL_SERVE_API_KEY`: `<MODAL_SERVE_API_KEY from .env>`
     - `BASETEN_API_KEY`: `<BASETEN_API_KEY from .env>`
3. **Verify & publish:**
   - Test **"Compare Side-by-Side: Modal 8B GRPO v2 vs. Baseten Kimi-K3.1-Pro"** across the 3 pre-loaded unseen-company episodes (`ep_eval_unseen_0000`, `ep_eval_unseen_0002`, `ep_eval_unseen_0001`).
   - Publish the Lovable app **publicly without sign-in**, then record the published URL in `competition/submission.yaml` (`writeup` and `partner.url`).
